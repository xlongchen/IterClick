from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset


_UINT8_MAX = np.float32(255.0)
_PETCT_INPUT_MIN = np.float32(-1.6)
_PETCT_INPUT_RANGE = np.float32(3.2)


def _as_hw(image_size: Optional[Sequence[int]]) -> Optional[Tuple[int, int]]:
    if image_size is None:
        return None
    if len(image_size) != 2:
        raise ValueError(f"image_size must contain [height, width], got {image_size}")
    return int(image_size[0]), int(image_size[1])


def _read_split_file(split_file: Path) -> List[str]:
    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file not found: {split_file}. Check data.root and data.split_dir."
        )
    ids: List[str] = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if item and not item.startswith("#"):
            if "/" in item or "\\" in item or item.split("_")[0] in {"", ".", ".."}:
                raise ValueError("Expected slice keys, not paths")
            ids.append(item)
    if not ids:
        raise ValueError(f"Split file is empty: {split_file}")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate slice key in split")
    return ids


def _limit_sample_ids(
    sample_ids: List[str],
    max_samples: Optional[int],
    random_subset: bool,
    seed: int,
) -> List[str]:
    if max_samples is None or max_samples <= 0 or max_samples >= len(sample_ids):
        return sample_ids
    if not random_subset:
        return sample_ids[:max_samples]
    rng = random.Random(seed)
    selected = list(sample_ids)
    rng.shuffle(selected)
    return selected[:max_samples]


def _read_gray_png(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read grayscale image: {path}")
    return image


def _normalize_image(image: np.ndarray, mode: str) -> np.ndarray:
    image = image.astype(np.float32)
    if mode == "petct_default":
        # Published post-PNG contract: linearly map uint8 [0, 255] to [-1.6, 1.6].
        return image / _UINT8_MAX * _PETCT_INPUT_RANGE + _PETCT_INPUT_MIN
    if mode == "zero_one":
        return image / _UINT8_MAX
    if mode == "none":
        return image
    if mode == "zscore":
        scale = _UINT8_MAX if image.max() > 1.0 else np.float32(1.0)
        image = image / scale
        mean = float(image.mean())
        std = float(image.std())
        return (image - mean) / max(std, 1e-6)
    raise ValueError(f"Unsupported normalization mode: {mode}")


def _binarize_mask(mask: np.ndarray, threshold: float) -> np.ndarray:
    mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask = mask / 255.0
    return (mask >= threshold).astype(np.float32)


def _resize(image: np.ndarray, image_size: Optional[Tuple[int, int]], is_mask: bool) -> np.ndarray:
    if image_size is None:
        return image
    height, width = image_size
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _pad_tensor_list(tensors: Iterable[torch.Tensor], fill_value: float) -> torch.Tensor:
    tensors = list(tensors)
    if not tensors:
        raise ValueError("Cannot collate an empty batch.")
    max_channels = max(t.shape[0] for t in tensors)
    max_height = max(t.shape[-2] for t in tensors)
    max_width = max(t.shape[-1] for t in tensors)
    output = tensors[0].new_full((len(tensors), max_channels, max_height, max_width), fill_value)
    for index, tensor in enumerate(tensors):
        channels, height, width = tensor.shape
        output[index, :channels, :height, :width] = tensor
    return output


class PETCTPromptDataset(Dataset):
    """Aligned grayscale PET, CT, reference and optional prompt-source PNG files.

    Expected default layout:

    <root>/<patient_id>/<sample_id>_PET.png
    <root>/<patient_id>/<sample_id>_CT.png
    <root>/<patient_id>/<sample_id>_mask.png

    The patient folder is inferred as the prefix before the first underscore.
    A flat-root fallback is also tried for convenience.
    """

    def __init__(
        self,
        root: str | Path,
        split_file: str | Path,
        split_key: str = "train",
        image_size: Optional[Sequence[int]] = None,
        pet_suffix: str = "_PET.png",
        ct_suffix: str = "_CT.png",
        mask_suffix: str = "_mask.png",
        patient_subdirs: bool = True,
        normalization: str = "petct_default",
        mask_threshold: float = 0.5,
        augment: bool = False,
        flip_probability: float = 0.5,
        rotate90_probability: float = 0.0,
        max_samples: Optional[int] = None,
        random_subset: bool = False,
        subset_seed: int = 2026,
        prompt_source_mask: Optional[Dict[str, Any]] = None,
        prompt_source_masks: Optional[Dict[str, Dict[str, Any]]] = None,
        output_root: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.split_file = Path(split_file)
        self.split_key = str(split_key)
        self.sample_ids = _limit_sample_ids(
            _read_split_file(self.split_file),
            max_samples=max_samples,
            random_subset=random_subset,
            seed=subset_seed,
        )
        self.image_size = _as_hw(image_size)
        self.pet_suffix = pet_suffix
        self.ct_suffix = ct_suffix
        self.mask_suffix = mask_suffix
        self.patient_subdirs = patient_subdirs
        self.normalization = normalization
        self.mask_threshold = float(mask_threshold)
        self.augment = augment
        self.flip_probability = float(flip_probability)
        self.rotate90_probability = float(rotate90_probability)
        self.output_root = output_root
        self.prompt_source_specs = self._normalize_prompt_source_specs(
            prompt_source_mask=prompt_source_mask,
            prompt_source_masks=prompt_source_masks,
        )

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _patient_id(self, sample_id: str) -> str:
        return sample_id.split("_")[0]

    def _candidate_paths(self, sample_id: str, suffix: str) -> List[Path]:
        paths: List[Path] = []
        if self.patient_subdirs:
            paths.append(self.root / self._patient_id(sample_id) / f"{sample_id}{suffix}")
        paths.append(self.root / f"{sample_id}{suffix}")
        return paths

    def _resolve_image_path(self, sample_id: str, suffix: str) -> Path:
        candidates = self._candidate_paths(sample_id, suffix)
        for path in candidates:
            if path.exists():
                return path
        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not find image for id={sample_id}, suffix={suffix}. Tried: {searched}")

    def _normalize_prompt_source_specs(
        self,
        prompt_source_mask: Optional[Dict[str, Any]],
        prompt_source_masks: Optional[Dict[str, Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        specs: Dict[str, Dict[str, Any]] = {}
        legacy_cfg = dict(prompt_source_mask or {})
        if legacy_cfg.get("enabled", False):
            legacy_kind = str(legacy_cfg.get("kind", "fn"))
            legacy_name = str(legacy_cfg.get("name", legacy_cfg.get("alias", "auto_fn" if legacy_kind == "fn" else legacy_kind)))
            specs[legacy_name] = legacy_cfg

        for name, raw_cfg in dict(prompt_source_masks or {}).items():
            cfg = dict(raw_cfg or {})
            if cfg.get("enabled", True):
                cfg.setdefault("name", name)
                specs[str(name)] = cfg

        for name, cfg in specs.items():
            if cfg.get("root") is None:
                raise ValueError(f"data prompt source '{name}' requires a root path.")
        return specs

    def _prompt_source_candidates(self, sample_id: str, source_cfg: Dict[str, Any]) -> List[Path]:
        kind = str(source_cfg.get("kind", "fn"))
        suffix = str(source_cfg.get("suffix", f"_{kind}.png"))
        root_path = Path(source_cfg["root"])
        if self.output_root is not None and not root_path.is_absolute():
            root_path = Path(self.output_root) / root_path
        split_subdirs = bool(source_cfg.get("split_subdirs", True))
        patient_subdirs = bool(source_cfg.get("patient_subdirs", True))
        patient_id = self._patient_id(sample_id)
        roots = [root_path]
        if split_subdirs:
            roots.insert(0, root_path / self.split_key)

        paths: List[Path] = []
        for root in roots:
            if patient_subdirs:
                paths.append(root / kind / patient_id / f"{sample_id}{suffix}")
                paths.append(root / patient_id / f"{sample_id}{suffix}")
            paths.append(root / kind / f"{sample_id}{suffix}")
            paths.append(root / f"{sample_id}{suffix}")
        return paths

    def _read_prompt_source_mask(self, sample_id: str, source_cfg: Dict[str, Any]) -> Optional[np.ndarray]:
        candidates = self._prompt_source_candidates(sample_id, source_cfg)
        for path in candidates:
            if path.exists():
                return _read_gray_png(path)
        if str(source_cfg.get("missing", "error")) == "zeros":
            return None
        searched = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not find prompt source mask for id={sample_id}. Tried: {searched}")

    def _read_prompt_source_masks(self, sample_id: str) -> Dict[str, Optional[np.ndarray]]:
        return {
            name: self._read_prompt_source_mask(sample_id, source_cfg)
            for name, source_cfg in self.prompt_source_specs.items()
        }

    def _read_sample(self, sample_id: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pet = _read_gray_png(self._resolve_image_path(sample_id, self.pet_suffix))
        ct = _read_gray_png(self._resolve_image_path(sample_id, self.ct_suffix))
        mask = _read_gray_png(self._resolve_image_path(sample_id, self.mask_suffix))
        return pet, ct, mask

    def _augment(
        self,
        pet: np.ndarray,
        ct: np.ndarray,
        mask: np.ndarray,
        prompt_sources: Dict[str, Optional[np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Optional[np.ndarray]]]:
        if random.random() < self.flip_probability:
            pet = np.fliplr(pet)
            ct = np.fliplr(ct)
            mask = np.fliplr(mask)
            prompt_sources = {
                name: np.fliplr(source) if source is not None else None
                for name, source in prompt_sources.items()
            }
        if random.random() < self.flip_probability:
            pet = np.flipud(pet)
            ct = np.flipud(ct)
            mask = np.flipud(mask)
            prompt_sources = {
                name: np.flipud(source) if source is not None else None
                for name, source in prompt_sources.items()
            }
        if self.rotate90_probability > 0.0 and random.random() < self.rotate90_probability:
            k = random.randint(1, 3)
            pet = np.rot90(pet, k)
            ct = np.rot90(ct, k)
            mask = np.rot90(mask, k)
            prompt_sources = {
                name: np.rot90(source, k) if source is not None else None
                for name, source in prompt_sources.items()
            }
        return pet, ct, mask, prompt_sources

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample_id = self.sample_ids[index]
        pet, ct, mask = self._read_sample(sample_id)
        prompt_sources = self._read_prompt_source_masks(sample_id)

        pet = _resize(pet, self.image_size, is_mask=False)
        ct = _resize(ct, self.image_size, is_mask=False)
        mask = _resize(mask, self.image_size, is_mask=True)
        for name, source in list(prompt_sources.items()):
            source_cfg = self.prompt_source_specs[name]
            if source is None and str(source_cfg.get("missing", "error")) == "zeros":
                prompt_sources[name] = np.zeros_like(mask)
            elif source is not None:
                prompt_sources[name] = _resize(source, self.image_size, is_mask=True)

        if self.augment:
            pet, ct, mask, prompt_sources = self._augment(pet, ct, mask, prompt_sources)

        pet = _normalize_image(np.ascontiguousarray(pet), self.normalization)
        ct = _normalize_image(np.ascontiguousarray(ct), self.normalization)
        mask = _binarize_mask(np.ascontiguousarray(mask), self.mask_threshold)
        for name, source in list(prompt_sources.items()):
            if source is not None:
                threshold = float(self.prompt_source_specs[name].get("threshold", 0.5))
                prompt_sources[name] = _binarize_mask(np.ascontiguousarray(source), threshold)

        image = np.stack([pet, ct], axis=0).astype(np.float32)
        target = mask[None, ...].astype(np.float32)
        sample: Dict[str, Any] = {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(target),
            "id": sample_id,
        }
        tensor_sources = {
            name: torch.from_numpy(source[None, ...].astype(np.float32))
            for name, source in prompt_sources.items()
            if source is not None
        }
        if tensor_sources:
            sample["prompt_source_masks"] = tensor_sources
            legacy_source = tensor_sources.get("auto_fn", next(iter(tensor_sources.values())))
            sample["prompt_source_mask"] = legacy_source
        return sample


class RepeatedDataset(Dataset):
    """Repeat a small dataset so it remains visible in mixed-domain training."""

    def __init__(self, dataset: Dataset, repeats: int, name: str = "") -> None:
        if len(dataset) == 0:
            raise ValueError(f"Cannot repeat an empty dataset: {name}")
        self.dataset = dataset
        self.repeats = max(1, int(repeats))
        self.name = name

    def __len__(self) -> int:
        return len(self.dataset) * self.repeats

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.dataset[index % len(self.dataset)]


def collate_petct(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    images = _pad_tensor_list((item["image"] for item in batch), fill_value=0.0)
    masks = _pad_tensor_list((item["mask"] for item in batch), fill_value=0.0)
    collated = {
        "image": images,
        "mask": masks,
        "id": [item["id"] for item in batch],
    }
    source_names = sorted(
        {
            source_name
            for item in batch
            for source_name in item.get("prompt_source_masks", {}).keys()
        }
    )
    if source_names:
        source_masks: Dict[str, torch.Tensor] = {}
        for source_name in source_names:
            if all(source_name in item.get("prompt_source_masks", {}) for item in batch):
                source_masks[source_name] = _pad_tensor_list(
                    (item["prompt_source_masks"][source_name] for item in batch),
                    fill_value=0.0,
                )
        if source_masks:
            collated["prompt_source_masks"] = source_masks
            collated["prompt_source_mask"] = source_masks.get("auto_fn", next(iter(source_masks.values())))
    return collated


def _split_path(data_cfg: Dict[str, Any], split_key: str) -> Path:
    split_dir = Path(data_cfg.get("split_dir", data_cfg["root"]))
    split_name = data_cfg.get(f"{split_key}_split")
    if split_name is None:
        split_name = f"{split_key}.txt"
    return split_dir / split_name


def _max_samples_for_split(data_cfg: Dict[str, Any], split_key: str) -> Optional[int]:
    subset_cfg = dict(data_cfg.get("subset", {}))
    if not subset_cfg.get("enabled", False):
        return None
    value = subset_cfg.get(f"max_{split_key}_samples")
    if value is None:
        value = subset_cfg.get("max_samples")
    if value is None:
        return None
    return int(value)


def _merge_nested_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_nested_dict(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _config_for_train_source(config: Dict[str, Any], source_cfg: Dict[str, Any]) -> Dict[str, Any]:
    data_cfg = dict(config["data"])
    data_cfg.pop("train_sources", None)
    metadata_keys = {"name", "repeat", "repeats", "weight"}
    for key, value in dict(source_cfg).items():
        if key in metadata_keys:
            continue
        if isinstance(value, dict) and isinstance(data_cfg.get(key), dict):
            data_cfg[key] = _merge_nested_dict(dict(data_cfg[key]), value)
        else:
            data_cfg[key] = value

    source_config = dict(config)
    source_config["data"] = data_cfg
    return source_config


def build_petct_train_dataset_from_config(config: Dict[str, Any]) -> Dataset:
    data_cfg = dict(config["data"])
    train_sources = list(data_cfg.get("train_sources", []))
    if not train_sources:
        return build_petct_dataset_from_config(config, split_key="train", augment=None)

    datasets: List[Dataset] = []
    for source_index, raw_source_cfg in enumerate(train_sources):
        source_cfg = dict(raw_source_cfg or {})
        source_name = str(source_cfg.get("name", f"source_{source_index}"))
        source_dataset = build_petct_dataset_from_config(
            _config_for_train_source(config, source_cfg),
            split_key="train",
            augment=None,
        )
        repeats = int(source_cfg.get("repeats", source_cfg.get("repeat", 1)))
        if repeats > 1:
            source_dataset = RepeatedDataset(source_dataset, repeats=repeats, name=source_name)
        datasets.append(source_dataset)

    if not datasets:
        raise ValueError("data.train_sources is enabled but contains no sources.")
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def build_petct_dataset_from_config(
    config: Dict[str, Any],
    split_key: str,
    augment: Optional[bool] = None,
) -> PETCTPromptDataset:
    data_cfg = dict(config["data"])
    dataset_cfg = dict(data_cfg.get("dataset", {}))
    aug_cfg = dict(data_cfg.get("augmentation", {}))
    subset_cfg = dict(data_cfg.get("subset", {}))
    if augment is None:
        augment = bool(aug_cfg.get("enabled", False) and split_key == "train")
    return PETCTPromptDataset(
        root=data_cfg["root"],
        split_file=_split_path(data_cfg, split_key),
        split_key=split_key,
        image_size=data_cfg.get("image_size"),
        pet_suffix=dataset_cfg.get("pet_suffix", "_PET.png"),
        ct_suffix=dataset_cfg.get("ct_suffix", "_CT.png"),
        mask_suffix=dataset_cfg.get("mask_suffix", "_mask.png"),
        patient_subdirs=bool(dataset_cfg.get("patient_subdirs", True)),
        normalization=dataset_cfg.get("normalization", "petct_default"),
        mask_threshold=float(dataset_cfg.get("mask_threshold", 0.5)),
        augment=augment,
        flip_probability=float(aug_cfg.get("flip_probability", 0.5)),
        rotate90_probability=float(aug_cfg.get("rotate90_probability", 0.0)),
        max_samples=_max_samples_for_split(data_cfg, split_key),
        random_subset=bool(subset_cfg.get("random_subset", False)),
        subset_seed=int(subset_cfg.get("seed", config.get("seed", 2026))),
        prompt_source_mask=data_cfg.get("prompt_source_mask"),
        prompt_source_masks=data_cfg.get("prompt_source_masks"),
        output_root=config.get("output_root"),
    )


def build_petct_datasets(config: Dict[str, Any]) -> Tuple[Dataset, PETCTPromptDataset]:
    train_dataset = build_petct_train_dataset_from_config(config)
    val_dataset = build_petct_dataset_from_config(config, split_key="val", augment=False)
    return train_dataset, val_dataset
