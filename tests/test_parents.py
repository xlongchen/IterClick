"""CPU integration tests on generated geometric patterns in a temporary directory."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from datasets import build_petct_dataset_from_config, collate_petct
from training.p021_correction import validate_auto
from training.parents import _check_splits, cache_auto, fit, parent_config


def _fake_inputs(root):
    (root / "splits").mkdir()
    for split, label in (("train", "circle"), ("val", "square")):
        folder = root / "images" / label
        folder.mkdir(parents=True)
        keys = [f"{label}_{i}" for i in range(2)]
        (root / "splits" / f"{split}.txt").write_text("\n".join(keys))
        for key in keys:
            y, x = np.mgrid[:32, :32]
            target = (x - 16) ** 2 + (y - 16) ** 2 < 64
            if label == "square":
                target = (abs(x - 16) < 8) & (abs(y - 16) < 8)
            for role, values in (("PET", x * 8), ("CT", y * 8), ("mask", target * 255)):
                assert cv2.imwrite(str(folder / f"{key}_{role}.png"), values.astype(np.uint8))


def test_upstream_to_auto_cache_and_parent(tmp_path):
    _fake_inputs(tmp_path)
    torch.set_num_threads(1)

    def tiny(stage, source="gt_n1"):
        cfg = parent_config(tmp_path, 2026, stage, source)
        cfg["device"] = "cpu"
        cfg["data"]["image_size"] = [32, 32]
        cfg["model"]["base_channels"] = 2
        cfg["training"].update(epochs=1, num_workers=0, batch_size=2)
        cfg["validation"]["num_workers"] = 0
        return cfg

    auto = tiny("auto_unet")
    auto["prediction"]["num_workers"] = 0
    auto_path = fit(auto, tmp_path / "auto_run")
    cache_auto(auto, auto_path, tmp_path / "auto/2026")
    warm = fit(tiny("prompt_unet"), tmp_path / "prompt_run")
    for source in ("gt_n1", "mix_n1"):
        parent_path = fit(tiny("parent", source), tmp_path / source, warm)
        record = torch.load(parent_path, weights_only=True, map_location="cpu")
        assert (record["source"], record["seed"], record["epoch"]) == (source, 2026, 1)
    (tmp_path / "splits" / "train.txt").unlink()
    cache_auto(auto, auto_path, tmp_path / "external", validation_only=True)
    assert (tmp_path / "external/val").is_dir()
    assert not (tmp_path / "external/train").exists()
    # The downstream continuation stage also expects Auto's prediction itself.
    from training.protocol import load_config
    ds = build_petct_dataset_from_config(load_config(tmp_path, 2026), "val", augment=False)
    validate_auto(collate_petct([ds[0]]))


def test_disjoint_groups():
    split = SimpleNamespace(sample_ids=["circle_train"])
    with pytest.raises(ValueError, match="disjoint"):
        _check_splits(split, SimpleNamespace(sample_ids=["circle_val"]))
    with pytest.raises(ValueError, match="unique"):
        _check_splits(split, SimpleNamespace(sample_ids=["square", "square"]))
    with pytest.raises(ValueError, match="directory"):
        _check_splits(split, SimpleNamespace(sample_ids=["../unsafe"]))


def test_paper_upstream_settings(tmp_path):
    cfg = parent_config(tmp_path, 2027, "prompt_unet")
    assert "prompt_source_masks" not in cfg["data"]
    assert cfg["prompt"]["negative_clicks"] == 0
    assert cfg["validation"]["setting"] == "click_1"
    cfg = parent_config(tmp_path, 2028, "parent", "mix_n1")
    assert cfg["prompt"]["positive_source_mix"] == {"mask": .3, "auto_fn": .7}
    assert cfg["training"]["epochs"] == 30
    assert cfg["validation"]["setting"] == "click_3"
