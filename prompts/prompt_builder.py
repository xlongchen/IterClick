from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch

from .box_simulator import BoxPromptConfig, BoxPromptSimulator
from .click_simulator import ClickPromptConfig, ClickPromptSimulator


@dataclass
class PromptSetting:
    use_box: bool = False
    num_positive: int = 0
    num_negative: int = 0


def normalize_prompt_setting(setting: str | Dict[str, Any]) -> PromptSetting:
    if isinstance(setting, dict):
        mode = str(setting.get("mode", "none"))
        if mode == "none":
            return PromptSetting()
        return PromptSetting(
            use_box=bool(setting.get("use_box", mode in {"box", "box_click"})),
            num_positive=int(setting.get("num_positive", setting.get("num_clicks", 0))),
            num_negative=int(setting.get("num_negative", 0)),
        )

    name = str(setting).lower()
    if name in {"none", "zero", "0", "0_click", "0-click"}:
        return PromptSetting()
    if name == "box":
        return PromptSetting(use_box=True)
    if name.startswith("click_"):
        return PromptSetting(num_positive=int(name.split("_", 1)[1]))
    if name.startswith("box_click_"):
        return PromptSetting(use_box=True, num_positive=int(name.rsplit("_", 1)[1]))
    raise ValueError(f"Unsupported prompt setting: {setting}")


class PromptMapBuilder:
    """Build the four prompt channels used by the minimal prompt U-Net.

    Output channels are:
    0. positive click heatmap
    1. negative click heatmap
    2. box interior
    3. box boundary
    """

    prompt_channels = 4

    def __init__(self, config: Dict[str, Any] | None = None, seed: int | None = None) -> None:
        config = config or {}
        source_cfg = dict(config.get("source", {}))
        click_cfg = ClickPromptConfig(
            sigma=float(config.get("sigma", 8.0)),
            negative_ring_radius=int(config.get("negative_ring_radius", 12)),
        )
        box_cfg = BoxPromptConfig(
            jitter=float(config.get("box_jitter", 0.05)),
            min_margin=int(config.get("box_min_margin", 2)),
            boundary_width=int(config.get("box_boundary_width", 2)),
        )
        self.default_negative_clicks = int(config.get("negative_clicks", 0))
        self.positive_source = str(
            config.get("positive_source", source_cfg.get("positive_source", source_cfg.get("mode", "mask")))
        ).lower()
        self.positive_source_mix = self._normalize_source_mix(
            config.get("positive_source_mix", source_cfg.get("positive_source_mix"))
        )
        if self.positive_source in {"mixed", "mix", "positive_source_mix"} and not self.positive_source_mix:
            self.positive_source_mix = {"auto_fn": 0.7, "mask": 0.3}
        self.negative_source = str(config.get("negative_source", source_cfg.get("negative_source", "ring"))).lower()
        self.box_source = str(config.get("box_source", source_cfg.get("box_source", "mask"))).lower()
        self.fallback_to_mask = bool(config.get("fallback_to_mask", source_cfg.get("fallback_to_mask", True)))
        self.negative_fallback_to_ring = bool(
            config.get("negative_fallback_to_ring", source_cfg.get("negative_fallback_to_ring", True))
        )
        self.click_simulator = ClickPromptSimulator(click_cfg, seed=seed)
        self.box_simulator = BoxPromptSimulator(box_cfg, seed=seed)

    @staticmethod
    def _uses_prompt_source(source_name: str) -> bool:
        return source_name in {"auto_fn", "fn", "miss_aware", "prompt_source", "prompt_source_mask", "auto_fp", "fp"}

    @staticmethod
    def _normalize_source_mix(raw_mix: Any) -> Dict[str, float]:
        if raw_mix is None:
            return {}
        if isinstance(raw_mix, dict):
            return {str(name).lower(): float(weight) for name, weight in raw_mix.items()}
        mix: Dict[str, float] = {}
        for item in raw_mix:
            if isinstance(item, dict):
                source = str(item.get("source", item.get("name", "mask"))).lower()
                mix[source] = float(item.get("weight", 1.0))
            else:
                mix[str(item).lower()] = 1.0
        return mix

    @staticmethod
    def _source_tensor(
        source_name: str,
        masks: torch.Tensor,
        prompt_sources: Dict[str, torch.Tensor],
        positive_masks: torch.Tensor | None,
        negative_masks: torch.Tensor | None,
        box_masks: torch.Tensor | None,
    ) -> torch.Tensor | None:
        name = str(source_name).lower()
        if name in {"mask", "gt", "gt_mask", "target", "truth"}:
            return masks
        if name in {"ring", "background", "none", "default"}:
            return None
        if name in {"auto_fn", "fn", "miss_aware", "prompt_source", "prompt_source_mask"}:
            if "auto_fn" in prompt_sources:
                return prompt_sources["auto_fn"]
            if "fn" in prompt_sources:
                return prompt_sources["fn"]
            return positive_masks
        if name in {"auto_fp", "fp"}:
            if "auto_fp" in prompt_sources:
                return prompt_sources["auto_fp"]
            if "fp" in prompt_sources:
                return prompt_sources["fp"]
            return negative_masks
        if name in {"box_source", "box_mask"}:
            return box_masks
        return prompt_sources.get(name)

    def build(
        self,
        masks: torch.Tensor,
        setting: str | Dict[str, Any],
        deterministic: bool = False,
        positive_masks: torch.Tensor | None = None,
        negative_masks: torch.Tensor | None = None,
        box_masks: torch.Tensor | None = None,
        prompt_sources: Dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        parsed = normalize_prompt_setting(setting)
        if parsed.num_positive > 0 and parsed.num_negative == 0:
            parsed.num_negative = self.default_negative_clicks

        batch_size, _, height, width = masks.shape
        output = masks.new_zeros((batch_size, self.prompt_channels, height, width))
        prompt_sources = {str(name).lower(): source for name, source in dict(prompt_sources or {}).items()}
        if positive_masks is not None:
            prompt_sources.setdefault("auto_fn", positive_masks)
        if negative_masks is not None:
            prompt_sources.setdefault("auto_fp", negative_masks)

        if parsed.num_positive > 0 or parsed.num_negative > 0:
            positive_mix_masks: Dict[str, torch.Tensor] = {}
            positive_mix_weights: Dict[str, float] = {}
            for source_name, weight in self.positive_source_mix.items():
                source_tensor = self._source_tensor(
                    source_name,
                    masks=masks,
                    prompt_sources=prompt_sources,
                    positive_masks=positive_masks,
                    negative_masks=negative_masks,
                    box_masks=box_masks,
                )
                if source_tensor is not None and weight > 0.0:
                    positive_mix_masks[source_name] = source_tensor
                    positive_mix_weights[source_name] = float(weight)

            click_source = None
            if not positive_mix_masks:
                click_source = self._source_tensor(
                    self.positive_source,
                    masks=masks,
                    prompt_sources=prompt_sources,
                    positive_masks=positive_masks,
                    negative_masks=negative_masks,
                    box_masks=box_masks,
                )
            negative_source = self._source_tensor(
                self.negative_source,
                masks=masks,
                prompt_sources=prompt_sources,
                positive_masks=positive_masks,
                negative_masks=negative_masks,
                box_masks=box_masks,
            )
            click_maps = self.click_simulator.batch_from_masks(
                masks,
                num_positive=parsed.num_positive,
                num_negative=parsed.num_negative,
                deterministic=deterministic,
                positive_masks=click_source,
                positive_mix_masks=positive_mix_masks,
                positive_mix_weights=positive_mix_weights,
                negative_masks=negative_source,
                fallback_to_masks=self.fallback_to_mask,
                negative_fallback_to_ring=self.negative_fallback_to_ring,
            )
            output[:, 0:2] = click_maps

        if parsed.use_box:
            box_source = self._source_tensor(
                self.box_source,
                masks=masks,
                prompt_sources=prompt_sources,
                positive_masks=positive_masks,
                negative_masks=negative_masks,
                box_masks=box_masks,
            )
            box_maps = self.box_simulator.batch_from_masks(box_source if box_source is not None else masks, deterministic=deterministic)
            output[:, 2:4] = box_maps

        return output
