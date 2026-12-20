from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion_blocks import ConvBlock, DownBlock, UpBlock
from .prompt_encoder import PromptEncoder


class PromptUNet(nn.Module):
    """Minimal prompt-guided PET-CT U-Net.

    Input is PET/CT image channels plus four prompt channels:
    positive clicks, negative clicks, box interior, and box boundary.
    """

    def __init__(
        self,
        image_channels: int = 2,
        prompt_channels: int = 4,
        prompt_embed_channels: int = 8,
        out_channels: int = 1,
        base_channels: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.image_channels = image_channels
        self.prompt_channels = prompt_channels
        self.prompt_encoder = PromptEncoder(prompt_channels, prompt_embed_channels)

        in_channels = image_channels + prompt_embed_channels
        self.inc = ConvBlock(in_channels, base_channels, dropout=dropout)
        self.down1 = DownBlock(base_channels, base_channels * 2, dropout=dropout)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4, dropout=dropout)
        self.down3 = DownBlock(base_channels * 4, base_channels * 8, dropout=dropout)
        self.down4 = DownBlock(base_channels * 8, base_channels * 16, dropout=dropout)

        self.up1 = UpBlock(base_channels * 16, base_channels * 8, base_channels * 8, dropout=dropout)
        self.up2 = UpBlock(base_channels * 8, base_channels * 4, base_channels * 4, dropout=dropout)
        self.up3 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2, dropout=dropout)
        self.up4 = UpBlock(base_channels * 2, base_channels, base_channels, dropout=dropout)
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, image: torch.Tensor, prompt: torch.Tensor | None = None) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(f"Expected image tensor [B, C, H, W], got {tuple(image.shape)}")
        if prompt is None:
            prompt = image.new_zeros((image.shape[0], self.prompt_channels, image.shape[-2], image.shape[-1]))
        if prompt.shape[-2:] != image.shape[-2:]:
            prompt = F.interpolate(prompt, size=image.shape[-2:], mode="nearest")

        prompt_features = self.prompt_encoder(prompt)
        x = torch.cat([image, prompt_features], dim=1)

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.out_conv(x)


def build_prompt_unet(config: Dict[str, Any]) -> PromptUNet:
    model_cfg = dict(config.get("model", {}))
    return PromptUNet(
        image_channels=int(model_cfg.get("image_channels", 2)),
        prompt_channels=int(model_cfg.get("prompt_channels", 4)),
        prompt_embed_channels=int(model_cfg.get("prompt_embed_channels", 8)),
        out_channels=int(model_cfg.get("out_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
