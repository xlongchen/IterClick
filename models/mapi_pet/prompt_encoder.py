from __future__ import annotations

import torch
import torch.nn as nn


class PromptEncoder(nn.Module):
    """A tiny prompt stem for sparse click/box maps."""

    def __init__(self, in_channels: int = 4, out_channels: int = 8) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, prompt: torch.Tensor) -> torch.Tensor:
        return self.encoder(prompt)
