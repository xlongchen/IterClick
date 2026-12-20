from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

Box = Tuple[int, int, int, int]


@dataclass
class BoxPromptConfig:
    jitter: float = 0.05
    min_margin: int = 2
    boundary_width: int = 2


class BoxPromptSimulator:
    """Simulate box prompt channels from binary masks.

    Channel 0 is the box interior and channel 1 is the box boundary.
    """

    def __init__(self, config: BoxPromptConfig | None = None, seed: int | None = None) -> None:
        self.config = config or BoxPromptConfig()
        self.rng = random.Random(seed)

    def batch_from_masks(self, masks: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if masks.ndim != 4 or masks.shape[1] != 1:
            raise ValueError(f"Expected masks with shape [B, 1, H, W], got {tuple(masks.shape)}")

        masks_np = masks.detach().cpu().numpy()
        outputs: List[np.ndarray] = []
        for batch_index in range(masks_np.shape[0]):
            binary = masks_np[batch_index, 0] >= 0.5
            box = self.sample_box(binary, deterministic)
            outputs.append(np.stack(self.render_box_maps(binary.shape, box), axis=0))
        return torch.from_numpy(np.stack(outputs, axis=0)).to(device=masks.device, dtype=masks.dtype)

    def sample_box(self, binary: np.ndarray, deterministic: bool) -> Optional[Box]:
        if not binary.any():
            return None

        ys, xs = np.where(binary)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        height, width = binary.shape
        margin = max(0, int(self.config.min_margin))
        y0 = max(0, y0 - margin)
        y1 = min(height - 1, y1 + margin)
        x0 = max(0, x0 - margin)
        x1 = min(width - 1, x1 + margin)

        if not deterministic and self.config.jitter > 0.0:
            box_h = max(1, y1 - y0 + 1)
            box_w = max(1, x1 - x0 + 1)
            max_jitter_y = max(1, int(box_h * self.config.jitter))
            max_jitter_x = max(1, int(box_w * self.config.jitter))
            y0 += self.rng.randint(-max_jitter_y, max_jitter_y)
            y1 += self.rng.randint(-max_jitter_y, max_jitter_y)
            x0 += self.rng.randint(-max_jitter_x, max_jitter_x)
            x1 += self.rng.randint(-max_jitter_x, max_jitter_x)

        y0 = min(max(0, y0), height - 1)
        y1 = min(max(0, y1), height - 1)
        x0 = min(max(0, x0), width - 1)
        x1 = min(max(0, x1), width - 1)
        y0, y1 = sorted((y0, y1))
        x0, x1 = sorted((x0, x1))
        return y0, x0, y1, x1

    def render_box_maps(self, shape: Tuple[int, int], box: Optional[Box]) -> Tuple[np.ndarray, np.ndarray]:
        height, width = int(shape[0]), int(shape[1])
        interior = np.zeros((height, width), dtype=np.float32)
        boundary = np.zeros((height, width), dtype=np.float32)
        if box is None:
            return interior, boundary

        y0, x0, y1, x1 = box
        interior[y0 : y1 + 1, x0 : x1 + 1] = 1.0

        bw = max(1, int(self.config.boundary_width))
        boundary[y0 : min(y0 + bw, height), x0 : x1 + 1] = 1.0
        boundary[max(y1 - bw + 1, 0) : y1 + 1, x0 : x1 + 1] = 1.0
        boundary[y0 : y1 + 1, x0 : min(x0 + bw, width)] = 1.0
        boundary[y0 : y1 + 1, max(x1 - bw + 1, 0) : x1 + 1] = 1.0
        return interior, boundary
