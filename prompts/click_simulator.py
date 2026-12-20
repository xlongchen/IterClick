from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch

Point = Tuple[int, int]


@dataclass
class ClickPromptConfig:
    sigma: float = 8.0
    negative_ring_radius: int = 12


class ClickPromptSimulator:
    """Simulate sparse click prompts from binary masks.

    Channel 0 is positive clicks and channel 1 is negative clicks. Clicks are
    rendered as Gaussian heatmaps, which keeps the model input fully convolutional.
    """

    def __init__(self, config: ClickPromptConfig | None = None, seed: int | None = None) -> None:
        self.config = config or ClickPromptConfig()
        self.rng = random.Random(seed)

    def batch_from_masks(
        self,
        masks: torch.Tensor,
        num_positive: int = 1,
        num_negative: int = 0,
        deterministic: bool = False,
        positive_masks: torch.Tensor | None = None,
        positive_mix_masks: Dict[str, torch.Tensor] | None = None,
        positive_mix_weights: Dict[str, float] | None = None,
        negative_masks: torch.Tensor | None = None,
        fallback_to_masks: bool = True,
        negative_fallback_to_ring: bool = True,
    ) -> torch.Tensor:
        if masks.ndim != 4 or masks.shape[1] != 1:
            raise ValueError(f"Expected masks with shape [B, 1, H, W], got {tuple(masks.shape)}")
        if positive_masks is not None and tuple(positive_masks.shape) != tuple(masks.shape):
            raise ValueError(
                f"Expected positive_masks with shape {tuple(masks.shape)}, got {tuple(positive_masks.shape)}"
            )
        if negative_masks is not None and tuple(negative_masks.shape) != tuple(masks.shape):
            raise ValueError(
                f"Expected negative_masks with shape {tuple(masks.shape)}, got {tuple(negative_masks.shape)}"
            )
        for name, tensor in dict(positive_mix_masks or {}).items():
            if tuple(tensor.shape) != tuple(masks.shape):
                raise ValueError(
                    f"Expected positive_mix_masks['{name}'] with shape {tuple(masks.shape)}, got {tuple(tensor.shape)}"
                )

        masks_np = masks.detach().cpu().numpy()
        positive_masks_np = positive_masks.detach().cpu().numpy() if positive_masks is not None else None
        positive_mix_np = {
            name: tensor.detach().cpu().numpy()
            for name, tensor in dict(positive_mix_masks or {}).items()
        }
        positive_mix_weights = dict(positive_mix_weights or {})
        negative_masks_np = negative_masks.detach().cpu().numpy() if negative_masks is not None else None
        outputs: List[np.ndarray] = []
        for batch_index in range(masks_np.shape[0]):
            binary = masks_np[batch_index, 0] >= 0.5
            positive_binary = binary
            if positive_masks_np is not None:
                positive_binary = positive_masks_np[batch_index, 0] >= 0.5
                if fallback_to_masks and not positive_binary.any():
                    positive_binary = binary
            positive_sources = [
                (positive_mix_np[name][batch_index, 0] >= 0.5, float(positive_mix_weights.get(name, 1.0)))
                for name in positive_mix_np
            ]
            if positive_sources:
                pos_points = self.sample_positive_points_from_sources(
                    sources=positive_sources,
                    count=num_positive,
                    deterministic=deterministic,
                    fallback_binary=binary if fallback_to_masks else None,
                )
            else:
                pos_points = self.sample_positive_points(positive_binary, num_positive, deterministic)

            negative_binary = negative_masks_np[batch_index, 0] >= 0.5 if negative_masks_np is not None else None
            neg_points = self.sample_negative_points(
                binary,
                num_negative,
                deterministic,
                candidate_binary=negative_binary,
                fallback_to_ring=negative_fallback_to_ring,
            )
            positive_map = self.render_gaussian_map(binary.shape, pos_points)
            negative_map = self.render_gaussian_map(binary.shape, neg_points)
            outputs.append(np.stack([positive_map, negative_map], axis=0))

        prompt = torch.from_numpy(np.stack(outputs, axis=0)).to(device=masks.device, dtype=masks.dtype)
        return prompt

    def sample_positive_points_from_sources(
        self,
        sources: Sequence[Tuple[np.ndarray, float]],
        count: int,
        deterministic: bool,
        fallback_binary: np.ndarray | None,
    ) -> List[Point]:
        if count <= 0:
            return []

        valid_sources = [(source, weight) for source, weight in sources if weight > 0.0 and source.any()]
        if not valid_sources:
            if fallback_binary is None:
                return []
            return self.sample_positive_points(fallback_binary, count, deterministic)

        if deterministic:
            source = max(valid_sources, key=lambda item: item[1])[0]
            return self.sample_positive_points(source, count, deterministic=True)

        points: List[Point] = []
        for _ in range(count):
            source = self.weighted_source_choice(valid_sources)
            point = self.sample_random_point(source)
            if point is not None:
                points.append(point)
        return points

    def weighted_source_choice(self, sources: Sequence[Tuple[np.ndarray, float]]) -> np.ndarray:
        total_weight = sum(max(0.0, float(weight)) for _, weight in sources)
        if total_weight <= 0.0:
            return sources[0][0]
        target = self.rng.random() * total_weight
        running = 0.0
        for source, weight in sources:
            running += max(0.0, float(weight))
            if running >= target:
                return source
        return sources[-1][0]

    def sample_random_point(self, binary: np.ndarray) -> Point | None:
        ys, xs = np.where(binary)
        if len(ys) == 0:
            return None
        index = self.rng.randrange(len(ys))
        return int(ys[index]), int(xs[index])

    def sample_positive_points(self, binary: np.ndarray, count: int, deterministic: bool) -> List[Point]:
        if count <= 0 or not binary.any():
            return []

        points: List[Point] = []
        foreground = binary.astype(np.uint8)
        distance = cv2.distanceTransform(foreground, cv2.DIST_L2, 5)

        first_y, first_x = np.unravel_index(int(distance.argmax()), distance.shape)
        points.append((int(first_y), int(first_x)))

        if count == 1:
            return points

        ys, xs = np.where(binary)
        if len(ys) == 0:
            return points

        for _ in range(count - 1):
            if deterministic:
                stacked = np.stack([ys, xs], axis=1).astype(np.float32)
                clicked = np.asarray(points, dtype=np.float32)
                distances = ((stacked[:, None, :] - clicked[None, :, :]) ** 2).sum(axis=2)
                farthest_index = int(distances.min(axis=1).argmax())
                points.append((int(ys[farthest_index]), int(xs[farthest_index])))
            else:
                index = self.rng.randrange(len(ys))
                points.append((int(ys[index]), int(xs[index])))
        return points

    def sample_negative_points(
        self,
        binary: np.ndarray,
        count: int,
        deterministic: bool,
        candidate_binary: np.ndarray | None = None,
        fallback_to_ring: bool = True,
    ) -> List[Point]:
        if count <= 0:
            return []

        if candidate_binary is not None and candidate_binary.any():
            if deterministic:
                return self.sample_positive_points(candidate_binary, count, deterministic=True)
            points = [self.sample_random_point(candidate_binary) for _ in range(count)]
            return [point for point in points if point is not None]
        if candidate_binary is not None and not fallback_to_ring:
            return []

        radius = max(1, int(self.config.negative_ring_radius))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        dilated = cv2.dilate(binary.astype(np.uint8), kernel, iterations=1).astype(bool)
        candidates = np.logical_and(dilated, np.logical_not(binary))
        if not candidates.any():
            candidates = np.logical_not(binary)
        ys, xs = np.where(candidates)
        if len(ys) == 0:
            return []

        points: List[Point] = []
        if deterministic:
            step = max(1, len(ys) // count)
            for index in range(0, len(ys), step):
                points.append((int(ys[index]), int(xs[index])))
                if len(points) == count:
                    break
        else:
            for _ in range(count):
                index = self.rng.randrange(len(ys))
                points.append((int(ys[index]), int(xs[index])))
        return points

    def render_gaussian_map(self, shape: Sequence[int], points: Sequence[Point]) -> np.ndarray:
        height, width = int(shape[0]), int(shape[1])
        heatmap = np.zeros((height, width), dtype=np.float32)
        if not points:
            return heatmap

        yy, xx = np.mgrid[0:height, 0:width]
        sigma2 = 2.0 * float(self.config.sigma) ** 2
        for y, x in points:
            gaussian = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / sigma2).astype(np.float32)
            heatmap = np.maximum(heatmap, gaussian)
        return heatmap
