from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

PointYX = tuple[int, int]
INITIALIZATION_POLICIES = ("gt_largest", "auto_fn_largest")


@dataclass(frozen=True)
class Click:
    y: int
    x: int
    label: int
    source: str
    area: int
    distance: float

    @property
    def point_yx(self) -> PointYX:
        return self.y, self.x


@dataclass(frozen=True)
class _Candidate:
    click: Click
    error_priority: int


def _as_binary(mask: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(mask)
    if value.ndim != 2:
        raise ValueError(f"{name} must be a 2D mask, got shape {value.shape}")
    return value.astype(bool, copy=False)


def _component_candidates(
    mask: np.ndarray,
    *,
    label: int,
    source: str,
    used_points: set[PointYX],
    error_priority: int,
) -> list[_Candidate]:
    binary = _as_binary(mask, source)
    count, components = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    candidates: list[_Candidate] = []
    for component_id in range(1, count):
        component = components == component_id
        area = int(component.sum())
        if area <= 0:
            continue
        padded = np.pad(component.astype(np.uint8), 1, mode="constant")
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        available = component.copy()
        for y, x in used_points:
            if 0 <= y < available.shape[0] and 0 <= x < available.shape[1]:
                available[y, x] = False
        if not available.any():
            continue
        maximum = float(distance[available].max())
        ys, xs = np.where(np.logical_and(available, np.isclose(distance, maximum)))
        order = np.lexsort((xs, ys))
        index = int(order[0])
        click = Click(
            y=int(ys[index]),
            x=int(xs[index]),
            label=int(label),
            source=source,
            area=area,
            distance=maximum,
        )
        candidates.append(_Candidate(click=click, error_priority=error_priority))
    return candidates


def _choose(candidates: Iterable[_Candidate]) -> Click | None:
    values = list(candidates)
    if not values:
        return None
    selected = min(
        values,
        key=lambda candidate: (
            -candidate.click.area,
            candidate.error_priority,
            candidate.click.y,
            candidate.click.x,
        ),
    )
    return selected.click


def select_initial_click(
    truth: np.ndarray,
    *,
    initialization_policy: str,
    auto_fn_mask: np.ndarray | None = None,
    used_points: Sequence[PointYX] = (),
) -> Click | None:
    policy = str(initialization_policy)
    if policy not in INITIALIZATION_POLICIES:
        raise ValueError(
            f"initialization_policy must be one of {INITIALIZATION_POLICIES}, got {policy!r}"
        )
    truth_binary = _as_binary(truth, "truth")
    if policy == "gt_largest":
        source_mask = truth_binary
    else:
        if auto_fn_mask is None:
            raise ValueError("auto_fn_largest initialization requires auto_fn_mask")
        source_mask = _as_binary(auto_fn_mask, "auto_fn_mask")
        if source_mask.shape != truth_binary.shape:
            raise ValueError(
                f"auto_fn_mask/truth shape mismatch: {source_mask.shape} != {truth_binary.shape}"
            )
        if np.logical_and(source_mask, np.logical_not(truth_binary)).any():
            raise ValueError("auto_fn_mask must be a subset of the ground-truth mask")
    return _choose(
        _component_candidates(
            source_mask,
            label=1,
            source=policy,
            used_points={(int(y), int(x)) for y, x in used_points},
            error_priority=0,
        )
    )


def select_correction_click(
    truth: np.ndarray,
    prediction: np.ndarray,
    *,
    used_points: Sequence[PointYX] = (),
) -> Click | None:
    truth_binary = _as_binary(truth, "truth")
    prediction_binary = _as_binary(prediction, "prediction")
    if truth_binary.shape != prediction_binary.shape:
        raise ValueError(
            f"Prediction/truth shape mismatch: {prediction_binary.shape} != {truth_binary.shape}"
        )
    used = {(int(y), int(x)) for y, x in used_points}
    false_negative = np.logical_and(truth_binary, np.logical_not(prediction_binary))
    false_positive = np.logical_and(prediction_binary, np.logical_not(truth_binary))
    candidates = _component_candidates(
        false_negative,
        label=1,
        source="false_negative",
        used_points=used,
        error_priority=0,
    )
    candidates.extend(
        _component_candidates(
            false_positive,
            label=0,
            source="false_positive",
            used_points=used,
            error_priority=1,
        )
    )
    return _choose(candidates)
