"""Exact pixel error transitions relative to a fixed automatic baseline."""
from __future__ import annotations
from collections.abc import Mapping
import numpy as np

CELL_FIELDS = (
    "tn_retained", "fp_introduced", "fp_removed", "fp_retained",
    "fn_retained", "fn_recovered", "tp_lost", "tp_retained",
)
METRIC_NAMES = (
    "fn_recovery_rate", "tp_loss_rate", "net_fn_reduction_rate",
    "net_fn_gain_per_gt", "recovered_fn_per_gt", "lost_tp_per_gt",
    "new_fp_per_gt", "removed_fp_per_gt", "fp_per_gt", "net_fp_change_per_gt", "dice",
)


def _binary(mask: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(mask)
    if value.ndim != 2 or not np.isin(value, (0, 1)).all():
        raise ValueError(f"{name} must be a finite binary 2D mask")
    return value.astype(bool, copy=False)


def error_transition_counts(truth: np.ndarray, automatic: np.ndarray, corrected: np.ndarray) -> dict[str, int]:
    g, a, p = (_binary(value, name) for value, name in zip((truth, automatic, corrected), ("truth", "automatic", "corrected")))
    if g.shape != a.shape or g.shape != p.shape:
        raise ValueError("Truth, automatic and corrected masks must have identical shapes")
    codes = (g.astype(np.uint8) << 2) | (a.astype(np.uint8) << 1) | p.astype(np.uint8)
    counts = np.bincount(codes.ravel(), minlength=8)
    result = {name: int(value) for name, value in zip(CELL_FIELDS, counts)}
    result.update(count_identities(result))
    return result


def count_identities(cells: Mapping[str, int | float]) -> dict[str, int | float]:
    values = np.asarray([cells[field] for field in CELL_FIELDS], dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Transition cells must be finite non-negative integer counts")
    tn, introduced, removed, retained_fp, remaining_fn, recovered, lost, retained_tp = (int(v) for v in values)
    return {
        "tp": recovered + retained_tp, "fp": introduced + retained_fp,
        "fn": remaining_fn + lost, "tn": tn + removed,
        "baseline_tp": lost + retained_tp, "baseline_fp": removed + retained_fp,
        "baseline_fn": remaining_fn + recovered, "baseline_tn": tn + introduced,
        "gt_pixels": remaining_fn + recovered + lost + retained_tp,
        "image_pixels": int(values.sum()),
        "net_fn_reduction_pixels": recovered - lost,
        "net_fp_change_pixels": introduced - removed,
    }


def metric_arrays(cells: np.ndarray) -> np.ndarray:
    values = np.asarray(cells, dtype=np.float64)
    if values.shape[-1] != 8 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite non-negative counts with a last dimension of eight")
    tn, new_fp, removed_fp, retained_fp, remaining_fn, recovered, lost, kept_tp = np.moveaxis(values, -1, 0)
    baseline_fn = remaining_fn + recovered
    baseline_tp = lost + kept_tp
    gt = baseline_fn + baseline_tp
    tp = recovered + kept_tp
    fp = new_fp + retained_fp
    fn = remaining_fn + lost

    def ratio(numerator, denominator):
        return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64), where=denominator > 0)

    return np.stack((
        ratio(recovered, baseline_fn), ratio(lost, baseline_tp),
        ratio(recovered - lost, baseline_fn), ratio(recovered - lost, gt),
        ratio(recovered, gt), ratio(lost, gt), ratio(new_fp, gt),
        ratio(removed_fp, gt), ratio(fp, gt), ratio(new_fp - removed_fp, gt),
        ratio(2 * tp, 2 * tp + fp + fn),
    ), axis=-1)


def metrics_from_cells(cells: Mapping[str, int | float]) -> dict[str, float | None]:
    metrics = metric_arrays(np.asarray([cells[field] for field in CELL_FIELDS], dtype=np.float64))
    return {name: (float(value) if np.isfinite(value) else None) for name, value in zip(METRIC_NAMES, metrics)}
