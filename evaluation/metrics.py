from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


def _safe_divide(numerator: float, denominator: float, empty_value: float = 1.0) -> float:
    if denominator <= 0.0:
        return empty_value
    return numerator / denominator


def compute_binary_metrics(
    logits_or_probs: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> Dict[str, float]:
    probs = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs
    pred = probs >= threshold
    truth = target >= 0.5

    tp = torch.logical_and(pred, truth).sum().item()
    fp = torch.logical_and(pred, torch.logical_not(truth)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred), truth).sum().item()
    tn = torch.logical_and(torch.logical_not(pred), torch.logical_not(truth)).sum().item()
    return _metrics_from_counts(float(tp), float(fp), float(fn), float(tn))


def _metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> Dict[str, float]:
    dice = _safe_divide(2.0 * tp, 2.0 * tp + fp + fn)
    iou = _safe_divide(tp, tp + fp + fn)
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    accuracy = _safe_divide(tp + tn, tp + tn + fp + fn)
    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@dataclass
class MetricAccumulator:
    threshold: float = 0.5
    from_logits: bool = True
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0

    def update(self, logits_or_probs: torch.Tensor, target: torch.Tensor) -> None:
        probs = torch.sigmoid(logits_or_probs) if self.from_logits else logits_or_probs
        pred = probs >= self.threshold
        truth = target >= 0.5
        self.tp += float(torch.logical_and(pred, truth).sum().item())
        self.fp += float(torch.logical_and(pred, torch.logical_not(truth)).sum().item())
        self.fn += float(torch.logical_and(torch.logical_not(pred), truth).sum().item())
        self.tn += float(torch.logical_and(torch.logical_not(pred), torch.logical_not(truth)).sum().item())

    def compute(self) -> Dict[str, float]:
        return _metrics_from_counts(self.tp, self.fp, self.fn, self.tn)
