from __future__ import annotations

from typing import Any

__all__ = ["MetricAccumulator", "compute_binary_metrics"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .metrics import MetricAccumulator, compute_binary_metrics

        return {
            "MetricAccumulator": MetricAccumulator,
            "compute_binary_metrics": compute_binary_metrics,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
