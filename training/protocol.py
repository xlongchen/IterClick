"""Portable paths for the frozen IterClick continuation conditions."""
from __future__ import annotations

import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "iterclick.json"
ARMS = ("static", "replacement", "seq_nomask", "seq_mask")


def load_config(data_root: str | Path, seed: int, source: str = "gt_n1") -> dict:
    """Resolve a single source and seed without reading data or checkpoints."""
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if seed not in cfg.pop("seeds"):
        raise ValueError("Choose a registered seed (2026, 2027, 2028)")
    sources = cfg.pop("sources")
    if source not in sources:
        raise ValueError("Unknown parent source")
    cfg.update(seed=seed, source=source)
    cfg["prompt"].update(sources[source])
    root = Path(data_root).expanduser().resolve()
    for key in ("root", "split_dir"):
        cfg["data"][key] = str(root / cfg["data"][key])
    for spec in cfg["data"]["prompt_source_masks"].values():
        spec["root"] = str(root / spec["root"].format(seed=seed))
    return cfg
