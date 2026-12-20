"""Exercise the CLI chain on generated patterns, retaining the epoch and seed counts."""
import json
import sys

import torch

from analysis import aggregate
from scripts import evaluate, prepare_parents, train_correction
from tests.test_parents import _fake_inputs
from training import parents, protocol


def test_synthetic_paired_chain(tmp_path, monkeypatch):
    def run(fn, *args):
        monkeypatch.setattr(sys, "argv", [fn.__module__, *map(str, args)])
        fn()

    _fake_inputs(tmp_path)
    cfg = json.loads(protocol.CONFIG.read_text())
    cfg["data"]["image_size"] = [32, 32]
    cfg["model"]["base_channels"] = 2
    cfg["training"].update(batch_size=2, num_workers=0)
    tiny = tmp_path / "tiny.json"
    tiny.write_text(json.dumps(cfg))
    monkeypatch.setattr(protocol, "CONFIG", tiny)

    def small(*args):
        local = parents.parent_config(*args)
        for name in ("training", "validation", "prediction"):
            if name in local:
                local[name]["num_workers"] = 0
        local["training"]["batch_size"] = 2
        return local

    monkeypatch.setattr(prepare_parents, "parent_config", small)
    torch.set_num_threads(1)
    files = []
    for seed in (2026, 2027, 2028):
        common = ["--data-root", tmp_path, "--device", "cpu", "--seed", seed]
        run(prepare_parents.main, *common, "--output", tmp_path / "parents")
        parent = tmp_path / "parents" / str(seed) / "gt_n1" / "last_checkpoint.pth"
        for arm in ("seq_mask", "static"):
            out = tmp_path / str(seed) / arm
            run(train_correction.main, *common, "--arm", arm, "--source", "gt_n1",
                "--parent", parent, "--output", out)
            path = tmp_path / f"{seed}-{arm}.csv"
            run(evaluate.main, *common, "--arm", arm, "--checkpoint", out / "last_checkpoint.pth",
                "--private-counts", path)
            files.append(path)

    summary = tmp_path / "paired.json"
    run(aggregate.main, "--candidate", "iterclick", "--reference", "static",
        "--output", summary, *files)
    result = json.loads(summary.read_text())
    assert result["n_slices"] == 2
    assert result["n_patients"] == 1
    assert result["metrics"]["dice_0"]["candidate_minus_reference"]["mean"] == 0.0
    assert "dice_3" in result["metrics"]
