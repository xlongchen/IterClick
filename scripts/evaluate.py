"""Evaluate one model on paired, positive PET/CT slices at budgets 0 to 10."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader

from baselines.native import EPOCHS, PUBLIC_DIGEST, trained_adapter
from datasets import build_petct_dataset_from_config, collate_petct
from evaluation.trajectories import (
    PRIVATE_FIELDS, CorrectionPredictor, NativePredictor, PatientSummary, setup, trajectory,
)
from models.mapi_pet.correction_unet import build_correction_model
from training.protocol import ARMS, load_config

ROOT = Path(__file__).resolve().parents[1]


def load_predictor(args, cfg):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    baseline = args.arm in PUBLIC_DIGEST
    arm = "seq_mask" if args.arm == "iterclick" else args.arm
    if checkpoint.get("arm") != arm or checkpoint.get("seed") != args.seed:
        raise ValueError("Wrong checkpoint arm or seed")
    added = checkpoint.get("added_epochs", 0)
    if added not in (0, 10) or (added and arm not in ("seq_mask", "focuscut")):
        raise ValueError("Unexpected additional training stage")
    if baseline:
        adapter = trained_adapter(arm, args.initial, checkpoint, args.seed)
        return NativePredictor(adapter), 1, added
    if checkpoint.get("source") != cfg["source"] or checkpoint.get("epoch") != 10:
        raise ValueError("Expected a matched final continuation checkpoint")
    with_mask = arm == "seq_mask"
    model = build_correction_model(cfg, with_mask)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    return CorrectionPredictor(model, with_mask, cfg["prompt"]["sigma"]), 4, added


def evaluate(args, stream=None):
    cfg = load_config(args.data_root, args.seed, args.source)
    setup(args.seed)
    predictor, batch_size, added = load_predictor(args, cfg)
    ds = build_petct_dataset_from_config(cfg, split_key="val", augment=False)
    loader = DataLoader(ds, shuffle=False, batch_size=batch_size, collate_fn=collate_petct)
    summary = PatientSummary()
    metadata = dict(arm="iterclick" if args.arm == "seq_mask" else args.arm, seed=args.seed,
                    source="upstream" if args.arm in PUBLIC_DIGEST else args.source,
                    added_epochs=added, policy=args.policy, replicate=args.replicate)
    writer = None
    if stream is not None:
        writer = csv.DictWriter(stream, fieldnames=PRIVATE_FIELDS)
        writer.writeheader()
    for batch in loader:
        truth, states, clicks = trajectory(batch, predictor, args.policy, args.replicate)
        for idx, sid in enumerate(batch["id"]):
            summary.add(sid, truth[idx], states[idx], clicks[idx], writer=writer, metadata=metadata)
    metrics = summary.result()
    if metrics["n_slices"] != len(ds):
        raise RuntimeError("Incomplete evaluation")
    return {**metadata, **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("iterclick", *ARMS, *PUBLIC_DIGEST))
    parser.add_argument("--source", choices=("gt_n1", "mix_n1"), default="gt_n1")
    parser.add_argument("--seed", type=int, choices=tuple(EPOCHS), required=True)
    parser.add_argument("--policy", choices=("center", "random_interior", "jitter"), default="center")
    parser.add_argument("--replicate", type=int, choices=(0, 11, 22, 33), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--initial", type=Path, help="Trusted upstream initialization for a baseline")
    parser.add_argument("--private-counts", type=Path, help="New private CSV file outside the checkout")
    args = parser.parse_args()
    if (args.policy == "center") != (args.replicate == 0):
        parser.error("Use replicate 0 for center or 11, 22, 33 for perturbations")
    if args.arm in PUBLIC_DIGEST:
        if args.initial is None or args.device != "cuda" or args.source != "gt_n1":
            parser.error("Baselines require --initial and CUDA. Do not change --source.")
    elif args.initial is not None:
        parser.error("--initial only applies to upstream baselines")
    for path in (args.data_root, args.checkpoint, args.initial, args.private_counts):
        if path is not None and path.resolve().is_relative_to(ROOT):
            parser.error("Keep inputs and private outputs outside the code repository")
    if args.private_counts is None:
        result = evaluate(args)
    else:
        output = args.private_counts.resolve()
        output.parent.mkdir(exist_ok=True, parents=True)
        if output.exists():
            raise FileExistsError("Choose an unused private counts path")
        # Use a private temporary file and publish only a complete table.
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            temp = Path(directory) / "counts"
            with temp.open("x", newline="", encoding="utf-8") as stream:
                os.chmod(temp, 0o600)
                result = evaluate(args, stream)
            os.link(temp, output)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
