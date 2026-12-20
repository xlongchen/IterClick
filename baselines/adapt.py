"""PET/CT adaptation of one independently installed interactive baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from baselines.native import EPOCHS, MILESTONES, PUBLIC_DIGEST
from baselines.petct import BaselineTrainer, TrainingDataset
from datasets import build_petct_dataset_from_config
from evaluation.trajectories import setup
from training.protocol import load_config

ROOT = Path(__file__).resolve().parents[1]
RATES = dict(ritm=5e-4, simpleclick=5e-5, focalclick=5e-4, scribbleprompt=1e-4, focuscut=.007)


def train(args):
    cfg = load_config(args.data_root, args.seed)
    seed, arm = args.seed, args.arm
    setup(seed)
    base = build_petct_dataset_from_config(cfg, split_key="train", augment=False)
    if not len(base) or len(base) % 4:
        raise ValueError("The frozen schedule requires complete batches of four slices")
    plan = dict(initial=args.initial, training=dict(
        methods={arm: dict(lr=RATES[arm])}, milestones=MILESTONES[seed]))
    trainer = BaselineTrainer(plan, arm)
    extra = args.added_from is not None
    if extra:
        if len(base) != 13436:
            raise ValueError("Matched 33,590-update extension requires 13,436 training slices")
        parent = torch.load(args.added_from, map_location="cpu", weights_only=True)
        if (parent["seed"], parent["arm"], parent["epoch"], parent["added_epochs"]) != (
                seed, "focuscut", EPOCHS[seed], 0):
            raise ValueError("Expected the matching FocusCut final checkpoint")
        trainer.model.load_state_dict(parent["model"], strict=True)
        trainer.optimizer.load_state_dict(parent["optimizer"])
        del parent
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    epochs = 10 if extra else EPOCHS[seed]
    for epoch in range(1, epochs + 1):
        loader = torch.utils.data.DataLoader(
            TrainingDataset(base, epoch, seed), batch_size=4, shuffle=True,
            generator=torch.Generator().manual_seed(seed + epoch), num_workers=2,
            pin_memory=True, drop_last=False)
        rng = random.Random(seed + 10000 * epoch)
        seen = set()
        total = 0.
        for batch in loader:
            seen.update(batch["index"].tolist())
            total += trainer.step(batch, rng)["loss"]
        if len(seen) != len(base) or trainer.counts["optimizer_updates"] != epoch * len(loader):
            raise RuntimeError("Incomplete coverage or update budget")
        if not extra:
            trainer.scheduler.step()
        record = dict(epoch=epoch, mean_loss=total / len(loader), **trainer.counts)
        history.append(record)
        print(json.dumps(record), flush=True)
    (args.output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    temp = args.output / "last_checkpoint.partial"
    torch.save(dict(arm=arm, seed=seed, epoch=EPOCHS[seed], added_epochs=10 if extra else 0,
                    model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                    counts=dict(trainer.counts)), temp)
    temp.replace(args.output / "last_checkpoint.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--seed", required=True, choices=tuple(EPOCHS), type=int)
    parser.add_argument("--arm", choices=tuple(PUBLIC_DIGEST), required=True)
    parser.add_argument("--initial", required=True, type=Path, help="Trusted upstream initialization")
    parser.add_argument("--output", type=Path, required=True, help="New private directory")
    parser.add_argument("--added-from", type=Path, help="Continue the matched FocusCut final checkpoint")
    args = parser.parse_args()
    if args.added_from is not None and args.arm != "focuscut":
        parser.error("The added baseline stage applies to FocusCut only")
    for path in (args.data_root, args.output, args.initial, args.added_from):
        if path is not None and path.resolve().is_relative_to(ROOT):
            parser.error("Keep inputs and private outputs outside the code repository")
    if not torch.cuda.is_available():
        parser.error("Baseline adaptation requires CUDA")
    train(args)


if __name__ == "__main__":
    main()
