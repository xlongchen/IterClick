"""Continue an epoch-30 prompt model under one of four matched protocols."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_petct_dataset_from_config, collate_petct
from models.mapi_pet.correction_unet import build_correction_model, load_initial_state
from prompts import PromptMapBuilder
from training.losses import PromptSegmentationLoss
from training.p018_negative_rng import independent_negative_rng
from training.p021_correction import EpochDataset, stable_seed, train_batch
from training.prompt_intervention import wrap_static_batch
from training.protocol import ARMS, load_config


def configure_torch(seed: int) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def train(cfg: dict, arm: str, parent: Path, output: Path, device: torch.device) -> None:
    """The matched loop uses a fresh optimizer for each continuation run."""
    if arm not in ARMS:
        raise ValueError("Unknown training arm")
    seed, source = cfg["seed"], cfg["source"]
    opts = cfg["training"]
    # These constants are intrinsic to the frozen batch kernel.
    protocol = cfg["protocol"]
    if (protocol["rounds"], protocol["hold_probability"], protocol["threshold"]) != (3, .1, .5):
        raise ValueError("This kernel implements the three-round IterClick protocol only")
    if device.type == "cuda" and not opts["amp"]:
        raise ValueError("The CUDA training kernel uses automatic mixed precision")
    initial = torch.load(parent, map_location="cpu", weights_only=True)
    for field, expected in (("epoch", protocol["parent_epoch"]), ("seed", seed), ("source", source)):
        if initial.get(field) != expected:
            raise ValueError(f"Parent {field} does not match this run")
    ds = build_petct_dataset_from_config(cfg, split_key="train", augment=True)
    if len(ds) < opts["batch_size"]:
        raise ValueError("Expected at least one complete training batch")

    configure_torch(seed)
    with_mask = arm == "seq_mask"
    model = build_correction_model(cfg, with_mask).to(device)
    load_initial_state(model, initial["model"], with_mask)
    del initial
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=opts["learning_rate"], weight_decay=opts["weight_decay"]
    )
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = PromptSegmentationLoss(
        bce_weight=opts["bce_weight"], dice_weight=opts["dice_weight"],
        positive_weight=opts["positive_weight"],
    )
    kernel = wrap_static_batch(train_batch) if arm == "replacement" else train_batch
    kernel_arm = "static" if arm == "replacement" else arm
    output.mkdir(parents=True, exist_ok=False)
    history = []
    for epoch in range(1, opts["epochs"] + 1):
        epoch_seed = stable_seed("epoch", seed, epoch)
        configure_torch(epoch_seed)
        loader = DataLoader(
            EpochDataset(ds, seed, epoch), batch_size=opts["batch_size"], shuffle=True,
            drop_last=opts["drop_last"], num_workers=opts["num_workers"],
            collate_fn=collate_petct, pin_memory=device.type == "cuda",
            timeout=120 if opts["num_workers"] else 0,
            generator=torch.Generator().manual_seed(stable_seed("order", seed, epoch)),
        )
        builder = PromptMapBuilder(cfg["prompt"], seed=epoch_seed)
        schedule = random.Random(stable_seed("schedule", seed, epoch))
        totals = Counter()
        model.train()
        with independent_negative_rng(epoch_seed):
            for batch in loader:
                totals.update(kernel(
                    model, batch, arm=kernel_arm, seed=seed, epoch=epoch,
                    builder=builder, schedule_rng=schedule, config=cfg,
                    optimizer=optimizer, scaler=scaler, loss_fn=loss_fn,
                ))
                totals["batches"] += 1
                totals["n_samples"] += len(batch["id"])
        if totals["batches"] != len(loader):
            raise RuntimeError("Epoch did not complete")
        row = dict(
            epoch=epoch, updates=totals["batches"] - totals["amp_skipped"],
            mean_loss=totals["loss"] / totals["batches"], **totals,
        )
        history.append(row)
        print(json.dumps(row), flush=True)
    metadata = dict(epoch=opts["epochs"], seed=seed, source=source, arm=arm, with_mask=with_mask)
    summary = {**metadata, "history": history}
    (output / "training_history.json").write_text(json.dumps(summary, indent=2) + "\n")
    temp = output / "last_checkpoint.partial"
    torch.save({**metadata, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, temp)
    temp.replace(output / "last_checkpoint.pth")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path, help="Epoch-30 prompt checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="New private directory")
    parser.add_argument("--seed", required=True, type=int, choices=(2026, 2027, 2028))
    parser.add_argument("--source", required=True, choices=("gt_n1", "mix_n1"))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    if any(p.resolve().is_relative_to(checkout) for p in (args.data_root, args.parent, args.output)):
        parser.error("Choose private storage outside this checkout")
    cfg = load_config(args.data_root, args.seed, args.source)
    train(cfg, args.arm, args.parent, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
