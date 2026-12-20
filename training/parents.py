"""Single-device reconstruction of the upstream E1 and P018 training stages."""
from __future__ import annotations

from contextlib import nullcontext
import csv
import json
from pathlib import Path
import random
import tempfile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import build_petct_dataset_from_config, collate_petct
from evaluation.metrics import MetricAccumulator
from models.mapi_pet import build_auto_unet, build_prompt_unet
from prompts import PromptMapBuilder
from training.losses import PromptSegmentationLoss
from training.p018_negative_rng import independent_negative_rng
from training.protocol import load_config

ROOT = Path(__file__).resolve().parents[1]


def parent_config(data_root, seed, stage, source="gt_n1"):
    config = load_config(data_root, seed, source)
    stages = json.loads((ROOT / "configs/parents.json").read_text())
    if stage != "parent":
        config["data"].pop("prompt_source_masks")
        config.pop("prompt")
    else:
        config["data"]["prompt_source_masks"].pop("auto_pred")
    config.update(stages[stage])
    config["stage"] = stage
    return config


def _loader(cfg, split, options, training=False):
    dataset = build_petct_dataset_from_config(cfg, split_key=split, augment=training)
    return DataLoader(
        dataset, batch_size=options["batch_size"], num_workers=options["num_workers"],
        pin_memory=cfg["device"].startswith("cuda"), shuffle=training,
        drop_last=training and options["drop_last"], collate_fn=collate_petct,
    )


def _check_splits(*datasets):
    groups = []
    for dataset in datasets:
        keys = dataset.sample_ids
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Expected nonempty splits and unique slice keys")
        for key in keys:
            if any(ch in key for ch in "/\\:") or key.split("_")[0] in ("", ".", ".."):
                raise ValueError("Use local slice keys without directory components")
        groups.append({key.split("_")[0] for key in keys})
    if len(groups) == 2 and groups[0] & groups[1]:
        raise ValueError("Training and development patients must be disjoint")


def _inputs(batch, builder, device, setting=None, deterministic=False):
    image = batch["image"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    if builder is None:
        return (image,), mask
    sources = {name: value.to(device, non_blocking=True)
               for name, value in batch.get("prompt_source_masks", {}).items()}
    prompt = builder.build(mask, setting=setting, deterministic=deterministic,
                           prompt_sources=sources)
    return (image, prompt), mask


@torch.no_grad()
def _validate(model, loader, cfg, builder):
    model.eval()
    val = cfg["validation"]
    counts = MetricAccumulator(threshold=val["threshold"], from_logits=True)
    for batch in loader:
        inputs, mask = _inputs(batch, builder, cfg["device"], val.get("setting"), True)
        logits = model(*inputs)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite validation prediction")
        counts.update(logits.cpu(), mask.cpu())
    return counts.compute()["dice"]


def _fit(cfg, output, warm_start):
    seed, device = cfg["seed"], cfg["device"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train = cfg["training"]
    batches = _loader(cfg, "train", train, training=True)
    dev = _loader(cfg, "val", cfg["validation"])
    _check_splits(batches.dataset, dev.dataset)
    if not len(batches):
        raise ValueError("The training split does not contain a complete batch")
    stage = cfg["stage"]
    factory = build_auto_unet if stage == "auto_unet" else build_prompt_unet
    model = factory(cfg).to(device)
    if stage == "parent":
        state = torch.load(warm_start, map_location="cpu", weights_only=True)
        if state["stage"] != "prompt_unet" or state["seed"] != seed:
            raise ValueError("Provide the matching seed's prompt initializer")
        model.load_state_dict(state["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"],
                                  weight_decay=train["weight_decay"])
    loss_fn = PromptSegmentationLoss(**{k: train[k] for k in (
        "bce_weight", "dice_weight", "positive_weight")})
    scaler = torch.cuda.amp.GradScaler(enabled=train["amp"] and device.startswith("cuda"))
    builder = validation = None
    if stage != "auto_unet":
        prompts = cfg["prompt"]
        schedule = prompts["train_schedule"]
        weights = [row["weight"] for row in schedule]
        simulator = PromptMapBuilder(prompts, seed=seed)
        builder = simulator
        if stage == "parent":
            common = dict(prompts, positive_source="mask",
                          positive_source_mix={"mask": 1.0}, negative_clicks=0)
            simulator = PromptMapBuilder(common, seed=seed)
        validation = simulator

    best = -1.0
    output.mkdir(parents=True, exist_ok=False)
    with (output / "history.csv").open("x", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "mean_loss", "selection_dice"])
        for epoch in range(1, train["epochs"] + 1):
            model.train()
            total = 0.0
            for batch in batches:
                setting = random.choices(schedule, weights=weights)[0]["setting"] if builder else None
                inputs, target = _inputs(batch, builder, device, setting)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    loss = loss_fn(model(*inputs), target)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite upstream loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item()
            dice = _validate(model, dev, cfg, validation)
            writer.writerow([epoch, total / len(batches), dice])
            log.flush()
            # Only the first two stages use the development score for selection.
            if stage == "parent" and epoch < train["epochs"]:
                continue
            if stage != "parent" and dice <= best:
                continue
            best = dice
            name = "last_checkpoint.pth" if stage == "parent" else "best_dice.pth"
            payload = dict(stage=stage, seed=seed, model=model.state_dict(), epoch=epoch)
            if stage == "parent":
                payload["source"] = cfg["source"]
            torch.save(payload, output / name)
    return output / name


def fit(cfg, output, warm_start=None):
    parent = cfg["stage"] == "parent"
    if parent != (warm_start is not None):
        raise ValueError("Only the parent stage needs a warm start")
    context = independent_negative_rng(cfg["seed"]) if parent else nullcontext()
    with context:
        return _fit(cfg, Path(output), warm_start)


@torch.no_grad()
def cache_auto(cfg, checkpoint, destination, *, validation_only=False):
    """Produce private, unaugmented masks. Publish the local directory only on success."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["stage"] != "auto_unet" or state["seed"] != cfg["seed"]:
        raise ValueError("Auto seed mismatch")
    model = build_auto_unet(cfg).to(cfg["device"]).eval()
    model.load_state_dict(state["model"], strict=True)
    opts = cfg["prediction"]
    splits = ("val",) if validation_only else ("train", "val")
    loaders = {s: _loader(cfg, s, opts) for s in splits}
    _check_splits(*(loader.dataset for loader in loaders.values()))
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        for split, loader in loaders.items():
            for batch in loader:
                logits = model(batch["image"].to(cfg["device"]))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite Auto prediction")
                preds = logits.sigmoid().cpu()[:, 0] >= opts["threshold"]
                truths = batch["mask"][:, 0] >= 0.5
                for key, pred, truth in zip(batch["id"], preds, truths):
                    masks = {"pred": pred, "fn": truth & ~pred, "fp": pred & ~truth}
                    for role, mask in masks.items():
                        folder = Path(tmp) / split / role / key.split("_")[0]
                        folder.mkdir(parents=True, exist_ok=True)
                        path = folder / f"{key}_{role}.png"
                        if not cv2.imwrite(str(path), mask.numpy().astype(np.uint8) * 255):
                            raise OSError("Failed to save a private Auto map")
        Path(tmp).rename(destination)
