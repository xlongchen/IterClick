"""FP32 continuation of the target-source, mask-conditioned IterClick run."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.petct import TrainingDataset
from datasets import build_petct_dataset_from_config
from models.mapi_pet.correction_unet import build_correction_model, predict_logits
from prompts.click_simulator import ClickPromptConfig, ClickPromptSimulator
from scripts.train_correction import configure_torch
from training.losses import PromptSegmentationLoss
from training.p021_correction import next_prompts, stable_seed
from training.protocol import load_config


def _step(model, optimizer, batch, sample_ids, seed, epoch, renderer, device):
    """One effective update. Do not use the mixed-precision main training kernel."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    image = batch["image"].to(device) * 3.2 - 1.6
    target = batch["truth"].to(device)
    truth = batch["truth"][:, 0].numpy().astype(bool)
    states = batch["auto"][:, 0].numpy().astype(bool).copy()
    histories = [[] for _ in states]
    stopped = [
        stable_seed("hold", seed, epoch, sample_ids[int(i)]) / 2**32 < .1
        for i in batch["index"]
    ]
    losses = []
    loss_fn = PromptSegmentationLoss()
    for _ in range(3):
        prompt, active = next_prompts(truth, states, histories, stopped, renderer)
        current = torch.from_numpy(states[:, None].astype(np.float32)).to(device)
        logits = predict_logits(model, image, torch.from_numpy(prompt).to(device), current, True)
        if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
            raise FloatingPointError("Expected finite FP32 logits")
        loss = loss_fn(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        (loss / 3).backward()
        losses.append(float(loss.detach()))
        pred = (logits.detach() >= 0)[:, 0].cpu().numpy()
        for i in active:
            states[i] = pred[i]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    if not torch.isfinite(norm) or norm <= 0:
        raise FloatingPointError("Invalid gradient")
    optimizer.step()
    return float(np.mean(losses)), sum(map(len, histories))


def continue_budget(cfg, checkpoint, output, device, *, epochs=10, slices=13436):
    """Use the baseline sampler and restore the optimizer from the main run."""
    seed = cfg["seed"]
    if cfg["source"] != "gt_n1":
        raise ValueError("The budget sensitivity analysis used the target-source parent")
    configure_torch(seed)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = dict(source="gt_n1", seed=seed, arm="seq_mask", with_mask=True)
    for key, value in dict(identity, epoch=10).items():
        if saved.get(key) != value:
            raise ValueError(f"Continuation checkpoint has the wrong {key}")
    if saved.get("stage") == "budget":
        raise ValueError("Expected the main checkpoint before added updates")
    model = build_correction_model(cfg, True).to(device)
    model.load_state_dict(saved["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    optimizer.load_state_dict(saved["optimizer"])
    del saved
    initial_rates = [g["lr"] for g in optimizer.param_groups]
    if not optimizer.state or initial_rates != [5e-5]:
        raise ValueError("Missing or mismatched AdamW state")
    base = build_petct_dataset_from_config(cfg, "train", augment=False)
    if len(base) != slices or slices % 4 or not slices:
        raise ValueError("The matched budget requires the full training set in batches of four")
    renderer = ClickPromptSimulator(ClickPromptConfig(sigma=cfg["prompt"]["sigma"]))
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter(skipped_updates=0)
    history = []
    for epoch in range(1, epochs + 1):
        data = TrainingDataset(base, epoch, seed)
        loader = DataLoader(
            data, batch_size=4, shuffle=True, drop_last=False,
            generator=torch.Generator().manual_seed(seed + epoch),
            pin_memory=device.type == "cuda", num_workers=cfg["training"]["num_workers"],
        )
        seen = set()
        total = 0.0
        for batch in loader:
            indices = batch["index"].tolist()
            if seen.intersection(indices) or len(set(indices)) != 4:
                raise ValueError("Repeated or incomplete batch")
            seen.update(indices)
            loss, clicks = _step(model, optimizer, batch, base.sample_ids, seed, epoch, renderer, device)
            total += loss
            counts.update(
                optimizer_updates=1, slice_presentations=len(indices),
                supervised_global_batch_forwards=3, simulated_training_clicks=clicks,
            )
        if seen != set(range(slices)) or counts["optimizer_updates"] != epoch * slices // 4:
            raise RuntimeError("Incomplete training coverage")
        if initial_rates != [group["lr"] for group in optimizer.param_groups]:
            raise RuntimeError("Learning rate changed")
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in model.state_dict().values()):
            raise FloatingPointError("Nonfinite model parameters")
        row = dict(epoch=epoch, mean_loss=total / len(loader), counts=dict(counts))
        history.append(row)
        print(json.dumps(row), flush=True)
    if counts["slice_presentations"] != epochs * slices or counts["skipped_updates"]:
        raise RuntimeError("Unmatched update budget")
    (output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
    temp = output / "last_checkpoint.partial"
    torch.save(dict(**identity, epoch=epochs, added_epochs=epochs, stage="budget", model=model.state_dict(),
                    optimizer=optimizer.state_dict(), counts=dict(counts)), temp)
    temp.replace(output / "last_checkpoint.pth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=(2026, 2027, 2028))
    parser.add_argument("--checkpoint", required=True, type=Path, help="Main IterClick checkpoint")
    parser.add_argument("--output", required=True, type=Path, help="New private directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    if any(p.resolve().is_relative_to(checkout) for p in (args.data_root, args.checkpoint, args.output)):
        parser.error("Choose private storage outside this checkout")
    cfg = load_config(args.data_root, args.seed)
    continue_budget(cfg, args.checkpoint, args.output, torch.device(args.device))


if __name__ == "__main__":
    main()
