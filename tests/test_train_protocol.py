"""Deterministic, local tests. All images are generated from small arrays."""
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pytest
import torch

from datasets import build_petct_dataset_from_config
from models.mapi_pet import build_prompt_unet
from prompts import PromptMapBuilder
from scripts.train_correction import train
from training.p018_negative_rng import independent_negative_rng
from training.p021_correction import stable_seed
from training.prompt_intervention import StaticPromptOverride
from training.protocol import ARMS, load_config


@pytest.mark.parametrize("seed,boxes", [(2026, 5134), (2027, 4994), (2028, 5051)])
def test_static_schedule_replay(seed, boxes):
    """Reference counts refer to batch draws, before rendering individual prompts."""
    schedule = load_config(".", seed)["prompt"]["train_schedule"]
    weights = [s["weight"] for s in schedule]
    count = 0
    for epoch in range(1, 11):
        rng = random.Random(stable_seed("schedule", seed, epoch))
        for _ in range(3359 * 3):
            count += rng.choices(schedule, weights=weights)[0]["setting"] == "box"
    assert count == boxes


@pytest.mark.parametrize("first", ["click_1", "click_3", "click_5", "box", "none"])
def test_replacement_keeps_later_draws_and_no_error_fallback(first):
    seed = 2027
    cfg = load_config(".", seed, "mix_n1")
    assert cfg["prompt"]["positive_source_mix"] == {"auto_fn": 0.7, "mask": 0.3}
    mask = torch.zeros(3, 1, 32, 32)
    mask[:, :, 4:10, 4:10] = 1
    pred = mask.clone()
    pred[0] = 0
    pred[1, :, 22:26, 22:26] = 1
    sources = {
        "auto_pred": pred, "auto_fn": (mask - pred).clamp_min(0),
        "auto_fp": (pred - mask).clamp_min(0),
    }

    def sample(on):
        builder = StaticPromptOverride(PromptMapBuilder(cfg["prompt"], seed), on=on)
        with independent_negative_rng(seed):
            events = [builder.build(mask, setting=s, deterministic=False, prompt_sources=sources)
                      for s in (first, "click_3", "box")]
        return builder.counts, events

    _, a = sample(False)
    counts, b = sample(True)
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
    if first.startswith("click_"):
        assert counts["first_signed_positive"] == counts["first_signed_negative"] == 1
        assert counts["first_fallback_slices"] == 1
        assert torch.equal(a[0][2], b[0][2])
        assert b[0][0, 0].max() == b[0][1, 1].max() == 1
        assert b[0][0, 1:].count_nonzero() == b[0][1, 0].count_nonzero() == 0
        assert b[0][1, 2:].count_nonzero() == 0
    else:
        assert torch.equal(a[0], b[0])


@pytest.fixture
def toy(tmp_path):
    cfg = load_config(tmp_path, 2026)
    cfg["data"]["image_size"] = [32, 32]
    cfg["model"]["base_channels"] = 2
    cfg["training"].update(epochs=1, num_workers=0)
    root = Path(cfg["data"]["root"]) / "synthetic"
    root.mkdir(parents=True)
    target = np.zeros((32, 32), np.uint8)
    target[4:12, 6:10] = 255
    empty = np.zeros_like(target)
    keys = [f"synthetic_{letter}" for letter in "abcd"]
    for key in keys:
        for kind, pixels in (("PET", empty), ("CT", 255 - empty), ("mask", target)):
            assert cv2.imwrite(str(root / f"{key}_{kind}.png"), pixels)
        for kind, pixels in (("pred", empty), ("fn", target), ("fp", empty)):
            dest = tmp_path / "auto" / "2026" / "train" / kind / "synthetic"
            dest.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(dest / f"{key}_{kind}.png"), pixels)
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.txt").write_text("\n".join(keys))
    return cfg


def test_channel_order_and_thresholds(toy):
    batch = build_petct_dataset_from_config(toy, "train", augment=False)[0]
    assert batch["image"].shape == (2, 32, 32)
    assert torch.all(batch["image"][0] == -1.6)
    assert torch.all(batch["image"][1] == 1.6)
    assert batch["mask"].sum() == 32
    assert torch.equal(batch["mask"], batch["prompt_source_masks"]["auto_fn"])


@pytest.mark.parametrize("arm", ARMS)
def test_cpu_single_batch(toy, arm, tmp_path):
    parent = tmp_path / "initial.pth"
    original = build_prompt_unet(toy)
    torch.save(dict(seed=2026, source="gt_n1", epoch=30, model=original.state_dict()), parent)
    out = tmp_path / "run"
    train(toy, arm, parent, out, torch.device("cpu"))
    summary = json.loads((out / "training_history.json").read_text())
    row = summary["history"][0]
    assert row["batches"] == row["updates"] == 1
    assert np.isfinite(row["mean_loss"])
    saved = torch.load(out / "last_checkpoint.pth", map_location="cpu", weights_only=True)
    assert saved["arm"] == arm
    assert saved["model"]["inc.block.0.weight"].shape[1] == (11 if arm == "seq_mask" else 10)
    # Exactly three supervised forward passes per attempted optimizer update.
    assert int(saved["model"]["inc.block.1.num_batches_tracked"]) == 3


def test_wrong_parent_is_rejected_before_training(toy, tmp_path):
    parent = tmp_path / "wrong.pth"
    torch.save(dict(seed=2027, source="gt_n1", epoch=30), parent)
    with pytest.raises(ValueError, match="seed"):
        train(toy, "seq_mask", parent, tmp_path / "run", torch.device("cpu"))


def test_fp32_budget_restores_optimizer_and_counts_steps(toy, tmp_path):
    from scripts.train_budget import continue_budget

    parent = tmp_path / "initial.pth"
    original = build_prompt_unet(toy)
    torch.save(dict(seed=2026, source="gt_n1", epoch=30, model=original.state_dict()), parent)
    toy["training"]["epochs"] = 10
    cpu = torch.device("cpu")
    main = tmp_path / "main"
    train(toy, "seq_mask", parent, main, cpu)
    before = main / "last_checkpoint.pth"
    extra = tmp_path / "extra"
    with pytest.raises(ValueError, match="full training set"):
        continue_budget(toy, before, extra, cpu)
    continue_budget(toy, before, extra, cpu, epochs=1, slices=4)
    saved = torch.load(extra / "last_checkpoint.pth", map_location="cpu", weights_only=True)
    assert saved["added_epochs"] == 1
    assert saved["counts"]["optimizer_updates"] == 1
    assert saved["counts"]["slice_presentations"] == 4
    assert saved["counts"]["supervised_global_batch_forwards"] == 3
    assert saved["counts"]["skipped_updates"] == 0
    steps = {int(state["step"]) for state in saved["optimizer"]["state"].values()}
    assert steps == {11}


def test_held_episode_still_supervises_all_rounds(toy, tmp_path, monkeypatch):
    from training import p021_correction

    parent = tmp_path / "initial.pth"
    torch.save(dict(seed=2026, source="gt_n1", epoch=30, model=build_prompt_unet(toy).state_dict()), parent)
    prediction = p021_correction.predict_logits
    calls = []

    def observe(model, image, prompt, current, with_mask):
        calls.append((int(prompt.count_nonzero()), int(current.count_nonzero())))
        return prediction(model, image, prompt, current, with_mask)

    def hold_all(name, *parts):
        return 0 if name == "hold" else stable_seed(name, *parts)

    monkeypatch.setattr(p021_correction, "stable_seed", hold_all)
    monkeypatch.setattr(p021_correction, "predict_logits", observe)
    run = tmp_path / "held"
    train(toy, "seq_mask", parent, run, torch.device("cpu"))
    history = json.loads((run / "training_history.json").read_text())["history"]
    assert history[0]["no_click_episode"] == 4
    assert history[0]["updates"] == 1
    assert calls == [(0, 0)] * 3
