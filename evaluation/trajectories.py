"""Simulate one paired click experiment using an isolated predictor interface."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import random

import cv2
import numpy as np
import torch

from evaluation.click_baseline_protocol import dice_counts, petct_rgb, threshold_event
from evaluation.click_reliability_policy import select_click
from evaluation.error_decomposition import CELL_FIELDS, error_transition_counts
from models.mapi_pet.correction_unet import predict_logits
from prompts.click_simulator import ClickPromptConfig, ClickPromptSimulator
from training.p021_correction import validate_auto

BUDGET = 10
PRIVATE_FIELDS = (
    "arm", "seed", "source", "added_epochs", "policy", "replicate", "id", "patient_id", "budget",
    "actual_clicks", "first_y", "first_x", "first_label", "auto_digest", *CELL_FIELDS,
)


def setup(seed):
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


class CorrectionPredictor:
    """Bind images once. Forward only active rows with accumulated signed points."""

    def __init__(self, model, with_mask, sigma=8.0):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.with_mask = with_mask
        self.renderer = ClickPromptSimulator(ClickPromptConfig(sigma=sigma))

    def start(self, images, auto):
        self.image = images.to(self.device)

    def predict(self, active, histories, states):
        shape = states.shape[1:]
        prompts = np.zeros((len(active), 4, *shape), dtype=np.float32)
        for row, idx in enumerate(active):
            for label, channel in ((1, 0), (0, 1)):
                positions = [c.point_yx for c in histories[idx] if c.label == label]
                prompts[row, channel] = self.renderer.render_gaussian_map(shape, positions)
        current = torch.from_numpy(states[active, None].astype(np.float32)).to(self.device)
        logits = predict_logits(self.model, self.image[active], torch.from_numpy(prompts).to(self.device),
                                current, self.with_mask)
        if logits.shape != current.shape or not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid correction logits")
        return (logits >= 0)[:, 0].cpu().numpy()


class NativePredictor:
    """The frozen upstream predictors process a single slice at a time."""

    def __init__(self, adapter):
        self.adapter = adapter

    def start(self, images, auto):
        if len(images) != 1:
            raise ValueError("Expected one slice for this baseline")
        self.adapter.start(petct_rgb(images[0].numpy()), auto[0])

    def predict(self, active, histories, states):
        if active != [0] or self.adapter.clicker.gt_mask is not None:
            raise ValueError("Invalid native predictor state")
        result = self.adapter.predict(histories[0][-1], states[0])
        return result[None]


@torch.inference_mode()
def trajectory(batch, predictor, policy="center", replicate=0):
    truth, auto = validate_auto(batch)
    if not truth.any(axis=(1, 2)).all():
        raise ValueError("Only reference-positive slices belong in this evaluation")
    if not torch.isfinite(batch["image"]).all():
        raise ValueError("Nonfinite input image")
    states = auto.copy()
    predictor.start(batch["image"], auto.copy())
    archive = [states.copy()]
    histories = [[] for _ in truth]
    stopped = [False] * len(truth)
    clicks = np.full((len(truth), BUDGET, 3), -1, np.int64)
    for step in range(1, BUDGET + 1):
        active = []
        for i, sid in enumerate(batch["id"]):
            if stopped[i]:
                continue
            click = select_click(
                truth[i], states[i], used_points=[c.point_yx for c in histories[i]],
                policy=policy, sample_id=sid, replicate=replicate, step=step)
            if click is None:
                stopped[i] = True
                continue
            histories[i].append(click)
            active.append(i)
            clicks[i, step - 1] = click.y, click.x, click.label
        if active:
            updates = predictor.predict(active, histories, states)
            if updates.shape != (len(active), *states.shape[1:]) or updates.dtype != np.bool_:
                raise ValueError("Expected one binary mask per active slice")
            states[active] = updates
        archive.append(states.copy())
    return truth, np.stack(archive, axis=1), clicks


class PatientSummary:
    """Patient confusion totals and within-patient mean slice first-hit outcomes."""

    def __init__(self):
        self.counts = defaultdict(lambda: np.zeros((BUDGET + 1, 3), np.int64))
        self.events = defaultdict(list)
        self.seen = set()

    def add(self, sample_id, truth, states, clicks, *, writer=None, metadata=None):
        patient = sample_id.split("_", 1)[0]
        if not patient or "_" not in sample_id or sample_id in self.seen:
            raise ValueError("Expected unique patient-prefixed slice identifiers")
        self.seen.add(sample_id)
        if states.shape != (BUDGET + 1, *truth.shape) or clicks.shape != (BUDGET, 3):
            raise ValueError("Incomplete trajectory")
        scores = []
        if writer is not None:
            digest = hashlib.sha256(truth.tobytes() + states[0].tobytes()).hexdigest()
        for k, state in enumerate(states):
            row = error_transition_counts(truth, states[0], state)
            counts = [row[key] for key in ("tp", "fp", "fn")]
            self.counts[patient][k] += counts
            scores.append(dice_counts(*counts))
            if writer is not None:
                writer.writerow(dict(
                    **metadata, id=sample_id, patient_id=patient, budget=k,
                    actual_clicks=int((clicks[:k, 0] >= 0).sum()),
                    first_y=clicks[0, 0], first_x=clicks[0, 1], first_label=clicks[0, 2],
                    auto_digest=digest, **{key: row[key] for key in CELL_FIELDS}))
        hit = threshold_event(scores, .90)
        self.events[patient].append([hit["restricted_clicks"], hit["reached"]])

    def result(self):
        if not self.seen:
            raise ValueError("No evaluation slices")
        counts = np.stack(list(self.counts.values()))
        tp, fp, fn = np.moveaxis(counts, -1, 0)
        dice = (2 * tp / (2 * tp + fp + fn)).mean(0)
        noc, rate = np.mean([np.mean(rows, axis=0) for rows in self.events.values()], axis=0)
        return dict(n_patients=len(self.counts), n_slices=len(self.seen),
                    dice=dice.tolist(), restricted_noc90=float(noc), reached90=float(rate))
