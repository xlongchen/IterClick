"""No study data, private model weights or external repositories are needed."""
from __future__ import annotations

import csv
import io

import numpy as np
import pytest
import torch

from baselines.native import FocusCut, _public_state
from evaluation.click_baseline_protocol import petct_rgb, threshold_event
from evaluation.click_reliability_policy import select_click, unique_scaled_points
from evaluation.iterative_click_policy import Click, select_correction_click
from evaluation.trajectories import (
    PRIVATE_FIELDS, CorrectionPredictor, PatientSummary, trajectory,
)


def batch_of_squares():
    mask = torch.zeros((2, 1, 16, 16))
    mask[:, 0, 4:7, 4:7] = 1
    auto = mask.clone()
    auto[1].zero_()
    return dict(id=["left_slice", "right_slice"], image=torch.zeros(2, 2, 16, 16),
                mask=mask, prompt_source_masks=dict(auto_pred=auto, auto_fn=mask-auto,
                                                     auto_fp=torch.zeros_like(mask)))


def test_active_rows_and_frozen_prompt_contract():
    class Echo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(0.))
            self.calls = 0

        def forward(self, image, prompt, current):
            self.calls += 1
            assert image.shape == (1, 2, 16, 16)
            assert prompt.shape == (1, 4, 16, 16)
            assert prompt[0, 0, 5, 5] == 1
            assert not prompt[0, 1:].count_nonzero() and not current.count_nonzero()
            logits = torch.full_like(current, -1)
            logits[:, 0, 4:7, 4:7] = 0  # exactly at the IterClick threshold
            return logits

    model = Echo()
    truth, states, clicks = trajectory(batch_of_squares(), CorrectionPredictor(model, True))
    assert model.calls == 1 and states.shape == (2, 11, 16, 16)
    assert (clicks[0] == -1).all() and (clicks[1, 1:] == -1).all()
    assert clicks[1, 0].tolist() == [5, 5, 1]
    assert (states[:, 1:] == truth[:, None]).all()
    batch = batch_of_squares()
    batch["prompt_source_masks"]["auto_fn"].zero_()
    with pytest.raises(ValueError, match="FN"):
        trajectory(batch, CorrectionPredictor(model, True))


def test_click_tie_sign_used_pixels_and_repeatable_perturbations():
    g = np.zeros((12, 12), bool)
    a = np.zeros_like(g)
    g[7:10, 7:10] = a[1:4, 1:4] = True
    assert select_correction_click(g, a).point_yx == (8, 8)
    for policy in ("center", "random_interior", "jitter"):
        args = dict(policy=policy, sample_id="synthetic", replicate=22, step=1)
        c = select_click(g, a, **args)
        assert c == select_click(g, a, **args)
        assert c.label == 1 and g[c.point_yx]
    used = list(map(tuple, np.argwhere(g)))
    assert select_correction_click(g, a, used_points=used).label == 0
    used.extend(map(tuple, np.argwhere(a)))
    assert select_correction_click(g, a, used_points=used) is None


def test_first_click_shared_then_predictor_specific_errors_and_stop():
    class Update:
        def __init__(self, size):
            self.size = size

        def start(self, image, auto):
            pass

        def predict(self, active, histories, states):
            state = states[active].copy()
            state[:, 4:7, 4:7] = True
            state[:, :self.size, :self.size] = True
            return state

    _, left, lclick = trajectory(batch_of_squares(), Update(0))
    _, right, rclick = trajectory(batch_of_squares(), Update(1))
    assert np.array_equal(left[:, 0], right[:, 0])
    assert np.array_equal(lclick[:, 0], rclick[:, 0])
    assert lclick[1, 1, 2] == -1 and rclick[1, 1, 2] == 0
    assert (rclick[1, 2:] == -1).all() and (right[:, 2:] == right[:, 1:2]).all()


def test_patient_pooling_and_private_schema():
    summary = PatientSummary()
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=PRIVATE_FIELDS)
    writer.writeheader()
    metadata = dict(arm="iterclick", seed=2026, source="gt_n1", added_epochs=0,
                    policy="center", replicate=0)
    for key, size, hit in (("alpha_one", 3, True), ("alpha_two", 1, False),
                            ("beta_one", 1, False)):
        truth = np.ones((size, size), bool)
        states = np.full((11, size, size), hit)
        summary.add(key, truth, states, np.full((10, 3), -1), writer=writer, metadata=metadata)
    result = summary.result()
    assert result["n_patients"] == 2 and result["n_slices"] == 3
    assert result["dice"][3] == pytest.approx((18 / 19) / 2)
    assert result["restricted_noc90"] == 7.5 and result["reached90"] == .25
    records = list(csv.DictReader(io.StringIO(output.getvalue())))
    assert len(records) == 33 and records[0]["first_label"] == "-1"
    assert len({r["auto_digest"] for r in records[:11]}) == 1
    assert threshold_event([.8, .9, .6], .9)["restricted_clicks"] == 1
    assert threshold_event([.8] * 10 + [.9], .9)["reached"]
    assert not threshold_event([.8] * 11, .9)["reached"]


def test_baseline_modalities_and_last_sign():
    rgb = petct_rgb(np.array([[[-1.6]], [[1.6]]], np.float32))
    assert rgb[0, 0].tolist() == [0., 1., .5]
    xy, labels = unique_scaled_points([(28, 20), (29, 21), (100, 200)], [1, 0, 1])
    assert xy.tolist() == [[5, 7], [50, 25]] and labels.tolist() == [0, 1]


def test_native_focus_warmup_and_coordinate_order():
    class Stub:
        def __init__(self):
            self.calls = []

        def predict_wo(self, params, model, sample, seq):
            self.calls.append(seq.tolist())
            return sample["pre_pred"], None

    adapter = FocusCut.__new__(FocusCut)
    adapter.inference, adapter.model, adapter.params = Stub(), None, {}
    initial = np.zeros((16, 16), bool)
    adapter.start(np.zeros((16, 16, 3)), initial)
    adapter.predict(Click(3, 8, 1, "false_negative", 12, 1.), initial)
    assert adapter.inference.calls == [[[8, 3, 1]], [[8, 3, 1]]]


def test_unexpected_initialization_rejected_before_deserialization(tmp_path):
    path = tmp_path / "untrusted"
    path.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="Unexpected public"):
        _public_state("ritm", path)
