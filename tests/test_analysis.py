"""Synthetic transition counts and public aggregate identities."""

import csv
import hashlib
import json
from itertools import product

import numpy as np
import pytest

from analysis.aggregate import (
    aggregate,
    crossed_interval,
    fixed_interval,
    patient_metrics,
    read_run,
)
from analysis.verify import SEEDS, verify
from evaluation.error_decomposition import CELL_FIELDS


def test_released_aggregates():
    assert verify() == 219


def test_crossed_resampling_uses_common_patients():
    # Anticorrelated columns would cancel if averaged over all three fixed seeds.
    x = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    stats = crossed_interval(x, draws=200)
    assert stats["mean"] == 0.5
    assert stats["conditional_patient_ci95"] == [0.5, 0.5]
    assert stats["crossed_ci95"][0] < 0.5 < stats["crossed_ci95"][1]
    assert stats == crossed_interval(x, draws=200)
    with pytest.raises(ValueError):
        crossed_interval(x[:2])


def test_fixed_seeds_missing_denominator():
    x = np.array([[np.nan, 1.0], [0.0, np.nan], [0.0, 1.0]])
    result = fixed_interval(x, draws=400)
    assert result["defined_patients"] == [1, 1, 2]
    assert result["mean"] == 0.5
    assert 0 < result["valid_bootstrap"] < 400
    assert result["fixed_ci95"] == [0.5, 0.5]
    assert fixed_interval(np.full_like(x, np.nan), draws=2)["mean"] is None


def test_slice_events_and_patient_dice():
    # One slice begins above threshold then regresses, another first reaches
    # threshold at 10 and the third never reaches threshold.
    cells = np.zeros((3, 11, 8), dtype=int)
    cells[0, :, 7] = 10
    cells[0, :, 3] = 1
    cells[0, 1:, 6] = 10
    cells[0, 1:, 7] = 0
    cells[1, :10, 4] = 1
    cells[1, 10, 5] = 1
    cells[2, :, 4] = 2
    values, n = patient_metrics(cells, np.array([0, 0, 1]), np.array([0, 1, 1]))
    np.testing.assert_allclose(values["dice_0"], [20 / 22, 0])
    np.testing.assert_allclose(values["restricted_noc90"], [5, 10])
    np.testing.assert_allclose(values["ever_dice90"], [1, 0])
    assert n["auto_lt50"] == 2
    assert n["auto_ge80"] == 1
    assert n["first_negative"] == 1
    assert values["first_negative/tp_loss_rate"][0] == 1
    assert np.isnan(values["first_negative/tp_loss_rate"][1])


def make_run(tmp_path, arm, seed, *, wrong=False, repeat=False, added=0):
    path = tmp_path / f"{arm}-{seed}-{added}.csv"
    header = [
        "arm",
        "seed",
        "source",
        "added_epochs",
        "policy",
        "replicate",
        "id",
        "patient_id",
        "budget",
        "actual_clicks",
        "first_y",
        "first_x",
        "first_label",
        "auto_digest",
        *CELL_FIELDS,
    ]
    digest = hashlib.sha256(b"synthetic").hexdigest()
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k in [*range(11), *([10] if repeat else [])]:
            resolved = int(k > 0 and arm == "iterclick")
            writer.writerow(
                [
                    arm,
                    seed,
                    "gt_n1" if arm == "iterclick" else "upstream",
                    added,
                    "center",
                    0,
                    "synthetic-owner_slice",
                    "synthetic-owner",
                    k,
                    min(k, 1),
                    0,
                    int(wrong),
                    1,
                    digest,
                    3,
                    0,
                    0,
                    0,
                    1 - resolved,
                    resolved,
                    0,
                    0,
                ]
            )
    return path


def test_count_file_pairing(tmp_path):
    files = [make_run(tmp_path, a, s) for a, s in product(("iterclick", "focuscut"), SEEDS)]
    result = aggregate(files, "iterclick", "focuscut")
    assert result["metrics"]["dice_3"]["candidate_minus_reference"]["mean"] == 1
    assert result["metrics"]["restricted_noc90"]["candidate_minus_reference"]["mean"] == -9
    assert "synthetic" not in json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(files[:-1], "iterclick", "focuscut")
    make_run(tmp_path, "iterclick", SEEDS[0], wrong=True)
    with pytest.raises(ValueError, match="first click"):
        aggregate(files, "iterclick", "focuscut")
    with pytest.raises(ValueError, match="duplicate slice"):
        read_run(make_run(tmp_path, "iterclick", SEEDS[0], repeat=True))


def test_gap_change_and_phase_matching(tmp_path):
    def phase(added):
        return [
            make_run(tmp_path, a, s, added=added)
            for a, s in product(("iterclick", "focuscut"), SEEDS)
        ]

    before, after = phase(0), phase(10)
    result = aggregate(after, "iterclick", "focuscut", before=before)
    assert result["gap_change_dice_3"]["crossed_ci95"] == [0, 0]
    with pytest.raises(ValueError, match="Additional training"):
        aggregate(before[:3] + after[3:], "iterclick", "focuscut")
