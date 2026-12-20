"""Aggregate two matched sets of local evaluation count files without exporting identifiers."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.error_decomposition import CELL_FIELDS, METRIC_NAMES, metric_arrays

from .verify import SEEDS


def crossed_interval(values, draws=10000, seed=2026):
    """Resample seeds and patients, keeping one patient index set per draw across all seeds."""
    values = np.asarray(values, float)
    if (
        values.ndim != 2
        or values.shape[0] != 3
        or not values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected three complete paired seed rows and finite patient columns")
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 3, size=(draws, 3))
    n = values.shape[1]
    p = rng.integers(0, n, size=(draws, n))
    sampled = values[s[:, :, None], p[:, None, :]].mean((1, 2))
    conditional = values.mean(0)[p].mean(1)
    per_seed = values.mean(1)
    return {
        "mean": float(values.mean()),
        "per_seed": per_seed.tolist(),
        "seed_sample_sd": float(per_seed.std(ddof=1)),
        "crossed_ci95": np.quantile(sampled, [0.025, 0.975]).tolist(),
        "crossed_ci98_75": np.quantile(sampled, [0.00625, 0.99375]).tolist(),
        "conditional_patient_ci95": np.quantile(conditional, [0.025, 0.975]).tolist(),
        "conditional_patient_ci98_75": np.quantile(conditional, [0.00625, 0.99375]).tolist(),
    }


def fixed_interval(values, draws=5000, seed=20261208):
    """Figure 5 design. Preserve stratum membership and any undefined denominators."""

    def finite_mean(x):
        n = np.isfinite(x).sum(axis=-1)
        return np.divide(np.nansum(x, axis=-1), n, out=np.full(n.shape, np.nan), where=n > 0)

    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[0] != 3 or not values.shape[1] or np.isinf(values).any():
        raise ValueError("Expected three seed rows with NaN marking undefined entries")
    n = values.shape[1]
    index = np.random.default_rng(seed).integers(0, n, (draws, n))
    means = finite_mean(values)
    sampled = finite_mean(values[:, index]).mean(0)
    valid = sampled[np.isfinite(sampled)]
    return {
        "mean": float(means.mean()) if np.isfinite(means).all() else None,
        "per_seed": [float(v) if np.isfinite(v) else None for v in means],
        "defined_patients": np.isfinite(values).sum(axis=1).tolist(),
        "valid_bootstrap": len(valid),
        "fixed_ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
    }


def read_run(path):
    """Read exactly one arm, seed, policy and replicate. Keep all raw rows local."""
    key = None
    tags, table = {}, defaultdict(dict)
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            current = (
                r["arm"],
                int(r["seed"]),
                r["policy"],
                int(r["replicate"]),
                r["source"],
                int(r["added_epochs"]),
            )
            if key is None:
                key = current
            if current != key:
                raise ValueError("Mixed runs in one count file")
            sid, patient = r["id"], r["patient_id"]
            k, used = int(r["budget"]), int(r["actual_clicks"])
            if (
                not patient
                or sid.partition("_")[0] != patient
                or "_" not in sid
                or not 0 <= used <= k <= 10
                or k in table[sid]
            ):
                raise ValueError(
                    "Missing identifier, invalid clicks or duplicate slice at a budget"
                )
            digest = r["auto_digest"]
            pt = tuple(int(r[j]) for j in ("first_y", "first_x", "first_label"))
            if not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError("Missing or invalid Auto digest")
            if pt != (-1, -1, -1) and (min(pt[:2]) < 0 or pt[2] not in {0, 1}):
                raise ValueError("Invalid first-click coordinates or sign")
            tag = (patient, digest, pt)
            if tags.setdefault(sid, tag) != tag:
                raise ValueError("Inconsistent patient, Auto or first click")
            table[sid][k] = (used, [int(r[name]) for name in CELL_FIELDS])
    if not table or any(len(steps) != 11 for steps in table.values()):
        raise ValueError("Need every slice at budgets 0 through 10")
    names = sorted(table)
    clicks = np.array([[table[s][k][0] for k in range(11)] for s in names])
    cells = np.array([[table[s][k][1] for k in range(11)] for s in names], dtype=np.int64)
    if (
        (cells < 0).any()
        or cells[:, 0, [1, 2, 5, 6]].any()
        or (cells[:, 0, 4:].sum(1) == 0).any()
    ):
        raise ValueError("Invalid transition counts or nonpositive reference slice")
    if np.diff(cells.reshape(len(names), 11, 4, 2).sum(-1), axis=1).any():
        raise ValueError("Reference or Auto counts changed across budgets")
    delta = np.diff(clicks, axis=1)
    if not np.isin(delta, [0, 1]).all() or (np.diff(delta, axis=1) > 0).any():
        raise ValueError("Invalid stop or restart")
    if np.diff(cells, axis=1)[delta == 0].any():
        raise ValueError("Prediction changed without another click")
    first = np.array([tags[s][2][2] for s in names])
    errors = cells[:, 0, 3] + cells[:, 0, 4]
    if not np.array_equal(first >= 0, errors > 0) or not np.array_equal(
        first >= 0, clicks[:, 1] > 0
    ):
        raise ValueError("First click and initial error disagree")
    if (cells[first == 0, 0, 3] == 0).any() or (cells[first == 1, 0, 4] == 0).any():
        raise ValueError("First sign is impossible for this Auto")
    return key, tags, cells


def patient_metrics(cells, owners, first):
    """Aggregate counts within each patient. NoC and attainment start at slice level."""
    size = int(owners.max()) + 1

    def pool(w):
        result = np.zeros((size, *w.shape[1:]), float)
        np.add.at(result, owners, w)
        return result

    def scores(w):
        return dict(zip(METRIC_NAMES, np.moveaxis(metric_arrays(w), -1, 0)))

    dice = scores(cells)["dice"]
    hit = dice >= 0.90
    achieved = hit.any(axis=1)
    restricted = np.where(achieved, hit.argmax(axis=1), 10)
    m = scores(pool(cells))["dice"]
    n = np.bincount(owners)
    result = {f"dice_{k}": m[:, k] for k in range(11)}
    result["restricted_noc90"] = pool(restricted) / n
    result["ever_dice90"] = pool(achieved) / n
    gt = cells[:, 0, 4:].sum(axis=1)
    strata = {
        "auto_lt50": dice[:, 0] < 0.5,
        "auto_50_80": (dice[:, 0] >= 0.5) & (dice[:, 0] < 0.8),
        "auto_ge80": dice[:, 0] >= 0.8,
        "gt_1_64": gt <= 64,
        "gt_65_256": (gt > 64) & (gt <= 256),
        "gt_gt256": gt > 256,
        "first_positive": first == 1,
        "first_negative": first == 0,
        "initial_no_error": first == -1,
    }
    subset = {}
    for name, mask in strata.items():
        if name.startswith(("auto_", "gt_")):
            subset[name + "/dice_3"] = scores(pool(cells[:, 3] * mask[:, None]))["dice"]
        else:
            values = scores(pool(cells[:, 1] * mask[:, None]))
            subset[name + "/dice_1"] = values["dice"]
            extra = {
                "first_negative": ["tp_loss_rate", "removed_fp_per_gt"],
                "first_positive": ["recovered_fn_per_gt", "new_fp_per_gt"],
            }
            for field in extra.get(name, []):
                subset[name + "/" + field] = values[field]
    return {**result, **subset}, {name: int(m.sum()) for name, m in strata.items()}


def _collect(paths, candidate, reference):
    """Pair by seed and replicate before reducing. Run separately for each dataset."""
    allowed = {
        "iterclick",
        "static",
        "replacement",
        "seq_nomask",
        "focuscut",
        "ritm",
        "simpleclick",
        "focalclick",
        "scribbleprompt",
    }
    if candidate not in allowed or reference not in allowed:
        raise ValueError("Unknown arm name")
    if candidate == reference:
        raise ValueError("Expected two different arms")
    rows, shared, coverage, by_seed = {}, {}, {}, {}
    owners = policy = cohort = truth_sizes = None
    init = epochs = None
    for path in paths:
        metadata, tags, cells = read_run(path)
        key = metadata[:4]
        source, extra = metadata[4:]
        arm, seed, new_policy, rep = key
        if arm not in {candidate, reference} or seed not in SEEDS:
            raise ValueError("Unexpected arm or seed")
        if arm in {"iterclick", "static", "seq_nomask", "replacement"}:
            if init is None:
                init = source
            if source not in ("gt_n1", "mix_n1") or source != init:
                raise ValueError("Initialization mismatch")
        elif source != "upstream":
            raise ValueError("Expected upstream initialization")
        if epochs is None:
            epochs = extra
        if (
            epochs != extra
            or epochs not in (0, 10)
            or (epochs and arm not in {"iterclick", "focuscut"})
        ):
            raise ValueError("Additional training mismatch")
        if policy is None:
            policy = new_policy
        if new_policy != policy or key in rows:
            raise ValueError("Mixed policies or duplicate run")
        names = sorted(tags)
        ids = [(sid, tags[sid][0]) for sid in names]
        areas = cells[:, 0, 4:].sum(1)
        if cohort is None:
            cohort, truth_sizes = ids, areas
            _, owners = np.unique([p for _, p in ids], return_inverse=True)
        if ids != cohort or not np.array_equal(areas, truth_sizes):
            raise ValueError("Matched slice and patient set or reference sizes differ")
        auto = {(sid, tags[sid][1], tuple(cells[j, 0])) for j, sid in enumerate(names)}
        if by_seed.setdefault(seed, auto) != auto:
            raise ValueError("Auto differs between arms or replicates")
        if shared.setdefault((seed, rep), tags) != tags:
            raise ValueError("Paired runs have different Auto or first click")
        first = np.array([tags[s][2][2] for s in names])
        rows[key], n = patient_metrics(cells, owners, first)
        coverage[(seed, rep)] = n

    reps = sorted({k[3] for k in rows})
    if (policy == "center" and reps != [0]) or (
        policy in ("jitter", "random_interior") and reps != [11, 22, 33]
    ):
        raise ValueError("Expected one center or three perturbation replicates per arm and seed")
    if policy not in ("center", "random_interior", "jitter"):
        raise ValueError("Unsupported click policy")
    required = {(a, s, policy, r) for a in (candidate, reference) for s in SEEDS for r in reps}
    if set(rows) != required:
        raise ValueError("Incomplete set of paired arms, seeds or replicates")
    result = {
        "candidate": candidate,
        "reference": reference,
        "seeds": SEEDS,
        "added_epochs": epochs,
        "initialization": init,
        "policy": policy,
        "replicates": reps,
        "n_slices": len(cohort),
        "n_patients": int(owners.max()) + 1,
        "stratum_slices": [[coverage[s, r] for r in reps] for s in SEEDS],
        "metrics": {},
    }

    return rows, shared, by_seed, result


def aggregate(paths, candidate, reference, before=None):
    """Return aggregate results only. Never serialize local slice keys or patient arrays."""
    rows, shared, by_seed, result = _collect(paths, candidate, reference)
    policy, reps = result["policy"], result["replicates"]

    def values(arm, metric, data=rows):
        return np.stack(
            [np.mean([data[(arm, s, policy, r)][metric] for r in reps], axis=0) for s in SEEDS]
        )

    for metric in next(iter(rows.values())):
        if len(reps) > 1 and metric.startswith(("first_", "initial_")):
            # Perturbations can change click history and selected regions.
            continue

        a, b = values(candidate, metric), values(reference, metric)
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise ValueError("Inconsistent paired denominator")
        # Overall estimates carry the main crossed intervals; the fixed
        # 5,000-draw design also covers the training ablations at 0/1/3.
        interval = fixed_interval if "/" in metric else crossed_interval
        result["metrics"][metric] = {
            "candidate": interval(a),
            "reference": interval(b),
            "candidate_minus_reference": interval(a - b),
        }
        if metric in ("dice_0", "dice_1", "dice_3"):
            result["metrics"][metric]["fixed_training_comparison"] = fixed_interval(a - b)
    if before:
        pre, pre_shared, pre_auto, pre_result = _collect(before, candidate, reference)
        if (
            result["added_epochs"] != 10
            or pre_result["added_epochs"] != 0
            or result["initialization"] != pre_result["initialization"]
            or policy != "center"
            or pre_result["policy"] != policy
            or shared != pre_shared
            or by_seed != pre_auto
        ):
            raise ValueError("Before/after runs are not matched")
        after_gap = values(candidate, "dice_3") - values(reference, "dice_3")
        before_gap = values(candidate, "dice_3", pre) - values(reference, "dice_3", pre)
        result["gap_change_dice_3"] = crossed_interval(after_gap - before_gap)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--before", nargs=6, type=Path, help="Six matched pre-continuation files for Figure 7d"
    )
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    for path in [*args.paths, *(args.before or []), args.output]:
        if path.resolve().is_relative_to(checkout):
            parser.error("Keep local count files and new summaries outside the checkout")
    report = aggregate(args.paths, args.candidate, args.reference, args.before)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
