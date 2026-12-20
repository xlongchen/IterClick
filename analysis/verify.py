"""Validate the released figure tables without reading any private data."""

import csv
import hashlib
from pathlib import Path

import numpy as np

SEEDS = (2026, 2027, 2028)
TABLES = Path(__file__).with_name("tables")


def rows(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def one(data, **keys):
    (result,) = [r for r in data if all(r[k] == str(v) for k, v in keys.items())]
    return result


def check(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=False)


def seeds(row, key="seed_{}"):
    return np.array([float(row[key.format(seed)]) for seed in SEEDS])


def verify():
    for line in (TABLES / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        # A checkout may convert LF to CRLF.
        data = (TABLES / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected changes in {name}")

    curves = rows("fig3_click_curves.csv")
    paired = rows("fig3_dice3_paired.csv")
    auto = seeds(one(curves, method="IterClick", clicks=0))
    for row in curves:
        check(seeds(row).mean(), float(row["mean_dice"]))
        if row["clicks"] == "0":
            check(seeds(row), auto)
    for row in paired:
        active, reference = [
            seeds(one(curves, method=row[k], clicks=3)) for k in ("method", "comparator")
        ]
        check(active - reference, seeds(row))
        check(seeds(row).mean(), float(row["mean_dice_difference"]))

    original = rows("fig5_original.csv")
    for row in original:
        check(seeds(row).mean(), float(row["mean"]))
        if row["budget"] == "0":
            check(seeds(row), auto)
        if row["source"] == "gt_n1" and row["arm"] == "seq_mask":
            check(seeds(row), seeds(one(curves, method="IterClick", clicks=row["budget"])))

    replacement = rows("fig5_replacement.csv")
    for row in replacement:
        values = seeds(row, "seed_{}_point")
        check(values.mean(), float(row["estimate"]))
        filters = {k: row[k] for k in ("initialization", "first_click_group", "budget", "metric")}
        if row["comparison"] == "B_minus_A":
            active, reference = [
                seeds(one(replacement, comparison=arm, **filters), "seed_{}_point")
                for arm in ("B", "A")
            ]
            check(active - reference, values)
        if row["comparison"] == "A" and row["first_click_group"] == "all":
            check(
                values,
                seeds(
                    one(
                        original, source=row["initialization"], arm="static", budget=row["budget"]
                    )
                ),
            )

    contrasts = rows("fig5_strata.csv")
    for row in contrasts:
        if row["seed"] == "fixed_three":
            filters = {k: row[k] for k in ("source", "group", "metric")}
            values = [float(one(contrasts, seed=s, **filters)["estimate"]) for s in SEEDS]
            check(np.mean(values), float(row["estimate"]))

    strata = rows("fig67_figure6_strata.csv")
    for row in strata:
        check(seeds(row, "dice3_pct_{}").mean(), float(row["dice3_pct"]))
        ref = one(strata, stratum=row["stratum"], method_label="IterClick")
        for key in ("n_slices_{}", "n_patients_{}"):
            check(seeds(row, key), seeds(ref, key))
    for panel in ("6a", "6b"):
        counts = [
            seeds(r, "n_slices_{}")
            for r in strata
            if r["panel"] == panel and r["method_label"] == "IterClick"
        ]
        check(np.sum(counts, axis=0), np.full(len(SEEDS), 3980))

    robustness = rows("fig67_figure7_robustness.csv")
    for row in robustness:
        values = seeds(row, "value_{}")
        check(values.mean(), float(row["value"]))
        check(values.std(ddof=1), float(row["seed_sample_sd_pp"]))
        panel, series = row["panel"], row["series"]
        if panel in ("7b", "7d"):
            if series == "gap_change":
                keys = [{"panel": "7d", "series": phase} for phase in ("after", "before")]
            else:
                source = {"7b": "7a", "7d": "7c"}[panel]
                keys = [
                    {"panel": source, "series": series, "method": row[k]}
                    for k in ("method", "comparator")
                ]
            left, right = [seeds(one(robustness, **k), "value_{}") for k in keys]
            check(left - right, values)
        elif series in ("center", "before"):
            (ref,) = [
                r
                for r in curves
                if r["clicks"] == "3"
                and r["method"].lower() == row["method"].replace("mapi_p021", "iterclick")
            ]
            check(100 * seeds(ref), values)
    return sum(map(len, [curves, paired, original, replacement, contrasts, strata, robustness]))


if __name__ == "__main__":
    print(f"Verified {verify()} aggregate rows for Figures 3, 5, 6 and 7.")
