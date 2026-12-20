"""Plot the accepted aggregates. No patient-level reads, fitting or inference."""

import argparse
from pathlib import Path

import numpy as np

from ._style import (
    ACCENT,
    ARMS,
    GRAY,
    GRID,
    INK,
    METHODS,
    TEAL,
    axes,
    export,
    forest,
    header,
    intervals_key,
    legend,
    page,
    seg,
    signed,
    symbol,
    txt,
)
from .verify import SEEDS, one, rows, verify


def f3():
    data = rows("fig3_click_curves.csv")
    paired = rows("fig3_dice3_paired.csv")
    assert len(data) == 66 and len(paired) == 5
    f = page(92)
    legend(f)
    header(f, 2.8, 15, "a", "PCLT20k development set")
    header(f, 97.7, 15, "b", "Paired differences at 3 clicks")
    intervals_key(f, 150.3, 15, 7.25, 12.9)
    a = axes(f, "a", 14.5, 21, 92.8, 78.3)
    b = axes(f, "b", 121.7, 21, 177.15, 78.3, "x", True)
    f.groups = [("ab", [1, 3])]
    a.set(
        xlim=(-0.22, 10.26),
        ylim=(55, 95),
        xticks=range(11),
        yticks=range(55, 96, 5),
        xlabel="Simulated clicks per slice",
        ylabel="Patient-mean Dice (%)",
    )
    a.axvline(3, ymax=0.895, color="#7E979D", lw=0.78, ls=(0, (3, 2.5)), zorder=1.4)
    a.get_xticklabels()[3].set(color=ACCENT, fontweight="bold")
    means = {}
    for i, name in enumerate(reversed(METHODS)):
        c, m = METHODS[name]
        primary = name == "IterClick"
        ordered = [one(data, method=name, clicks=k) for k in range(11)]
        v = 100 * np.array([float(r["mean_dice"]) for r in ordered])
        seeds = 100 * np.array([[float(r[f"seed_{s}"]) for s in SEEDS] for r in ordered])
        assert np.allclose(v, seeds.mean(axis=1), atol=1e-10, rtol=0)
        sd = seeds.std(axis=1, ddof=1)
        x = np.arange(len(v))
        assert (v - sd).min() > 55 and (v + sd).max() < 95
        a.fill_between(
            x, v - sd, v + sd, color=c, alpha=0.15 if primary else 0.12, lw=0, zorder=1.1
        )
        # Adjacent methods can coincide. Alternate the visible symbols only, never shift estimates.
        show = {"SimpleClick": [2, 4, 6, 8, 10], "RITM": [1, 3, 5, 7, 9]}.get(
            name, list(range(1, 11))
        )
        a.plot(
            x,
            v,
            lw=1.85 if primary else 1.06,
            c=c,
            zorder=2.65 if name == "RITM" else 2 + i * 0.1,
            ls=(0, (3, 2.7)) if name == "RITM" else "-",
        )
        a.plot(
            x,
            v,
            ls="none",
            markevery=show,
            ms=4.55 if primary else (4.2 if m == "P" else 3.85),
            marker=m,
            mec="white",
            mew=0.4,
            mfc=c,
            zorder=4 + i * 0.1,
        )
        means[name] = v
    auto = means["IterClick"][0]
    assert len({round(v[0], 10) for v in means.values()}) == 1
    a.plot(0, auto, "o", ms=4.6, color=INK, mec="white", mew=0.45, zorder=6)
    # Place the observed value directly above the 3-click reference between two guides.
    v = means["IterClick"][3]
    a.text(
        3,
        92.5,
        f"{v:.2f}%",
        color=ACCENT,
        fontsize=7.65,
        ha="center",
        va="center",
        fontweight="bold",
    )
    b.set(
        xlim=(0, 12.8),
        ylim=(4.5, -0.5),
        xticks=[0, 3, 6, 9, 12],
        yticks=range(5),
        yticklabels=list(METHODS)[1:],
        xlabel="IterClick − comparator (percentage points)",
    )
    # Some substitute fonts have wider glyphs than Arial.
    label = b.xaxis.label
    width = label.get_window_extent(f.canvas.get_renderer()).width / f.dpi * 25.4
    if width > 60.0:
        label.set_fontsize(label.get_fontsize() * 60.0 / width)
    for i, name in enumerate(list(METHODS)[1:]):
        r = one(paired, comparator=name, clicks=3)
        diff, lo, hi, ll, hh = [
            float(r[k]) * 100
            for k in [
                "mean_dice_difference",
                "crossed_95_lower",
                "crossed_95_upper",
                "crossed_98_75_lower",
                "crossed_98_75_upper",
            ]
        ]
        assert abs(diff - (means["IterClick"][3] - means[name][3])) < 1e-10
        forest(b, i, diff, lo, hi, METHODS[name], ll, hh, ms=5.7)
        if name == "FocusCut":
            b.text(
                7.5,
                i,
                signed(diff),
                size=7.65,
                weight="bold",
                ha="center",
                va="center",
                color=INK,
            )
    return f


def f5():
    original = rows("fig5_original.csv")
    bdata = rows("fig5_replacement.csv")
    pairs = rows("fig5_strata.csv")
    f = page(133)
    legend(f, ARMS)
    headers = [
        "Target-source initialization",
        "Mixed-source initialization",
        "First-click Dice by click polarity",
        "Changes after a negative first click",
    ]
    for i, title in enumerate(headers):
        header(f, 2.8 + 90.5 * (i % 2), 15 + 59 * (i // 2), "abcd"[i], title)
    f.groups = [("ab", [1, 2, 3]), ("cd", [1, 2, 3]), ("ac", [0, 2, 3]), ("bd", [0, 2, 3])]
    init = ("gt_n1", "mix_n1")
    budgets = [0, 1, 3]
    for j, source in enumerate(init):
        x0 = 20.2 + j * 90.5
        a = axes(f, "ab"[j], x0, 21, x0 + 66.4, 57.5)
        a.set(
            xlim=(-0.27, 3.53),
            ylim=(43, 93),
            xticks=budgets,
            xticklabels=["0 (Auto)", "1", "3"],
            yticks=[50, 60, 70, 80, 90],
            ylabel="Patient-mean Dice (%)",
            xlabel="Simulated clicks per slice",
        )
        for idx, (arm, style) in enumerate(
            zip(("static", "B", "seq_nomask", "seq_mask"), ARMS.values())
        ):
            color, m = style
            means = []
            values = []
            for k in budgets:
                if arm == "B":
                    r = one(
                        bdata,
                        initialization=source,
                        first_click_group="all",
                        budget=k,
                        metric="Dice",
                        comparison=arm,
                    )
                    v = float(r["estimate"])
                    seeds = [float(r[f"seed_{s}_point"]) for s in SEEDS]
                else:
                    r = one(original, source=source, arm=arm, budget=k)
                    v = float(r["mean"])
                    seeds = [float(r[f"seed_{s}"]) for s in SEEDS]
                assert abs(v - np.mean(seeds)) < 1e-12
                means.append(100 * v)
                values.append(np.array(seeds) * 100)
            primary = arm == "seq_mask"
            a.plot(budgets, means, lw=1.65 if primary else 1.08, color=color, zorder=2)
            for k, v, ss in zip(budgets[1:], means[1:], values[1:]):
                # Each group of three seed marks sits next to its mean without altering click budgets.
                side = 1 if arm in ("seq_mask", "B") else -1
                offset = np.array([0.142, 0.245, 0.348]) * side
                a.plot(
                    k + np.sort(offset),
                    ss,
                    marker=m,
                    ls="none",
                    ms=2.85,
                    mfc="white",
                    mec=color,
                    mew=0.7,
                    zorder=4,
                )
                a.plot(
                    k,
                    v,
                    marker=m,
                    mfc=color,
                    mec="white",
                    mew=0.48,
                    ms=4.25 if primary else (5.15 if arm == "seq_nomask" else 4.25),
                    zorder=5,
                )
        a.plot(0, means[0], marker="o", color=INK, ms=4.6, mec="white", mew=0.5, zorder=6)
    # A compact key distinguishes the meanings of filled and hollow marks in the two rows.
    for x, solid, label in [(60, True, "Mean"), (74, False, "Seed")]:
        symbol(f, x, 15, (GRAY, "o"), 4, solid)
        txt(f, x + 2.2, 15, label, 7.15, c=GRAY)
    for j, ((groups, labels), xmin, xmax, ticks) in enumerate(
        [
            (
                (
                    [("first_positive", "Dice"), ("first_negative", "Dice")],
                    ["Positive", "Negative"],
                ),
                -8,
                54,
                [0, 10, 20, 30, 40, 50],
            ),
            (
                (
                    [
                        ("first_negative", "lost_TP_over_Auto_TP"),
                        ("first_negative", "removed_FP_over_GT"),
                    ],
                    ["TP lost\n/ initial TP", "FP removed\n/ GT area"],
                ),
                -66,
                5,
                [-60, -45, -30, -15, 0],
            ),
        ]
    ):
        x0 = 20.2 + j * 90.5
        a = axes(f, "cd"[j], x0, 83, x0 + 66.4, 119.5, "x", True)
        a.set(
            xlim=(xmin, xmax),
            ylim=(8.6, -0.6),
            yticks=[1.5, 6.5],
            yticklabels=labels,
            xticks=ticks,
            xlabel="Difference from static (percentage points)",
        )
        a.tick_params(axis="y", pad=4)
        for label in a.get_yticklabels():
            label.set_linespacing(1.52)
        a.axhline(4, color=GRID, lw=0.55, zorder=1)
        for row, (group, metric) in enumerate(groups):
            for ii, arm in enumerate(("B", "seq_nomask")):
                for jj, source in enumerate(init):
                    y = row * 5 + ii * 2 + jj
                    if arm == "B":
                        r = one(
                            bdata,
                            initialization=source,
                            first_click_group=group,
                            budget=1,
                            metric=metric,
                            comparison="B_minus_A",
                        )
                        keys = ("estimate", "low95", "high95")
                    else:
                        m = {
                            "Dice": "Dice",
                            "lost_TP_over_Auto_TP": "TP_lost_over_Auto_TP",
                            "removed_FP_over_GT": "existing_FP_removed_over_GT",
                        }[metric]
                        r = one(
                            pairs,
                            source=source,
                            group=group,
                            candidate="seq_nomask",
                            control="static",
                            metric=m,
                            budget=1,
                            seed="fixed_three",
                        )
                        keys = ("estimate", "ci_low", "ci_high")
                    v, lo, hi = [100 * float(r[k]) for k in keys]
                    sty = list(ARMS.values())[1 + ii]
                    forest(a, y, v, lo, hi, sty, solid=jj == 0, ms=4.65)
    for x, solid, label in [(21, True, "Target source"), (47, False, "Mixed source")]:
        symbol(f, x, 79.1, (GRAY, "o"), 4.1, solid)
        txt(f, x + 2.3, 79.1, label, 7.15, c=GRAY)
    return f


def f6():
    data = rows("fig67_figure6_strata.csv")
    assert len(data) == 36
    f = page(87)
    legend(f)
    f.groups = [("ab", [1, 2, 3])]
    for j, (name, groups, labels) in enumerate(
        [
            (
                "Initial Auto Dice",
                ["auto_lt50", "auto_50_80", "auto_ge80"],
                ["<0.50", "0.50–<0.80", "≥0.80"],
            ),
            (
                "Target area (pixels)",
                ["gt_1_64", "gt_65_256", "gt_gt256"],
                ["1–64", "65–256", ">256"],
            ),
        ]
    ):
        header(f, 2.8 + 90 * j, 15, "ab"[j], name)
        left = 14.3 + j * 86.4
        a = axes(f, "ab"[j], left, 21, left + 76.4, 73.1)
        a.set(
            xticks=[3, 9, 15],
            xticklabels=labels,
            yticks=range(30, 101, 10),
            ylim=(30, 100),
            xlim=(0, 18),
        )
        if j == 0:
            a.set_ylabel("Dice at 3 clicks (%)")
        a.tick_params(axis="x", length=0, pad=4.5, labelsize=8)
        for x in (6, 12):
            a.axvline(x, c="#CFD9E0", lw=0.7, zorder=1)
        for i, g in enumerate(groups):
            for l, (method, (color, m)) in enumerate(METHODS.items()):
                r = one(data, stratum=g, method_label=method)
                mean = float(r["dice3_pct"])
                ss = [float(r[f"dice3_pct_{s}"]) for s in SEEDS]
                assert abs(mean - np.mean(ss)) < 1e-11 and min(ss) > 30 and max(ss) < 100
                x = i * 6 + 0.86 + 0.875 * l
                a.plot(
                    x + np.array([-0.254, 0, 0.254]),
                    ss,
                    ls="none",
                    marker=m,
                    ms=2.94 if m != "P" else 3.45,
                    mfc="white",
                    mec=color,
                    mew=0.75,
                    zorder=2,
                )
                a.plot(
                    x, mean, marker="_", ms=8.55, mew=1.65 if l == 0 else 1.28, c=color, zorder=3
                )
    for x in [57.7, 59.2, 60.7]:
        symbol(f, x, 82.8, (GRAY, "o"), 3.1, False, 0.65)
    txt(f, 62.8, 82.8, "Individual seeds", 7.45, c=GRAY)
    seg(f, 95.8, 82.8, 99.3, 82.8, GRAY, 1.45)
    txt(f, 101.2, 82.8, "Three-seed mean", 7.45, c=GRAY)
    return f


def f7():
    data = rows("fig67_figure7_robustness.csv")
    assert len(data) == 20
    f = page(116)
    legend(f, dict(list(METHODS.items())[:3]), left=11, right=113.5, rule=False)
    intervals_key(f, 135.7, 4.8, 7.45, 17)
    seg(f, 2.8, 9.1, 177.2, 9.1)
    for j, ttl in enumerate(
        [
            "Click location",
            "IterClick − comparator",
            "Additional training",
            "IterClick − FocusCut",
        ]
    ):
        header(f, 2.8 + 89.7 * (j % 2), 15 + 51.5 * (j // 2), "abcd"[j], ttl)
    f.groups = [("ab", [1, 3]), ("cd", [1, 3]), ("ac", [0, 2]), ("bd", [0, 2])]
    methods = {
        "mapi_p021": "IterClick",
        "focuscut": "FocusCut",
        "scribbleprompt": "ScribblePrompt",
    }
    for j, (panel, conditions, labels) in enumerate(
        [
            (
                "7a",
                ["center", "random_interior", "jitter"],
                ["Center", "Random interior", "Jitter"],
            ),
            ("7c", ["before", "after"], ["Before", "+33,590 updates"]),
        ]
    ):
        y0 = 20.5 + j * 51.5
        a = axes(f, "ac"[j], 14.4, y0, 85.8, y0 + 30.2)
        a.set(
            xlim=(-0.245, len(labels) - 0.755),
            xticks=range(len(labels)),
            xticklabels=labels,
            ylabel="Dice at 3 clicks (%)",
            ylim=(77.5, 89.5) if j == 0 else (81.5, 89.5),
            yticks=[78, 81, 84, 87] if j == 0 else [82, 84, 86, 88],
        )
        for code, name in list(methods.items())[: 3 - j]:
            cc, m = METHODS[name]
            rr = [one(data, panel=panel, method=code, series=k) for k in conditions]
            v = [float(r["value"]) for r in rr]
            sd = [float(r["seed_sample_sd_pp"]) for r in rr]
            seeds = [[float(r[f"value_{s}"]) for s in SEEDS] for r in rr]
            assert np.allclose(np.mean(seeds, 1), v) and np.allclose(np.std(seeds, 1, ddof=1), sd)
            a.errorbar(
                range(len(v)),
                v,
                yerr=sd,
                color=cc,
                marker=m,
                ms=5.1 if cc == TEAL else 4.65,
                mfc=cc,
                mec="white",
                mew=0.55,
                lw=1.65 if cc == TEAL else 1.08,
                elinewidth=0.92,
                capsize=2.65,
                capthick=0.9,
                zorder=3,
            )
        b = axes(f, "bd"[j], 115, y0, 177.05, y0 + 30.2, "x", True)
        b.set(
            xlim=(0, 8.3) if j == 0 else (-1, 5.36),
            xticks=[0, 2, 4, 6, 8] if j == 0 else [-1, 0, 1, 2, 3, 4, 5],
            yticks=[0.5, 3.5] if j == 0 else [0, 1, 2],
            ylim=(4.9, -0.9) if j == 0 else (2.53, -0.53),
            yticklabels=["Random interior", "Jitter"]
            if j == 0
            else ["Before", "After", "Gap change"],
            xlabel="Dice difference (percentage points)",
        )
        b.spines["left"].set_visible(True)
        if j == 0:
            b.axhline(2, color=GRID, lw=0.6)
        else:
            b.axhline(1.5, color=GRID, lw=0.6)
        selected = [r for r in data if r["panel"] == ("7b", "7d")[j]]
        for r in selected:
            if j == 0:
                y = 3 * conditions[1:].index(r["series"]) + ["focuscut", "scribbleprompt"].index(
                    r["comparator"]
                )
                style = METHODS[methods[r["comparator"]]]
            else:
                y = ["before", "after", "gap_change"].index(r["series"])
                style = METHODS["IterClick"] if y < 2 else (GRAY, "D")
            v, lo, hi, ll, hh = [
                float(r[k])
                for k in [
                    "value",
                    "crossed95_low",
                    "crossed95_high",
                    "crossed98_75_low",
                    "crossed98_75_high",
                ]
            ]
            forest(b, y, v, lo, hi, style, ll, hh, ms=5.5)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Local output directory")
    parser.add_argument(
        "--figures", type=int, nargs="+", choices=(3, 5, 6, 7), default=(3, 5, 6, 7)
    )
    args = parser.parse_args()
    verify()
    args.output.mkdir(parents=True, exist_ok=True)
    for n, build in [(3, f3), (5, f5), (6, f6), (7, f7)]:
        if n in args.figures:
            export(build(), n, args.output)


if __name__ == "__main__":
    main()
