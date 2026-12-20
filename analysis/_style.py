"""180 mm IterClick figures. Physical coordinates are mm from the page's top left."""

import itertools
import json
import re

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.text import Text

try:
    findfont(FontProperties(family="Arial"), fallback_to_default=False)
    FONT = "Arial"
except ValueError:
    FONT = "Liberation Sans"
    try:
        findfont(FontProperties(family=FONT), fallback_to_default=False)
    except ValueError:
        FONT = "DejaVu Sans"
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 7.6,
        "font.weight": "normal",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.56,
        "axes.labelsize": 8.15,
        "axes.labelpad": 4.2,
        "axes.axisbelow": True,
        "xtick.labelsize": 7.45,
        "ytick.labelsize": 7.45,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.52,
        "ytick.major.width": 0.52,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "IterClick-figures",
        "image.composite_image": False,
        "path.simplify": False,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)
INK = "#182D3C"
GRAY = "#445869"
EDGE = "#81919E"
GRID = "#DCE4E9"
LIGHT = "#F1F5F7"
TEAL = "#007567"
ACCENT = "#005F55"
METHODS = {
    "IterClick": (TEAL, "o"),
    "FocusCut": ("#C95723", "s"),
    "ScribblePrompt": ("#7554A8", "D"),
    "SimpleClick": ("#A7790B", "v"),
    "RITM": ("#366DA6", "^"),
    "FocalClick": ("#AD4267", "P"),
}
ARMS = {
    "Static": ("#556877", "v"),
    "First-round replacement": ("#BE6519", "D"),
    "Iterative without mask": ("#386CA9", "s"),
    "Iterative with mask": (TEAL, "o"),
}
PT = 25.4 / 72
mpl.rcParams.update(
    {
        "axes.edgecolor": EDGE,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
    }
)


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def page(h):
    f = plt.figure(figsize=(180 / 25.4, h / 25.4))
    f.mm = h
    f.panel_axes = {}
    f.groups = []
    return f


def txt(f, x, y, s, sz=8, weight="normal", c=INK, ha="left", **kw):
    return f.text(
        x / 180,
        1 - y / f.mm,
        s,
        ha=ha,
        va=kw.pop("va", "center"),
        color=c,
        fontsize=sz,
        fontweight=weight,
        **kw,
    )


def seg(f, x, y, x2, y2, color=GRID, lw=0.65, **kw):
    obj = Line2D(
        [x / 180, x2 / 180],
        [1 - y / f.mm, 1 - y2 / f.mm],
        transform=f.transFigure,
        lw=lw,
        color=color,
        clip_on=False,
        **kw,
    )
    f.add_artist(obj)
    return obj


def symbol(f, x, y, style, ms=4.8, fill=True, lw=0.8):
    c, m = style
    return seg(
        f,
        x,
        y,
        x,
        y,
        c,
        0,
        marker=m,
        markersize=ms,
        markeredgewidth=lw,
        markeredgecolor=c,
        markerfacecolor=c if fill else "white",
        markevery=[0],
        zorder=5,
    )


def header(f, x, y, letter, title):
    txt(f, x, y + 0.06, letter, 11.1, "bold", va="center_baseline")
    txt(f, x + 5.5, y, title, 9.1, "bold", va="center_baseline")


def legend(f, keys=METHODS, y=4.8, left=3, right=177, size=7.8, rule=True, sample=True):
    items = []
    for label, sty in keys.items():
        strong = sty[0] == TEAL
        ob = txt(f, 0, y, label, size, "bold" if strong else "normal", ACCENT if strong else INK)
        items.append(
            (ob, sty, ob.get_window_extent(f.canvas.get_renderer()).width / f.dpi * 25.4)
        )
    side = 8.35 if sample else 4.5
    gap = (right - left - sum(i[2] + side for i in items)) / (len(items) - 1)
    assert gap > 1.1, gap
    x = left
    for ob, (c, m), wid in items:
        if sample:
            seg(
                f,
                x,
                y,
                x + 6.6,
                y,
                c,
                1.7 if c == TEAL else 1.05,
                ls=(0, (3, 2.7)) if m == "^" else "-",
            )
        symbol(f, x + (3.3 if sample else 1.5), y, (c, m), 4.5 if c == TEAL else 4.0, lw=0.35)
        ob.set_x((x + side) / 180)
        x += side + wid + gap
    if rule:
        seg(f, 2.8, y + 4.3, 177.2, y + 4.3)


def axes(f, letter, x, top, right, bottom, grid="y", forest=False):
    a = f.add_axes([x / 180, 1 - bottom / f.mm, (right - x) / 180, (bottom - top) / f.mm])
    f.panel_axes[letter] = a
    if grid:
        a.grid(axis=grid, color=GRID, lw=0.46)
    if forest:
        a.tick_params(axis="y", length=0, pad=5)
        a.spines["left"].set_visible(False)
        a.axvline(0, color=EDGE, lw=0.82, zorder=1)
    return a


def intervals_key(f, x, y, sz=7.2, space=18.0):
    for j, (label, lw) in enumerate([("95%", 2.25), ("98.75%", 0.8)]):
        xx = x + j * space
        seg(f, xx, y, xx + 4.25, y, GRAY, lw, solid_capstyle="butt")
        if j:
            for dx in [0, 4.25]:
                seg(f, xx + dx, y - 0.7, xx + dx, y + 0.7, GRAY, 0.65)
        txt(f, xx + 5.55, y, label, sz, c=GRAY)


def forest(a, y, x, lo, hi, style, lo2=None, hi2=None, solid=True, ms=5):
    c, m = style
    assert lo <= x <= hi
    if lo2 is not None:
        assert lo2 <= lo <= hi <= hi2
        a.hlines(y, lo2, hi2, lw=0.82, color=c, zorder=2)
        a.plot([lo2, hi2], [y, y], ls="none", marker="|", ms=4, mew=0.76, color=c, zorder=2)
        a.hlines(y, lo, hi, lw=2.35, color=c, zorder=3)
    else:
        a.hlines(y, lo, hi, lw=1.05, color=c, zorder=2)
        a.plot([lo, hi], [y, y], ls="none", marker="|", ms=3.8, mew=0.75, color=c, zorder=2)
    a.plot(
        x,
        y,
        marker=m,
        mfc=c if solid else "white",
        mec="white" if solid else c,
        mew=0.58 if solid else 1,
        ms=ms,
        ls="none",
        zorder=4,
    )


def audit(f, n, output):
    f.canvas.draw()
    rr = f.canvas.get_renderer()
    bounds = f.bbox
    box = []
    issues = []
    for t in f.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        r = t.get_window_extent(rr)
        box.append((t.get_text(), r, t.get_fontsize()))
        if min(r.x0, r.y0, bounds.x1 - r.x1, bounds.y1 - r.y1) < -0.01:
            issues.append(("off-page", t.get_text()))
    for (s, p, _), (t, q, _) in itertools.combinations(box, 2):
        if min(p.x1, q.x1) - max(p.x0, q.x0) > 0.01 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0.01:
            issues.append(("text", s, t))
    coords = {
        k: np.round(np.array(a.get_position().bounds) * [180, f.mm, 180, f.mm], 4).tolist()
        for k, a in f.panel_axes.items()
    }
    for letters, dims in f.groups:
        assert np.ptp([np.array(coords[k])[dims] for k in letters], axis=0).max() < 0.015, (
            letters,
            coords,
        )
    out = {
        "width_mm": 180,
        "height_mm": f.mm,
        "axes_xywh_mm_lower_left": coords,
        "alignment_checks": f.groups,
        "text_objects": len(box),
        "min_font_pt": min(b[2] for b in box),
        "issues": issues,
    }
    (output / f"Figure{n}_layout.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(n, len(box), "texts", issues, flush=True)
    return issues


def export(f, n, output):
    issues = audit(f, n, output)
    try:
        if issues:
            raise ValueError(issues)
        path = output / f"Figure{n}"
        f.savefig(
            path.with_suffix(".pdf"),
            metadata={
                "Creator": "IterClick | reproducible figures",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        svg = path.with_suffix(".svg")
        f.savefig(svg, format="svg", metadata={"Date": None}, dpi=600)
        s = svg.read_text("utf-8")
        s = re.sub(
            r'width="[\d.]+pt" height="[\d.]+pt"', f'width="180mm" height="{f.mm}mm"', s, count=1
        )
        svg.write_text(s, encoding="utf-8")
        # Integer pixel grid nearest to the requested physical canvas. Never crop artists.
        f.set_size_inches((np.rint(np.array([180, f.mm]) * 600 / 25.4) + 0.001) / 600)
        f.savefig(path.with_suffix(".png"), dpi=600)
    finally:
        plt.close(f)
