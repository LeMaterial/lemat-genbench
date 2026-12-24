"""Figures for docs/sun_v2/README.md, from final.py's and soft_credit.py's JSON outputs.

python doc_figs.py SUNV2_JSON SOFT_CREDIT_JSON OUT_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

V2, SC, OUT = (
    json.loads(Path(sys.argv[1]).read_text()),
    json.loads(Path(sys.argv[2]).read_text()),
    Path(sys.argv[3]),
)
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, LBLUE, DARK, MID = "#2a78d6", "#86b6ef", "#52514e", "#a3a29c"
plt.rcParams.update(
    {
        "font.size": 13,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1. How each score credits one structure, and where the pooled candidates sit
x = np.linspace(-120, 220, 681)
fig, (a, b) = plt.subplots(
    2,
    1,
    figsize=(8, 7.4),
    sharex=True,
    gridspec_kw={"height_ratios": [1, 1.05], "hspace": 0.12},
)
a.step(x, (x <= 0).astype(float), where="post", color=DARK, lw=2, label="SUN: E ≤ 0")
a.step(
    x,
    (x <= 100).astype(float),
    where="post",
    color=MID,
    lw=2,
    ls=(0, (5, 3)),
    label="SUN+mSUN: E ≤ 100 meV",
)
for s, lw, c in ((20, 1.2, LBLUE), (50, 1.2, LBLUE), (30, 2.6, BLUE)):
    a.plot(
        x,
        norm.cdf(-x / s),
        color=c,
        lw=lw,
        label="SUN v2: Φ(−E / 30 meV)" if s == 30 else None,
    )
a.text(
    112,
    0.62,
    "thin blue: σ = 20 (steeper)\nand σ = 50 meV (flatter)",
    fontsize=11,
    color=INK2,
)
a.set_ylabel("credit per structure")
a.set_yticks([0, 0.5, 1])
a.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=3,
    fontsize=11.5,
    handlelength=2.2,
    columnspacing=1.2,
)
a.grid(axis="y", color=GRID, lw=0.8)
e = np.array(SC["hist"]["edges"])
mid, cnt, soft = (
    (e[:-1] + e[1:]) / 2,
    np.array(SC["hist"]["count"]),
    np.array(SC["hist"]["soft"]),
)
b.bar(
    mid,
    cnt / 1e3,
    width=4.4,
    color="#dcdbd5",
    label=f"candidates ({SC['candidates']:,}, {SC['runs']} runs pooled)",
)
b.bar(
    mid[e[1:] <= 0],
    cnt[e[1:] <= 0] / 1e3,
    width=4.4,
    color="none",
    edgecolor=DARK,
    lw=1.1,
    label="counted by the hard cut",
)
b.bar(mid, soft / 1e3, width=2.4, color=BLUE, label="credit under SUN v2")
b.axvline(0, color=INK2, lw=0.8)
b.set_ylabel("structures per 5 meV (thousands)")
b.set_xlabel("relaxed energy above hull E, mean of ORB, MACE and UMA (meV/atom)")
b.legend(loc="upper right", fontsize=11)
b.grid(axis="y", color=GRID, lw=0.8)
b.annotate(
    f"{100 * SC['share']['hard_within_5']:.0f}% of the hard cut's count\nis within 5 meV of the hull",
    (-2.5, cnt[(mid > -5) & (mid < 0)].max() / 1e3),
    xytext=(-118, 2.2),
    fontsize=11,
    color=INK,
    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8},
)
b.text(
    60,
    1.0,
    f"{100 * SC['share']['soft_above']:.0f}% of SUN v2's credit\ncomes from E > 0",
    fontsize=11,
    color=BLUE,
)
a.set_title("SUN v2 replaces SUN's cut at the hull with a 30 meV ramp", pad=34)
save(fig, "fig1_credit.png")

# 2. A uniform energy shift: relative change of each run's score
sh = SC["shift"]
d = np.array(sh["d"])
fig, ax = plt.subplots(figsize=(8, 4.6))
for k, c, lab in (("hard", DARK, "hard cut at 0"), ("soft", BLUE, "SUN v2")):
    p10, p50, p90 = np.array(sh[k])
    ax.fill_between(d, p10, p90, color=c, alpha=0.13, lw=0)
    ax.plot(d, p50, color=c, lw=2.2, label=f"{lab}: median run, band p10–p90")
for k, (h, s) in SC["at"].items():
    if k == "1":
        ax.plot(
            [1, 1], [h, s], ls="none", marker="o", ms=6, color="white", mec=INK, mew=1.2
        )
        ax.annotate(
            f"{h:+.0f}%",
            (1, h),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=11,
            color=DARK,
        )
        ax.annotate(
            f"{s:+.0f}%",
            (1, s),
            xytext=(8, 2),
            textcoords="offset points",
            fontsize=11,
            color=BLUE,
        )
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("energy shift added to every structure (meV/atom)")
ax.set_ylabel("change in the run's score (%)")
ax.legend(loc="lower left", fontsize=11)
ax.grid(color=GRID, lw=0.8)
ax.set_title("Sensitivity to shifts in energy above the hull")
save(fig, "fig2_shift.png")

# 3. Ranks under the board's scores and SUN v2, with 95% bootstrap intervals
runs = sorted(V2["runs"], key=lambda r: r["soft"]["rank"])
fig, ax = plt.subplots(figsize=(8, 10.5))
for off, k, c, m, lab in (
    (-0.25, "rsun_msun", MID, "s", "SUN+mSUN (board)"),
    (0, "rsun", DARK, "o", "SUN (board)"),
    (0.25, "soft", BLUE, "o", "SUN v2"),
):
    for i, r in enumerate(runs):
        lo, hi = r[k]["rank_ci"]
        ax.plot(
            [lo, hi], [i + off] * 2, color=c, lw=2, alpha=0.55, solid_capstyle="round"
        )
    ax.plot(
        [r[k]["rank"] for r in runs],
        np.arange(len(runs)) + off,
        ls="none",
        marker=m,
        ms=6.5,
        color=c,
        mfc="white" if k == "rsun" else c,
        mew=1.5,
        label=lab,
    )
ax.set_yticks(
    range(len(runs)),
    [r["run"] if r["n"] == 10_000 else f"{r['run']} (n = {r['n']:,})" for r in runs],
    fontsize=10.5,
)
ax.set_ylim(len(runs) - 0.5, -0.8)
ax.set_xlim(0.3, len(runs) + 0.7)
ax.set_xticks(sorted({1, *range(5, len(runs) + 1, 5), len(runs)}))
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("rank (dot) and 95% bootstrap interval (line)")
for y in np.arange(len(runs) - 1) + 0.5:
    ax.axhline(y, color=GRID, lw=0.6)
ax.spines["bottom"].set_visible(False)
ax.spines["top"].set_visible(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.005), ncol=3, fontsize=11.5)
ax.set_title("Rank under each score, runs ordered by SUN v2", pad=12)
save(fig, "fig3_ranks.png")
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
