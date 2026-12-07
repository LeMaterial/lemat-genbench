"""How SUN v2's soft stability credit works, on the board's protocol-v2 runs: a self-contained HTML page.

python soft_credit.py BOARD_DIR SNAPSHOT OUT.html   (same inputs as final.py)
Also writes OUT.json with the plotted numbers, which doc_figs.py draws.
"""

import base64
import io
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import board_runs, disorder_flags, energies, snapshot_files, unique_novel

B, SNAP, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
SIGMA = 0.030
INK, MUTED, BLUE, ORANGE, GREEN, LIGHT = (
    "#1f2328",
    "#6b7280",
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#cfd8e3",
)
files = snapshot_files(SNAP)

# Per run: the mean relaxed E_hull of every structure that passes SUN v2's U and N (as in final.py).
runs = []
for name, r, sid in board_runs(B):
    t = pq.read_table(files[sid]).to_pandas()
    e, erel = energies(t)
    known, dup, _ = disorder_flags(t, sid)
    un = unique_novel(t) & np.isfinite(erel) & ~known & ~dup
    runs.append({"run": name, "n": len(t), "e": erel[un]})

def soft(e, s=SIGMA):
    return norm.cdf(-e / s)


def score(x, f, d=0.0):
    return 100 * f(x["e"] + d).sum() / x["n"]


def hard(e):
    return (e <= 0).astype(float)


pool = np.concatenate([x["e"] for x in runs])


def png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.tick_params(colors=INK, labelsize=9)


# Figure 1: credit per structure against its energy above the hull, and where the candidates sit.
x = np.linspace(-0.12, 0.22, 1000)
fig, (a, h) = plt.subplots(
    2,
    1,
    figsize=(9, 7.4),
    sharex=True,
    gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.08},
)
a.fill_between(
    1e3 * x,
    soft(x, 0.020),
    soft(x, 0.050),
    color=BLUE,
    alpha=0.12,
    lw=0,
    label="SUN v2, σ from 20 to 50 meV",
)
a.plot(
    1e3 * x,
    (x <= 0.1).astype(float),
    color=MUTED,
    lw=1.6,
    ls=(0, (5, 3)),
    label="Board SUN + mSUN: 1 up to +100 meV",
)
a.plot(
    1e3 * x, hard(x), color=ORANGE, lw=2.2, label="Board SUN: 1 at or below the hull"
)
a.plot(
    1e3 * x,
    np.clip(1 - np.maximum(x, 0) / 0.4289, 0, 1),
    color=GREEN,
    lw=1.6,
    ls=":",
    label="xtalmet cSUN: linear to 0 at +429 meV",
)
a.plot(1e3 * x, soft(x), color=BLUE, lw=2.8, label="SUN v2: Φ(−Ē / 30 meV)")
for ev in (-0.03, 0.0, 0.03, 0.06):
    c = soft(ev)
    a.scatter([1e3 * ev], [c], s=34, color=BLUE, zorder=5, edgecolor="white", lw=1.2)
    a.annotate(
        f"{1e3 * ev:+.0f} → {c:.2f}".replace("+0 ", "0 ").replace("-", "−"),
        (1e3 * ev, c),
        xytext=(-9, 2) if ev < 0 else (7, 6),
        textcoords="offset points",
        ha="right" if ev < 0 else "left",
        fontsize=9,
        color=INK,
    )
a.set_ylabel("credit for one unique,\nnovel structure", color=INK, fontsize=10)
a.set_ylim(-0.04, 1.1)
a.legend(
    frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2
)
style(a)

bins = np.arange(-120, 225, 5)
cnt, _ = np.histogram(1e3 * pool, bins)
w_soft, _ = np.histogram(1e3 * pool, bins, weights=soft(pool))
mid = (bins[:-1] + bins[1:]) / 2
h.bar(
    mid,
    cnt / 1e3,
    width=4.2,
    color=LIGHT,
    label=f"unique, novel candidates,\n{len(runs)} runs pooled",
)
h.bar(mid, w_soft / 1e3, width=4.2, color=BLUE, label="credit they earn under SUN v2")
h.step(
    bins,
    np.r_[cnt * (mid <= 0), 0] / 1e3,
    where="post",
    color=ORANGE,
    lw=1.6,
    label="credit under the hard cut",
)
h.axvline(0, color=INK, lw=0.8)
h.set_xlabel(
    "Ē: mean energy above the hull over ORB, MACE and UMA, after relaxing (meV/atom)",
    color=INK,
    fontsize=10,
)
h.set_ylabel("structures (thousands)", color=INK, fontsize=10)
h.set_xlim(-120, 220)
h.legend(frameon=False, fontsize=8.5, loc="upper left")
style(h)
fig1 = png(fig)

# Figure 2: what a small uniform energy error does to each run's score (e.g. hull references relaxed later).
d = np.linspace(-0.005, 0.005, 41)


def rel(f):
    return 100 * np.array(
        [[score(x, f, dd) / max(score(x, f), 1e-9) - 1 for dd in d] for x in runs]
    )


REL = {"hard": rel(hard), "soft": rel(soft)}
fig, ax = plt.subplots(figsize=(9, 3.9))
for f, c, lab in (("hard", ORANGE, "hard cut"), ("soft", BLUE, "SUN v2 (soft)")):
    r_ = REL[f]
    ax.fill_between(1e3 * d, *np.percentile(r_, [10, 90], 0), color=c, alpha=0.15, lw=0)
    ax.plot(
        1e3 * d,
        np.median(r_, 0),
        color=c,
        lw=2.4,
        label=f"{lab}: median run, band 10th–90th percentile",
    )
ax.axhline(0, color=INK, lw=0.8)
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel(
    "energy shift added to every structure (meV/atom)", color=INK, fontsize=10
)
ax.set_ylabel("change in the run's score (%)", color=INK, fontsize=10)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
style(ax)
fig2 = png(fig)

# Numbers quoted on the page.
def at(f, dd):
    return 100 * np.median(
        [score(x, f, dd) / max(score(x, f), 1e-9) - 1 for x in runs]
    )


k = {dd: (at(hard, dd), at(soft, dd)) for dd in (0.001, 0.002)}
near = np.abs(pool) <= 0.005
share_near_hard = hard(pool)[near].sum() / hard(pool).sum()
share_above = soft(pool)[pool > 0].sum() / soft(pool).sum()
share_0_50 = soft(pool)[(pool > 0) & (pool <= 0.05)].sum() / soft(pool).sum()
top = max(runs, key=lambda x: score(x, soft))
print(
    f"pooled candidates {len(pool)}; hard credit within ±5 meV of the hull {100 * share_near_hard:.0f}%; soft credit from above the hull {100 * share_above:.0f}%, from 0 to +50 meV {100 * share_0_50:.0f}%"
)
print(
    f"median change at +1 / +2 meV: hard {k[0.001][0]:.1f} / {k[0.002][0]:.1f} %, "
    f"soft {k[0.001][1]:.1f} / {k[0.002][1]:.1f} %"
)

OUT.write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SUN v2 soft credit</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:{INK};background:#fff;max-width:56rem;margin:0 auto;padding:2rem 1rem}}
h1{{font-size:1.6rem;margin:0 0 .3rem}} h2{{font-size:1.15rem;margin:2rem 0 .4rem}} p,li{{max-width:48rem}} .muted{{color:{MUTED};font-size:13px}}
img{{width:100%;height:auto}} code{{background:#f3f4f6;padding:0 .25rem;border-radius:4px}}
</style></head><body>
<h1>SUN v2: soft stability credit</h1>
<p class="muted">Local evaluation of {len(runs)} protocol-v2 runs.</p>

<h2>1. How much credit a structure earns</h2>
<p>Every structure that passes the uniqueness and novelty checks earns a credit between 0 and 1 from Ē, its energy above the hull averaged over ORB, MACE and UMA after relaxation. SUN v2 is the sum of credits divided by the run's attempt count, as a percentage.</p>
<ul>
<li><b>Hard cut</b> (the board's SUN): 1 at or below the hull, 0 above. A structure at −1 meV and one at +1 meV get opposite verdicts, although the models' errors are far larger than 2 meV.</li>
<li><b>SUN v2</b>: Φ(−Ē / 30 meV), the probability that the true energy is below the hull if the estimate has 30 meV/atom of noise. On the hull it earns 0.5; 30 meV below, 0.84; 30 meV above, 0.16; 60 meV above, 0.02.</li>
<li><b>The board's SUN + mSUN</b> gives full credit up to +100 meV.</li>
</ul>
<img src="data:image/png;base64,{fig1}" alt="Credit per structure against its energy above the hull for the hard cut, SUN + mSUN, xtalmet cSUN and SUN v2, above a histogram of the candidates' energies with the credit each bin earns.">
<p>{100 * share_near_hard:.0f}% of the hard cut's credit comes from structures within ±5 meV of the hull. For SUN v2, {100 * share_above:.0f}% of the credit comes from structures above the hull and {100 * share_0_50:.0f}% from 0 to +50 meV.</p>

<h2>2. Small energy errors</h2>
<p>Apply the same energy shift to every structure and measure the resulting change in scores.</p>
<img src="data:image/png;base64,{fig2}" alt="Relative change of each run's score against a uniform energy shift, for the hard cut and for SUN v2.">
<p>A +1 meV/atom shift changes the median run's hard-cut score by {k[0.001][0]:+.0f}% and its SUN v2 by {k[0.001][1]:+.0f}%. At +2 meV/atom, the changes are {k[0.002][0]:+.0f}% and {k[0.002][1]:+.0f}%.</p>

<h2>3. Choices left open</h2>
<ul>
<li><b>σ = 30 meV/atom</b> is a guess at the models' error near the hull; the shaded band in figure 1 shows 20 to 50 meV. It should be calibrated against DFT on a sample of candidates.</li>
<li><b>mSUN</b> is shown next to SUN v2, not added to it.</li>
</ul>
<p class="muted">Code: <code>results/sun_study/v2_board/soft_credit.py</code>, same inputs as <code>final.py</code>. Best run: {top["run"]} at {score(top, soft):.2f}%.</p>
</body></html>""")
print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")

g = np.arange(-120, 221, 2) / 1e3
OUT.with_suffix(".json").write_text(
    json.dumps(
        {
            "runs": len(runs),
            "candidates": len(pool),
            "sigma": round(1e3 * SIGMA),
            "curve": {
                "x": (1e3 * g).round(1).tolist(),
                **{
                    k: soft(g, s).round(4).tolist()
                    for k, s in (("soft", SIGMA), ("s20", 0.02), ("s50", 0.05))
                },
            },
            "hist": {
                "edges": bins.tolist(),
                "count": cnt.tolist(),
                "soft": w_soft.round(1).tolist(),
            },
            "shift": {
                "d": (1e3 * d).round(2).tolist(),
                **{
                    k: np.percentile(v, [10, 50, 90], 0).round(2).tolist()
                    for k, v in REL.items()
                },
            },
            "share": {
                "hard_within_5": round(share_near_hard, 4),
                "soft_above": round(share_above, 4),
                "soft_0_50": round(share_0_50, 4),
            },
            "at": {
                "1": np.round(k[0.001], 2).tolist(),
                "2": np.round(k[0.002], 2).tolist(),
            },
        }
    )
)
print("wrote", OUT.with_suffix(".json"))
