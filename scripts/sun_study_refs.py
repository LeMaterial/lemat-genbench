"""What relaxing the hull references with each MLIP changes, per MLIP: reference shifts, near-hull energies, SUN per run.

Each MLIP's hull uses its energies at the DFT geometry, while candidates are scored at the MLIP's own minimum.
sun_study_relax.py relaxed the references with each MLIP (OUT/sun-relax-jobs); this compares the study's hull
before and after, on the structures within reach of the hull (``near``, as in sun_study.table).

python scripts/sun_study_refs.py OUT   # -> OUT/relaxed_refs.html
"""

import base64
import io
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from pymatgen.core import Composition

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import sun_study as ss  # noqa: E402

sv = ss.sv
NAMES = {"orb": "ORB", "mace": "MACE", "uma": "UMA"}
COLORS = {"orb": "#0072B2", "mace": "#D55E00", "uma": "#009E73"}  # Okabe-Ito, as in the other study figures
GUARD = 0.01  # eV/atom
INK, INK2, GRID = "#1f2328", "#6b7280", "#e4e3df"


def collect(out):
    relaxed = ss.relaxed_energies(out)
    assert relaxed, "every MLIP's relaxed.jsonl must be in OUT/sun-relax-jobs"
    # Guarded: a reference whose relaxation drops more than GUARD keeps its DFT-geometry energy, to
    # see how much of the change comes from the few large (possibly broken) relaxations.
    guarded = {m: {k: r for k, r in rel.items() if not (k.startswith("ref:") and (r["e_50"] - r["e_0"]) / r["n"] < -GUARD)} for m, rel in relaxed.items()}
    hull, hull_r, hull_g = ss.hulls(), ss.hulls(relaxed, 50), ss.hulls(guarded, 50)
    runs = json.loads((out / "runs.json").read_text())
    rows, pooled, check = [], {m: {"before": [], "after": []} for m in sv.MLIPS}, []
    for job, info in runs.items():
        feat = out / "features" / f"{Path(job).name}.parquet"
        if not feat.exists():
            continue
        t = ss.table(Path(job), pq.read_table(feat).to_pylist(), hull)
        recs = ss.records(Path(job))
        comps = [Composition(Counter(r["input"]["species"])) if t["valid"][i] else None for i, r in enumerate(recs)]
        near = t["valid"] & ((t["e_r_mean"] <= 0.1) | ((t["e_r"] <= 0).sum(1) >= 2))
        novel_v2 = t["novel_r"] & ~t["known_mg_r"]
        row = {"run": info["name"], "n": t["n"]}
        before, after, guard = (t["e_r"].copy() for _ in range(3))  # outside ``near`` all keep the record's value
        for k, m in enumerate(sv.MLIPS):
            energy = np.array([np.nan if r["properties"].get(f"relaxation_energy_{m}") is None else r["properties"][f"relaxation_energy_{m}"] for r in recs], float)
            b = hull[m].e_above_hull(comps, energy, mask=near)
            a = hull_r[m].e_above_hull(comps, energy, mask=near)
            guard[near, k] = hull_g[m].e_above_hull(comps, energy, mask=near)[near]
            check.append(np.abs(b[near] - t["e_r"][near, k]))
            before[near, k], after[near, k] = b[near], a[near]
            sel = near & t["novel_r"]
            pooled[m]["before"].append(b[sel])
            pooled[m]["after"].append(a[sel])
            row[m] = {
                "hard": [int(sv.sun_mask(e <= 0, t["dup_r"], t["novel_r"]).sum()) for e in (before[:, k], after[:, k], guard[:, k])],
                "soft": [float(sv.sun_mask(sv.soft_stability(e), t["dup_v2"], novel_v2).sum()) for e in (before[:, k], after[:, k], guard[:, k])],
                "single_outside_near": int((~near & t["valid"] & (t["e_r"][:, k] <= 0)).sum()),
            }
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mb, ma, mg = np.nanmean(before, 1), np.nanmean(after, 1), np.nanmean(guard, 1)
        row["mean"] = {
            "hard": [int(sv.sun_mask(e <= 0, t["dup_r"], t["novel_r"]).sum()) for e in (mb, ma, mg)],
            "soft": [float(sv.sun_mask(sv.soft_stability(e), t["dup_v2"], novel_v2).sum()) for e in (mb, ma, mg)],
        }
        rows.append(row)
        print(f"{info['name']:<22}", {m: row[m]["hard"] for m in [*sv.MLIPS, "mean"]}, flush=True)
    check = np.concatenate(check)
    shifts = {
        m: np.array([(r["e_50"] - r["e_0"]) / r["n"] for r in relaxed[m].values() if r["id"].startswith("ref:")])
        for m in sv.MLIPS
    }
    pooled = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in pooled.items()}
    return rows, pooled, shifts, check


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def style(ax):
    ax.grid(axis="both", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_shifts(shifts):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for m, d in shifts.items():
        drop = np.sort(np.maximum(-1000 * d, 1e-3))  # meV/atom the reference went down, floored for the log axis
        ax.step(drop, np.arange(1, len(drop) + 1) / len(drop), where="post", color=COLORS[m], lw=2,
                label=f"{NAMES[m]}: median {np.median(-1000 * d):.2f} meV/atom, {len(d):,} references")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 300)
    ax.set_xlabel("How far relaxing lowered the reference, meV/atom (log scale; below 0.001 shown at 0.001)", color=INK2, fontsize=8)
    ax.set_ylabel("Share of references at or below", color=INK2, fontsize=8)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    return png(fig)


def fig_near(pooled):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout="constrained")
    bins = np.arange(-10, 10.01, 0.5)
    for ax, m in zip(axes, sv.MLIPS):
        b, a = (1000 * pooled[m][k] for k in ("before", "after"))
        ax.hist(b[np.abs(b) <= 10], bins=bins, color=COLORS[m], alpha=0.35, label="references at DFT geometry")
        ax.hist(a[np.abs(a) <= 10], bins=bins, histtype="step", color=COLORS[m], lw=1.6, label="references relaxed")
        ax.axvline(0, color=INK, lw=0.8)
        flipped = int(((b <= 0) & (a > 0)).sum())
        ax.set_title(f"{NAMES[m]}: {int((b <= 0).sum()):,} on or below the hull,\n{flipped:,} pushed above by relaxed references", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("Novel structures near the hull", color=INK2, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.supxlabel("Energy above the hull, meV/atom (structures within ±10 shown)", color=INK2, fontsize=8)
    return png(fig)


def fig_runs(rows):
    rows = sorted(rows, key=lambda r: r["mean"]["hard"][0])
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * len(rows) + 1.2), sharey=True)
    for ax, kind, title in zip(axes, ("hard", "soft"), ("Hard cut at 0 (relaxed SUN)", "Soft credit (SUN v2)")):
        for j, m in enumerate([*sv.MLIPS, "mean"]):
            v = np.array([100 * (r[m][kind][1] / r[m][kind][0] - 1) if r[m][kind][0] else np.nan for r in rows])
            ax.scatter(v, y + (j - 1.5) * 0.15, s=22 if m != "mean" else 30, marker="o" if m != "mean" else "D",
                       color=COLORS.get(m, INK), label=NAMES.get(m, "Mean of the three") , zorder=3, linewidths=0)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlabel("Change after relaxing the references, % of the run's count", color=INK2, fontsize=8)
        style(ax)
    axes[0].set_yticks(y, [f"{r['run']} ({r['mean']['hard'][0]})" for r in rows], fontsize=8, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    return png(fig)


def table(rows):
    def pooled(m, kind):
        b, a, g = (sum(r[m][kind][i] for r in rows) for i in (0, 1, 2))
        return b, a, 100 * (a / b - 1), 100 * (g / b - 1)

    head = ("<tr><th></th><th>Hard: before → after</th><th>Change</th><th>Guarded</th>"
            "<th>Soft: before → after</th><th>Change</th><th>Guarded</th></tr>")
    body = "".join(
        f"<tr><td>{NAMES.get(m, 'Mean of the three')}</td>"
        + "".join(f"<td>{b:,.0f} → {a:,.0f}</td><td>{c:+.1f}%</td><td>{g:+.1f}%</td>" for b, a, c, g in (pooled(m, "hard"), pooled(m, "soft")))
        + "</tr>"
        for m in [*sv.MLIPS, "mean"]
    )
    return f"<table>{head}{body}</table>"


def main(out):
    rows, pooled, shifts, check = collect(out)
    # The mean-of-three counts must reproduce the study's relaxed SUN and SUN v2 variants.
    scores = json.loads((out / "scores.json").read_text())["runs"]
    keys = {"hard": ("relaxed SUN", "relaxed SUN, relaxed references"), "soft": ("SUN v2 (proposed)", "SUN v2, relaxed references")}
    for r in rows:
        c = scores[r["run"]]["count"]
        for kind, (kb, ka) in keys.items():
            got, want = r["mean"][kind][:2], (c[kb], c[ka])
            if max(abs(g - w) for g, w in zip(got, want)) > 0.5:
                print("MISMATCH", r["run"], kind, got, want)
    outside = {m: sum(r[m]["single_outside_near"] for r in rows) for m in sv.MLIPS}
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relaxed hull references</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:{INK};background:#fff;max-width:60rem;margin:0 auto;padding:2rem 1rem}}
h1{{font-size:1.6rem;margin:0 0 .3rem}} h2{{font-size:1.15rem;margin:2rem 0 .4rem}} p,li{{max-width:50rem}} .muted{{color:{INK2};font-size:13px}}
img{{width:100%;height:auto}} table{{border-collapse:collapse;font-size:14px;margin:.5rem 0}} td,th{{padding:.25rem .8rem;text-align:right;border-bottom:1px solid {GRID}}}
td:first-child,th:first-child{{text-align:left}}
</style></head><body>
<h1>Relaxing the hull references, per energy model</h1>
<p class="muted">SUN study, {len(rows)} protocol v1 runs. Internal, not for sharing.</p>
<p>Each energy model's hull is built from LeMat-Bulk references at their DFT-relaxed geometry, evaluated with that model. The generated
structures are scored at the model's own minimum. Relaxing the references with the same model (BFGSLineSearch, FrechetCellFilter,
fmax 0.02, 50 steps) puts both sides at the model's minimum. It can only lower a reference, so it can only raise a structure's energy
above the hull.</p>

<h2>1. How far each model's references move</h2>
<img src="data:image/png;base64,{fig_shifts(shifts)}" alt="Cumulative share of references by how far relaxation lowered them, per energy model">

<h2>2. What that does to structures near the hull</h2>
<p>Novel structures within reach of the hull (mean within 0.1 eV/atom, or on the hull for two models), pooled over the runs.
Shaded: the hull from references at the DFT geometry; outline: references relaxed.</p>
<img src="data:image/png;base64,{fig_near(pooled)}" alt="Histograms of energy above the hull near zero, before and after relaxing references, per energy model">

<h2>3. SUN per run</h2>
<p>Change in each run's SUN count when the references are relaxed, per model and for the mean of the three (the headline).
Runs are sorted by their relaxed SUN count, in brackets. Small counts make large percentages.</p>
<img src="data:image/png;base64,{fig_runs(rows)}" alt="Per-run percentage change in SUN, hard cut and soft credit, per energy model">
<p>Pooled over the {len(rows)} runs. <i>Guarded</i>: references that relaxation lowers by more than {1000 * GUARD:.0f} meV/atom
keep their DFT-geometry energy.</p>
{table(rows)}

<p class="muted">Checks: the study's hull with unrelaxed references reproduces the benchmark's per-model energies above the hull on the
near-hull structures to a median of {1000 * np.nanmedian(check):.1e} meV/atom (99th percentile {1000 * np.nanpercentile(check, 99):.1e}).
Structures on the hull for one model only and outside the near set keep their value on both sides ({", ".join(f"{NAMES[m]} {v}" for m, v in outside.items())}),
so the hard per-model changes are slight underestimates. Single-model columns use the relaxed SUN definition (hard) and the SUN v2 definition (soft).</p>
</body></html>"""
    (out / "relaxed_refs.html").write_text(html)
    print("wrote", out / "relaxed_refs.html", "| check median/p99 (meV):", 1000 * np.nanmedian(check), 1000 * np.nanpercentile(check, 99))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
