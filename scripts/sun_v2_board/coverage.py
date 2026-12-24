"""LeMat-Bulk coverage by number of elements, and how often candidates sit on or below the hull.

Candidates as in final.py (relaxed unique and novel for 2 of 3 MLIPs, all three relaxations valid,
not a disorder-aware match) but with >= 2 elements, since an element always has references.
Coverage: whether the UMA hull reference split has any entry in the candidate's own chemical system (subsystems excluded).

python coverage.py BOARD_DIR SNAPSHOT HULL_PARQUET OUT.png [RUN_NAME ...]

Optionally plot exact run names separately from the other runs.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import board_runs, disorder_flags, energies, snapshot_files, unique_novel

B, SNAP, HULL, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
files = snapshot_files(SNAP)
def els(f):
    return frozenset(re.findall(r"[A-Z][a-z]?", f or ""))

rows = []
for name, r, sid in board_runs(B):
    t = pq.read_table(files[sid]).to_pandas()
    e, erel = energies(t)
    system = t["reduced_formula"].fillna("").map(els)
    nel = system.map(len).to_numpy()
    known = disorder_flags(t, sid)[0]
    un = unique_novel(t) & np.isfinite(erel) & (nel >= 2) & ~known
    rows.append(
        pd.DataFrame(
            {
                "run": name,
                "system": system[un].to_numpy(),
                "nel": nel[un],
                "e": erel[un],
            }
        )
    )
P = pd.concat(rows)

ref = Counter(
    frozenset(s)
    for s in pq.read_table(HULL, columns=["species_at_sites"]).column(0).to_pylist()
)
P["k"] = P["nel"].clip(upper=6)
P["covered"] = P["system"].map(lambda s: ref.get(s, 0) > 0)
P["stable"] = P["e"] <= 0
focus = sys.argv[5:]
pooled = "Other runs" if focus else "All runs"
P["group"] = P["run"].where(P["run"].isin(focus), pooled)
refs = {
    k: sum(v for s, v in ref.items() if (len(s) >= 6 if k == 6 else len(s) == k))
    for k in range(2, 7)
}


def wilson(x, n, z=1.96):
    p = x / n
    c, h = (
        (p + z * z / (2 * n)) / (1 + z * z / n),
        z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n),
    )
    return p, c - h, c + h


INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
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
K, labels = range(2, 7), ["2", "3", "4", "5", "6+"]
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.3})

none = [100 * (1 - P.loc[P["k"] == k, "covered"].mean()) for k in K]
a.bar(K, none, width=0.62, color="#2a78d6")
for k, v in zip(K, none):
    a.text(k, v + 2, f"{v:.0f}%", ha="center", fontsize=12, color=INK)
    a.text(k, -15, f"{refs[k]:,}", ha="center", fontsize=11, color=INK2)
a.text(1.45, -15, "refs", ha="right", fontsize=11, color=INK2)
a.set_ylim(0, 110)
a.set_yticks([0, 25, 50, 75, 100])
a.set_xticks(K, labels)
a.set_xlabel("elements in the candidate", labelpad=26)
a.set_ylabel("% of candidates")
a.set_title("No reference entry in their own system")
a.grid(axis="y", color=GRID, lw=0.8)
a.set_axisbelow(True)

groups = [name for name in dict.fromkeys([*focus, pooled]) if (P["group"] == name).any()]
offsets = np.linspace(-0.2, 0.2, len(groups)) if len(groups) > 1 else [0]
for g, dx in zip(groups, offsets):
    q = P[P["group"] == g]
    ks = [k for k in K if (q["k"] == k).sum() >= 50]
    if not ks:
        continue
    st = (
        np.array(
            [
                wilson(q.loc[q["k"] == k, "stable"].sum(), (q["k"] == k).sum())
                for k in ks
            ]
        )
        * 100
    )
    x = np.array(ks) + dx
    b.errorbar(
        x,
        st[:, 0],
        yerr=np.clip([st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]], 0, None),
        color="#52514e" if g == pooled else None,
        lw=2,
        marker="o",
        ms=8,
        mec="white",
        mew=1.5,
        capsize=0,
        elinewidth=1.2,
        label=g,
    )
b.set_xticks(K, labels)
b.set_xlim(1.6, 6.4)
b.set_ylim(bottom=0)
b.set_xlabel("elements in the candidate")
b.set_ylabel("% of candidates with Ē ≤ 0")
b.set_title("On or below the hull (95% CI)")
b.legend(loc="upper left", fontsize=11)
b.grid(axis="y", color=GRID, lw=0.8)
b.set_axisbelow(True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")

tab = P.groupby(["group", "k"]).agg(n=("e", "size"), stable=("stable", "mean")).round(4)
print(tab.to_string())
print("no own-system entry %:", dict(zip(labels, np.round(none, 1))), "refs:", refs)
