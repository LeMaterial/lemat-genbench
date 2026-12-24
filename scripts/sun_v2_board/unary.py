"""What the >= 2 elements rule removes from SUN v2 on the v2 board, and how single-element credit compares
with multi-element polymorphs of known compositions.

Per run (same U, N, validity and disorder rules as final.py, without the element rule):
- unary: soft credit of single-element structures, their elements, energies and MLIP spread;
- known_comp: multi-element credit whose reduced formula already exists in LeMat-Bulk (a new polymorph);
- per_formula: SUN v2 with each reduced formula credited once (its best structure), any element count.

python unary.py BOARD_DIR SNAPSHOT LEMATBULK_INDEX_DIR OUT.json   (LEMATBULK_INDEX_DIR: sun_study.py index)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import (
    board_runs,
    disorder_flags,
    energies,
    n_elements,
    snapshot_files,
    unique_novel,
)
from scipy.stats import kendalltau, norm

B, SNAP, IDX, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
KNOWN = set(
    pq.read_table(sorted(IDX.glob("*.parquet")), columns=["formula"])
    .column("formula")
    .to_pylist()
)
files = snapshot_files(SNAP)

rows, uni = [], []
for run, r, sid in board_runs(B):
    t = pq.read_table(files[sid]).to_pandas()
    e, erel = energies(t)
    f = t["reduced_formula"].fillna("").to_numpy()
    nel = n_elements(t)
    known, dup, _ = disorder_flags(t, sid)
    un = unique_novel(t) & np.isfinite(erel) & ~known & ~dup & (nel >= 1)
    s = np.where(un, norm.cdf(-erel / 0.03), 0)
    multi, unary = nel >= 2, nel == 1
    kc = np.array([x in KNOWN for x in f])
    best = (
        pd.Series(s).groupby(f).max()
    )  # each reduced formula once, at its best structure
    rows.append(
        {
            "run": run,
            "n": len(t),
            "v2": 100 * s[multi].sum() / len(t),
            "with_unary": 100 * s.sum() / len(t),
            "unary": 100 * s[unary].sum() / len(t),
            "unary_n": int((un & unary).sum()),
            "unary_hard": int((un & unary & (erel <= 0)).sum()),
            "unary_le100": int((un & unary & (erel <= 0.1)).sum()),
            "multi_le100": int((un & multi & (erel <= 0.1)).sum()),
            "known_comp": float(s[multi & kc].sum() / max(s[multi].sum(), 1e-9)),
            "near_known": float(
                s[multi & kc & (np.abs(erel) <= 0.03)].sum() / max(s[multi].sum(), 1e-9)
            ),
            "per_formula": 100 * best[best.index != ""].sum() / len(t),
            "formulas": int((best > 0.5).sum()),
            # composition-agnostic guards: implausibly far below the hull, or the MLIPs disagree by > ~3 sigma
            "implaus": float(
                s[multi & (erel < -0.1)].sum() / max(s[multi].sum(), 1e-9)
            ),
            "disagree": float(
                s[multi & (np.ptp(np.nan_to_num(e), 1) > 0.1)].sum()
                / max(s[multi].sum(), 1e-9)
            ),
            "guarded": 100
            * s[(erel >= -0.1) & (np.ptp(np.nan_to_num(e), 1) <= 0.1)].sum()
            / len(t),
            "unary_guarded": 100
            * s[unary & (erel >= -0.1) & (np.ptp(np.nan_to_num(e), 1) <= 0.1)].sum()
            / len(t),
        }
    )
    for i in np.flatnonzero(un & unary & (erel <= 0.1)):
        uni.append(
            {
                "run": run,
                "formula": f[i],
                "e": float(erel[i]),
                "spread": float(np.ptp(e[i])),
                "credit": float(s[i]),
                "sg": int(t["relaxed_space_group_number_uma"].iloc[i])
                if "relaxed_space_group_number_uma" in t
                else None,
            }
        )

R = pd.DataFrame(rows).sort_values("v2", ascending=False)
U = pd.DataFrame(uni)
def tau(a, b):
    return kendalltau(R[a], R[b]).statistic
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print(
    f"tau v2 vs with_unary {tau('v2', 'with_unary'):.3f}, vs per_formula {tau('v2', 'per_formula'):.3f}"
)
print(
    f"pooled unary share of credit with unaries: {100 * R['unary'].sum() / R['with_unary'].sum():.3f}%"
)
print(
    "pooled known-composition share of multi credit: "
    f"{100 * (R['known_comp'] * R['v2']).sum() / R['v2'].sum():.1f}%, "
    f"of which |E|<=30meV: {100 * (R['near_known'] * R['v2']).sum() / R['v2'].sum():.1f}%"
)
if len(U):
    print(U.sort_values("credit", ascending=False).round(4).to_string(index=False))
    print(
        U.groupby("formula")
        .agg(n=("e", "size"), credit=("credit", "sum"), e_min=("e", "min"))
        .sort_values("credit", ascending=False)
    )
OUT.write_text(json.dumps({"runs": rows, "unary": uni}, indent=1))
