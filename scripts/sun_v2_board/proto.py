"""Prototype novelty of SUN v2's credit: is the relaxed structure's symmetry label already in LeMat-Bulk?

Candidates and credit as in final.py (u_i * Phi(-E/30 meV), disorder-aware novelty and uniqueness), with
mean relaxed E_hull <= 0.1 eV/atom. Labels (sv.symmetry_labels, symprec 0.1) of
the UMA-relaxed structure, compared with sun_study.py's LeMat-Bulk index (same labels, every entry):
- prototype: space group + Wyckoff letters grouped by (anonymous) element, AFLOW-like;
- template: space group + occupied Wyckoff letters, ignoring elements (Kazeev et al., ICML 2025).
A label seen in LeMat-Bulk means "a known prototype/template", not a structure match: no lattice or
free-coordinate check, so it is the strict end of prototype novelty.

python proto.py BOARD_DIR PACKAGE_DIR STUDY_OUT OUT.parquet [RUN_NAME]

Optionally compare one exact run name with the other runs.
"""

import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import board_runs, disorder_flags, energies, n_elements, sv, unique_novel
from pymatgen.core import Element
from scipy.stats import norm

B, PKG, STUDY, OUT = map(Path, sys.argv[1:5])
ECUT = 0.1


def label(x):
    warnings.filterwarnings("ignore")
    L, sp, fc = x
    return sv.symmetry_labels(np.stack(L), np.stack(fc), [Element(s).Z for s in sp])


if __name__ == "__main__":
    rows = []
    for name, r, sid in board_runs(B):
        t = pq.read_table(PKG / "per_attempt" / f"{sid}.parquet").to_pandas()
        erel = energies(t)[1]
        nel = n_elements(t)
        known, dup, _ = disorder_flags(t, sid)
        un = (
            unique_novel(t) & ~known & ~dup & (erel <= ECUT)
        )  # erel is inf unless all three relaxations are valid
        c = pd.DataFrame(
            {
                "attempt_index": t["attempt_index"][un],
                "e": erel[un],
                "nel": nel[un],
                "credit": norm.cdf(-erel[un] / 0.03),
            }
        )
        rel = pq.read_table(
            PKG / "relaxed" / f"{sid}.relaxed_structures.parquet"
        ).to_pandas()
        rel = rel[
            (rel["model"] == "uma") & rel["attempt_index"].isin(c["attempt_index"])
        ]
        c = c.merge(
            rel[["attempt_index", "lattice", "species", "frac_coords"]],
            on="attempt_index",
        )
        rows.append(c.assign(run=name, set=sid, n=len(t)))
        print(sid, len(c), flush=True)
    P = pd.concat(rows, ignore_index=True)
    with mp.get_context("fork").Pool(20) as pool:
        labs = pool.map(
            label, zip(P["lattice"], P["species"], P["frac_coords"]), chunksize=256
        )
    P[["sg", "template", "prototype"]] = pd.DataFrame(labs, index=P.index)
    P = P.drop(columns=["lattice", "species", "frac_coords"])
    idx = pq.read_table(STUDY / "lematbulk_index", columns=["template", "prototype"])
    P["new_template"] = ~P["template"].isin(set(idx["template"].to_pylist()))
    P["new_prototype"] = ~P["prototype"].isin(set(idx["prototype"].to_pylist()))
    P.to_parquet(OUT)

    g = P.assign(
        ge5=P["nel"] >= 5,
        cp=P["credit"] * P["new_prototype"],
        ct=P["credit"] * P["new_template"],
    )
    s = g.groupby("run").agg(
        n=("n", "first"), v2=("credit", "sum"), proto=("cp", "sum"), templ=("ct", "sum")
    )
    s[["v2", "proto", "templ"]] = 100 * s[["v2", "proto", "templ"]].div(s["n"], axis=0)
    for k in ("v2", "proto", "templ"):
        s[f"#{k}"] = s[k].rank(ascending=False).astype(int)
    print(s.sort_values("v2", ascending=False).round(2).to_string())
    for k, q in (("all", g), ("5+ el", g[g["ge5"]]), ("<=4 el", g[~g["ge5"]])):
        groups = [("all runs", q)]
        if focus := sys.argv[5:6]:
            selected = q["run"] == focus[0]
            groups = [(focus[0], q[selected]), ("other runs", q[~selected])]
        for w, h in groups:
            credit = h["credit"].sum()
            if not credit:
                continue
            print(
                f"{k:7} {w:16} credit {credit:8.1f}  known prototype {1 - h['cp'].sum() / credit:.1%}"
                f"  known template {1 - h['ct'].sum() / credit:.1%}"
            )
