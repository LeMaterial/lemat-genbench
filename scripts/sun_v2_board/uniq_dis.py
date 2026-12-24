"""Disorder-aware uniqueness: the novelty check (sv.matches_known) applied within each run.

Among disorder.parquet's novel candidates (known_mg False), structures of the same reduced formula in
the same run are compared on the UMA-relaxed structure, best first by mean relaxed E_hull, so each class
keeps its lowest-energy member. kind says whether the plain ordered match already merged the pair
("ordered") or only the disordered one did ("disorder").

python uniq_dis.py PACKAGE_DIR uniq_dis.parquet   (reads disorder.parquet from the work directory)
"""

import multiprocessing as mp
import signal
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import sv
from pymatgen.core import Structure

PKG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
M, TIMEOUT = ("orb", "mace", "uma"), 600


def alarm(*_):
    raise TimeoutError


def run(group):
    warnings.filterwarnings("ignore")
    sid, keys, structs = group
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(TIMEOUT)
    try:
        s = [Structure(d["lattice"], d["species"], d["frac_coords"]) for d in structs]
        dup = sv.duplicates(s)
        return [
            {
                "set": sid,
                "attempt_index": k,
                "dup_of": None if j is None else keys[j],
                "kind": None
                if j is None
                else "ordered"
                if sv.ORDERED.fit(s[i], s[j])
                else "disorder",
            }
            for i, (k, j) in enumerate(zip(keys, dup))
        ]
    except TimeoutError:
        return [
            {"set": sid, "attempt_index": k, "dup_of": None, "kind": "timeout"}
            for k in keys
        ]
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    D = pd.read_parquet("disorder.parquet")
    D = D[D["known_mg"].ne(True)]
    groups = []
    for sid, g in D.groupby("set"):
        t = (
            pq.read_table(PKG / "per_attempt" / f"{sid}.parquet")
            .to_pandas()
            .set_index("attempt_index")
            .loc[g["attempt_index"]]
        )
        t["e"] = t[[f"relaxed_e_above_hull_{m}" for m in M]].mean(axis=1)
        t = t[t.groupby("reduced_formula")["e"].transform("size") > 1].sort_values(
            ["reduced_formula", "e"]
        )
        rel = pq.read_table(
            PKG / "relaxed" / f"{sid}.relaxed_structures.parquet"
        ).to_pandas()
        rel = rel[rel["attempt_index"].isin(t.index)]
        rel = (
            rel.assign(o=rel["model"].map({"uma": 0, "orb": 1, "mace": 2}))
            .sort_values("o")
            .drop_duplicates("attempt_index")
            .set_index("attempt_index")
        )
        for _, f in t.groupby("reduced_formula", sort=False):
            groups.append(
                (
                    sid,
                    [int(k) for k in f.index],
                    [
                        {
                            "lattice": np.stack(rel.at[k, "lattice"]),
                            "species": list(rel.at[k, "species"]),
                            "frac_coords": np.stack(rel.at[k, "frac_coords"]),
                        }
                        for k in f.index
                    ],
                )
            )
    print(
        len(groups),
        "formula groups,",
        sum(len(g[1]) for g in groups),
        "structures",
        flush=True,
    )
    with mp.get_context("fork").Pool(20) as pool:
        df = pd.DataFrame(
            [r for rows in pool.imap_unordered(run, groups) for r in rows]
        )
    df.to_parquet(OUT)
    print(df["kind"].value_counts(dropna=False))
    print(
        df.groupby("set")["dup_of"]
        .apply(lambda x: x.notna().sum())
        .sort_values(ascending=False)
        .head(10)
    )
