"""Shared by the v2-board scripts: the board's protocol-v2 model runs and SUN v2's candidate rule.

Inputs:
- BOARD_DIR: the static board checkout (site/data/board.json and site/data/stats/<run>.json.gz);
- SNAPSHOT: the Hugging Face cache of the board data (snapshots/*/data/<submission>/structures.parquet);
- PACKAGE_DIR: the geometry package (per_attempt/<submission>.parquet and relaxed/<submission>.relaxed_structures.parquet).

Run every script from one work directory: disorder.py and uniq_dis.py write disorder.parquet and
uniq_dis.parquet there, and the other scripts read them from it.
"""

import functools
import glob
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src/lemat_genbench/metrics"), str(ROOT / "scripts")]
import sun_variants as sv  # noqa: E402, F401

M = ("orb", "mace", "uma")


def board_runs(board_dir):
    """(name, board row, submission id) of each protocol-v2 model run on the board."""
    B = Path(board_dir)
    for r in json.loads((B / "site/data/board.json").read_text())["runs"]:
        if r["protocol"] == "v2" and not r.get("baseline"):
            with gzip.open(B / f"site/data/stats/{r['id']}.json.gz") as f:
                sid = json.load(f)["summary"]["submission_id"]
            yield f"{r['model']} {'/'.join(r['training'] or [])}".strip(), r, sid


def snapshot_files(snapshot):
    """Submission id -> its per-attempt parquet in the board data cache; the newest snapshot wins."""
    paths = sorted(
        glob.glob(f"{snapshot}/snapshots/*/data/*/structures.parquet"),
        key=os.path.getmtime,
    )
    return {p.split("/")[-2]: p for p in paths}


def energies(t):
    """Per-MLIP relaxed E_hull (NaN where that relaxation is invalid) and its mean (inf unless all three are valid)."""
    e = t[[f"relaxed_e_above_hull_{m}" for m in M]].to_numpy(float, copy=True)
    e[t[[f"relaxed_valid_{m}" for m in M]].to_numpy(float) != 1] = np.nan
    return e, np.where(np.isfinite(e).all(1), np.nan_to_num(e).mean(1), np.inf)


def unique_novel(t):
    """Relaxed unique and relaxed novel, each for at least 2 of the 3 MLIPs."""
    def maj(c):
        return sum((t[f"{c}_{m}"] == 1).astype(int) for m in M).to_numpy() >= 2
    return maj("relaxed_unique") & maj("relaxed_novel")


def n_elements(t):
    return np.array(
        [
            len(set(re.findall(r"[A-Z][a-z]?", x)))
            for x in t["reduced_formula"].fillna("")
        ]
    )


@functools.cache
def _work(name):
    return pd.read_parquet(name)


def disorder_flags(t, sid):
    """known: a disorder-aware match to a LeMat-Bulk entry (disorder.parquet); dup: a disorder-aware match to a
    lower-energy structure of the same run (uniq_dis.parquet); parent: the formula of a known compound it decorates."""

    def col(name, c):
        D = _work(name)
        return t["attempt_index"].map(D[D["set"] == sid].set_index("attempt_index")[c])

    return (
        col("disorder.parquet", "known_mg").eq(True).to_numpy(),
        col("uniq_dis.parquet", "dup_of").notna().to_numpy(),
        col("disorder.parquet", "parent").notna().to_numpy(),
    )
