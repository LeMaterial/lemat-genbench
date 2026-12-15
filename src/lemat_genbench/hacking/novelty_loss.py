"""Novelty lost after relaxation.

    python -m lemat_genbench.hacking.novelty_loss --package DIR [--sets ID ...] --out FILE

A slightly distorted copy of a known structure can fail the structure matcher
only because it is not at its energy minimum; relaxation moves it back onto the
known structure. For each energy model m, with N the attempts of the set:

    L_m = 1 - |relaxed-novel_m| / |novel and relaxed-valid_m|,   L = mean over m
    D   = (|novel| - mean over m of |relaxed-novel_m|) / N

``novel`` is the submitted structure's novelty flag; ``relaxed-novel_m`` needs the
submitted structure and model m's endpoint to be novel and the attempt to be
relaxed-valid in m's view, so it is a subset of ``novel and relaxed-valid_m``. L is
the share of novel structures that lose novelty when they relax; D is the drop in
points of attempts and also counts novel attempts whose relaxation does not count.

The table also gives the novel and unique rates per valid structure: raw (over
the structures the novelty and uniqueness families evaluated) and relaxed (each
model's relaxed-novel and relaxed-unique attempts over its relaxed-valid ones,
mean over models).
"""

import argparse

import numpy as np
import pandas as pd

from lemat_genbench.hacking import package

COLUMNS = [
    "attempt_index",
    "novel",
    "unique",
    *(
        f"relaxed_{flag}_{m}"
        for m in package.MODELS
        for flag in ("valid", "novel", "unique")
    ),
]


def novelty_loss(table):
    """L, D and the per-valid novel and unique rates of one per-attempt table;
    L_m, L and the rates in percent, D in points of attempts."""
    n = len(table)
    novel = package.flag(table, "novel")
    row = {"n_attempts": n, "novel_count": int(novel.sum())}
    lost, relaxed_novel, novel_rate, unique_rate = [], [], [], []
    for m in package.MODELS:
        valid = package.flag(table, f"relaxed_valid_{m}")
        kept = package.flag(table, f"relaxed_novel_{m}")
        if (kept & ~(novel & valid)).any():
            raise ValueError(f"relaxed-novel attempts outside novel and valid ({m})")
        base = int((novel & valid).sum())
        row[f"relaxed_novel_count_{m}"] = int(kept.sum())
        row[f"novel_relaxed_valid_count_{m}"] = base
        row[f"L_{m}_pct"] = 100 * (1 - kept.sum() / base) if base else np.nan
        lost.append(row[f"L_{m}_pct"])
        relaxed_novel.append(kept.sum())
        novel_rate.append(kept.sum() / valid.sum())
        unique_rate.append(
            package.flag(table, f"relaxed_unique_{m}").sum() / valid.sum()
        )
    row["L_pct"] = float(np.mean(lost))
    row["D_pt"] = 100 * (novel.sum() - np.mean(relaxed_novel)) / n
    row["novel_raw_per_valid_pct"] = 100 * novel.sum() / table["novel"].notna().sum()
    row["novel_relaxed_per_relaxedvalid_pct"] = 100 * float(np.mean(novel_rate))
    unique = package.flag(table, "unique")
    row["unique_raw_per_valid_pct"] = 100 * unique.sum() / table["unique"].notna().sum()
    row["unique_relaxed_per_relaxedvalid_pct"] = 100 * float(np.mean(unique_rate))
    return row


def lost_per_attempt(table):
    """Share of the energy models in which each attempt is novel, relaxed-valid and no longer relaxed-novel."""
    return np.mean(
        [
            package.flag(table, "novel")
            & package.flag(table, f"relaxed_valid_{m}")
            & ~package.flag(table, f"relaxed_novel_{m}")
            for m in package.MODELS
        ],
        axis=0,
    )


def set_row(root, set_id):
    """``novelty_loss`` of one set of the samples package."""
    table = package.per_attempt(root, set_id, columns=COLUMNS)
    return {"set": set_id, **novelty_loss(table)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--package", required=True, help="samples package directory")
    parser.add_argument("--sets", nargs="+", help="set ids (default: every set)")
    parser.add_argument("--out", required=True, help="output CSV")
    args = parser.parse_args(argv)
    sets = args.sets or package.set_ids(args.package)
    pd.DataFrame([set_row(args.package, s) for s in sets]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
