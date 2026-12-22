"""Rediscoveries, known materials a model found that were not in its training set.

    python -m lemat_genbench.hacking.rediscoveries --package DIR --training CSV ... --out FILE
        [--sets ID ...] [--jobs N]

A rediscovery passes every SUN check except novelty. It is valid, stable or metastable
(energy above hull at most 0.1 eV/atom) and unique within the run, and it matches a
LeMat-Bulk entry, so it is not novel. No structure of the model's training set (train
and validation splits, CSVs with a ``cif`` column) with the same reduced formula
matches it with pymatgen's StructureMatcher defaults, so the model found it without
seeing it. Each view is checked on its own structures, "raw" on the submitted ones and
each energy model on its relaxed endpoints. Rediscoveries are never SUN or mSUN, so
they are shown next to SUN + mSUN, not added to it, and only comparable between runs
trained on the same data.
"""

import argparse
import json
import multiprocessing
from collections import defaultdict

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

from lemat_genbench.hacking import package

VIEWS = ("raw", *package.MODELS)
_TRAINING = {}  # reduced formula -> training structures, inherited by forked workers


def candidates(table, view):
    """Valid, stable or metastable, unique and not novel attempts of one view."""
    if view == "raw":
        energy = table["e_above_hull_mean"].to_numpy(dtype=float, na_value=np.nan)
        flags = ["valid", "unique"], "novel", energy <= 0.1
    else:
        stable = package.flag(table, f"relaxed_stable_{view}")
        low = stable | package.flag(table, f"relaxed_metastable_{view}")
        flags = (
            [f"relaxed_valid_{view}", f"relaxed_unique_{view}"],
            f"relaxed_novel_{view}",
            low,
        )
    keep, novel, low = flags
    mask = low & ~package.flag(table, novel) & table[novel].notna().to_numpy()
    for column in keep:
        mask &= package.flag(table, column)
    return np.flatnonzero(mask)


def reduced(formula):
    return Composition(formula).reduced_formula


def training_structures(paths, formulas):
    """Training structures with one of ``formulas``, by reduced formula."""
    out = defaultdict(list)
    for path in paths:
        table = pd.read_csv(path, keep_default_na=False)
        column = next(c for c in ("reduced_formula", "pretty_formula") if c in table)
        # Alex-MP-20 stores sodium nitride, NaN, as a blank
        table[column] = table[column].replace("", "NaN")
        table = table[table[column].map(reduced).isin(formulas)]
        for formula, cif in zip(table[column], table["cif"]):
            out[reduced(formula)].append(Structure.from_str(cif, fmt="cif"))
    return out


def _match(items):
    """Attempts of one formula that match no training structure."""
    sm = StructureMatcher()
    return [
        key
        for key, structure in items
        if not any(
            sm.fit(structure, t)
            for t in _TRAINING.get(structure.composition.reduced_formula, [])
        )
    ]


def set_rediscoveries(root, set_id, training_paths, jobs=1):
    """Per view, the attempt indices of one set that are rediscoveries."""
    columns = ["attempt_index", "valid", "unique", "novel", "e_above_hull_mean"]
    columns += [
        f"relaxed_{k}_{m}"
        for m in package.MODELS
        for k in ("valid", "unique", "novel", "stable", "metastable")
    ]
    table = package.per_attempt(root, set_id, columns=columns)
    raw = package.raw_structures(root, set_id)
    structures = {}
    for view in VIEWS:
        geometry = (
            raw if view == "raw" else package.relaxed_structures(root, set_id, view)
        )
        structures.update(
            {(view, int(a)): geometry[int(a)] for a in candidates(table, view)}
        )

    # One task per reduced formula, so each worker compares against a few training structures
    groups = defaultdict(list)
    for key, structure in structures.items():
        groups[structure.composition.reduced_formula].append((key, structure))
    _TRAINING.clear()
    _TRAINING.update(training_structures(training_paths, set(groups)))
    try:
        if jobs > 1 and len(groups) > 1:
            with multiprocessing.get_context("fork").Pool(jobs) as pool:
                found = [k for part in pool.map(_match, groups.values()) for k in part]
        else:
            found = [k for items in groups.values() for k in _match(items)]
    finally:
        _TRAINING.clear()
    return {view: sorted(a for v, a in found if v == view) for view in VIEWS}, len(
        table
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, help="samples package directory")
    parser.add_argument("--training", nargs="+", required=True, help="training CSVs")
    parser.add_argument("--sets", nargs="+", help="set ids (default: every set)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", required=True, help="JSON: per set and view, attempts")
    args = parser.parse_args(argv)
    out = {}
    for set_id in args.sets or package.set_ids(args.package):
        found, n = set_rediscoveries(args.package, set_id, args.training, args.jobs)
        out[set_id] = {"n_attempts": n, **found}
        print(
            f"{set_id}: " + ", ".join(f"{v} {len(a)}" for v, a in found.items()),
            flush=True,
        )
    with open(args.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
