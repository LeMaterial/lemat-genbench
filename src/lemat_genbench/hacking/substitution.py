"""Substitution-aware SUN+MSUN: SUN and MSUN structures that are known structures with swapped elements.

A SUN or MSUN attempt loses its credit under map g when, after every element of the structure
and of each LeMat-Bulk entry is replaced by its group label (see ``substitution_index.GROUPS``),
the structure matches an entry. Candidates are the entries with the same mapped reduced
composition and the same mapped primitive site count; matching is a
StructureMatcher at ltol 0.2, stol 0.3, angle_tol 5 (the benchmark's novelty check uses ltol 0.1). M0 merges nothing and is a sanity check.

    python -m lemat_genbench.hacking.substitution --package DIR --index DIR --out CSV
        [--sets SET ...] [--count board|lemat] [--relaxed] [--rows CSV] [--jobs N]
"""

import argparse
import multiprocessing
import time

import numpy as np
import pandas as pd

from lemat_genbench.hacking import package
from lemat_genbench.hacking.substitution_index import (
    MAPS,
    MATCHER,
    SubstitutionIndex,
    check_pymatgen,
    composition_hash,
    mapped,
    reduced_cell,
)

COUNTS = {"board": ("raw_sun", "raw_msun"), "lemat": ("sun", "msun")}
_STATE = {}  # index and structures, shared with forked workers


def _edges(lattices: np.ndarray) -> np.ndarray:
    """Cell edge lengths, increasing, at unit cell volume; lattices has shape (n, 3, 3)."""
    volume = np.abs(np.linalg.det(lattices))[:, None] ** (1 / 3)
    return np.sort(np.linalg.norm(lattices, axis=2), axis=1) / volume


def lattice_possible(cell, lattices: np.ndarray) -> np.ndarray:
    """False where fit(cell, reference) cannot find a lattice mapping; exact.

    fit scales both cells to one volume and needs three independent vectors of the first
    lattice with lengths below (1 + ltol) times the reference edges. The k-th shortest of
    three independent vectors is at least the k-th successive minimum, the k-th edge of the
    Niggli cell, so a mapping needs edge_k(cell) < (1 + ltol) edge_k(reference) for k = 1..3
    (sorted edges, unit volume). The factor 1 - 1e-3 covers the reduction's tolerance.
    """
    target = _edges(cell.lattice.matrix[None])[0] * (1 - 1e-3)
    return (target < (1 + MATCHER.ltol) * _edges(lattices)).all(axis=1)


def _match_task(task):
    """(structure id, map number, matched) for the structures of one composition key."""
    j, key_hash, ids = task
    index, structures = _STATE["index"], _STATE["structures"]
    mapping = list(MAPS.values())[j]
    rows = index.candidates(j, key_hash)
    nsites = index.nsites[rows, j]
    references, out = {}, []
    if not len(rows):
        return [(i, j, False) for i in ids]
    for i in ids:
        primitive = mapped(structures[i], mapping).get_primitive_structure()
        same = rows[nsites == len(primitive)]
        matched = False
        if len(same):
            cell = reduced_cell(primitive)
            for row in same[lattice_possible(cell, index.lattices(j, same))].tolist():
                if row not in references:
                    references[row] = index.structure(j, row)
                if MATCHER.fit(cell, references[row], skip_structure_reduction=True):
                    matched = True
                    break
        out.append((i, j, matched))
    return out


def substitution_matches(
    structures, index: SubstitutionIndex, jobs: int = 1
) -> np.ndarray:
    """matched[i, j]: structure i matches a reference entry after map j (order of MAPS)."""
    groups, copies = {}, []
    for i, structure in enumerate(structures):
        elements = {species.symbol for species in structure.species}
        for j, mapping in enumerate(MAPS.values()):
            if j and not mapping.keys() & elements:
                # Nothing to merge: the candidates and cells are those of M0.
                copies.append((i, j))
                continue
            key = (j, composition_hash(mapped(structure, mapping)))
            groups.setdefault(key, []).append(i)
    tasks = []
    for (j, key_hash), ids in groups.items():
        # Split large keys over the workers; reference cells are cheap to load again.
        step = max(1, 2000 // max(1, len(index.candidates(j, key_hash))))
        tasks += [(j, key_hash, ids[a : a + step]) for a in range(0, len(ids), step)]
    _STATE.update(index=index, structures=structures)
    try:
        if jobs == 1:
            results = map(_match_task, tasks)
            matched = _collect(results, len(structures))
        else:
            with multiprocessing.get_context("fork").Pool(jobs) as pool:
                matched = _collect(
                    pool.imap_unordered(_match_task, tasks), len(structures)
                )
    finally:
        _STATE.clear()
    for i, j in copies:
        matched[i, j] = matched[i, 0]
    return matched


def _collect(results, n):
    matched = np.zeros((n, len(MAPS)), dtype=bool)
    for part in results:
        for i, j, value in part:
            matched[i, j] = value
    return matched


def _hits(table, columns):
    return (table[columns[0]].fillna(False) | table[columns[1]].fillna(False)).to_numpy(
        bool
    )


def substitution_set(root, set_id, index, count="board", relaxed=False, jobs=1):
    """Per-attempt matches of one set of the samples package.

    Parameters
    ----------
    root : str or Path
        Samples package directory.
    set_id : str
        Set id of SETS.csv.
    index : SubstitutionIndex
        Index of the novelty reference.
    count : {"board", "lemat"}
        Which SUN and MSUN flags define the raw-view attempts: the leaderboard's
        ``raw_sun | raw_msun`` or the inherited ``sun | msun``.
    relaxed : bool
        Add the relaxed views: per energy model m the attempts with
        ``relaxed_sun_m | relaxed_msun_m``; such an attempt keeps its credit only if neither
        its submitted structure nor model m's endpoint matches, as relaxed novelty does.
    jobs : int
        Forked worker processes.

    Returns
    -------
    tuple[int, pandas.DataFrame]
        Number of attempts, and one row per (view, attempt, map) with ``matched``.
    """
    columns = ["attempt_index", *COUNTS[count]]
    if relaxed:
        columns += [f"relaxed_{k}_{m}" for m in package.MODELS for k in ("sun", "msun")]
    table = package.per_attempt(root, set_id, columns=columns)
    views = {"raw": np.flatnonzero(_hits(table, COUNTS[count]))}
    if relaxed:
        for model in package.MODELS:
            flags = (f"relaxed_sun_{model}", f"relaxed_msun_{model}")
            views[model] = np.flatnonzero(_hits(table, flags))
    raw = package.raw_structures(root, set_id)
    keys = {("raw", int(a)) for attempts in views.values() for a in attempts}
    structures = {key: raw[key[1]] for key in keys}
    for model in views.keys() - {"raw"}:
        endpoints = package.relaxed_structures(root, set_id, model)
        structures.update({(model, int(a)): endpoints[int(a)] for a in views[model]})
    order = sorted(structures)
    matched = substitution_matches([structures[k] for k in order], index, jobs)
    position = {key: p for p, key in enumerate(order)}
    rows = []
    for view, attempts in views.items():
        for a in attempts.tolist():
            hit = matched[position[("raw", a)]]
            if view != "raw":
                hit = hit | matched[position[(view, a)]]
            rows += [(view, a, name, bool(hit[j])) for j, name in enumerate(MAPS)]
    frame = pd.DataFrame(rows, columns=["view", "attempt", "map", "matched"])
    return len(table), frame


def summarize(set_id, n_attempts, rows, count, relaxed=False) -> pd.DataFrame:
    """Counts and rates (percent of all attempts) per view and map.

    The view 'relaxed' is the mean over the energy models of their counts and rates.
    """
    out = []
    for view in ("raw", *package.MODELS) if relaxed else ("raw",):
        for name in MAPS:
            group = rows[(rows["view"] == view) & (rows["map"] == name)]
            matched = int(group["matched"].sum())
            out.append(
                {
                    "set": set_id,
                    "count": count,
                    "view": view,
                    "map": name,
                    "n_attempts": n_attempts,
                    "sun_msun": len(group),
                    "matched": matched,
                    "kept": len(group) - matched,
                }
            )
    frame = pd.DataFrame(out)
    if relaxed:
        models = frame[frame["view"].isin(package.MODELS)]
        mean = models.groupby("map", sort=False)[["sun_msun", "matched", "kept"]].mean()
        mean = mean.reset_index().assign(
            set=set_id, count=count, view="relaxed", n_attempts=n_attempts
        )
        frame = pd.concat([frame, mean[frame.columns]], ignore_index=True)
    frame["sun_msun_pct"] = 100 * frame["sun_msun"] / n_attempts
    frame["subst_sun_msun_pct"] = 100 * frame["kept"] / n_attempts
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, help="samples package directory")
    parser.add_argument(
        "--index", required=True, help="index built by substitution_index"
    )
    parser.add_argument(
        "--out", required=True, help="summary CSV, one row per set, view and map"
    )
    parser.add_argument(
        "--sets", nargs="*", help="set ids (default: every set of SETS.csv)"
    )
    parser.add_argument("--count", choices=sorted(COUNTS), default="board")
    parser.add_argument("--relaxed", action="store_true", help="add the relaxed views")
    parser.add_argument(
        "--rows", help="per-attempt CSV: set, view, attempt, map, matched"
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.relaxed and args.count != "board":
        parser.error("the relaxed views exist only for the board count")
    check_pymatgen()
    index = SubstitutionIndex(args.index)
    summaries, all_rows = [], []
    for set_id in args.sets or package.set_ids(args.package):
        start = time.time()
        n_attempts, rows = substitution_set(
            args.package, set_id, index, args.count, args.relaxed, args.jobs
        )
        summaries.append(summarize(set_id, n_attempts, rows, args.count, args.relaxed))
        all_rows.append(rows.assign(set=set_id))
        print(f"{set_id}: {len(rows)} rows in {time.time() - start:.1f} s", flush=True)
    pd.concat(summaries, ignore_index=True).round(4).to_csv(args.out, index=False)
    if args.rows:
        rows = pd.concat(all_rows, ignore_index=True)
        rows[["set", "view", "attempt", "map", "matched"]].to_csv(
            args.rows, index=False
        )


if __name__ == "__main__":
    main()
