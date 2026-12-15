"""Prototype yield and structure types among 400 SUN/MSUN structures, relaxed view.

    python -m lemat_genbench.hacking.prototypes --package DIR [--sets ID ...]
        [--count board|lemat] [--jobs N] --out FILE.csv

A prototype is a geometry without its element labels. Two SUN/MSUN structures share
one when ``StructureMatcher.fit_anonymous`` matches them in both argument orders
(ltol 0.2, stol 0.3, angle_tol 5, primitive cells, volume scaling, no supercell
search). Types are the connected groups of such direct matches. Per energy model
of the relaxed view, with N attempts, m SUN/MSUN structures, K matching pairs and
G types of sizes n_t:

    prototype yield  = 100 * G / N                       (% of attempts)
    types among 400  = sum_t [1 - C(m - n_t, 400) / C(m, 400)]   (m >= 400)
    pairs per 400    = C(400, 2) * K / C(m, 2)           (m >= 2)

The set value is the mean over the energy models. Pairs are only compared within
blocks of equal anonymous reduced composition (sorted element multiplicities) and
equal primitive site count; both are necessary for a match, so no match is lost.
"""

import argparse
import math
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher

from lemat_genbench.fingerprinting.reference_index import match_key
from lemat_genbench.hacking import package
from lemat_genbench.rarefaction import subset_moments

BUDGET = 400
CHUNK = 2000  # candidate pairs per worker task
COUNTS = ("board", "lemat")
_structures = None  # reduced structures, inherited by forked workers


def matcher() -> StructureMatcher:
    return StructureMatcher(
        ltol=0.2,
        stol=0.3,
        angle_tol=5,
        primitive_cell=True,
        scale=True,
        attempt_supercell=False,
        allow_subset=False,
    )


def reduce_structure(structure):
    """Niggli-reduced primitive cell, exactly as the matcher prepares its inputs."""
    return StructureMatcher._get_reduced_structure(
        structure, primitive_cell=True, niggli=True
    )


def prototype_key(reduced):
    """(sorted reduced element multiplicities, site count), or None when the
    composition is not a plain integer one (then it is compared with every hit)."""
    key = match_key(reduced)
    if key is None:
        return None
    return tuple(sorted(count for _, count in key)), len(reduced)


def candidate_pairs(keys):
    """Unordered position pairs (a < b) that can match: equal keys, or a None key."""
    blocks = defaultdict(list)
    for position, key in enumerate(keys):
        blocks[key].append(position)
    wild = set(blocks.pop(None, []))
    pairs = [pair for members in blocks.values() for pair in combinations(members, 2)]
    pairs += [
        (min(w, other), max(w, other))
        for w in wild
        for other in range(len(keys))
        if other != w and (other not in wild or other > w)
    ]
    return sorted(pairs)


def _reduce(structure):
    try:
        return reduce_structure(structure)
    except Exception:  # noqa: BLE001 - counted and reported by the caller
        return None


def _match_chunk(pairs):
    """(a, b, reverse matches) of each pair whose forward fit matches; errors."""
    sm = matcher()
    found, errors = [], 0
    for a, b in pairs:
        x, y = _structures[a], _structures[b]
        try:
            if sm.fit_anonymous(x, y, skip_structure_reduction=True):
                reverse = sm.fit_anonymous(y, x, skip_structure_reduction=True)
                found.append((a, b, bool(reverse)))
        except Exception:  # noqa: BLE001 - counted, no match
            errors += 1
    return found, errors


def prototype_pairs(structures, jobs=1):
    """Match every candidate pair of ``structures`` (a list).

    Returns a dict: ``edges`` (a, b) matching in both orders, ``one_direction``
    (a, b) matching only with the earlier structure first, ``n_candidate_pairs``,
    ``n_errors`` (comparisons that raised; counted as no match) and
    ``n_prepare_failed`` (structures whose primitive cell could not be found;
    they stay single types).
    """
    global _structures
    context = mp.get_context("fork")
    if jobs > 1 and len(structures) > 1:
        with context.Pool(jobs) as pool:
            reduced = pool.map(_reduce, structures, chunksize=16)
    else:
        reduced = [_reduce(s) for s in structures]
    keys = [None if r is None else prototype_key(r) for r in reduced]
    failed = {i for i, r in enumerate(reduced) if r is None}
    pairs = [p for p in candidate_pairs(keys) if not failed & set(p)]
    chunks = [pairs[i : i + CHUNK] for i in range(0, len(pairs), CHUNK)]
    _structures = reduced
    try:
        if jobs > 1 and len(chunks) > 1:
            with context.Pool(jobs) as pool:
                results = pool.map(_match_chunk, chunks, chunksize=1)
        else:
            results = [_match_chunk(chunk) for chunk in chunks]
    finally:
        _structures = None
    found = sorted(f for chunk, _ in results for f in chunk)
    return {
        "edges": [(a, b) for a, b, reverse in found if reverse],
        "one_direction": [(a, b) for a, b, reverse in found if not reverse],
        "n_candidate_pairs": len(pairs),
        "n_errors": sum(e for _, e in results),
        "n_prepare_failed": len(failed),
    }


def type_labels(n_hits, edges):
    """Type label (the smallest member) of each hit 0 .. n_hits - 1: the connected
    groups of ``edges``."""
    parent = list(range(n_hits))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return [find(x) for x in range(n_hits)]


def types_among(n_hits, edges, budget=BUDGET):
    """Expected number of types in a uniform random subset of ``budget`` hits,
    with the types of the full set fixed; NaN when n_hits < budget.

    Each hit is an item blocked by the earlier hits of its type, so the kept
    items of a subset are its first member of each type present.
    """
    if n_hits < budget:
        return math.nan
    earlier = defaultdict(list)
    items = []
    for x, label in enumerate(type_labels(n_hits, edges)):
        items.append((x, tuple(earlier[label])))
        earlier[label].append(x)
    return subset_moments(n_hits, items, [budget])[0][0]


def prototype_stats(n_attempts, n_hits, edges, budget=BUDGET):
    """The metric values of one view from its hit count and matching pairs."""
    sizes = list(Counter(type_labels(n_hits, edges)).values())
    n_types, n_pairs = len(sizes), len(edges)
    scale = math.comb(budget, 2)
    per_budget = se = math.nan
    if n_hits >= 2:
        per_budget = scale * n_pairs / math.comb(n_hits, 2)
    if n_hits >= 3:
        # Leave one hit out: a hit with d pairs leaves K - d pairs among C(m-1, 2).
        degree = Counter(x for pair in edges for x in pair)
        loo = np.array(
            [(n_pairs - degree[x]) / math.comb(n_hits - 1, 2) for x in range(n_hits)]
        )
        se = scale * math.sqrt((n_hits - 1) / n_hits * ((loo - loo.mean()) ** 2).sum())
    return {
        "n_attempts": n_attempts,
        "n_hits": n_hits,
        "n_types": n_types,
        "n_pairs": n_pairs,
        "prototype_yield_pct": 100 * n_types / n_attempts if n_attempts else math.nan,
        "types_per_hit": n_types / n_hits if n_hits else math.nan,
        "types_among_400": types_among(n_hits, edges, budget),
        "pairs_per_400": per_budget,
        "pairs_per_400_se": se,
        "largest_type": max(sizes, default=0),
    }


def hit_mask(table, model, count):
    """SUN or MSUN attempts of one energy model's relaxed view (board count), or
    of the inherited LeMat flags on the submitted geometry (lemat count)."""
    if count == "board":
        columns = [f"relaxed_sun_{model}", f"relaxed_msun_{model}"]
    elif count == "lemat":
        columns = ["sun", "msun"]
    else:
        raise ValueError(f"count must be one of {COUNTS}")
    first, second = (table[c].astype("boolean").fillna(False) for c in columns)
    return (first | second).to_numpy(bool)


def set_prototypes(root, set_id, count="board", jobs=1):
    """One row per energy model and one ``mean`` row for a set of the package.

    The geometry is each energy model's relaxed endpoint. With ``count="lemat"``
    a hit without an endpoint of that model is left out of that model's m and
    counted in ``n_hits_without_endpoint``; N stays all attempts.
    """
    columns = [f"relaxed_{f}_{m}" for f in ("sun", "msun") for m in package.MODELS]
    table = package.per_attempt(
        root, set_id, columns=["attempt_index", *columns, "sun", "msun"]
    )
    rows = []
    for model in package.MODELS:
        start = time.perf_counter()
        attempts = np.flatnonzero(hit_mask(table, model, count))
        endpoints = package.relaxed_structures(root, set_id, model)
        kept = [int(a) for a in attempts if int(a) in endpoints]
        found = prototype_pairs([endpoints[a] for a in kept], jobs=jobs)
        rows.append(
            {
                "set": set_id,
                "model": model,
                "count": count,
                **prototype_stats(len(table), len(kept), found["edges"]),
                "n_pairs_one_direction": len(found["one_direction"]),
                "n_hits_without_endpoint": len(attempts) - len(kept),
                "n_candidate_pairs": found["n_candidate_pairs"],
                "n_errors": found["n_errors"],
                "n_prepare_failed": found["n_prepare_failed"],
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
    frame = pd.DataFrame(rows)
    mean = frame.mean(numeric_only=True, skipna=False).to_dict()
    mean.update(
        set=set_id,
        model="mean",
        count=count,
        n_attempts=len(table),
        seconds=float(frame["seconds"].sum()),
    )
    return [*rows, mean]


def set_types(root, set_id, view, swaps=(), jobs=1):
    """Type of each SUN/MSUN attempt of one view, named by its smallest attempt index.

    ``view`` is "raw" (submitted structures, board flags) or an energy model (its
    relaxed endpoints). Attempts in ``swaps``, the substitution matches of the same
    view, leave first, so a type never links two structures through a swap. Counted
    once, each member of a type of n keeps 1/n of its credit, so each non-swap
    prototype counts once.
    """
    flags = (
        ("raw_sun", "raw_msun")
        if view == "raw"
        else (f"relaxed_sun_{view}", f"relaxed_msun_{view}")
    )
    table = package.per_attempt(root, set_id, columns=["attempt_index", *flags])
    hits = package.flag(table, flags[0]) | package.flag(table, flags[1])
    if view == "raw":
        structures = package.raw_structures(root, set_id)
    else:
        structures = package.relaxed_structures(root, set_id, view)
    attempts = [int(a) for a in np.flatnonzero(hits) if int(a) not in swaps]
    edges = prototype_pairs([structures[a] for a in attempts], jobs=jobs)["edges"]
    labels = type_labels(len(attempts), edges)
    return {a: attempts[t] for a, t in zip(attempts, labels)}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m lemat_genbench.hacking.prototypes",
        description="Prototype yield, types among 400 and same-type pairs per 400 "
        "of the SUN/MSUN structures of each relaxed view.",
    )
    parser.add_argument("--package", required=True, help="samples package directory")
    parser.add_argument("--sets", nargs="+", help="set ids (default: every set)")
    parser.add_argument("--count", choices=COUNTS, default="board")
    parser.add_argument("--jobs", type=int, default=1, help="CPU worker processes")
    parser.add_argument("--out", required=True, help="CSV to write")
    args = parser.parse_args(argv)
    sets = args.sets or package.set_ids(args.package)
    rows = []
    for set_id in sets:
        rows += set_prototypes(args.package, set_id, args.count, args.jobs)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"{set_id}: {rows[-1]['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
