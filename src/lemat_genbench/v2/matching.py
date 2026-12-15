"""Fast structure matching for protocol v2 runs and LeMat-Bulk references.

Computes which structures in a run are the same material or share a prototype,
and which match a LeMat-Bulk entry directly or after an easy element swap:

- ``matching_pairs``: every matching index pair ``(i, j)`` with ``i < j`` inside a run.
- ``known_matches``: first ``ReferenceIndex`` entry matching each structure via ``same_material``.
- ``easy_swap_matches``: first ``ReferenceIndex`` entry matching each structure via ``easy_swap``.

Argument direction matters because ``same_material(a, b)`` disorders ``a`` (merging
interchangeable elements onto shared sites) and keeps ``b`` ordered. All functions
preserve this direction: ``same_material(generated, reference)`` against LeMat-Bulk
and ``same_material(later, earlier)`` inside a run. ``None`` entries are skipped and
never match anything.
"""

import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.compute as pc
from pymatgen.core import Element

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.fingerprinting.reference_index import (
    _SITE_COUNT_LIMIT,
    ReferenceIndex,
    _encoded_column,
    _key_hash,
    _mix,
    match_key,
)
from lemat_genbench.metrics.sun_variants import (
    DISORDERED,
    ORDERED,
    disorder,
    family_labels,
    same_material,
    same_prototype,
)

_UNSET = object()
_EMPTY_ROWS = np.empty(0, dtype=np.int64)
_GROUP_KEY = {
    same_material: lambda s: s.composition.reduced_formula,
    same_prototype: lambda s: s.composition.anonymized_formula,
}
_WORKER_DATASET = None
# Fork, so workers inherit the reference index and skip re-importing the caller, whatever
# start method the scorer set (multi_mlip_preprocess sets "spawn" globally).
_FORK = multiprocessing.get_context("fork")


def _reduce(structure):
    return ORDERED._get_reduced_structure(structure)


def _match_material(rq, fq, q, mixed_box, rr, fr):
    """Equivalent of ``same_material(q, r)`` using pre-reduced cells and lazy disordering of ``q``."""
    if ORDERED.fit(rq, rr, skip_structure_reduction=True):
        return True
    if fq != fr:
        return False
    if mixed_box[0] is _UNSET:
        d = disorder(q)
        mixed_box[0] = None if d is None else _reduce(d)
    return mixed_box[0] is not None and DISORDERED.fit(
        mixed_box[0], rr, skip_structure_reduction=True
    )


def _pairs_worker(task):
    idxs, gs, same, start, stop = task
    out = []
    if same is same_material:
        red = [_reduce(s) for s in gs[:stop]]
        formulas = [s.composition.reduced_formula for s in gs[:stop]]
        for pos_j in range(start, stop):
            j, rj, fj, mixed_box = idxs[pos_j], red[pos_j], formulas[pos_j], [_UNSET]
            for pos_i in range(pos_j):
                if _match_material(
                    rj, fj, gs[pos_j], mixed_box, red[pos_i], formulas[pos_i]
                ):
                    out.append((idxs[pos_i], j))
    elif same is same_prototype:
        red = [_reduce(s) for s in gs[:stop]]
        for pos_j in range(start, stop):
            j, rj = idxs[pos_j], red[pos_j]
            for pos_i in range(pos_j):
                ri = red[pos_i]
                if ORDERED.fit_anonymous(
                    rj, ri, skip_structure_reduction=True
                ) and ORDERED.fit_anonymous(ri, rj, skip_structure_reduction=True):
                    out.append((idxs[pos_i], j))
    else:
        for pos_j in range(start, stop):
            j, sj = idxs[pos_j], gs[pos_j]
            for pos_i in range(pos_j):
                if same(sj, gs[pos_i]):
                    out.append((idxs[pos_i], j))
    return out


def matching_pairs(structures, same=same_material, jobs=1):
    """Return sorted index pairs ``(i, j)`` with ``i < j`` where ``same(structures[j], structures[i])``.

    Every matching pair is returned, not only matches against kept structures, because
    structure matching is not transitive and downstream scoring needs all earlier matches.
    Arguments are passed as ``same(later, earlier)`` because ``same_material(a, b)``
    disorders ``a``. ``None`` entries are skipped. Structures are grouped so only compatible
    pairs are compared: same reduced formula for ``same_material``, same anonymized formula
    for ``same_prototype``.
    """
    key_fn = _GROUP_KEY.get(same)
    groups = defaultdict(list)
    for i, s in enumerate(structures):
        if s is not None:
            groups[None if key_fn is None else key_fn(s)].append(i)

    tasks = []
    for idxs in groups.values():
        m = len(idxs)
        if m < 2:
            continue
        gs = [structures[i] for i in idxs]
        if jobs <= 1 or m <= 64:
            tasks.append((idxs, gs, same, 1, m))
        else:
            n_chunks = min(jobs * 2, m - 1)
            bounds = [
                max(1, int(round(m * (t / n_chunks) ** 0.5)))
                for t in range(n_chunks + 1)
            ]
            bounds[0], bounds[-1] = 1, m
            for start, stop in zip(bounds, bounds[1:]):
                if start < stop:
                    tasks.append((idxs, gs, same, start, stop))

    if not tasks:
        return []
    if jobs <= 1 or len(tasks) == 1:
        chunks = [_pairs_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=_FORK) as pool:
            chunks = list(pool.map(_pairs_worker, tasks))
    return sorted(pair for chunk in chunks for pair in chunk)


def _init_ref_worker(dataset):
    global _WORKER_DATASET
    _WORKER_DATASET = dataset


def _match_ref_group(task, dataset):
    idxs, queries, cand_rows, families = task
    q_red = [_reduce(q) for q in queries]
    q_formula = [q.composition.reduced_formula for q in queries]
    ref_cache = []
    results = []

    for k, idx in enumerate(idxs):
        rq, fq, q, mixed_box = q_red[k], q_formula[k], queries[k], [_UNSET]
        hit = None
        for pos, row in enumerate(cand_rows):
            if pos == len(ref_cache):
                item = dataset[int(row)]
                ref = lematbulk_item_to_structure(item)
                if families is not None:
                    ref = family_labels(ref, families)
                ref_cache.append(
                    (_reduce(ref), ref.composition.reduced_formula, item["immutable_id"])
                )
            rr, fr, imm_id = ref_cache[pos]
            if _match_material(rq, fq, q, mixed_box, rr, fr):
                hit = imm_id
                break
        results.append((idx, hit))
    return results


def _match_ref_worker(task):
    return _match_ref_group(task, _WORKER_DATASET)


def _family_lookup(index: ReferenceIndex, target_hashes, families):
    """Map family-relabeled composition hashes to sorted candidate row IDs in ``index``.

    Scans ``index.dataset``'s ``species_at_sites`` column once in Arrow batches without
    constructing structures.
    """
    remap = np.arange(128, dtype=np.int64)
    first = {el: family[0] for family in families for el in family}
    for el, rep in first.items():
        remap[Element(el).Z] = Element(rep).Z

    target = np.sort(np.unique(np.asarray(list(target_hashes), dtype=np.uint64)))
    by_hash = defaultdict(list)
    oversized = []
    if len(target) == 0:
        return {}, np.empty(0, dtype=np.int64)

    dataset = index.dataset.select(range(index.row_count)).select_columns(
        ["species_at_sites"]
    )
    offset = 0
    for batch in dataset.with_format("arrow").iter(batch_size=65_536):
        size = len(batch)
        site_counts = pc.list_value_length(batch["species_at_sites"]).to_numpy()
        oversized.extend(offset + np.flatnonzero(site_counts >= _SITE_COUNT_LIMIT))
        rows, codes = _encoded_column(batch["species_at_sites"])
        if len(rows):
            codes = remap[codes]
            pairs, counts = np.unique(rows * 128 + codes, return_counts=True)
            pair_rows, pair_codes = pairs // 128, pairs % 128
            starts = np.r_[0, np.flatnonzero(np.diff(pair_rows)) + 1]
            divisors = np.gcd.reduceat(counts, starts)
            reduced = counts // np.repeat(
                divisors, np.diff(np.r_[starts, len(pairs)])
            )
            row_ids = pair_rows[starts]
            row_hashes = np.add.reduceat(
                _mix(
                    reduced.astype(np.uint64) * np.uint64(128)
                    + pair_codes.astype(np.uint64)
                ),
                starts,
            )
            pos = np.searchsorted(target, row_hashes)
            matched = (pos < len(target)) & (
                target[np.minimum(pos, len(target) - 1)] == row_hashes
            )
            hit_pos = np.flatnonzero(matched)
            if len(hit_pos):
                hit_hashes = row_hashes[hit_pos]
                hit_rows = offset + row_ids[hit_pos]
                order = np.argsort(hit_hashes, kind="stable")
                sorted_h = hit_hashes[order]
                sorted_r = hit_rows[order]
                cuts = np.r_[0, np.flatnonzero(np.diff(sorted_h)) + 1, len(sorted_h)]
                for a, b in zip(cuts, cuts[1:]):
                    by_hash[int(sorted_h[a])].append(sorted_r[a:b])
        offset += size

    merged = {h: np.concatenate(chunks) for h, chunks in by_hash.items()}
    return merged, np.asarray(oversized, dtype=np.int64)


def _match_references(structures, index: ReferenceIndex, families=None, jobs=1):
    out = [None] * len(structures)
    valid = [(i, s) for i, s in enumerate(structures) if s is not None]
    if not valid or index.row_count == 0:
        return out

    if families is not None:
        families = [list(f) for f in families]
        queries = {i: family_labels(s, families) for i, s in valid}
    else:
        queries = {i: s for i, s in valid}

    by_key = defaultdict(list)
    unkeyed = []
    for i, q in queries.items():
        key = match_key(q)
        if key is None:
            unkeyed.append(i)
        else:
            by_key[key].append(i)

    raw_tasks = []
    if families is None:
        for idxs in by_key.values():
            rows = index.candidates(queries[idxs[0]])
            if len(rows):
                raw_tasks.append((idxs, [queries[i] for i in idxs], rows, None))
        for i in unkeyed:
            rows = index.candidates(queries[i])
            if len(rows):
                raw_tasks.append(([i], [queries[i]], rows, None))
    else:
        key_hashes = {key: int(_key_hash(key)) for key in by_key}
        by_hash, oversized = _family_lookup(index, key_hashes.values(), families)
        for key, idxs in by_key.items():
            rows = by_hash.get(key_hashes[key], _EMPTY_ROWS)
            if len(oversized):
                rows = np.union1d(rows, oversized)
            if len(rows):
                raw_tasks.append((idxs, [queries[i] for i in idxs], rows, families))
        if unkeyed:
            all_rows = np.arange(index.row_count, dtype=np.int64)
            raw_tasks.append(
                (unkeyed, [queries[i] for i in unkeyed], all_rows, families)
            )

    if not raw_tasks:
        return out

    # Split large groups when there are fewer groups than workers so all workers stay busy.
    tasks = raw_tasks
    if jobs > 1 and len(raw_tasks) < jobs:
        tasks = []
        for idxs, qs, rows, fam in raw_tasks:
            if len(idxs) <= 1:
                tasks.append((idxs, qs, rows, fam))
            else:
                step = max(1, (len(idxs) + jobs - 1) // jobs)
                for start in range(0, len(idxs), step):
                    tasks.append(
                        (idxs[start : start + step], qs[start : start + step], rows, fam)
                    )

    if jobs <= 1 or len(tasks) == 1:
        batches = [_match_ref_group(t, index.dataset) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(tasks)),
            mp_context=_FORK,
            initializer=_init_ref_worker,
            initargs=(index.dataset,),
        ) as pool:
            batches = list(pool.map(_match_ref_worker, tasks))

    for batch in batches:
        for idx, hit in batch:
            out[idx] = hit
    return out


def known_matches(structures, index: ReferenceIndex, jobs=1):
    """For each structure, ``immutable_id`` of the first entry in ``index`` matching it, else None.

    Uses ``same_material(generated, reference)`` (disordering the generated structure against
    the reference) and skips ``None`` entries.
    """
    return _match_references(structures, index, families=None, jobs=jobs)


def easy_swap_matches(structures, index: ReferenceIndex, families, jobs=1):
    """For each structure, ``immutable_id`` of the first entry in ``index`` matching via ``easy_swap``.

    Checks ``easy_swap(generated, reference, families)`` — i.e. ``same_material`` after replacing
    elements with the first of their swap family via ``family_labels`` (disordering the relabeled
    generated structure). Candidate rows are found once per call from ``index``'s composition
    column without constructing structures for entries that cannot match. ``None`` entries return
    ``None``.
    """
    return _match_references(structures, index, families=families, jobs=jobs)
