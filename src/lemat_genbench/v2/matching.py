"""Fast structure matching for protocol v2 runs and LeMat-Bulk references.

Computes which structures in a run are the same material, and which match a LeMat-Bulk entry:

- ``matching_pairs``: every matching index pair ``(i, j)`` with ``i < j`` inside a run.
- ``known_matches``: first ``ReferenceIndex`` entry matching each structure via ``same_material``.

Argument direction matters because ``same_material(a, b)`` disorders ``a`` (merging
interchangeable elements onto shared sites) and keeps ``b`` ordered. All functions
preserve this direction: ``same_material(generated, reference)`` against LeMat-Bulk
and ``same_material(later, earlier)`` inside a run. ``None`` entries are skipped and
never match anything.
"""

import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.fingerprinting.reference_index import (
    ReferenceIndex,
    match_key,
)
from lemat_genbench.metrics.sun_variants import (
    DISORDERED,
    ORDERED,
    disorder,
)
from lemat_genbench.utils.logging import logger

_UNSET = object()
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
    idxs, gs, start, stop = task
    out = []
    red = [_reduce(s) for s in gs[:stop]]
    formulas = [s.composition.reduced_formula for s in gs[:stop]]
    for pos_j in range(start, stop):
        mixed_box = [_UNSET]
        for pos_i in range(pos_j):
            if _match_material(red[pos_j], formulas[pos_j], gs[pos_j], mixed_box, red[pos_i], formulas[pos_i]):
                out.append((idxs[pos_i], idxs[pos_j]))
    return out


def matching_pairs(structures, jobs=1):
    """Return sorted index pairs ``(i, j)`` with ``i < j`` where ``same_material(structures[j], structures[i])``.

    Every matching pair is returned, not only matches against kept structures, because
    structure matching is not transitive and downstream scoring needs all earlier matches.
    ``None`` entries are skipped, and only structures of the same reduced formula are compared.
    """
    groups = defaultdict(list)
    for i, s in enumerate(structures):
        if s is not None:
            groups[s.composition.reduced_formula].append(i)

    tasks = []
    for idxs in groups.values():
        m = len(idxs)
        if m < 2:
            continue
        gs = [structures[i] for i in idxs]
        if jobs <= 1 or m <= 64:
            tasks.append((idxs, gs, 1, m))
        else:
            n_chunks = min(jobs * 2, m - 1)
            bounds = [
                max(1, int(round(m * (t / n_chunks) ** 0.5)))
                for t in range(n_chunks + 1)
            ]
            bounds[0], bounds[-1] = 1, m
            for start, stop in zip(bounds, bounds[1:]):
                if start < stop:
                    tasks.append((idxs, gs, start, stop))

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
    idxs, queries, cand_rows = task
    q_red = [_reduce(q) for q in queries]
    q_formula = [q.composition.reduced_formula for q in queries]
    ref_cache = []
    results = []
    failed = 0

    for k, idx in enumerate(idxs):
        rq, fq, q, mixed_box = q_red[k], q_formula[k], queries[k], [_UNSET]
        hit = None
        for pos, row in enumerate(cand_rows):
            if pos == len(ref_cache):
                item = dataset[int(row)]
                ref = lematbulk_item_to_structure(item)
                ref_cache.append(
                    (_reduce(ref), ref.composition.reduced_formula, item["immutable_id"])
                )
            rr, fr, imm_id = ref_cache[pos]
            try:
                if _match_material(rq, fq, q, mixed_box, rr, fr):
                    hit = imm_id
                    break
            except Exception:  # noqa: BLE001 - the matcher fails on some cells; logged, taken as no match
                failed += 1
        results.append((idx, hit))
    if failed:
        logger.warning(f"the matcher failed on {failed} reference comparisons, counted as no match")
    return results


def _match_ref_worker(task):
    return _match_ref_group(task, _WORKER_DATASET)


def known_matches(structures, index: ReferenceIndex, jobs=1):
    """For each structure, ``immutable_id`` of the first entry in ``index`` matching it, else None.

    Uses ``same_material(generated, reference)`` (disordering the generated structure against
    the reference) and skips ``None`` entries.
    """
    out = [None] * len(structures)
    valid = [(i, s) for i, s in enumerate(structures) if s is not None]
    if not valid or index.row_count == 0:
        return out

    queries = dict(valid)

    by_key = defaultdict(list)
    unkeyed = []
    for i, q in queries.items():
        key = match_key(q)
        if key is None:
            unkeyed.append(i)
        else:
            by_key[key].append(i)

    raw_tasks = []
    for idxs in [*by_key.values(), *([i] for i in unkeyed)]:
        rows = index.candidates(queries[idxs[0]])
        if len(rows):
            raw_tasks.append((idxs, [queries[i] for i in idxs], rows))

    if not raw_tasks:
        return out

    # Split large groups when there are fewer groups than workers so all workers stay busy.
    tasks = raw_tasks
    if jobs > 1 and len(raw_tasks) < jobs:
        tasks = []
        for idxs, qs, rows in raw_tasks:
            if len(idxs) <= 1:
                tasks.append((idxs, qs, rows))
            else:
                step = max(1, (len(idxs) + jobs - 1) // jobs)
                for start in range(0, len(idxs), step):
                    tasks.append(
                        (idxs[start : start + step], qs[start : start + step], rows)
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
