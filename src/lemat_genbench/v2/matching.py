"""Fast structure matching for protocol v2 runs and LeMat-Bulk references.

Computes which structures in a run are the same material or share a prototype,
and which match a LeMat-Bulk entry directly or after an easy element swap:

- ``matching_pairs``: every matching index pair ``(i, j)`` with ``i < j`` inside a run.
- ``known_matches``: first ``ReferenceIndex`` entry matching each structure via ``same_material``.
- ``easy_swap_matches``: a ``ReferenceIndex`` entry matching each structure via ``easy_swap``.

Argument direction matters because ``same_material(a, b)`` disorders ``a`` (merging
interchangeable elements onto shared sites) and keeps ``b`` ordered. All functions
preserve this direction: ``same_material(generated, reference)`` against LeMat-Bulk
and ``same_material(later, earlier)`` inside a run. ``None`` entries are skipped and
never match anything.
"""

import multiprocessing
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from pymatgen.core import Element

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.fingerprinting.reference_index import (
    ReferenceIndex,
    _key_hash,
    match_key,
)
from lemat_genbench.metrics.sun_variants import (
    DISORDERED,
    ORDERED,
    SWAP,
    disorder,
    relabel,
    same_material,
    same_prototype,
    swap_relabellings,
)
from lemat_genbench.utils.logging import logger

_UNSET = object()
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


def _match_material(rq, fq, q, mixed_box, rr, fr, ordered=ORDERED):
    """Equivalent of ``same_material(q, r)`` (``easy_swap`` of a relabelled ``q`` with ``ordered=SWAP``) using
    pre-reduced cells and lazy disordering of ``q``."""
    if ordered.fit(rq, rr, skip_structure_reduction=True):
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
    idxs, queries, cand_rows, swap = task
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
                if swap:
                    ref.remove_oxidation_states()
                ref_cache.append(
                    (_reduce(ref), ref.composition.reduced_formula, item["immutable_id"])
                )
            rr, fr, imm_id = ref_cache[pos]
            try:
                if _match_material(rq, fq, q, mixed_box, rr, fr, SWAP if swap else ORDERED):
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


def _match_references(structures, index: ReferenceIndex, jobs=1, swap=False):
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
            raw_tasks.append((idxs, [queries[i] for i in idxs], rows, swap))

    if not raw_tasks:
        return out

    # Split large groups when there are fewer groups than workers so all workers stay busy.
    tasks = raw_tasks
    if jobs > 1 and len(raw_tasks) < jobs:
        tasks = []
        for idxs, qs, rows, _ in raw_tasks:
            if len(idxs) <= 1:
                tasks.append((idxs, qs, rows, swap))
            else:
                step = max(1, (len(idxs) + jobs - 1) // jobs)
                for start in range(0, len(idxs), step):
                    tasks.append(
                        (idxs[start : start + step], qs[start : start + step], rows, swap)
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
    return _match_references(structures, index, jobs=jobs)


def easy_swap_matches(structures, index: ReferenceIndex, jobs=1, batch=20_000):
    """For each structure, ``(immutable_id, relabelling)`` of an entry in ``index`` matching it via ``easy_swap``
    once its elements are exchanged as in ``relabelling`` (a dict, identities included), else None.

    Only the ``swap_relabellings`` whose composition some entry has are built (pruned as soon as no entry has all
    their elements, by the ``elements`` metadata or the site species), and they are matched as in ``easy_swap``
    in batches of ``batch``, skipping structures already matched. ``None`` entries return None. Structures
    without a composition key (``match_key``, e.g. mixed valence) are relabelled from their elements and matched
    against every candidate.
    """
    hashes = index.composition_hashes
    # An entry covers a relabelling if its elements or its site species include all the images.
    masks = index.metadata_masks[: index.row_count].copy()
    masks[index.disagreement_rows] |= index.disagreement_species_masks
    sets = np.unique(masks, axis=0)
    # Entries too large to hash match any relabelling with their element set.
    oversized = {
        frozenset(Element.from_Z(64 * h + b + 1).symbol for h in range(2) for b in range(64) if int(m[h]) >> b & 1)
        for m in masks[index._oversized_rows]
    }

    @lru_cache(maxsize=10_000)
    def cover(images):
        if not images:
            return np.arange(len(sets), dtype=np.int32)
        z = max(Element(e).Z for e in images)
        rows = cover(images - {Element.from_Z(z).symbol})
        return rows[(sets[rows, (z - 1) // 64] & np.uint64(1 << ((z - 1) % 64))) != 0]

    def keep(images):
        return len(cover(images)) > 0

    def known_compositions(s):
        key = match_key(s)
        for h in swap_relabellings(dict(key) if key else [e.symbol for e in s.composition], keep):
            if key is None or frozenset(h.values()) in oversized:
                yield h
                continue
            counts = Counter()
            for el, n in key:
                counts[h[el]] += n
            divisor = int(np.gcd.reduce(list(counts.values())))
            hashed = _key_hash(sorted((el, n // divisor) for el, n in counts.items()))
            pos = np.searchsorted(hashes, hashed)
            if pos < len(hashes) and hashes[pos] == hashed:
                yield h

    out, pending = [None] * len(structures), []

    def flush():
        hits = _match_references([s for *_, s in pending], index, jobs=jobs, swap=True)
        for (i, h, _), hit in zip(pending, hits):
            if out[i] is None and hit is not None:
                out[i] = (hit, h)
        pending.clear()

    for i, s in enumerate(structures):
        for h in () if s is None else known_compositions(s):
            if out[i] is not None:
                break
            pending.append((i, h, relabel(s, h)))
            if len(pending) >= batch:
                flush()
    flush()
    return out
