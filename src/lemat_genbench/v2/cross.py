"""MatterGen2's cross-system novelty and uniqueness (×-SUN, MatterGen2 paper, Appendix C.2).

Plain novelty compares a structure with the LeMat-Bulk entries of its own formula. Cross-system novelty also compares
it with the entries of its chemical subsystems, its own system and its supersystems, once each structure's
interchangeable elements (``sun_variants.substitution_groups``: MatterGen's radius and electronegativity rule, with
cations and anions kept apart) are merged into one species with equal shares, whatever their ratio inside the group.
Two structures match when every merged group of one lies in a distinct group of the other with the same share of
atoms, and the merged cells fit (``DISORDERED``). So (Li,Na)CoO2 matches LiCoO2. MatterGen2 fits with a length
tolerance of 0.2; ``DISORDERED`` uses 0.1, as all GenBench matchers do.

- ``cross_matches``: the LeMat-Bulk entry each structure matches this way, else None.
- ``cross_unique``: which structures of a run match no structure kept before them, taken in a given order.

Every reference whose groups pair with the structure's is fitted, so a strong run takes about 12 CPU-hours.
"""

from collections import OrderedDict, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.metrics.sun_variants import DISORDERED, substitution_groups
from lemat_genbench.utils.logging import logger

_FORK = get_context("fork")
_SHARED = {}  # what forked workers read: the CrossIndex, or the merged cells of a run
BATCH = 256  # references read from the dataset at once
CACHED = 2000  # merged references each worker keeps
SUBSETS_UP_TO = 12  # elements up to which candidates enumerates the subsystems; beyond, it scans every system


@lru_cache(maxsize=None)
def families(elements):
    """Element symbol -> its group of interchangeable elements (a frozenset of symbols) for one element set."""
    groups = [frozenset(e.symbol for e in g) for g in substitution_groups(elements)]
    of = {e: g for g in groups for e in g}
    return {e: of.get(e, frozenset([e])) for e in elements}


def shares(counts):
    """Each group's share of the atoms, as ``(group, share)`` pairs sorted by share; ``counts`` maps symbol -> count."""
    of = families(frozenset(counts))
    total = sum(counts.values())
    out = defaultdict(Fraction)
    for el, n in counts.items():
        out[of[el]] += Fraction(n, total)
    return tuple(sorted(out.items(), key=lambda x: (x[1], sorted(x[0]))))


def paired(a, b):
    """Whether every group of one ``shares`` result lies in a distinct group of the other with the same share."""
    if len(a) != len(b):
        return False

    def assign(a, b, k, free):
        if k == len(a):
            return True
        group, share = a[k]
        return any(b[j][1] == share and group <= b[j][0] and assign(a, b, k + 1, free - {j}) for j in free)

    free = frozenset(range(len(b)))
    return assign(a, b, 0, free) or assign(b, a, 0, free)


def merged(structure):
    """Copy of ``structure`` with each group of interchangeable elements on shared sites, in equal parts."""
    s = structure.copy().remove_oxidation_states()
    for g in set(families(frozenset(e.symbol for e in s.composition)).values()):
        if len(g) > 1:
            s.replace_species({e: {x: 1 / len(g) for x in sorted(g)} for e in g})
    return s


def _counts(species):
    c = defaultdict(int)
    for x in species:
        c[x] += 1
    d = int(np.gcd.reduce(list(c.values())))
    return {el: n // d for el, n in sorted(c.items())}


def _counts_of(structure):
    return _counts(x.symbol for x in structure.species)


def _shares_of(structure):
    return shares(_counts_of(structure))


def _nested(a, b):
    return a <= b or b <= a


class CrossIndex:
    """LeMat-Bulk rows by reduced formula and element set; ``index`` is the ``ReferenceIndex`` of plain novelty."""

    def __init__(self, index):
        self.dataset = index.dataset
        formulas = []
        data = self.dataset.select(range(index.row_count)).select_columns(["species_at_sites"])
        for batch in data.with_format("arrow").iter(batch_size=65_536):
            formulas += [tuple(_counts(sp).items()) for sp in batch["species_at_sites"].to_pylist()]
        self.rows = pd.Series(range(len(formulas))).groupby(pd.Series(formulas)).indices  # formula -> rows
        self.systems, self.holding = defaultdict(list), defaultdict(set)  # element set -> formulas; element -> sets
        for f in self.rows:
            els = frozenset(e for e, _ in f)
            self.systems[els].append(f)
            for e in els:
                self.holding[e].add(els)
        self._shares = lru_cache(maxsize=None)(lambda f: shares(dict(f)))

    def candidates(self, structure):
        """Rows of the entries in a subsystem, the same system or a supersystem whose groups pair with the
        structure's: the same system first, then the closest in size."""
        counts = _counts_of(structure)
        g, els = shares(counts), frozenset(counts)
        if len(els) <= SUBSETS_UP_TO:
            systems = {frozenset(x) for k in range(1, len(els) + 1) for x in combinations(sorted(els), k)} & self.systems.keys()
        else:  # 2^n subsets would not fit: scan the systems instead
            systems = {x for x in self.systems if x <= els}
        rarest = min(els, key=lambda e: len(self.holding.get(e, ())))
        systems |= {x for x in self.holding.get(rarest, ()) if els <= x}
        rows = [self.rows[f] for x in sorted(systems, key=lambda x: (abs(len(x) - len(els)), sorted(x)))
                for f in self.systems[x] if paired(g, self._shares(f))]
        return np.concatenate(rows) if rows else np.array([], int)


def _match(task):
    """The first of ``rows`` whose merged reference fits the merged query, else None; references are read in
    batches and the last CACHED kept, as queries share many."""
    i, query, rows = task
    failed = 0
    cross, cache = _SHARED["cross"], _SHARED.setdefault("cache", OrderedDict())
    for start in range(0, len(rows), BATCH):
        batch = rows[start : start + BATCH].tolist()
        refs = {r: cache[r] for r in batch if r in cache}
        for r in refs:
            cache.move_to_end(r)
        missing = [r for r in batch if r not in refs]
        for r, item in zip(missing, cross.dataset.select(missing) if missing else ()):
            refs[r] = cache[r] = (merged(lematbulk_item_to_structure(item)), item["immutable_id"])
        while len(cache) > CACHED:
            cache.popitem(last=False)
        for r in batch:
            try:
                if DISORDERED.fit(query, refs[r][0]):
                    return i, refs[r][1], failed
            except Exception:  # noqa: BLE001 - the matcher fails on some cells; counted and logged
                failed += 1
    return i, None, failed


def _one_thread():
    """Keep each worker on one core: numpy's BLAS and Arrow otherwise start a thread per core in every worker."""
    threadpool_limits(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _pool_map(fn, tasks, jobs, shared):
    """``fn`` over ``tasks``, in forked workers that see ``shared``; longest tasks first."""
    _SHARED.clear()
    _SHARED.update(shared)
    try:
        if jobs <= 1 or len(tasks) < 2:
            return [fn(t) for t in tasks]
        with _FORK.Pool(min(jobs, len(tasks)), _one_thread) as pool:
            return list(pool.imap_unordered(fn, tasks, chunksize=1))
    finally:
        _SHARED.clear()


def cross_matches(structures, cross, jobs=1):
    """For each structure, ``immutable_id`` of a LeMat-Bulk entry it matches across systems, else None (also for
    None entries), and how many comparisons raised (counted as no match)."""
    tasks = [(i, merged(s), rows) for i, s in enumerate(structures) if s is not None and len(rows := cross.candidates(s))]
    tasks.sort(key=lambda t: -len(t[2]))
    out, failed = [None] * len(structures), np.zeros(len(structures), int)
    for i, ref_id, f in _pool_map(_match, tasks, jobs, {"cross": cross}):
        out[i], failed[i] = ref_id, f
    if failed.any():
        logger.warning(f"×-SUN: the matcher failed on {failed.sum()} reference comparisons, counted as no match")
    return out, failed


def _earlier_matches(task):
    i, earlier = task
    cells = _SHARED["cells"]
    found, failed = [], 0
    for j in earlier:
        try:
            if DISORDERED.fit(cells[i], cells[j]):
                found.append(j)
        except Exception:  # noqa: BLE001 - counted and logged
            failed += 1
    return i, found, failed


def cross_unique(structures, order, jobs=1):
    """Boolean mask of the structures that match, across systems, no structure kept before them, for each
    structure the first kept one it matches (-1 if none), and how many of its comparisons raised (counted as no
    match). Structures are taken in ``order`` (MatterGen2 takes the
    fewest elements first, then the lowest energy above hull, then the sampling order); None entries are False."""
    order = [i for i in order if structures[i] is not None]
    info = {i: (_shares_of(structures[i]), frozenset(_counts_of(structures[i]))) for i in order}
    tasks = []
    for k, i in enumerate(order):
        g, els = info[i]
        earlier = [j for j in order[:k] if _nested(els, info[j][1]) and paired(g, info[j][0])]
        if earlier:
            tasks.append((i, earlier))
    cells = {i: merged(structures[i]) for i in {i for t in tasks for i in (t[0], *t[1])}}
    results = _pool_map(_earlier_matches, sorted(tasks, key=lambda t: -len(t[1])), jobs, {"cells": cells})
    matches = {i: found for i, found, _ in results}
    failed = np.zeros(len(structures), int)
    for i, _, f in results:
        failed[i] = f
    if failed.any():
        logger.warning(f"×-SUN: the matcher failed on {failed.sum()} comparisons within the run, counted as no match")
    rank = {i: k for k, i in enumerate(order)}
    unique, kept_by = np.zeros(len(structures), bool), np.full(len(structures), -1)
    for i in order:
        kept_by[i] = min((j for j in matches.get(i, ()) if unique[j]), key=rank.get, default=-1)
        unique[i] = kept_by[i] < 0
    return unique, kept_by, failed
