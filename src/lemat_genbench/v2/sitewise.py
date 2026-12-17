"""×-SUN+: site-wise decorations of known crystals.

A structure is a decoration of a reference when, ignoring species, both have the same arrangement (primitive cells of
integer size ratio up to 20, every site of the larger mapped one-to-one within ``stol`` 0.3, 5° angles, 10% lengths,
volume scaled) and exactly k* = N - sum_e min(n_e, n'_e) sites differ, each exchanging an element in surplus for one in
deficit along an easy-swap pair (``sun_variants.SWAP_PAIRS``: same group, or two trivalent rare earths). So Ce/Nd
on the La sites of LaN, or K on some Na sites of NaCl, decorate a known crystal; Cu on Ni sites, or S on O sites, do not.

- ``decoration_matches``: the LeMat-Bulk entry each structure decorates, and the swaps made, else None.
- ``decoration_unique``: which structures of a run decorate no structure kept before them, taken in a given order.

The candidates of a structure are the reference formulas its swaps can reach (Hall's condition on the surplus
elements), so the cost grows with how many entries share its elements' groups; a strong run takes CPU-hours.
"""

import signal
import threading
from collections import Counter, OrderedDict
from itertools import combinations
from math import lcm

import numpy as np
from pymatgen.analysis.structure_matcher import (
    OrderDisorderElementComparator,
    StructureMatcher,
)
from pymatgen.util.coord import pbc_shortest_vectors
from scipy.optimize import linear_sum_assignment

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.metrics.sun_variants import SWAP_PAIRS, SWAP_PARTNERS
from lemat_genbench.utils.logging import logger
from lemat_genbench.v2.cross import _SHARED, BATCH, _counts_of, _pool_map

PAIRS = frozenset(frozenset(p.split("-")) for p in " ".join(SWAP_PAIRS).split())
MAX_RATIO = 20  # largest primitive-cell size ratio compared
TIMEOUT = 120  # s per comparison; a few cells make the supercell search run for hours
CACHED = 500  # reduced references each worker keeps


def closed(elements):
    """``elements`` and their swap partners."""
    elements = set(elements)
    return elements.union(*(SWAP_PARTNERS.get(e, ()) for e in elements))


def feasible(g, r):
    """Whether formulas ``g`` and ``r`` (symbol -> count) meet at a common size with every element in surplus in
    ``g`` sent to elements in deficit along swap pairs (Hall's condition on the surplus elements)."""
    n = lcm(sum(g.values()), sum(r.values()))
    a = {e: c * n // sum(g.values()) for e, c in g.items()}
    b = {e: c * n // sum(r.values()) for e, c in r.items()}
    surplus = {e: c - b.get(e, 0) for e, c in a.items() if c > b.get(e, 0)}
    deficit = {e: c - a.get(e, 0) for e, c in b.items() if c > a.get(e, 0)}
    for k in range(1, len(surplus) + 1):
        for s in combinations(surplus, k):
            reach = set().union(*(SWAP_PARTNERS.get(e, set()) for e in s)) & deficit.keys()
            if sum(surplus[e] for e in s) > sum(deficit[e] for e in reach):
                return False
    return True


class _AnySite(OrderDisorderElementComparator):
    def get_hash(self, composition):
        return 1

    def are_equal(self, a, b):
        return True


class Decoration(StructureMatcher):
    """Species-blind matcher whose ``witness`` finds the site mapping that changes exactly k* sites along swap pairs."""

    def __init__(self):
        super().__init__(ltol=0.1, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=True,
                         allow_subset=False, comparator=_AnySite())

    def reduced(self, s):
        return self._get_reduced_structure(s, self._primitive_cell, True)

    def witness(self, hit, ref):
        """``{e→e': sites}`` swaps that make reduced ``hit`` a decoration of reduced ``ref`` (empty when they are the
        same material), else None."""
        big, small = max(len(hit), len(ref)), min(len(hit), len(ref))
        if big % small or big // small > MAX_RATIO:
            return None
        a, b, fu, expand = self._preprocess(hit, ref, skip_structure_reduction=True)
        u = [e.symbol for e in a.species for _ in range(fu if expand else 1)]
        v = [e.symbol for e in b.species for _ in range(1 if expand else fu)]
        n = len(u)
        if n != len(v):
            return None
        ix = np.arange(n)
        ca, cb = Counter(u), Counter(v)

        def penalty(i, j):
            if i == j:
                return 0
            if ca[i] <= cb[i] or cb[j] <= ca[j] or frozenset((i, j)) not in PAIRS:
                return np.inf
            return 1

        cost = np.array([[penalty(i, j) for j in v] for i in u], float)
        try:  # no assignment at all: some site has no allowed partner
            linear_sum_assignment(cost)
        except ValueError:
            return None
        mask, stol = np.isfinite(cost), self.stol
        for af, bf, lat, mat in self._get_supercells(a, b, fu, expand):
            small_s, large_s = (a, b) if expand else (b, a)
            lengths = np.linalg.norm(mat @ small_s.lattice.matrix, axis=1) / large_s.lattice.abc
            if max(lengths.max(), 1 / lengths.min()) - 1 >= self.ltol:
                continue
            factor = (n / lat.volume) ** (1 / 3)
            offsets = af - bf[0]  # anchor reference site 0 on every hit site
            vs = pbc_shortest_vectors(lat, af, (bf[None, :, :] + offsets[:, None, :]).reshape(-1, 3))
            vs = vs.reshape(n, len(offsets), n, 3).transpose(1, 0, 2, 3) * factor
            for vec in vs:
                ds = np.einsum("ijk,ijk->ij", vec, vec)
                if np.any(ds.min(axis=1) > 4 * stol**2 + 1e-10):
                    continue
                for cutoff in (stol, 2 * stol):
                    try:
                        _, j = linear_sum_assignment(np.where(mask & (ds <= cutoff**2 + 1e-12), cost * (n + 1) + ds, np.inf))
                    except ValueError:
                        continue
                    chosen = vec[ix, j]
                    shift = chosen.mean(0)
                    # The centroid minimises the RMS, not the max: move into the intersection of the stol balls.
                    if (cutoff > stol and np.linalg.norm(chosen - shift, axis=1).max() > stol
                            and np.linalg.norm(chosen[:, None] - chosen, axis=2).max() <= 2 * stol):
                        for _ in range(60):
                            delta = chosen - shift
                            dist = np.linalg.norm(delta, axis=1)
                            m = dist.argmax()
                            if dist[m] <= stol + 1e-12:
                                break
                            shift += delta[m] * (1 - stol / dist[m])
                    if cutoff == stol and np.linalg.norm(vec[ix, j] - shift, axis=1).max() > stol:
                        shift = 0
                    d2 = np.sum((vec - shift) ** 2, axis=2)
                    try:
                        _, j = linear_sum_assignment(np.where(mask & (d2 <= stol**2 + 1e-12), cost * (n + 1) + d2, np.inf))
                    except ValueError:
                        continue
                    swaps = Counter(f"{u[i]}→{v[y]}" for i, y in enumerate(j) if u[i] != v[y])
                    assert sum(swaps.values()) == n - sum((ca & cb).values())  # exactly k* sites changed
                    return dict(swaps)
        return None


DECORATION = Decoration()


def describe(swaps):
    """e.g. "Ce→La ×2, Nd→La"."""
    return ", ".join(f"{s} ×{c}" if c > 1 else s for s, c in sorted(swaps.items()))


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout


def _fit(a, b):
    """``witness`` of reduced a on reduced b, None, or "failed" (raised or ran over TIMEOUT)."""
    timed = threading.current_thread() is threading.main_thread()
    if timed:
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(TIMEOUT)
    try:
        return DECORATION.witness(a, b)
    except Exception:  # noqa: BLE001 - the matcher fails on some cells (and _Timeout); counted and logged
        return "failed"
    finally:
        if timed:
            signal.alarm(0)


def candidates(cross, structure):
    """Rows of the entries whose formula the structure's swaps can reach (``feasible``), at most MAX_RATIO times its
    primitive cell: its own system first, then the closest in size."""
    counts = _counts_of(structure)
    els, near = frozenset(counts), closed(counts)
    # Every candidate system holds each element or a partner: start from the element whose partners are rarest.
    seed = min(els, key=lambda e: sum(len(cross.holding.get(t, ())) for t in closed([e])))
    systems = {x for t in closed([seed]) for x in cross.holding.get(t, ()) if x <= near and els <= closed(x)}
    size = MAX_RATIO * len(DECORATION.reduced(structure))
    rows = [cross.rows[f] for x in sorted(systems, key=lambda x: (x != els, abs(len(x) - len(els)), sorted(x)))
            for f in cross.systems[x] if sum(c for _, c in f) <= size and feasible(counts, dict(f))]
    return np.concatenate(rows) if rows else np.array([], int)


def _against_references(task):
    """The first of ``rows`` the query decorates: (index, immutable_id, swaps, failed), with references read in
    batches and the last CACHED kept, reduced, as queries share many."""
    i, query, rows = task
    cross, cache = _SHARED["cross"], _SHARED.setdefault("sitewise_cache", OrderedDict())
    a, failed = DECORATION.reduced(query), 0
    for start in range(0, len(rows), BATCH):
        batch = rows[start : start + BATCH].tolist()
        missing = [r for r in batch if r not in cache]
        for r, item in zip(missing, cross.dataset.select(missing) if missing else ()):
            try:
                cache[r] = (DECORATION.reduced(lematbulk_item_to_structure(item)), item["immutable_id"])
            except Exception:  # noqa: BLE001 - counted as a failed comparison
                cache[r] = (None, item["immutable_id"])
        for r in batch:
            cache.move_to_end(r)
        while len(cache) > CACHED:
            cache.popitem(last=False)
        for r in batch:
            ref, ref_id = cache[r]
            w = "failed" if ref is None else _fit(a, ref)
            if w == "failed":
                failed += 1
            elif w is not None:
                return i, ref_id, w, failed
    return i, None, None, failed


def decoration_matches(structures, cross, jobs=1):
    """For each structure, ``(immutable_id, swaps)`` of a LeMat-Bulk entry it decorates, else None (also for None
    entries), and how many comparisons failed (counted as no match)."""
    tasks = [(i, s, rows) for i, s in enumerate(structures) if s is not None and len(rows := candidates(cross, s))]
    tasks.sort(key=lambda t: -len(t[2]))
    out, failed = [None] * len(structures), np.zeros(len(structures), int)
    for i, ref_id, w, f in _pool_map(_against_references, tasks, jobs, {"cross": cross}):
        out[i], failed[i] = ref_id and (ref_id, w), f
    if failed.any():
        logger.warning(f"×-SUN+: {failed.sum()} reference comparisons failed or timed out, counted as no match")
    return out, failed


def _against_earlier(task):
    i, earlier = task
    cells = _SHARED["cells"]
    found, failed = [], 0
    for j in earlier:
        w = _fit(cells[i], cells[j])
        if w == "failed":
            failed += 1
        elif w is not None:
            found.append(j)
    return i, found, failed


def decoration_unique(structures, order, jobs=1):
    """Boolean mask of the structures that decorate no structure kept before them, for each the first kept one it
    decorates (-1 if none), and how many of its comparisons failed (counted as no match). Structures are taken in
    ``order``; None entries are False."""
    order = [i for i in order if structures[i] is not None]
    counts = {i: _counts_of(structures[i]) for i in order}
    near = {i: closed(counts[i]) for i in order}
    tasks = []
    for k, i in enumerate(order):
        earlier = [j for j in order[:k] if set(counts[j]) <= near[i] and set(counts[i]) <= near[j]
                   and feasible(counts[i], counts[j])]
        if earlier:
            tasks.append((i, earlier))
    cells = {i: DECORATION.reduced(structures[i]) for i in {i for t in tasks for i in (t[0], *t[1])}}
    results = _pool_map(_against_earlier, sorted(tasks, key=lambda t: -len(t[1])), jobs, {"cells": cells})
    matches = {i: found for i, found, _ in results}
    failed = np.zeros(len(structures), int)
    for i, _, f in results:
        failed[i] = f
    if failed.any():
        logger.warning(f"×-SUN+: {failed.sum()} comparisons within the run failed or timed out, counted as no match")
    rank = {i: k for k, i in enumerate(order)}
    unique, kept_by = np.zeros(len(structures), bool), np.full(len(structures), -1)
    for i in order:
        kept_by[i] = min((j for j in matches.get(i, ()) if unique[j]), key=rank.get, default=-1)
        unique[i] = kept_by[i] < 0
    return unique, kept_by, failed
