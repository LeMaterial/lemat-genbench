"""Substitution-free SUN (SF-SUN): hits that cannot be made from a known crystal by swapping elements.

A swap replaces an element by another of its column of the periodic table, or a rare earth by another. Hydrogen, the
noble gases and the actinides are never swapped. A hit is a substitution of a crystal when both are the same crystal
once every element is replaced by its column. That comparison ignores species: primitive cells of integer size ratio up
to 20, every site of the larger mapped one-to-one within ``stol`` 0.3, 5° angles, 10% lengths, volume scaled. So KBr
and Na3KCl4 on the rocksalt sites are substitutions of NaCl, and Cu on the Ni sites of NiO is not.

- ``substitution_matches``: the LeMat-Bulk entry each structure is a substitution of.
- ``substitution_unique``: which structures of a run are a substitution of none kept before them, in a given order.

Both also report two weaker matches, which are logged and never drop a hit:

- ``similar``: the same crystal only once columns with interchangeable elements (MatterGen's disorder rule) are merged.
- ``shuffle``: the same sites and column amounts, with the columns on different sites.

A structure is compared with every entry of the same column amounts, so a strong run takes CPU-days.
"""

import signal
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from pymatgen.analysis.structure_matcher import (
    OrderDisorderElementComparator,
    StructureMatcher,
)
from pymatgen.core import Element, Structure
from pymatgen.util.coord import pbc_shortest_vectors
from scipy.optimize import linear_sum_assignment

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.metrics.sun_variants import substitution_groups
from lemat_genbench.utils.logging import logger
from lemat_genbench.v2.cross import _FORK, _SHARED, _counts_of, _pool_map

LEVELS = ("swap", "similar", "shuffle")  # strictest first; only a swap drops a hit
MAX_RATIO = 20  # largest primitive-cell size ratio compared
TIMEOUT = 60  # s per comparison; a few cells make the supercell search run for hours
CHUNK = 64  # references, or earlier hits, compared per task
CACHED = 2000  # references each worker keeps


def _columns():
    """Element symbol -> the first element of its column, or Sc for the rare earths."""
    rare = "Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()
    out, first = dict.fromkeys(rare, "Sc"), {}
    for z in range(1, 87):
        e = Element.from_Z(z)
        if e.symbol not in out and e.group != 18 and e.symbol not in ("H", "Po", "At"):
            out[e.symbol] = first.setdefault(e.group, e.symbol)
    return out


COLUMNS = _columns()


def column(symbol):
    return COLUMNS.get(symbol, symbol)


def column_amounts(counts):
    """Smallest whole-number amounts of each column in a formula (symbol -> count); swaps never change them."""
    out = Counter()
    for symbol, n in counts.items():
        out[column(symbol)] += n
    divisor = int(np.gcd.reduce(list(out.values())))
    return tuple(sorted((c, n // divisor) for c, n in out.items()))


class _AnySite(OrderDisorderElementComparator):
    def get_hash(self, composition):
        return 1

    def are_equal(self, a, b):
        return True


class SiteMatcher(StructureMatcher):
    """Species-blind matcher; ``same_sites`` then asks every site to keep its element, or to swap it within its
    column where the two cells hold different amounts."""

    def __init__(self):
        super().__init__(ltol=0.1, stol=0.3, angle_tol=5, primitive_cell=True, scale=True, attempt_supercell=True,
                         allow_subset=False, comparator=_AnySite())

    def reduced(self, s):
        return self._get_reduced_structure(s, True, True)

    def same_sites(self, hit, ref):
        """Whether the sites of two ``reduced`` cells map onto each other, with as few swaps as their formulas need."""
        big, small = max(len(hit), len(ref)), min(len(hit), len(ref))
        if big % small or big // small > MAX_RATIO:
            return False
        a, b, fu, expand = self._preprocess(hit, ref, skip_structure_reduction=True)
        u = [e.symbol for e in a.species for _ in range(fu if expand else 1)]
        v = [e.symbol for e in b.species for _ in range(1 if expand else fu)]
        n = len(u)
        if n != len(v):
            return False
        ca, cb = Counter(u), Counter(v)
        allowed = {(i, j) for i in ca for j in cb
                   if i == j or (column(i) == column(j) and ca[i] > cb[i] and cb[j] > ca[j])}
        cost = np.array([[float(i != j) if (i, j) in allowed else np.inf for j in v] for i in u])
        try:  # no assignment at all: some site has no allowed partner
            linear_sum_assignment(cost)
        except ValueError:
            return False
        for af, bf, lattice, matrix in self._get_supercells(a, b, fu, expand):
            small_s, large_s = (a, b) if expand else (b, a)
            lengths = np.linalg.norm(matrix @ small_s.lattice.matrix, axis=1) / large_s.lattice.abc
            if max(lengths.max(), 1 / lengths.min()) - 1 >= self.ltol:
                continue
            offsets = af - bf[0]  # put reference site 0 on every hit site
            vectors = pbc_shortest_vectors(lattice, af, (bf[None, :, :] + offsets[:, None, :]).reshape(-1, 3))
            vectors = vectors.reshape(n, len(offsets), n, 3).transpose(1, 0, 2, 3) * (n / lattice.volume) ** (1 / 3)
            if any(self._aligned(vec, cost) for vec in vectors):
                return True
        return False

    def _aligned(self, vec, cost):
        """Whether some rigid shift puts every hit site within ``stol`` of its own allowed reference site, given the
        site-to-site vectors ``vec`` at one offset."""
        n, stol = len(vec), self.stol

        def assign(d2, cutoff):
            return linear_sum_assignment(np.where(d2 <= cutoff**2 + 1e-12, cost * (n + 1) + d2, np.inf))[1]

        d2 = np.einsum("ijk,ijk->ij", vec, vec)
        if np.any(d2.min(axis=1) > 4 * stol**2 + 1e-10):
            return False
        for cutoff in (stol, 2 * stol):
            try:
                chosen = vec[np.arange(n), assign(d2, cutoff)]
                shift = chosen.mean(0)
                far = np.linalg.norm(chosen - shift, axis=1).max() > stol
                if far and cutoff == stol:
                    shift = 0
                # The mean minimises the RMS, not the largest distance: move into the intersection of the stol balls.
                elif far and np.linalg.norm(chosen[:, None] - chosen, axis=2).max() <= 2 * stol:
                    for _ in range(60):
                        delta = chosen - shift
                        dist = np.linalg.norm(delta, axis=1)
                        m = dist.argmax()
                        if dist[m] <= stol + 1e-12:
                            break
                        shift += delta[m] * (1 - stol / dist[m])
                assign(np.sum((vec - shift) ** 2, axis=2), stol)
                return True
            except ValueError:  # no assignment within the cutoff
                continue
        return False


MATCHER = SiteMatcher()


class Cell:
    """A crystal reduced once per labelling of its elements, on first use."""

    def __init__(self, structure):
        self.structure, self._reduced = structure, {}

    def reduced(self, labels):
        """The primitive cell with each element replaced by ``labels`` (symbol -> symbol), others unchanged."""
        key = tuple(sorted(labels.items()))
        if key not in self._reduced:
            s = self.structure
            species = [labels.get(e.symbol, e.symbol) for e in s.species]
            self._reduced[key] = MATCHER.reduced(Structure(s.lattice, species, s.frac_coords))
        return self._reduced[key]


def _merged_columns(symbols):
    """Element -> column, joining the columns that hold interchangeable elements among ``symbols``."""
    joined = {column(e): column(e) for e in symbols}
    for group in substitution_groups(set(symbols)):
        together = {joined[column(e.symbol)] for e in group}
        joined = {c: min(together) if r in together else r for c, r in joined.items()}
    return {e: joined.get(c, c) for e, c in COLUMNS.items()} | {c: r for c, r in joined.items() if c not in COLUMNS}


def level(a, b):
    """Strictest of ``LEVELS`` at which cells ``a`` (the hit) and ``b``, of equal ``column_amounts``, match, or None."""
    def same(labels):
        return MATCHER.same_sites(a.reduced(labels), b.reduced(labels))

    # Two cells can reduce differently before and after the replacement, so both are tried.
    if same(COLUMNS) or same({}):
        return "swap"
    symbols = {e.symbol for s in (a.structure, b.structure) for e in s.species}
    if not same(dict.fromkeys(symbols, "Fe")):
        return None
    return "similar" if same(_merged_columns({e.symbol for e in a.structure.species})) else "shuffle"


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout


def _guarded(a, b):
    """``level`` of a and b(), or "failed" when it raised or ran over TIMEOUT."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(TIMEOUT)
    try:
        try:
            return level(a, b())
        finally:
            signal.alarm(0)
    except Exception:  # noqa: BLE001 - the matcher fails on some cells (and _Timeout); counted and logged
        return "failed"


def _against_references(task):
    """The first entry of ``rows`` at each level: (index, {level: immutable_id}, failed). Stops at a swap, here or in
    another chunk of the same structure."""
    i, structure, rows = task
    swapped, reference = _SHARED["swapped"], _SHARED["reference"]
    a, found, failed = Cell(structure), {}, 0
    for row in rows.tolist():
        if swapped[i]:
            break
        got = _guarded(a, lambda: reference(row)[0])
        if got == "failed":
            failed += 1
        elif got:
            found.setdefault(got, reference(row)[1])
            swapped[i] = got == "swap"
    return i, found, failed


def substitution_matches(structures, cross, jobs=1):
    """For each structure, ``{level: immutable_id}`` of the LeMat-Bulk entries it matches (empty for None entries), and
    how many comparisons failed (counted as no match). ``swap`` is there when it is a substitution of an entry; the
    weaker levels are complete only when it is not."""
    amounts = {i: column_amounts(_counts_of(s)) for i, s in enumerate(structures) if s is not None}
    rows = {a: [] for a in amounts.values()}
    for formula, at in cross.rows.items():
        a = column_amounts(dict(formula))
        if a in rows:
            rows[a].append(at)
    rows = {a: np.concatenate(at) for a, at in rows.items() if at}

    def load(row):
        item = cross.dataset[row]
        return Cell(lematbulk_item_to_structure(item)), item["immutable_id"]

    tasks = [(i, structures[i], rows[a][k : k + CHUNK])
             for i, a in amounts.items() if a in rows for k in range(0, len(rows[a]), CHUNK)]
    tasks.sort(key=lambda t: -len(t[1]))  # large cells first, as they are slow
    shared = {"reference": lru_cache(CACHED)(load), "swapped": _FORK.RawArray("b", max(1, len(structures)))}
    out, failed = [{} for _ in structures], np.zeros(len(structures), int)
    for i, found, f in _pool_map(_against_references, tasks, jobs, shared):
        out[i] = found | out[i]
        failed[i] += f
    if failed.any():
        logger.warning(f"SF-SUN: {failed.sum()} reference comparisons failed or timed out, counted as no match")
    return out, failed


def _against_earlier(task):
    i, earlier = task
    cells = _SHARED["cells"]
    levels = {j: _guarded(cells[i], lambda: cells[j]) for j in earlier}
    failed = sum(x == "failed" for x in levels.values())
    return i, {j: x for j, x in levels.items() if x and x != "failed"}, failed


def substitution_unique(structures, order, jobs=1):
    """Boolean mask of the structures that are a substitution of none kept before them; for each, the first kept one it
    is a substitution of (-1 if none) and the levels at which it matches kept ones; and how many of its comparisons
    failed (counted as no match). Structures are taken in ``order``; None entries are False."""
    order = [i for i in order if structures[i] is not None]
    alike, tasks = defaultdict(list), []
    for i in order:
        earlier = alike[column_amounts(_counts_of(structures[i]))]
        tasks += [(i, earlier[k : k + CHUNK]) for k in range(0, len(earlier), CHUNK)]
        earlier.append(i)
    tasks.sort(key=lambda t: -len(t[1]))
    matches, failed = defaultdict(dict), np.zeros(len(structures), int)
    for i, found, f in _pool_map(_against_earlier, tasks, jobs, {"cells": {i: Cell(structures[i]) for i in order}}):
        matches[i] |= found
        failed[i] += f
    if failed.any():
        logger.warning(f"SF-SUN: {failed.sum()} comparisons within the run failed or timed out, counted as no match")
    rank = {i: k for k, i in enumerate(order)}
    unique, kept_by = np.zeros(len(structures), bool), np.full(len(structures), -1)
    levels = [set() for _ in structures]
    for i in order:
        kept = {j: x for j, x in matches[i].items() if unique[j]}
        levels[i] = set(kept.values())
        kept_by[i] = min((j for j, x in kept.items() if x == "swap"), key=rank.get, default=-1)
        unique[i] = kept_by[i] < 0
    return unique, kept_by, levels, failed
