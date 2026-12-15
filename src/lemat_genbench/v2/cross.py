"""MatterGen2's cross-system novelty and uniqueness (×-SUN, MatterGen2 paper, Appendix C.2).

Plain novelty compares a structure with the LeMat-Bulk entries of its own formula. Cross-system novelty also compares
it with the entries of its chemical subsystems, its own system and its supersystems, once each structure's
interchangeable elements (``sun_variants.substitution_groups``: MatterGen's radius and electronegativity rule, with
cations and anions kept apart) are merged into one species with equal shares, whatever their ratio inside the group.
Two structures match when their merged groups pair one to one, each pair sharing an element and the same share of
atoms, and the merged cells fit (``DISORDERED``). So (Li,Na)CoO2 matches LiCoO2, and a Ni-doped LiCoO2 cell matches
both.

- ``cross_matches``: the LeMat-Bulk entry each structure matches this way, else None.
- ``cross_unique``: which structures of a run match no structure kept before them, taken in a given order.

References are compared only when their merged cells have the space group and primitive size of the query's at 0.1 Å
(``symmetry_key``), which ``CrossIndex`` stores for every entry. Computing it takes about 20 minutes on 20 cores for
LeMat-Bulk, so the keys are written to a cache file once.
"""

import hashlib
import re
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import spglib

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.metrics.sun_variants import DISORDERED, substitution_groups
from lemat_genbench.utils.logging import logger

KEY_VERSION = 1  # bump when the grouping rule or the symmetry key changes, so cached keys are rebuilt
SYMPREC = 0.1
_FORK = get_context("fork")
_REFS = {}  # row -> merged reference cell, inherited by forked workers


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
    out = defaultdict(float)
    for el, n in counts.items():
        out[of[el]] += n / total
    return tuple(sorted(((g, round(v, 6)) for g, v in out.items()), key=lambda x: (x[1], sorted(x[0]))))


def paired(a, b):
    """Whether two ``shares`` results pair up one to one, each pair with the same share and a shared element."""
    if len(a) != len(b):
        return False

    def assign(k, free):
        if k == len(a):
            return True
        group, share = a[k]
        return any(b[j][1] == share and group & b[j][0] and assign(k + 1, free - {j}) for j in free)

    return assign(0, frozenset(range(len(b))))


def merged(structure):
    """Copy of ``structure`` with each group of interchangeable elements on shared sites, in equal parts."""
    s = structure.copy().remove_oxidation_states()
    for g in set(families(frozenset(e.symbol for e in s.composition)).values()):
        if len(g) > 1:
            s.replace_species({e: {x: 1 / len(g) for x in sorted(g)} for e in g})
    return s


def symmetry_key(lattice, species, frac_coords):
    """(space group, primitive sites) at 0.1 Å once each group of interchangeable elements is one species; (0, 0)
    when spglib fails. Structures that match once merged share it."""
    of = families(frozenset(species))
    ids = {}
    numbers = [ids.setdefault(of[x], len(ids) + 1) for x in species]
    cell = (np.asarray(lattice, float).reshape(3, 3), np.asarray(frac_coords, float).reshape(-1, 3), numbers)
    try:
        data = spglib.get_symmetry_dataset(cell, symprec=SYMPREC)
        prim = spglib.find_primitive(cell, symprec=SYMPREC)
    except Exception:  # noqa: BLE001 - spglib fails on some cells
        return 0, 0
    return (int(data.number), len(prim[2])) if data is not None and prim is not None else (0, 0)


def _counts(species):
    c = defaultdict(int)
    for x in species:
        c[x] += 1
    d = int(np.gcd.reduce(list(c.values())))
    return {el: n // d for el, n in c.items()}


def _formula(counts):
    return "".join(f"{el}{n}" for el, n in sorted(counts.items()))


def _parse(formula):
    return {el: int(n) for el, n in re.findall(r"([A-Z][a-z]?)(\d+)", formula)}


def _structure_key(s):
    species = [x.symbol for x in s.species]
    return _formula(_counts(species)), symmetry_key(s.lattice.matrix, species, s.frac_coords)


def _reference_keys(batch):
    out = []
    for lattice, species, xyz in batch:
        lattice = np.asarray(lattice, float)
        frac = np.asarray(xyz, float).reshape(-1, 3) @ np.linalg.inv(lattice)
        out.append((_formula(_counts(species)), *symmetry_key(lattice, species, frac)))
    return out


class CrossIndex:
    """LeMat-Bulk entries bucketed by their merged groups' shares and their merged cell's ``symmetry_key``.

    ``index`` is the ``ReferenceIndex`` of plain novelty; the keys of its rows are read from ``cache_dir`` or
    computed with ``jobs`` processes and written there.
    """

    def __init__(self, index, cache_dir="./data", jobs=1):
        self.dataset, self.row_count = index.dataset, index.row_count
        tag = hashlib.sha256(f"{self.dataset._fingerprint}:{self.row_count}:{KEY_VERSION}".encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"cross_keys_{tag}.parquet"
        if path.exists():
            keys = pd.read_parquet(path)
        else:
            keys = self._compute(jobs)
            path.parent.mkdir(parents=True, exist_ok=True)
            keys.to_parquet(path)
        self.rows = defaultdict(list)  # (formula, space group, primitive sites) -> rows
        for r, k in enumerate(zip(keys.formula.tolist(), keys.sg.tolist(), keys.nprim.tolist())):
            self.rows[k].append(r)
        self.info = {f: shares(_parse(f)) for f in set(keys.formula.tolist())}
        # bucket (share signature, space group, primitive sites) -> element set -> formulas, and -> element -> sets
        self.index, self.holding = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(set))
        for f, sg, n in self.rows:
            g = self.info[f]
            bucket, els = (tuple(v for _, v in g), sg, n), frozenset(_parse(f))
            self.index[bucket][els].append(f)
            for e in els:
                self.holding[bucket][e].add(els)

    def _compute(self, jobs):
        logger.info(f"Computing cross-system keys of {self.row_count} reference rows; cached afterwards")
        columns = ["lattice_vectors", "species_at_sites", "cartesian_site_positions"]
        data = self.dataset.select(range(self.row_count)).select_columns(columns)
        out = []
        with _FORK.Pool(max(1, jobs)) as pool:
            for batch in data.with_format("arrow").iter(batch_size=65_536):
                cells = list(zip(*(batch[c].to_pylist() for c in columns)))
                chunks = [cells[i : i + 2000] for i in range(0, len(cells), 2000)]
                out += [k for part in pool.imap(_reference_keys, chunks) for k in part]
        return pd.DataFrame(out, columns=["formula", "sg", "nprim"])

    def candidates(self, structure):
        """Rows of the entries in a subsystem, the same system or a supersystem whose groups pair with the
        structure's and whose merged cell has its symmetry key, subsystems first."""
        formula, (sg, n) = _structure_key(structure)
        counts = _parse(formula)
        g = shares(counts)
        bucket, els = (tuple(v for _, v in g), sg, n), frozenset(counts)
        if bucket not in self.index:
            return []
        systems = {frozenset(x) for k in range(1, len(els) + 1) for x in combinations(sorted(els), k)}
        systems &= set(self.index[bucket])
        rarest = min(els, key=lambda e: len(self.holding[bucket].get(e, ())))
        systems |= {x for x in self.holding[bucket].get(rarest, ()) if els <= x}
        return [r for x in sorted(systems, key=len) for f in self.index[bucket][x] if paired(g, self.info[f])
                for r in self.rows[f, sg, n]]


def _match(task):
    i, query, rows = task
    for r in rows:
        try:
            if DISORDERED.fit(query, _REFS[r]):
                return i, r
        except Exception:  # noqa: BLE001 - the matcher fails on some cells
            continue
    return i, None


def cross_matches(structures, cross, jobs=1):
    """For each structure, ``immutable_id`` of a LeMat-Bulk entry it matches across systems, else None (also for
    None entries)."""
    tasks = [(i, merged(s), rows) for i, s in enumerate(structures) if s is not None and (rows := cross.candidates(s))]
    tasks.sort(key=lambda t: -len(t[2]))  # longest first
    need = sorted({r for *_, rows in tasks for r in rows})
    ids, out = {}, [None] * len(structures)
    try:
        for start in range(0, len(need), 10_000):
            part = need[start : start + 10_000]
            for r, item in zip(part, cross.dataset.select(part)):
                _REFS[r], ids[r] = merged(lematbulk_item_to_structure(item)), item["immutable_id"]
        if jobs > 1 and len(tasks) > 1:
            with _FORK.Pool(min(jobs, len(tasks))) as pool:
                found = list(pool.imap_unordered(_match, tasks, chunksize=1))
        else:
            found = map(_match, tasks)
        for i, r in found:
            out[i] = None if r is None else ids[r]
    finally:
        _REFS.clear()
    return out


def cross_unique(structures, order):
    """Boolean mask of the structures that match, across systems, no structure kept before them. Structures are
    taken in ``order`` (MatterGen2 takes the fewest elements first, then the lowest energy above hull, then the
    sampling order); None entries are False."""
    keyed = {}
    for i, s in enumerate(structures):
        if s is not None:
            formula, (sg, n) = _structure_key(s)
            g = shares(_parse(formula))
            keyed[i] = (tuple(v for _, v in g), sg, n), frozenset(_parse(formula)), g
    unique = np.zeros(len(structures), bool)
    kept = defaultdict(list)  # bucket -> kept indices
    cells = {}
    for i in order:
        if i not in keyed:
            continue
        bucket, els, g = keyed[i]
        for j in kept[bucket]:
            _, other, h = keyed[j]
            if (els <= other or other <= els) and paired(g, h):
                for k in (i, j):
                    if k not in cells:
                        cells[k] = merged(structures[k])
                try:
                    if DISORDERED.fit(cells[i], cells[j]):
                        break
                except Exception:  # noqa: BLE001
                    continue
        else:
            unique[i] = True
            kept[bucket].append(i)
    return unique

