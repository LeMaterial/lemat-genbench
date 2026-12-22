"""Unique prototypes: how many arrangements of atoms a run's hits have, whatever their elements.

Two hits share a prototype when ``fit_anonymous`` matches them in both argument orders, either as they are or once every
element is replaced by its column (``substitution.COLUMNS``), so a mix of rare earths on the sites of fcc is fcc. Hits
are taken in a random order: each joins the first earlier prototype it matches, or starts its own. As matching is not
transitive the count depends on the order, so it is the mean over ``ORDERS`` of them.
"""

from collections import defaultdict

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from lemat_genbench.v2.cross import _pool_map
from lemat_genbench.v2.substitution import column

ORDERS = 20
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, attempt_supercell=False)


def _reduced(structure, species):
    """The primitive cell and its element amounts, which must agree for two cells to match; None if it has none."""
    try:
        s = MATCHER._get_reduced_structure(Structure(structure.lattice, species, structure.frac_coords), True, True)
        return tuple(sorted(int(n) for n in s.composition.get_el_amt_dict().values())), s
    except Exception:  # noqa: BLE001 - spglib or Niggli reduction fails on some cells
        return None


def _forms(structure):
    species = [e.symbol for e in structure.species]
    columns = [column(e) for e in species]
    plain = _reduced(structure, species)
    return plain, plain if len(set(columns)) == len(set(species)) else _reduced(structure, columns)


def _fit(a, b):
    try:
        return bool(MATCHER.fit_anonymous(a, b, skip_structure_reduction=True)
                    and MATCHER.fit_anonymous(b, a, skip_structure_reduction=True))
    except Exception:  # noqa: BLE001 - taken as no match
        return False


def _count(structures):
    cells, known = [_forms(s) for s in structures], {}

    def same(form, a, b):
        key = form, min(a, b), max(a, b)
        if key not in known:
            known[key] = _fit(cells[key[1]][form][1], cells[key[2]][form][1])
        return known[key]

    rng, counts = np.random.default_rng(0), []
    for _ in range(ORDERS):
        prototypes, count = defaultdict(list), 0  # (form, amounts) -> the hit that started each prototype
        for i in rng.permutation(len(cells)).tolist():
            keys = [(form, cell[0]) for form, cell in enumerate(cells[i]) if cell]
            if not any(same(key[0], i, j) for key in keys for j in prototypes[key]):
                count += 1
                for key in keys:
                    prototypes[key].append(i)
        counts.append(count)
    return float(np.mean(counts))


def _task(task):
    i, structures = task
    return i, _count(structures)


def unique_prototypes(runs, jobs=1):
    """Number of unique prototypes in each list of structures of ``runs``, one process per list."""
    tasks = sorted(enumerate(runs), key=lambda t: -len(t[1]))
    counts = dict(_pool_map(_task, tasks, jobs, {}))
    return [counts[i] for i in range(len(runs))]
