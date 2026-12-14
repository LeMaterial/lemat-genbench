"""SUN variants proposed in the literature, computed from per-structure benchmark records.

Plain functions over arrays and pymatgen objects, so any run's records can be rescored
without rerunning the MLIPs:

- ``sun_mask``: stable -> unique within the stable set -> novel, as in ``SUNMetric``.
- ``continuous_stability``: cS of Negishi, Park, Mastej & Walsh, MLST 7, 035064 (2026).
- ``soft_stability``: the same idea with a width matched to MLIP error, Phi(-E_hull / sigma).
- ``Hull.e_above_hull(..., with_generated=True)``: hull that also contains the run's own
  entries, so generated phases compete with each other (GNoME; Szymanski & Bartel,
  Mater. Horiz. 12, 8000 (2025)).
- ``Hull.density``: near-hull reference phases in a chemical system, for the sparse-hull
  tier of Prakash et al., arXiv:2610.03880.
- ``symmetry_labels``: space group, element-agnostic Wyckoff template (Kazeev et al.,
  ICML 2025) and a per-element Wyckoff prototype.
- ``same_material``: the benchmark's structure matcher, with MatterGen's rule for disorder
  (Zeni et al., Nature 2025): orderings of interchangeable elements are one material.
- ``easy_swap``, ``same_prototype``: wider matches, for credit that is easy to farm: a known crystal
  with elements exchanged within a chemical family, and the same geometry whatever the elements.
"""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import spglib
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.analysis.structure_matcher import (
    OrderDisorderElementComparator,
    StructureMatcher,
)
from pymatgen.core import Composition, Element, Structure
from scipy.special import ndtr

MLIPS = ("orb", "mace", "uma")
CS_TAU = (
    0.4289  # eV/atom, 99.9th percentile of the MP-20 test-set E_hull (Negishi et al.)
)
SOFT_SIGMA = 0.03  # eV/atom, about the MLIPs' E_hull error against DFT
SPARSE_HULL = 12  # fewer near-hull reference phases than this is the "sparse" tier (Prakash et al.)
# eV/atom: further below the hull is an MLIP or reference failure (Prakash et al.)
IMPLAUSIBLE = -0.1
# eV/atom, about 3 SOFT_SIGMA: MLIPs that disagree by more leave stability open
MAX_SPREAD = 0.1


def sun_mask(stable, matches, novel):
    """SUNMetric's order: stable, then unique within the stable set, then novel.

    ``matches[i]`` holds the indices j < i whose structure matches structure i; i is unique
    when none of them is stable, as in ``SUNMetric._compute_uniqueness_within_set``.
    ``stable`` may also be a soft weight in [0, 1]: each structure then keeps only what it
    adds over its earlier matches, so a group of duplicates counts its best member once.
    """
    w = np.asarray(stable, float)
    credit = np.array(
        [
            max(0.0, x - max((w[j] for j in matches.get(i, ())), default=0.0))
            for i, x in enumerate(w)
        ]
    ).reshape(w.shape) * np.asarray(novel, bool)
    return credit.astype(bool) if np.asarray(stable).dtype == bool else credit


def continuous_stability(e_hull, tau=CS_TAU):
    """1 on or below the hull, linear down to 0 at ``tau`` eV/atom; missing energies score 0."""
    e = np.asarray(e_hull, float)
    return np.where(np.isnan(e), 0.0, np.clip(1 - np.maximum(e, 0) / tau, 0, 1))


def soft_stability(e_hull, sigma=SOFT_SIGMA):
    """Probability that the true E_hull is <= 0 when the estimate has Gaussian error ``sigma``
    eV/atom: 0.5 on the hull, 0.98 at 2 sigma below; missing energies score 0."""
    e = np.asarray(e_hull, float)
    return np.where(np.isnan(e), 0.0, ndtr(-e / sigma))


def plausible(e_hull):
    """Per row of per-MLIP E_hull (one column per MLIP): the mean is not implausibly far below the
    hull and the MLIPs agree within MAX_SPREAD. Rows with a missing energy are not plausible."""
    e = np.asarray(e_hull, float)
    return (e.mean(1) >= IMPLAUSIBLE) & (np.ptp(e, 1) <= MAX_SPREAD)


class Hull:
    """Reference entries of one MLIP (a LeMat-Bulk-MLIP-Hull split), queried by chemical system."""

    def __init__(self, species_at_sites, energies):
        self.entries = [
            PDEntry(Composition(Counter(s)), float(e))
            for s, e in zip(species_at_sites, energies)
        ]
        self.by_elements = defaultdict(list)
        for entry in self.entries:
            self.by_elements[
                frozenset(el.symbol for el in entry.composition.elements)
            ].append(entry)

    def within(self, elements):
        """Reference entries whose elements are a subset of ``elements``."""
        elements = sorted(set(elements))
        return [
            e
            for k in range(1, len(elements) + 1)
            for sub in combinations(elements, k)
            for e in self.by_elements.get(frozenset(sub), ())
        ]

    def density(self, elements):
        return len(self.within(elements))

    def e_above_hull(self, compositions, energies, with_generated=False, mask=None):
        """E_hull (eV/atom) of each generated entry; NaN where ``mask`` is False or energy is missing.

        With ``with_generated`` each entry is measured against the references plus every *other*
        valid generated entry, so it only counts as stable if nothing else in the run (alone or
        mixed with references) undercuts it; like the standard E_hull it can be negative.
        """
        gen = [
            PDEntry(c, e)
            if c is not None and e is not None and np.isfinite(e)
            else None
            for c, e in zip(compositions, energies)
        ]
        mask = np.ones(len(gen), bool) if mask is None else np.asarray(mask, bool)
        pool = defaultdict(list)
        if with_generated:
            for g in gen:
                if g is not None:
                    pool[frozenset(el.symbol for el in g.composition.elements)].append(
                        g
                    )
        out = np.full(len(gen), np.nan)
        todo = defaultdict(list)
        for i, g in enumerate(gen):
            if g is not None and mask[i]:
                todo[frozenset(el.symbol for el in g.composition.elements)].append(i)
        for system, idx in todo.items():
            refs = self.within(system)
            if {el.symbol for e in refs for el in e.composition.elements} != system:
                continue  # an element has no reference phase
            others = [g for k, v in pool.items() if k <= system for g in v]
            pd = PhaseDiagram(refs + others)
            for i in idx:
                e = pd.get_decomp_and_e_above_hull(gen[i], allow_negative=True)[1]
                if (
                    with_generated and e < 1e-8
                ):  # a hull vertex itself: measure it without itself
                    loo = PhaseDiagram(refs + [g for g in others if g is not gen[i]])
                    e = loo.get_decomp_and_e_above_hull(gen[i], allow_negative=True)[1]
                out[i] = e
        return out


def symmetry_labels(lattice, frac_coords, numbers, symprec=0.1):
    """(space group, element-agnostic Wyckoff template, per-element Wyckoff prototype).

    Template ``"225:ab"`` = space group plus the sorted letters of the occupied orbits.
    Prototype ``"225:a.b"`` also groups the letters by (anonymous) element. Letters come
    from spglib's standard setting, so settings related by the Euclidean normalizer can
    still get different labels; references and samples are labelled the same way.
    """
    try:
        ds = spglib.get_symmetry_dataset(
            (lattice, frac_coords, numbers), symprec=symprec
        )
    except Exception:
        ds = None
    if ds is None:
        return 0, "", ""
    orbits = {}
    for i, rep in enumerate(ds.equivalent_atoms):
        orbits.setdefault(rep, (numbers[i], ds.wyckoffs[i]))
    by_element = defaultdict(list)
    for z, letter in orbits.values():
        by_element[z].append(letter)
    template = "".join(sorted(letter for _, letter in orbits.values()))
    prototype = ".".join(sorted("".join(sorted(v)) for v in by_element.values()))
    return ds.number, f"{ds.number}:{template}", f"{ds.number}:{prototype}"


def structure_labels(structure, symprec=0.1):
    return symmetry_labels(
        structure.lattice.matrix,
        structure.frac_coords,
        list(structure.atomic_numbers),
        symprec,
    )


def substitution_groups(elements, radius_tol=0.3, x_tol=1.0):
    """Groups of elements that can share a site: relative atomic-radius difference <= 0.3 and
    Pauling electronegativity difference <= 1.0, merged transitively (MatterGen's rule)."""
    groups = []
    for a, b in combinations(sorted({Element(str(e)) for e in elements}), 2):
        if (
            a.atomic_radius is None
            or b.atomic_radius is None
            or np.isnan(a.X)
            or np.isnan(b.X)
        ):
            continue
        if (
            abs(a.atomic_radius - b.atomic_radius)
            / ((a.atomic_radius + b.atomic_radius) / 2)
            <= radius_tol
            and abs(a.X - b.X) <= x_tol
        ):
            hit = [g for g in groups if a in g or b in g]
            merged = {a, b}.union(*hit)
            groups = [g for g in groups if g not in hit] + [merged]
    return groups


def disorder(structure):
    """Copy of ``structure`` with each substitution group on mixed sites (atomic-fraction occupancies),
    or None when no elements can substitute."""
    groups = substitution_groups(structure.composition.elements)
    if not groups:
        return None
    s = structure.copy().remove_oxidation_states()
    comp = s.composition
    for group in groups:
        total = sum(comp[el] for el in group)
        mixed = {el.symbol: comp[el] / total for el in group}
        s.replace_species({el: mixed for el in group})
    return s


TOLERANCE = dict(ltol=0.1, stol=0.3, angle_tol=5)
ORDERED = StructureMatcher(**TOLERANCE)
# Same tolerances. The supercell search lets an ordering match a disordered cell smaller than its own.
DISORDERED = StructureMatcher(
    **TOLERANCE,
    attempt_supercell=True,
    allow_subset=True,
    comparator=OrderDisorderElementComparator(),
)


def same_material(a, b):
    """Whether two structures match, directly or as two orderings of one disordered crystal: the same
    reduced formula, and a match once the interchangeable elements of one share their sites."""
    if ORDERED.fit(a, b):
        return True
    if a.composition.reduced_formula != b.composition.reduced_formula:
        return False
    mixed = disorder(a)
    return mixed is not None and DISORDERED.fit(mixed, b)


def family_labels(structure, families):
    """Copy of ``structure`` with every element replaced by the first of its swap family.
    ``families`` lists groups of elements that are commonly exchanged, e.g. ``[["Cl", "Br", "I"]]``."""
    first = {el: family[0] for family in families for el in family}
    s = structure.copy().remove_oxidation_states()
    s.replace_species(
        {el.symbol: first.get(el.symbol, el.symbol) for el in s.composition}
    )
    return s


def easy_swap(a, b, families):
    """Whether two structures are the ``same_material`` up to exchanging elements of one family.
    Also true when they are the same material without any exchange."""
    return same_material(family_labels(a, families), family_labels(b, families))


def same_prototype(a, b):
    """Whether two structures share a geometry whatever their elements, in both argument orders
    (``fit_anonymous`` is not symmetric)."""
    return ORDERED.fit_anonymous(a, b) and ORDERED.fit_anonymous(b, a)


def matches_known(structure, references):
    """Index of the first reference that is the ``same_material`` as ``structure``, or None."""
    return next(
        (k for k, r in enumerate(references) if same_material(structure, r)), None
    )


def duplicates(structures):
    """Uniqueness with the novelty check: for each structure, the index of an earlier kept one that
    ``matches_known`` matches (same formula, directly or after disordering interchangeable elements),
    or None if it is the first of its kind. Pass the structures best first (e.g. by energy) so each
    class keeps its best member."""
    kept, out = defaultdict(list), []
    for k, s in enumerate(structures):
        same = kept[s.composition.reduced_formula]
        j = matches_known(s, [structures[i] for i in same])
        out.append(None if j is None else same[j])
        if j is None:
            same.append(k)
    return out


def as_structure(d):
    """Structure from the ``{lattice, species, frac_coords}`` dicts stored in the records."""
    return Structure(d["lattice"], d["species"], d["frac_coords"])
