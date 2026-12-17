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
  with elements exchanged for same-chemistry substitutes (``SWAP_PAIRS``), and the same geometry whatever the elements.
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
    Pauling electronegativity difference <= 1.0, merged transitively (MatterGen's rule), except that
    a cation never shares a site with an anion. Metals are cations and non-metals anions; metalloids
    (B, Si, Ge, As, Sb, Te) are cations next to a non-metal (Si in silicates, Te in tellurates) and
    anions otherwise (As in arsenides, Te in tellurides)."""
    elements = sorted({Element(str(e)) for e in elements})
    nonmetal = any(not e.is_metal and not e.is_metalloid for e in elements)

    def cation(e):
        return e.is_metal or (e.is_metalloid and nonmetal)

    groups = []
    for a, b in combinations(elements, 2):
        if cation(a) != cation(b):
            continue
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


# Ordered fit of a relabelled cell for easy swaps: it may be a supercell of the known one, never a subset of it.
SWAP = StructureMatcher(**TOLERANCE, attempt_supercell=True, allow_subset=False)


def mixed_fit(a, b):
    """Whether ``a`` and ``b`` have the same reduced formula and match once the interchangeable elements of ``a``
    share their sites."""
    if a.composition.reduced_formula != b.composition.reduced_formula:
        return False
    mixed = disorder(a)
    return mixed is not None and DISORDERED.fit(mixed, b)


def same_material(a, b):
    """Whether two structures match, directly or as two orderings of one disordered crystal."""
    return ORDERED.fit(a, b) or mixed_fit(a, b)


# Easy swaps: pairs of elements that make the same chemistry on a shared site, frozen (version 2, 149 pairs) so scores
# do not move with pymatgen releases. Same periodic group (main group, then transition metals) or two trivalent rare
# earths (Sc, Y, La and the lanthanides but Eu and Yb, often divalent; Ce and Sm listed apart). Blind labels of merged
# known pairs (three independent labellers) found that pairs across groups (Cu-Ni, Fe-Ti, Ag-Li, Cd-Mg, ...) join
# distinct chemistry, so version 1's pairs from pymatgen's SubstitutionProbability are gone. Anion swaps (O-S, O-Se,
# F-Cl/Br/I) and Li-Rb, Li-Cs change the chemistry too much to be easy and are not listed either.
SWAP_PAIRS = (
    # main group, same group
    """
Li-Na Li-K Na-K Na-Rb Na-Cs Mg-Ca Mg-Sr Al-Ga Al-In Si-Ge Si-Sn P-As S-Se S-Te Cl-Br Cl-I K-Rb K-Cs Ca-Sr Ca-Ba
Ga-In Ge-Sn As-Sb As-Bi Se-Te Br-I Rb-Cs Sr-Ba In-Tl Sn-Pb Sb-Bi
""",
    # transition metals, same group
    """
Ti-Zr Ti-Hf V-Nb V-Ta Cr-Mo Cr-W Mn-Re Fe-Ru Fe-Os Co-Rh Co-Ir Ni-Pd Ni-Pt Cu-Ag Cu-Au Zn-Cd Zn-Hg Zr-Hf Nb-Ta
Mo-W Ru-Os Rh-Ir Pd-Pt Ag-Au Cd-Hg
""",
    # trivalent rare earths
    """
Sc-Y Sc-Lu Y-La Y-Pr Y-Nd Y-Pm Y-Gd Y-Tb Y-Dy Y-Ho Y-Er Y-Tm Y-Lu La-Pr La-Nd La-Pm La-Gd La-Tb La-Dy La-Ho La-Er
La-Tm La-Lu Pr-Nd Pr-Pm Pr-Gd Pr-Tb Pr-Dy Pr-Ho Pr-Er Pr-Tm Pr-Lu Nd-Pm Nd-Gd Nd-Tb Nd-Dy Nd-Ho Nd-Er Nd-Tm Nd-Lu
Pm-Gd Pm-Tb Pm-Dy Pm-Ho Pm-Er Pm-Tm Pm-Lu Gd-Tb Gd-Dy Gd-Ho Gd-Er Gd-Tm Gd-Lu Tb-Dy Tb-Ho Tb-Er Tb-Tm Tb-Lu Dy-Ho
Dy-Er Dy-Tm Dy-Lu Ho-Er Ho-Tm Ho-Lu Er-Tm Er-Lu Tm-Lu
""",
    # Ce and Sm, with the trivalent rare earths but Sc
    """
Y-Ce Y-Sm La-Ce La-Sm Ce-Pr Ce-Nd Ce-Pm Ce-Sm Ce-Gd Ce-Tb Ce-Dy Ce-Ho Ce-Er Ce-Tm Ce-Lu Pr-Sm Nd-Sm Pm-Sm Sm-Gd
Sm-Tb Sm-Dy Sm-Ho Sm-Er Sm-Tm Sm-Lu
""",
)
SWAP_PARTNERS = defaultdict(set)
for _pair in " ".join(SWAP_PAIRS).split():
    _a, _b = _pair.split("-")
    SWAP_PARTNERS[_a].add(_b)
    SWAP_PARTNERS[_b].add(_a)
# Sc, Y and the lanthanides.
RARE_EARTHS = frozenset(Element.from_Z(z).symbol for z in (21, 39, *range(57, 72)))


def swap_relabellings(elements, keep=None):
    """Each way to exchange at least one of ``elements`` for a ``SWAP_PARTNERS`` partner, as a dict.
    One-to-one, except that several rare earths may become the same rare earth (a decoration of a known parent).
    ``keep(images)``, if given, prunes: a partial relabelling whose set of images it rejects is not extended."""
    elements, image, sources = sorted(set(elements)), {}, defaultdict(list)

    def extend(k):
        if k == len(elements):
            if any(a != b for a, b in image.items()):
                yield dict(image)
            return
        e = elements[k]
        for t in (e, *sorted(SWAP_PARTNERS.get(e, ()))):
            if sources[t] and not (
                t in RARE_EARTHS and RARE_EARTHS.issuperset([e, *sources[t]])
            ):
                continue
            image[e] = t
            sources[t].append(e)
            if keep is None or keep(frozenset(image.values())):
                yield from extend(k + 1)
            sources[t].pop()
            del image[e]

    yield from extend(0)


def relabel(structure, mapping):
    """Copy of ``structure`` without oxidation states and with its elements replaced by ``mapping``."""
    s = structure.copy().remove_oxidation_states()
    s.replace_species({a: b for a, b in mapping.items() if a != b})
    return s


def easy_swap(a, b):
    """Whether ``a``, with at least one element exchanged as in ``swap_relabellings``, is the same material as ``b``:
    site for site (``SWAP``: possibly as a supercell of ``b``) or once its interchangeable elements share sites."""
    b = b.copy().remove_oxidation_states()
    return any(
        SWAP.fit(r, b) or mixed_fit(r, b)
        for r in (relabel(a, h) for h in swap_relabellings(e.symbol for e in a.composition))
    )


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
    """Uniqueness with the novelty check: for each structure, the index of the first earlier one
    that ``matches_known`` matches (same formula, directly or after disordering interchangeable
    elements), or None if no earlier structure matches. Pass the structures best first (e.g. by
    energy) so each class keeps its best member."""
    seen, out = defaultdict(list), []
    for k, s in enumerate(structures):
        same = seen[s.composition.reduced_formula]
        j = matches_known(s, [structures[i] for i in same])
        out.append(None if j is None else same[j])
        same.append(k)
    return out


def as_structure(d):
    """Structure from the ``{lattice, species, frac_coords}`` dicts stored in the records."""
    return Structure(d["lattice"], d["species"], d["frac_coords"])
