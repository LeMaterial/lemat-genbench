import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Lattice, Species, Structure

# Loaded by path: the package __init__ imports every MLIP, which these pure functions do not need.
_path = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "lemat_genbench"
    / "metrics"
    / "sun_variants.py"
)
_spec = importlib.util.spec_from_file_location("sun_variants", _path)
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)


def rocksalt(a="Na", b="Cl", lattice=5.64):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(lattice), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def test_sun_mask_follows_sun_metric_order():
    stable = [True, True, False, True, True]
    matches = {
        1: [0],
        3: [2],
        4: [0, 2],
    }  # 1 and 4 duplicate stable 0; 3 duplicates only unstable 2
    novel = [True, True, True, False, True]
    assert sv.sun_mask(stable, matches, novel).tolist() == [
        True,
        False,
        False,
        False,
        False,
    ]
    # A non-novel stable representative still removes its duplicates (unique before novel).
    assert sv.sun_mask([True, True], {1: [0]}, [False, True]).tolist() == [False, False]


def test_sun_mask_soft_weights_count_each_duplicate_group_once():
    # 1 duplicates 0 with a higher weight; 2 duplicates 0 with a lower one.
    credit = sv.sun_mask([0.2, 0.9, 0.1, 0.5], {1: [0], 2: [0]}, [True] * 4)
    assert np.allclose(credit, [0.2, 0.7, 0.0, 0.5])


def test_soft_stability():
    s = sv.soft_stability([0.0, -2 * sv.SOFT_SIGMA, np.inf, np.nan])
    assert np.allclose(s, [0.5, 0.97725, 0, 0], atol=1e-5)


def test_plausible():
    e = [[0.0, 0.01, -0.02], [-0.15, -0.12, -0.13], [0.0, 0.0, 0.2], [0.0, np.nan, 0.0]]
    assert sv.plausible(e).tolist() == [True, False, False, False]


def test_continuous_stability():
    cs = sv.continuous_stability([-0.2, 0.0, sv.CS_TAU / 2, 1.0, np.nan])
    assert np.allclose(cs, [1, 1, 0.5, 0, 0])


def test_hull_standard_and_discovery():
    hull = sv.Hull([["Li"], ["Na"]], [0.0, 0.0])
    comps = [Composition("LiNa"), Composition("LiNa"), Composition("Li2Na2")]
    energies = [-1.0, -0.5, None]
    e = hull.e_above_hull(comps, energies)
    assert np.allclose(e[:2], [-0.5, -0.25]) and np.isnan(
        e[2]
    )  # below the reference hull
    d = hull.e_above_hull(comps, energies, with_generated=True)
    assert np.allclose(
        d[:2], [-0.25, 0.25]
    )  # each against the other: only the lower one stays stable
    tie = hull.e_above_hull(comps[:2], [-1.0, -1.0], with_generated=True)
    assert np.allclose(
        tie, 0
    )  # exact duplicates are both on the hull; uniqueness then keeps one
    assert hull.density(["Li", "Na"]) == 2 and hull.density(["Li"]) == 1
    # A system with a missing elemental reference is skipped, not an error.
    assert np.isnan(hull.e_above_hull([Composition("LiK")], [-1.0])[0])


def test_symmetry_labels_rocksalt():
    sg, template, prototype = sv.structure_labels(rocksalt())
    assert (sg, template, prototype) == (225, "225:ab", "225:a.b")
    assert sv.structure_labels(rocksalt("K", "Br", 6.6)) == (
        sg,
        template,
        prototype,
    )  # element-agnostic


def test_substitution_groups_and_disorder():
    assert sv.substitution_groups(["Fe", "Co", "O"]) == [
        {sv.Element("Fe"), sv.Element("Co")}
    ]
    assert sv.substitution_groups(["Na", "Cl"]) == []
    # A cation never shares a site with an anion, metalloids taking their role from the compound.
    assert sv.substitution_groups(["Ga", "As"]) == []  # without the guard: one group
    assert sv.substitution_groups(["Eu", "Te"]) == []
    assert sv.substitution_groups(["Al", "Si", "O"]) == [{sv.Element("Al"), sv.Element("Si")}]
    assert {sv.Element("Cd"), sv.Element("Te")} in sv.substitution_groups(["Cd", "Te", "O"])
    s = Structure(
        Lattice.cubic(2.86), ["Fe", "Co"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )  # B2 FeCo
    d = sv.disorder(s)
    assert not d.is_ordered and d.composition.reduced_formula == "FeCo"
    assert sv.disorder(rocksalt()) is None


def test_matches_known():
    b2 = Structure(Lattice.cubic(2.86), ["Fe", "Co"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    # Another ordering of bcc FeCo (Fe and Co layers): a different ordered structure...
    layered = Structure(
        Lattice.tetragonal(2.86, 5.72),
        ["Fe", "Fe", "Co", "Co"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )
    assert not sv.ORDERED.fit(layered, b2)
    # ...but the same alloy once interchangeable elements share sites, so it is not new.
    assert sv.matches_known(layered, [rocksalt(), b2]) == 1
    assert sv.matches_known(b2.copy().scale_lattice(b2.volume * 1.03), [b2]) == 0
    assert sv.matches_known(rocksalt(), [b2]) is None
    # A lone B2 cell and its layered ordering match whichever comes first.
    assert sv.same_material(b2, layered) and sv.same_material(layered, b2)
    # Uniqueness uses the same check: the layered ordering duplicates B2, rocksalt is new.
    assert sv.duplicates([b2, rocksalt(), layered, b2.copy()]) == [None, None, 0, 0]
    assert sv.ORDERED.fit(
        rocksalt(), rocksalt(lattice=5.8)
    )  # the benchmark's matcher rescales volume


def test_easy_swap_and_prototype_are_wider_than_the_same_material():
    nacl = rocksalt()
    cases = {  # other structure: (same material, easy swap, same prototype)
        "itself": (rocksalt(lattice=5.7), (True, False, True)),
        "K for Na": (rocksalt("K"), (False, True, True)),
        "K for Na, Br for Cl": (rocksalt("K", "Br"), (False, True, True)),
        "Ca for Na": (rocksalt("Ca"), (False, False, True)),
        "CsCl type": (
            Structure(Lattice.cubic(3.5), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3]),
            (False, False, False),
        ),
    }
    for name, (other, expected) in cases.items():
        for a, b in ((nacl, other), (other, nacl)):
            got = (sv.same_material(a, b), sv.easy_swap(a, b), sv.same_prototype(a, b))
            assert got == expected, name


def test_duplicates_checks_all_earlier_structures_not_only_kept(monkeypatch):
    # Non-transitive chain: A matches B, B matches C, A does not match C.
    a, b, c = rocksalt(lattice=5.5), rocksalt(lattice=5.6), rocksalt(lattice=5.7)
    pairs = {(id(b), id(a)), (id(c), id(b))}
    monkeypatch.setattr(sv, "same_material", lambda x, y: (id(x), id(y)) in pairs)
    assert sv.duplicates([a, b, c]) == [None, 0, 1]


def test_swap_pairs_are_pymatgen_pairs_plus_partners_for_the_elements_it_leaves_out():
    from pymatgen.analysis.structure_prediction.substitution_probability import (
        SubstitutionProbability,
    )

    table = SubstitutionProbability()
    best = defaultdict(lambda: -np.inf)
    for a in table.species:
        for b in table.species:
            if a.symbol != b.symbol and a.oxi_state == b.oxi_state:
                pair = frozenset((a.symbol, b.symbol))
                best[pair] = max(best[pair], table.get_lambda(a, b))
    pymatgen_pairs, gap_pairs = ({frozenset(p.split("-")) for p in s.split()} for s in sv.SWAP_PAIRS)
    assert pymatgen_pairs == {p for p, x in best.items() if x >= 2.5}
    covered = {e for p in pymatgen_pairs for e in p}
    assert all(not p <= covered for p in gap_pairs) and not gap_pairs & pymatgen_pairs
    gaps = "S-Te Se-Te Ti-Zr Ti-Hf Zr-Hf Ru-Os Rh-Ir Pd-Pt Cu-Au Ag-Au As-Bi Sb-Bi"
    rare = sorted(sv.RARE_EARTHS - {"Pm", "Eu", "Sc"})
    assert gap_pairs == {frozenset(p.split("-")) for p in gaps.split()} | {
        frozenset((e, r)) for e in ("Pm", "Eu") for r in [*rare, "Pm", "Eu"] if r != e
    }


def test_swap_relabellings_are_one_to_one_except_rare_earth_merges():
    maps = list(sv.swap_relabellings(["Ce", "Nd", "N"]))
    assert {"Ce": "La", "Nd": "La", "N": "N"} in maps  # two rare earths onto one parent
    assert {"Ce": "Ce", "Nd": "Nd", "N": "N"} not in maps  # at least one exchange
    assert {"Ce": "La", "Nd": "La", "Sm": "Y", "N": "N"} in list(sv.swap_relabellings(["Ce", "Nd", "Sm", "N"]))
    assert all(set(m.values()) - {"N"} <= sv.RARE_EARTHS for m in maps)
    assert {"Na": "K", "K": "K", "Cl": "Cl"} not in list(sv.swap_relabellings(["Na", "K", "Cl"]))
    assert list(sv.swap_relabellings(["C"])) == []  # no partner
    assert {"Fe": "Mn", "O": "O"} in list(sv.swap_relabellings(["Fe", "Fe", "O"]))  # Fe2+ and Fe3+ are one element


ROCKSALT_COORDS = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0.5]]


def test_easy_swap_matches_supercells_and_disordered_fits():
    nacl = Structure(Lattice.cubic(5.64), ["Na"] * 4 + ["Cl"] * 4, ROCKSALT_COORDS)
    kcl = Structure(Lattice.cubic(6.29), ["K"] * 4 + ["Cl"] * 4, ROCKSALT_COORDS)
    kcl.make_supercell([2, 1, 1])
    kcl.translate_sites([0], [0.03, 0, 0])  # breaks the small primitive cell, within tolerance
    assert not sv.ORDERED.fit(sv.relabel(kcl, {"K": "Na"}), nacl)
    assert sv.easy_swap(kcl, nacl)
    feco_b2 = Structure(Lattice.cubic(2.86), ["Fe", "Co"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    # Layered FeNi: Ni -> Co gives another ordering of B2 FeCo, an easy swap though not site for site.
    layered = Structure(Lattice.cubic(2.86), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    layered.make_supercell([1, 1, 2])
    layered.replace(1, "Ni")
    layered.replace(2, "Ni")
    assert not sv.SWAP.fit(sv.relabel(layered, {"Ni": "Co"}), feco_b2)
    assert not sv.same_material(layered, feco_b2) and sv.easy_swap(layered, feco_b2)
    fe3o4 = Structure(
        Lattice.cubic(4.2), ["Fe2+", "Fe3+", "O2-", "O2-"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0]]
    )
    assert sv.easy_swap(fe3o4, sv.relabel(fe3o4, {"Fe": "Mn"}))  # mixed valence does not break relabelling


def test_easy_swap_ignores_reference_oxidation_states():
    # Mixed-valence Mn2+/Mn3+ reference: FeO -> MnO is a swap whatever the decorations.
    ref = rocksalt("Mn", "O", 4.44)
    ref.make_supercell([2, 1, 1])
    mn = [i for i, site in enumerate(ref) if site.specie.symbol == "Mn"]
    for k, i in enumerate(mn):
        ref.replace(i, Species("Mn", 2 + k % 2))
    assert sv.easy_swap(rocksalt("Fe", "O", 4.33), ref)
    assert {site.specie.oxi_state for site in ref if site.specie.symbol == "Mn"} == {2, 3}
