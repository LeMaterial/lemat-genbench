from datasets import Dataset
from pymatgen.core import Lattice, Structure

from lemat_genbench.fingerprinting.reference_index import ReferenceIndex
from lemat_genbench.metrics.sun_variants import (
    easy_swap,
    same_material,
    same_prototype,
)
from lemat_genbench.v2 import matching
from lemat_genbench.v2.matching import (
    easy_swap_matches,
    known_matches,
    matching_pairs,
)


def rocksalt(a="Na", b="Cl", lattice=5.64):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(lattice), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def cscl(a="Na", b="Cl", lattice=3.5):
    return Structure(Lattice.cubic(lattice), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]])


def zincblende(a="Zn", b="S", lattice=5.41):
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(lattice), [a, b], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def perovskite(a="Ca", b="Ti", c="O", lattice=3.85):
    return Structure(
        Lattice.cubic(lattice),
        [a, b, c, c, c],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


def layered_feco():
    return Structure(
        Lattice.tetragonal(2.86, 5.72),
        ["Fe", "Fe", "Co", "Co"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )


def diamond(el="Si", lattice=5.43):
    return Structure.from_spacegroup(
        "Fd-3m", Lattice.cubic(lattice), [el], [[0, 0, 0]]
    )


def make_reference_dataset(entries):
    rows = []
    for imm_id, s in entries:
        rows.append(
            {
                "elements": sorted({el.symbol for el in s.composition.elements}),
                "immutable_id": imm_id,
                "chemical_formula_descriptive": s.composition.formula,
                "energy": -1.0,
                "species_at_sites": [site.specie.symbol for site in s],
                "cartesian_site_positions": s.cart_coords.tolist(),
                "lattice_vectors": s.lattice.matrix.tolist(),
            }
        )
    return Dataset.from_list(rows)


def brute_force_pairs(structures, same):
    return [
        (i, j)
        for i in range(len(structures))
        for j in range(i + 1, len(structures))
        if structures[i] is not None
        and structures[j] is not None
        and same(structures[j], structures[i])
    ]


def test_matching_pairs_agrees_with_brute_force():
    nacl = rocksalt()
    nacl_super = nacl.copy()
    nacl_super.make_supercell([2, 1, 1])
    nacl_rescaled = rocksalt(lattice=5.85)
    b2 = cscl("Fe", "Co", 2.86)
    b2_rescaled = b2.copy().scale_lattice(b2.volume * 1.04)
    layered = layered_feco()
    nakcl2 = rocksalt("Na", "Cl", 5.8).copy()
    nakcl2.replace(0, "K")
    nakcl2.replace(1, "K")

    structures = [
        None,
        nacl,  # 1
        nacl_rescaled,  # 2: rescaled NaCl -> matches 1
        nacl_super,  # 3: supercell NaCl -> matches 1, 2
        cscl("Na", "Cl"),  # 4: same formula NaCl, different crystal
        None,
        b2,  # 6: B2 FeCo
        layered,  # 7: layered ordering of bcc FeCo -> disorder-matches 6
        b2_rescaled,  # 8: rescaled B2 FeCo -> matches 6, 7
        rocksalt("Fe", "Co", 4.0),  # 9: rocksalt FeCo -> does NOT match bcc FeCo
        rocksalt("K", "Br", 6.6),  # 10
        rocksalt("K", "Br", 6.7),  # 11: matches 10
        rocksalt("Li", "F", 4.03),  # 12
        rocksalt("Mg", "O", 4.21),  # 13
        cscl("K", "Br", 4.1),  # 14: same prototype as 4, 6, 8
        zincblende("Zn", "S", 5.41),  # 15
        zincblende("Zn", "S", 5.50),  # 16: matches 15
        rocksalt("Zn", "S", 5.10),  # 17: same formula ZnS, different crystal
        zincblende("Ga", "As", 5.65),  # 18: same prototype as 15, 16
        perovskite("Ca", "Ti", "O", 3.85),  # 19
        perovskite("Ca", "Ti", "O", 3.92),  # 20: matches 19
        perovskite("Sr", "Ti", "O", 3.91),  # 21: same prototype as 19, 20
        diamond("Si", 5.43),  # 22
        diamond("Si", 5.50),  # 23: matches 22
        diamond("Ge", 5.66),  # 24: same prototype as 22, 23
        Structure(Lattice.cubic(3.6), ["Cu"], [[0, 0, 0]]),  # 25
        Structure(Lattice.cubic(2.87), ["Fe"], [[0, 0, 0]]),  # 26
        nakcl2,  # 27
        None,
        rocksalt("Na", "Cl", 5.70),  # 29: matches 1, 2, 3
        perovskite("Ba", "Ti", "O", 4.0),  # 30: same prototype as 19, 20, 21
        cscl("Cs", "Cl", 4.12),  # 31: same prototype as 4, 6, 8, 14
    ]

    for same in (same_material, same_prototype):
        expected = brute_force_pairs(structures, same)
        got_1 = matching_pairs(structures, same=same, jobs=1)
        got_2 = matching_pairs(structures, same=same, jobs=2)
        assert got_1 == expected
        assert got_2 == expected

    # Hand-worked checks on specific pairs.
    mat_pairs = set(matching_pairs(structures, same=same_material))
    assert {(1, 2), (1, 3), (2, 3), (6, 7), (6, 8), (7, 8)} <= mat_pairs
    assert (1, 4) not in mat_pairs  # rocksalt vs CsCl NaCl
    assert (6, 9) not in mat_pairs  # bcc vs rocksalt FeCo
    assert (1, 10) not in mat_pairs  # NaCl vs KBr
    assert all(0 not in p and 5 not in p and 28 not in p for p in mat_pairs)

    proto_pairs = set(matching_pairs(structures, same=same_prototype))
    assert {(1, 10), (1, 12), (4, 14), (15, 18), (19, 21), (22, 24)} <= proto_pairs
    assert (1, 4) not in proto_pairs


def test_matching_pairs_non_transitive_and_argument_order():
    a, b, c = rocksalt(lattice=5.5), rocksalt(lattice=5.6), rocksalt(lattice=5.7)
    seen_calls = []

    def chain(later, earlier):
        seen_calls.append((id(later), id(earlier)))
        return (id(later), id(earlier)) in {(id(b), id(a)), (id(c), id(b))}

    # Non-transitive chain keeps every matching pair, not only matches against kept items.
    assert matching_pairs([a, b, c], same=chain, jobs=1) == [(0, 1), (1, 2)]
    # Verify argument direction is strictly (later, earlier).
    assert seen_calls == [(id(b), id(a)), (id(c), id(a)), (id(c), id(b))]


def test_matching_pairs_empty_and_large_group_jobs_agree():
    assert matching_pairs([]) == []
    assert matching_pairs([None, None]) == []
    assert matching_pairs([rocksalt()]) == []

    # 70 structures in one formula group exercises multi-chunk splitting for jobs=2.
    group = [rocksalt(lattice=5.5 + 0.01 * (i % 5)) if i % 3 else cscl() for i in range(70)]
    got_1 = matching_pairs(group, same=same_material, jobs=1)
    got_2 = matching_pairs(group, same=same_material, jobs=2)
    assert got_1 == got_2
    # Every rocksalt matches every rocksalt, every CsCl matches every CsCl, never across.
    rs_idx = [i for i in range(70) if i % 3]
    cs_idx = [i for i in range(70) if not i % 3]
    expected_count = len(rs_idx) * (len(rs_idx) - 1) // 2 + len(cs_idx) * (len(cs_idx) - 1) // 2
    assert len(got_1) == expected_count


def test_known_and_easy_swap_matches_agree_with_brute_force():
    nakcl2 = rocksalt("Na", "Cl", 5.8).copy()
    nakcl2.replace(0, "K")
    nakcl2.replace(1, "K")

    ref_entries = [
        ("ref-nacl-1", rocksalt("Na", "Cl", 5.64)),
        ("ref-nacl-2", rocksalt("Na", "Cl", 5.68)),  # duplicate: ref-nacl-1 must win
        ("ref-nacl-cscl", cscl("Na", "Cl", 3.5)),
        ("ref-kbr", rocksalt("K", "Br", 6.6)),
        ("ref-lif", rocksalt("Li", "F", 4.03)),
        ("ref-feco-b2", cscl("Fe", "Co", 2.86)),
        ("ref-feco-rs", rocksalt("Fe", "Co", 4.0)),
        ("ref-catio3", perovskite("Ca", "Ti", "O", 3.85)),
        ("ref-mgo", rocksalt("Mg", "O", 4.21)),
        ("ref-si", diamond("Si", 5.43)),
        ("ref-nakcl2", nakcl2),
        ("ref-lan", rocksalt("La", "N", 5.3)),
    ]
    ds = make_reference_dataset(ref_entries)
    index = ReferenceIndex(ds)

    nacl_super = rocksalt("Na", "Cl", 5.64).copy()
    nacl_super.make_supercell([2, 1, 1])
    nakbrcl = rocksalt("Na", "Cl", 6.0).copy()
    nakbrcl.replace(0, "K")
    nakbrcl.replace(1, "K")
    nakbrcl.replace(4, "Br")
    nakbrcl.replace(5, "Br")

    cendn = rocksalt("Ce", "N", 5.0)
    cendn.replace(0, "Nd")
    cendn.replace(1, "Nd")
    queries = [
        None,
        rocksalt("Na", "Cl", 5.75),  # matches ref-nacl-1
        nacl_super,  # matches ref-nacl-1
        cscl("Na", "Cl", 3.55),  # matches ref-nacl-cscl
        layered_feco(),  # disorder-matches ref-feco-b2
        rocksalt("Rb", "I", 7.3),  # novel, easy-swap -> ref-nacl-1
        rocksalt("K", "Cl", 6.29),  # novel, easy-swap -> ref-nacl-1
        cscl("Cs", "I", 4.56),  # novel, easy-swap -> ref-nacl-cscl
        nakbrcl,  # novel, and Br and Cl may not both become Cl -> None for both
        cendn,  # novel, a Ce/Nd decoration of LaN -> ref-lan
        rocksalt("Ca", "Cl", 5.14),  # no allowed swap reaches a reference -> None for both
        zincblende("Zn", "S", 5.41),  # absent from reference -> None for both
        perovskite("Ca", "Ti", "O", 3.9),  # matches ref-catio3
        None,
    ]

    expected_known = [
        None
        if q is None
        else next(
            (
                ds[r]["immutable_id"]
                for r in range(index.row_count)
                if same_material(q, index.structure(r))
            ),
            None,
        )
        for q in queries
    ]
    swaps = [
        None
        if q is None
        else {ds[r]["immutable_id"] for r in range(index.row_count) if easy_swap(q, index.structure(r))}
        for q in queries
    ]

    # Sanity-check hand-worked expectations.
    assert expected_known == [
        None,
        "ref-nacl-1",
        "ref-nacl-1",
        "ref-nacl-cscl",
        "ref-feco-b2",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        "ref-catio3",
        None,
    ]
    kbr_lif = {"ref-kbr", "ref-lif"}  # Na->K, Cl->Br and Na->Li, Cl->F: a known crystal is an easy swap of others
    assert swaps == [
        None,
        kbr_lif,
        kbr_lif,
        set(),
        {"ref-feco-b2"},  # Fe and Co exchanged: the same layered cell, another ordering of B2
        kbr_lif | {"ref-nacl-1", "ref-nacl-2"},
        kbr_lif | {"ref-nacl-1", "ref-nacl-2"},
        {"ref-nacl-cscl"},
        set(),  # Br and Cl may not both become Cl
        {"ref-lan"},  # Ce and Nd may both become La
        set(),
        set(),
        set(),
        None,
    ]

    for jobs in (1, 2):
        assert known_matches(queries, index, jobs=jobs) == expected_known
        got = easy_swap_matches(queries, index, jobs=jobs)
        assert [g is None for g in got] == [not s for s in swaps]
        assert all(g is None or g[0] in s for g, s in zip(got, swaps))

    # Respects ReferenceIndex(max_reference_size=...)
    small_index = ReferenceIndex(ds, max_reference_size=3)
    assert known_matches([layered_feco(), rocksalt()], small_index) == [
        None,
        "ref-nacl-1",
    ]
    assert easy_swap_matches(
        [rocksalt("Rb", "I", 7.3), perovskite("Ca", "Ti", "O", 3.9)],
        small_index,
    ) == [("ref-nacl-1", {"I": "Cl", "Rb": "Na"}), None]

    # Empty / all-None queries return matching-length Nones.
    assert known_matches([], index) == []
    assert known_matches([None, None], index) == [None, None]
    assert easy_swap_matches([], index) == []
    assert easy_swap_matches([None], index) == [None]


def test_easy_swap_skips_non_candidate_structure_construction(monkeypatch):
    ref_entries = [
        ("ref-si", diamond("Si", 5.43)),
        ("ref-mgo", rocksalt("Mg", "O", 4.21)),
        ("ref-feco", cscl("Fe", "Co", 2.86)),
        ("ref-catio3", perovskite("Ca", "Ti", "O", 3.85)),
        ("ref-nacl", rocksalt("Na", "Cl", 5.64)),
        ("ref-zns", zincblende("Zn", "S", 5.41)),
    ]
    index = ReferenceIndex(make_reference_dataset(ref_entries))
    constructed = []
    orig = matching.lematbulk_item_to_structure

    def spy(item):
        constructed.append(item["immutable_id"])
        return orig(item)

    monkeypatch.setattr(matching, "lematbulk_item_to_structure", spy)
    got = easy_swap_matches([rocksalt("Rb", "I", 7.3)], index, jobs=1)
    assert got == [("ref-nacl", {"I": "Cl", "Rb": "Na"})]
    assert constructed == ["ref-nacl"]


def test_easy_swap_uses_site_species_when_elements_metadata_disagrees():
    ds = make_reference_dataset([("ref-nacl", rocksalt("Na", "Cl", 5.64))])
    ds = ds.map(lambda row: {"elements": ["Na"]})
    index = ReferenceIndex(ds)
    assert index.disagreement_count == 1
    for batch in (1, 20_000):
        assert easy_swap_matches([rocksalt("K", "Cl", 6.29)], index, batch=batch) == [("ref-nacl", {"Cl": "Cl", "K": "Na"})]
