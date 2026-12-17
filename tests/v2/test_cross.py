import numpy as np
import pytest
from test_matching import cscl, make_reference_dataset, rocksalt
from test_score import CONFIG, cell, scored

from lemat_genbench.fingerprinting.reference_index import ReferenceIndex
from lemat_genbench.v2.cross import (
    CrossIndex,
    cross_matches,
    cross_unique,
    paired,
    shares,
)
from lemat_genbench.v2.score import score


def mixed(a="K", b="Rb", lattice=6.3):
    """Rocksalt with ``a`` and ``b`` ordered on the cation sites."""
    s = rocksalt(a, "Cl", lattice)
    for i in (0, 1):
        s.replace(i, b)
    return s


def cross_index(entries):
    return CrossIndex(ReferenceIndex(make_reference_dataset(entries)))


def test_groups_pair_by_share_and_containment():
    krb = shares({"K": 1, "Rb": 1, "Cl": 2})
    assert {g: v for g, v in krb} == {frozenset({"K", "Rb"}): 0.5, frozenset({"Cl"}): 0.5}
    assert paired(krb, shares({"K": 1, "Cl": 1}))
    assert not paired(krb, shares({"K": 1, "Cl": 2}))
    assert not paired(shares({"Na": 1, "Cl": 1}), shares({"K": 1, "Br": 1}))
    # (K,Rb) and (Rb,Cs) share Rb, but neither group lies in the other.
    assert not paired(krb, shares({"Rb": 1, "Cs": 1, "Cl": 2}))


def test_subsystems_and_supersystems_match():
    cross = cross_index([("kcl", rocksalt("K", "Cl", 6.3)), ("cscl", cscl("Cs"))])
    found, failed = cross_matches([mixed(), cscl("K", "Cl", 3.7), None, rocksalt("Na", "Br")], cross)
    # A K/Rb mix of KCl is its supersystem; CsCl-type KCl has another symmetry; NaBr shares no system.
    assert found == ["kcl", None, None, None] and not failed.any()
    # Moving one atom by 0.13 Å lowers the symmetry at 0.1 Å, but the matcher still accepts it.
    distorted = mixed()
    distorted.translate_sites([0], [0.02, 0, 0])
    assert cross_matches([distorted], cross)[0] == ["kcl"]
    # The other way round, KCl is a subsystem of the K/Rb mix, and forked workers agree.
    cross = cross_index([("krbcl", mixed())])
    assert cross_matches([rocksalt("K", "Cl", 6.3), rocksalt("Rb", "Cl", 6.3), cscl("K")], cross, jobs=2)[0] == ["krbcl", "krbcl", None]


def test_cross_unique_keeps_the_first_in_order():
    structures = [mixed(), rocksalt("K", "Cl", 6.3), cscl("K"), None]
    unique, kept_by, failed = cross_unique(structures, [1, 0, 2, 3])
    assert unique.tolist() == [False, True, True, False] and kept_by.tolist() == [1, -1, -1, -1] and not failed.any()
    unique, kept_by, _ = cross_unique(structures, [0, 1, 2], jobs=2)
    assert unique.tolist() == [True, False, True, False] and kept_by.tolist() == [-1, 0, -1, -1]


def test_score_ranks_xsun():
    records = [scored(rocksalt("Na", "Cl", 6.0), -0.05, True), scored(cscl("Cs"), 0.05, True)]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    index = ReferenceIndex(make_reference_dataset([("nakcl", mixed("Na", "K", 6.0))]))
    df, counts, _ = score(records, CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index))
    # NaCl is new to plain novelty but a subsystem of the Na/K mix, so only CsCl counts for ×-SUN.
    assert df.novel.tolist() == [True, True] and df.cross_known.tolist() == [True, False]
    assert df.relaxed_xsun_mace.tolist() == [False, True]
    for mode in ("raw", "relaxed"):
        assert counts["rankings"][mode]["sun_msun"] == pytest.approx(100)
        assert counts["rankings"][mode]["sun_msun_cross"] == pytest.approx(50)
    assert np.all(df.relaxed_cross_known_orb == df.cross_known)


def test_xsun_plus_drops_decorations_of_known_crystals():
    records = [scored(rocksalt("Na", "Cl", 6.0), -0.05, True), scored(cscl("Cs"), 0.05, True)]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    entries = [("nakcl", mixed("Na", "K", 6.0)), ("csbr", cscl("Cs", "Br"))]
    index = ReferenceIndex(make_reference_dataset(entries))
    df, counts, _ = score(records, CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index))
    # CsCl is in no system of CsBr, but Cl on the Br sites decorates it: ×-SUN keeps it, ×-SUN+ does not. NaCl is
    # the Na/K mix with Na on its K sites.
    assert df.cross_known.tolist() == [True, False] and df.decoration.tolist() == [True, True]
    assert df.decoration_of.tolist() == ["nakcl", "csbr"] and df.decoration_swaps.tolist() == ["Na→K", "Cl→Br"]
    assert df.relaxed_xsun_orb.tolist() == [False, True] and not df.relaxed_xsun_plus_orb.any()
    for mode in ("raw", "relaxed"):
        assert counts["rankings"][mode]["sun_msun_cross"] == pytest.approx(50)
        assert counts["rankings"][mode]["sun_msun_cross_plus"] == pytest.approx(0)
        assert "sun_msun_new_chemistry" not in counts["rankings"][mode]


def test_score_names_what_each_attempt_matched():
    cells = [rocksalt("Na", "Cl", 5.64), cscl("Cs"), cscl("Cs"), rocksalt("K", "Cl", 6.3)]
    records = [scored(c, -0.05, True) for c in cells]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    entries = [("nacl", rocksalt("Na", "Cl", 5.64)), ("csbr", cscl("Cs", "Br")), ("krbcl", mixed())]
    index = ReferenceIndex(make_reference_dataset(entries))
    df, _, _ = score(records, CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index))
    # NaCl is known as is, the second CsCl repeats the first, which decorates CsBr, and KCl lies in the K/Rb mix's
    # system and decorates NaCl: each rule names its own match.
    assert df.known_as.tolist() == ["nacl", None, None, None]
    assert df.raw_duplicate_of.fillna(-1).tolist() == [-1, -1, 1, -1] and df.scorer_novelty.tolist() == [1.0] * 4
    assert df.decoration_of.tolist() == [None, "csbr", None, "nacl"]
    assert df.decoration_swaps.tolist() == [None, "Cl→Br", None, "K→Na"]
    assert df.cross_known_as.tolist() == [None, None, None, "krbcl"]
    assert df.relaxed_duplicate_of_orb.fillna(-1).tolist() == [-1, -1, 1, -1]
    assert df.relaxed_xsun_duplicate_of_orb.isna().all() and not df.xsun_unresolved.any()
    assert df.relaxed_xsun_plus_duplicate_of_orb.isna().all() and not df.xsun_plus_unresolved.any()


def test_xsun_plus_keeps_the_first_of_decorations_within_a_run():
    # No reference is near. The K/Rb mix decorates KCl, taken first as it has fewer elements; CsCl-type KCl is
    # another arrangement.
    cells = (mixed("K", "Rb"), rocksalt("K", "Cl", 6.3), cscl("K", "Cl", 3.7))
    records = [scored(c, -0.05, True) for c in cells]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    index = ReferenceIndex(make_reference_dataset([("mgo", rocksalt("Mg", "O", 4.21))]))
    df, counts, _ = score(records, CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index))
    assert not df.decoration.any() and df.relaxed_xsun_plus_orb.tolist() == [False, True, True]
    assert df.relaxed_xsun_plus_duplicate_of_orb.fillna(-1).tolist() == [1, -1, -1]
    assert counts["rankings"]["raw"]["sun_msun_cross_plus"] == pytest.approx(200 / 3)


def test_an_endpoint_decoration_drops_a_raw_hit_too():
    # A rocksalt CsCl decorates no CsCl-type CsBr, but its ORB endpoint does.
    record = scored(rocksalt("Cs", "Cl", 7.0), -0.05, True)
    record["source"], record["properties"]["relaxed_structure_orb"] = "00000.cif", cell(cscl("Cs") * (2, 2, 1))
    index = ReferenceIndex(make_reference_dataset([("csbr", cscl("Cs", "Br"))]))
    df, counts, _ = score([record], CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index))
    assert df.decoration.tolist() == [False] and df.relaxed_decoration_of_orb.tolist() == ["csbr"]
    for mode in ("raw", "relaxed"):
        assert counts["rankings"][mode]["sun_msun_cross_plus"] == pytest.approx(200 / 3)
