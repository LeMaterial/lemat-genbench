import numpy as np
import pytest
from test_matching import cscl, make_reference_dataset, rocksalt
from test_score import CONFIG, scored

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


def cross_index(entries, tmp_path):
    return CrossIndex(ReferenceIndex(make_reference_dataset(entries)), tmp_path)


def test_groups_pair_by_share_and_shared_element():
    krb = shares({"K": 1, "Rb": 1, "Cl": 2})
    assert {g: v for g, v in krb} == {frozenset({"K", "Rb"}): 0.5, frozenset({"Cl"}): 0.5}
    assert paired(krb, shares({"K": 1, "Cl": 1}))
    assert not paired(krb, shares({"K": 1, "Cl": 2}))
    assert not paired(shares({"Na": 1, "Cl": 1}), shares({"K": 1, "Br": 1}))


def test_subsystems_and_supersystems_match(tmp_path):
    cross = cross_index([("kcl", rocksalt("K", "Cl", 6.3)), ("cscl", cscl("Cs"))], tmp_path)
    found = cross_matches([mixed(), cscl("K", "Cl", 3.7), None, rocksalt("Na", "Br")], cross)
    # A K/Rb mix of KCl is its supersystem; CsCl-type KCl has another symmetry; NaBr shares no system.
    assert found == ["kcl", None, None, None]
    # The other way round, KCl is a subsystem of the K/Rb mix, and forked workers agree.
    cross = cross_index([("krbcl", mixed())], tmp_path / "other")
    assert cross_matches([rocksalt("K", "Cl", 6.3), rocksalt("Rb", "Cl", 6.3), cscl("K")], cross, jobs=2) == ["krbcl", "krbcl", None]


def test_keys_are_cached(tmp_path):
    cross_index([("kcl", rocksalt("K", "Cl", 6.3))], tmp_path)
    [path] = tmp_path.glob("cross_keys_*.parquet")
    assert cross_index([("kcl", rocksalt("K", "Cl", 6.3))], tmp_path).rows == {("Cl1K1", 225, 2): [0]}
    assert list(tmp_path.glob("cross_keys_*.parquet")) == [path]


def test_cross_unique_keeps_the_first_in_order():
    structures = [mixed(), rocksalt("K", "Cl", 6.3), cscl("K"), None]
    assert cross_unique(structures, [1, 0, 2, 3]).tolist() == [False, True, True, False]
    assert cross_unique(structures, [0, 1, 2]).tolist() == [True, False, True, False]


def test_score_ranks_xsun(tmp_path):
    records = [scored(rocksalt("Na", "Cl", 6.0), -0.05, True), scored(cscl("Cs"), 0.05, True)]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    index = ReferenceIndex(make_reference_dataset([("nakcl", mixed("Na", "K", 6.0))]))
    df, counts, _ = score(records, CONFIG, index, lambda s: [True] * len(s), cross=CrossIndex(index, tmp_path))
    # NaCl is new to plain novelty but a subsystem of the Na/K mix, so only CsCl counts for ×-SUN.
    assert df.novel.tolist() == [True, True] and df.cross_known.tolist() == [True, False]
    assert df.relaxed_xsun_mace.tolist() == [False, True]
    for mode in ("raw", "relaxed"):
        assert counts["rankings"][mode]["sun_msun"] == pytest.approx(100)
        assert counts["rankings"][mode]["sun_msun_cross"] == pytest.approx(50)
    assert np.all(df.relaxed_cross_known_orb == df.cross_known)
