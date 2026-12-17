"""Tests for protocol v2 raw and relaxed views."""

import numpy as np
import pytest

from lemat_genbench.v2.views import (
    earlier_match,
    rates,
    raw_view,
    reason,
    relaxed_view,
    unique_among,
)


def _brute_unique(members, pairs, keep):
    n = len(members)
    adj = {i: set() for i in range(n)}
    for i, j in pairs:
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
    out = np.zeros(n, dtype=bool)
    for k in range(n):
        if not members[k]:
            continue
        if keep == "first":
            out[k] = not any(members[i] for i in adj[k] if i < k)
        else:
            out[k] = not any(members[j] for j in adj[k] if j > k)
    return out


def test_unique_among_chain_nontransitive():
    # Chain A-B, B-C without A-C: C still duplicates B even though B duplicates A.
    pairs = [(0, 1), (1, 2)]
    assert unique_among([True, True, True], pairs, keep="first").tolist() == [
        True,
        False,
        False,
    ]
    assert unique_among([True, True, True], pairs, keep="last").tolist() == [
        False,
        False,
        True,
    ]
    # Non-members never eliminate members or bridge matches.
    assert unique_among([True, False, True], pairs, keep="first").tolist() == [
        True,
        False,
        True,
    ]
    assert unique_among([False, True, True], pairs, keep="first").tolist() == [
        False,
        True,
        False,
    ]
    assert unique_among([False, True, True], pairs, keep="last").tolist() == [
        False,
        False,
        True,
    ]


def test_unique_among_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(0, 15))
        members = rng.random(n) < 0.6
        pairs = [
            (i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.25
        ]
        for keep in ("first", "last"):
            got = unique_among(members, pairs, keep=keep)
            expected = _brute_unique(members, pairs, keep)
            assert got.tolist() == expected.tolist()
    with pytest.raises(ValueError):
        unique_among([True], [], keep="middle")


def test_earlier_match_names_the_first_member_matched():
    # Chain A-B, B-C, A-C: C is dropped for A, the earliest; non-members never count.
    assert earlier_match([True, True, True], [(1, 2), (0, 1), (0, 2)]).tolist() == [-1, 0, 0]
    assert earlier_match([False, True, True], [(0, 1), (1, 2), (0, 2)]).tolist() == [-1, -1, 1]
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(0, 12))
        members = rng.random(n) < 0.6
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.3]
        got = earlier_match(members, pairs)
        assert (members & (got < 0)).tolist() == unique_among(members, pairs).tolist()


def test_reason_every_case_and_boundaries():
    assert reason() is None
    # 1. not relaxed
    assert reason(submitted_valid=False) == "not relaxed"
    assert reason(dropped=True) == "not relaxed"
    # 2. incomplete
    assert reason(complete=False) == "incomplete"
    assert reason(energy=np.nan) == "incomplete"
    assert reason(energy=np.inf) == "incomplete"
    assert reason(energy=-np.inf) == "incomplete"
    assert reason(energy=None) == "incomplete"
    # 3. relaxation failed (strict > 100 A, > 5 or < 1/5)
    assert reason(rmsd=100.0) is None
    assert reason(rmsd=100.01) == "relaxation failed"
    assert reason(rmsd=np.nan) == "relaxation failed"
    assert reason(volume_ratio=5.0) is None
    assert reason(volume_ratio=5.01) == "relaxation failed"
    assert reason(volume_ratio=1 / 5) is None
    assert reason(volume_ratio=0.199) == "relaxation failed"
    assert reason(volume_ratio=0.0) == "relaxation failed"
    # 4. step cap
    assert reason(converged=False) == "step cap"
    # 5. invalid endpoint
    assert reason(endpoint_valid=False) == "invalid endpoint"
    # 6. too sparse (strict > 100 A^3)
    assert reason(volume_per_atom=100.0) is None
    assert reason(volume_per_atom=100.01) == "too sparse"
    # 7. energy implausibly low (strict < -0.2 eV/atom)
    assert reason(energy=-0.2) is None
    assert reason(energy=-0.2001) == "energy implausibly low"


def test_reason_priority_order():
    # Start with every failure triggered and clear them in exact priority order.
    kwargs = dict(
        submitted_valid=False,
        dropped=True,
        complete=False,
        rmsd=200.0,
        volume_ratio=10.0,
        converged=False,
        endpoint_valid=False,
        volume_per_atom=150.0,
        energy=-0.5,
    )
    assert reason(**kwargs) == "not relaxed"

    kwargs["submitted_valid"] = True
    kwargs["dropped"] = False
    assert reason(**kwargs) == "incomplete"

    kwargs["complete"] = True
    assert reason(**kwargs) == "relaxation failed"

    kwargs["rmsd"] = 1.0
    assert reason(**kwargs) == "relaxation failed"  # volume_ratio still 10.0

    kwargs["volume_ratio"] = 1.0
    assert reason(**kwargs) == "step cap"

    kwargs["converged"] = True
    assert reason(**kwargs) == "invalid endpoint"

    kwargs["endpoint_valid"] = True
    assert reason(**kwargs) == "too sparse"

    kwargs["volume_per_atom"] = 20.0
    assert reason(**kwargs) == "energy implausibly low"

    kwargs["energy"] = -0.2
    assert reason(**kwargs) is None


def test_raw_view_duplicates_before_energy_and_boundaries():
    # 0: unstable finite; 1: stable duplicate of 0 -> gets no credit.
    # 2: non-finite; 3: e=0.0 duplicate of 2 -> NOT shadowed by 2, counts as SUN.
    # 4: e=0.1 -> mSUN (exact upper bound); 5: e=0.1001 -> neither.
    # 6: e=-0.2 -> SUN (exact plausibility bound, plausible=True).
    # 7: implausible; 8: non-novel.
    energy = [0.5, -0.05, np.nan, 0.0, 0.1, 0.1001, -0.2, -0.05, -0.05]
    novel = [True, True, True, True, True, True, True, True, False]
    plausible = [True, True, True, True, True, True, True, False, True]
    pairs = [(0, 1), (2, 3)]

    out = raw_view(energy, novel, plausible, pairs)
    assert out["sun"].tolist() == [
        False,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
    ]
    assert out["msun"].tolist() == [
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert not np.any(out["sun"] & out["msun"])


def test_relaxed_view_plausibility_boundaries_and_novelty():
    # 0: e=-0.2 (exact bound) -> SUN
    # 1: e=0.0 (exact bound) -> SUN, also metastable
    # 2: e=0.1 (exact bound) -> mSUN, metastable but not stable
    # 3: e=0.1001 -> valid, unique, novel, not metastable
    # 4: too sparse (e=-0.05) -> valid, unique, novel, NOT stable/metastable/SUN/mSUN
    # 5: matches 4 (which is valid!) -> valid, novel, NOT unique, NOT SUN
    # 6: energy implausibly low (e=-0.2001) -> valid, unique, novel, NOT stable/metastable/SUN/mSUN
    # 7: step cap -> invalid (all False), does NOT shadow 8
    # 8: matches 7, e=0.05 -> valid, unique, novel, mSUN
    # 9: novel as submitted, NOT novel as relaxed (or failed novelty check -> False) -> not novel
    # 10: NOT novel as submitted, novel as relaxed -> not novel
    energies = [
        -0.2,
        0.0,
        0.1,
        0.1001,
        -0.05,
        -0.05,
        -0.2001,
        -0.05,
        0.05,
        -0.05,
        -0.05,
    ]
    reasons = [
        reason(energy=-0.2),
        reason(energy=0.0),
        reason(energy=0.1),
        reason(energy=0.1001),
        reason(volume_per_atom=120.0, energy=-0.05),
        reason(energy=-0.05),
        reason(energy=-0.2001),
        reason(converged=False, energy=-0.05),
        reason(energy=0.05),
        reason(energy=-0.05),
        reason(energy=-0.05),
    ]
    submitted_novel = [True] * 10 + [False]
    endpoint_novel = [True] * 9 + [False, True]
    pairs = [(4, 5), (7, 8)]

    out = relaxed_view(energies, reasons, submitted_novel, endpoint_novel, pairs)

    assert out["valid"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    assert out["stable"].tolist() == [
        True,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
    ]
    assert out["metastable"].tolist() == [
        True,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        True,
        True,
    ]
    assert out["unique"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        True,
    ]
    assert out["novel"].tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        False,
        False,
    ]
    assert out["sun"].tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert out["msun"].tolist() == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    assert not np.any(out["sun"] & out["msun"])


def test_rates_per_model_and_mean():
    # 10 attempts total, only 4 entries checked per model (simulating failures included in n_attempts).
    v_orb = relaxed_view(
        [-0.05, 0.05, 0.2, -0.05],
        [None, None, None, "step cap"],
        [True, True, True, True],
        [True, True, True, True],
        [],
    )
    v_mace = relaxed_view(
        [-0.05, -0.05, 0.05, 0.2],
        [None, None, None, None],
        [True, True, True, True],
        [True, True, False, True],
        [],
    )
    res = rates({"orb": v_orb, "mace": v_mace}, n_attempts=10)
    assert res["per_model"]["orb"] == pytest.approx(
        {
            "valid": 30.0,
            "stable": 10.0,
            "metastable": 20.0,
            "unique": 30.0,
            "novel": 30.0,
            "sun": 10.0,
            "msun": 10.0,
        }
    )
    assert res["per_model"]["mace"] == pytest.approx(
        {
            "valid": 40.0,
            "stable": 20.0,
            "metastable": 30.0,
            "unique": 40.0,
            "novel": 30.0,
            "sun": 20.0,
            "msun": 0.0,
        }
    )
    assert res["mean"] == pytest.approx(
        {
            "valid": 35.0,
            "stable": 15.0,
            "metastable": 25.0,
            "unique": 35.0,
            "novel": 30.0,
            "sun": 15.0,
            "msun": 5.0,
        }
    )
    assert rates({}, n_attempts=10) == {"per_model": {}, "mean": {}}
    assert rates({"orb": v_orb}, n_attempts=0)["mean"]["sun"] == 0.0
