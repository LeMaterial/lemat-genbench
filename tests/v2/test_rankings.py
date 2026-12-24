"""Tests for protocol v2 rankings."""

import pytest

from lemat_genbench.v2.rankings import (
    credited,
    rule_rate,
)
from lemat_genbench.v2.views import raw_view, relaxed_view


def test_credited_relaxed_and_raw_modes():
    raw = raw_view(
        energy=[-0.05, 0.05, -0.05, 0.2],
        novel=[True, True, True, True],
        plausible=[True, True, True, True],
        pairs=[],
    )
    # Attempt 0: raw SUN, stays novel in orb, loses novelty on relaxation in mace.
    # Attempt 1: raw mSUN, stays novel in both, unstable in orb (not relaxed SUN/mSUN).
    # Attempt 2: raw SUN, invalid ("step cap") in orb -> not novel in orb's relaxed cell.
    # Attempt 3: raw unstable, becomes relaxed SUN in orb.
    v_orb = relaxed_view(
        [-0.05, 0.3, -0.05, -0.05],
        [None, None, "step cap", None],
        [True, True, True, True],
        [True, True, True, True],
        [],
    )
    v_mace = relaxed_view(
        [-0.05, 0.05, -0.05, 0.3],
        [None, None, None, None],
        [True, True, True, True],
        [False, True, True, True],
        [],
    )
    relaxed = {"orb": v_orb, "mace": v_mace}

    c_rel = credited(raw, relaxed, "relaxed")
    assert c_rel["orb"].tolist() == [True, False, False, True]
    assert c_rel["mace"].tolist() == [False, True, True, False]

    c_raw = credited(raw, relaxed, "raw")
    # orb: raw hit is [T, T, T, F], orb novel is [T, T, F, T] -> [T, T, F, F]
    assert c_raw["orb"].tolist() == [True, True, False, False]
    # mace: raw hit is [T, T, T, F], mace novel is [F, T, T, T] -> [F, T, T, F]
    assert c_raw["mace"].tolist() == [False, True, True, False]

    with pytest.raises(ValueError):
        credited(raw, relaxed, "other")


def test_rule_rate_shared_and_per_model():
    cred = {
        "orb": [True, True, False, True],
        "mace": [True, False, True, True],
    }
    # Shared allowed mask: orb keeps 2 (indices 0, 1), mace keeps 1 (index 0) -> (20 + 10) / 2 = 15%.
    assert rule_rate(cred, [True, True, False, False], n_attempts=10) == pytest.approx(
        15.0
    )
    # Per-model allowed mask: orb keeps 3 (30%), mace keeps 1 (10%) -> 20%.
    allowed_by_model = {
        "orb": [True, True, True, True],
        "mace": [False, False, True, False],
    }
    assert rule_rate(cred, allowed_by_model, n_attempts=10) == pytest.approx(20.0)
    assert rule_rate({}, [], n_attempts=10) == 0.0
