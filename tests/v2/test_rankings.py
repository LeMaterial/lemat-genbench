"""Tests for protocol v2 rankings."""

import pytest

from lemat_genbench.v2.rankings import (
    credited,
    drift_rate,
    rule_rate,
    symmetry_rate,
    within_band,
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


def test_within_band_absent_feature_and_exact_limit():
    # Empty input gives 0.
    assert within_band([], {"Fe": 50}, 100) == 0.0

    # Feature absent from reference (q = 0):
    # 10 structures all carrying "Unseen" -> p = 1.0, w = min(1, 0.01 / 1.0) = 0.01, sum = 0.1.
    assert within_band([("Unseen",)] * 10, {"Fe": 100}, 100) == pytest.approx(0.1)
    # 1 of 200 structures carries "Unseen" -> p = 0.005 <= 0.01 -> w = 1.0, sum = 200.
    feats = [("Unseen",)] + [("Fe",)] * 199
    assert within_band(feats, {"Fe": 100}, 100) == pytest.approx(200.0)

    # Feature exactly on the limit: q = 20/100 = 0.2 -> limit = 1.5 * 0.2 + 0.01 = 0.31.
    known = {"Fe": 20, "O": 100}
    at_limit = [("Fe",)] * 31 + [("O",)] * 69
    assert within_band(at_limit, known, 100) == pytest.approx(100.0)

    # Twice the limit: p("Fe") = 0.62 -> w("Fe") = 0.31 / 0.62 = 0.5 -> 62*0.5 + 38*1 = 69.
    above_limit = [("Fe",)] * 62 + [("O",)] * 38
    assert within_band(above_limit, known, 100) == pytest.approx(69.0)

    # Structure with multiple features takes the lowest weight of its features.
    # 2 structures: {"Fe", "Unseen"} and {"O"} with known={"Fe": 100, "O": 100}, n=100.
    # p("Unseen") = 0.5, q = 0 -> w("Unseen") = 0.01 / 0.5 = 0.02.
    # First structure gets min(1.0, 0.02) = 0.02; second gets 1.0 -> sum = 1.02.
    assert within_band(
        [["Fe", "Unseen", "Fe"], ["O"]], {"Fe": 100, "O": 100}, 100
    ) == pytest.approx(1.02)


def test_drift_rate_elements_and_count_without_collision():
    # Reference has n=100: O in 100%, Fe in 20% (limit 0.31), unary=100%, binary=0% (limit 0.01).
    # Also include adversarial element key "1" with count 0 to verify element names and counts
    # never collide as keys.
    reference = {
        "n": 100,
        "elements": {"O": 100, "Fe": 20, "1": 0},
        "n_elements": [100, 0],
        "space_group": [100] + [0] * 229,
    }
    # 2 credited structures out of n_attempts=10:
    # 0: ["O"] -> ("el","O") q=1, ("n",1) q=1 -> both weights 1.0 -> structure weight 1.0.
    # 1: ["O", "Fe"] -> ("el","O") w=1, ("el","Fe") p=0.5 limit=0.31 w=0.62,
    #                    ("n",2) p=0.5 limit=0.01 w=0.02 -> lowest weight is 0.02.
    # Sum = 1.02; rate = 100 * 1.02 / 10 = 10.2%.
    cred = {"orb": [True, True, False]}
    elements = [["O"], ["O", "Fe"], ["1"]]
    assert drift_rate(cred, elements, reference, n_attempts=10) == pytest.approx(10.2)

    # Now credit only structure 2 with element "1" (absent in reference, q=0) and count 1 (q=1):
    # If element "1" collided with count 1, weight would be 1.0 instead of 0.01.
    cred_collision = {"orb": [False, False, True]}
    assert drift_rate(
        cred_collision, elements, reference, n_attempts=10
    ) == pytest.approx(0.1)


def test_symmetry_rate_and_undetermined_zero():
    sg_counts = [0] * 230
    sg_counts[224] = 100  # space group 225 (1-indexed) has q = 1.0
    reference = {
        "n": 100,
        "elements": {},
        "n_elements": [],
        "space_group": sg_counts,
    }
    # 2 credited structures for orb: SG 225 (w=1.0) and SG 0 (undetermined, q=0, p=0.5, w=0.02).
    # orb sum = 1.02 -> 10.2% of 10 attempts.
    # 2 credited structures for mace: both SG 225 -> sum = 2.0 -> 20.0% of 10 attempts.
    # Mean over models = (10.2 + 20.0) / 2 = 15.1%.
    cred = {"orb": [True, True, False], "mace": [True, True, False]}
    space_groups = {"orb": [225, 0, 1], "mace": [225, 225, 1]}
    assert symmetry_rate(cred, space_groups, reference, n_attempts=10) == pytest.approx(
        15.1
    )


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


def test_mean_over_models_differs_from_pooled():
    # Two models credit disjoint features that are both absent from the reference (q = 0, limit = 0.01).
    # Per-model: each model has 10 credited structures all with its own unseen feature -> p = 1.0,
    # weight = 0.01, sum = 0.1 -> 0.1% of 100 attempts. Mean over the 2 models = 0.1%.
    # Pooled across both models: 20 structures (10 A + 10 B) -> p(A) = p(B) = 0.5, weight = 0.02,
    # sum = 0.4, per-model average = 0.2% (double the true per-model mean!).
    reference = {
        "n": 100,
        "elements": {"A": 0, "B": 0},
        "n_elements": [100],
        "space_group": [0] * 230,
    }
    cred = {
        "orb": [True] * 10 + [False] * 10,
        "mace": [False] * 10 + [True] * 10,
    }
    elements = [["A"]] * 10 + [["B"]] * 10
    space_groups = [1] * 10 + [2] * 10

    # Hand-worked pooled value (per model, in % of 100 attempts):
    pooled_drift = (
        within_band(
            [[("el", "A"), ("n", 1)]] * 10 + [[("el", "B"), ("n", 1)]] * 10,
            {("el", "A"): 0, ("el", "B"): 0, ("n", 1): 100},
            100,
        )
        / 2
    )  # = 0.2%
    pooled_sym = within_band([(1,)] * 10 + [(2,)] * 10, {}, 100) / 2  # = 0.2%

    got_drift = drift_rate(cred, elements, reference, n_attempts=100)
    got_sym = symmetry_rate(cred, space_groups, reference, n_attempts=100)

    assert got_drift == pytest.approx(0.1)
    assert got_sym == pytest.approx(0.1)
    assert got_drift != pytest.approx(pooled_drift)
    assert got_sym != pytest.approx(pooled_sym)
