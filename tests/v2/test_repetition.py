"""Tests for v2 repetition metrics."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest

from lemat_genbench.v2.repetition import (
    earlier_matches,
    expected_groups,
    group_yield,
    groups,
    uniqueness_curve,
)


def _brute_force_expected_groups(labels: np.ndarray, k: int) -> float:
    subsets = list(itertools.combinations(range(len(labels)), k))
    return sum(len({int(labels[i]) for i in subset}) for subset in subsets) / len(
        subsets
    )


def _brute_force_uniqueness_rate(
    n: int,
    pairs: list[tuple[int, int]],
    k: int,
    counted: np.ndarray | None = None,
) -> float:
    pair_set = {(min(i, j), max(i, j)) for i, j in pairs if i != j}
    mask = (
        np.ones(n, dtype=bool) if counted is None else np.asarray(counted, dtype=bool)
    )
    subsets = list(itertools.combinations(range(n), k))
    total_rate = 0.0
    for subset in subsets:
        unique_count = 0
        for pos, item in enumerate(subset):
            if not mask[item]:
                continue
            if not any((prev, item) in pair_set for prev in subset[:pos]):
                unique_count += 1
        total_rate += unique_count / k
    return total_rate / len(subsets)


def test_groups_chains_and_first_appearance_order():
    # 0 is alone; (1, 3) form a pair; 2-4-5 is a non-transitive chain
    labels = groups(6, [(2, 4), (4, 5), (1, 3)])
    assert labels.dtype == np.int64
    assert labels.tolist() == [0, 1, 2, 1, 2, 2]

    # Duplicate, reversed, and self pairs do not change grouping
    labels_noisy = groups(6, [(5, 4), (4, 2), (2, 4), (3, 1), (0, 0)])
    assert labels_noisy.tolist() == [0, 1, 2, 1, 2, 2]

    # Numpy 2D array input and empty cases
    assert groups(4, np.empty((0, 2), dtype=int)).tolist() == [0, 1, 2, 3]
    assert groups(0, []).tolist() == []


def test_group_yield_hand_worked():
    assert group_yield([0, 0, 1, 1, 1], n_attempts=10) == pytest.approx(20.0)
    # Filtered hit labels with non-contiguous IDs
    assert group_yield([2, 5, 5, 9], n_attempts=8) == pytest.approx(37.5)
    assert group_yield([], n_attempts=5) == 0.0


def test_earlier_matches_non_transitive_chain_and_clique():
    # Non-transitive chain 0-1-2-3 plus 3-clique {4, 5, 6}
    pairs = [(0, 1), (1, 2), (2, 3), (4, 5), (4, 6), (5, 6)]
    b = earlier_matches(7, pairs)
    assert b.dtype == np.int64
    assert b.tolist() == [0, 1, 1, 1, 0, 1, 2]

    # Duplicate, reversed, and self pairs are canonicalized
    noisy = pairs + [(2, 1), (4, 6), (3, 3)]
    assert earlier_matches(7, noisy).tolist() == [0, 1, 1, 1, 0, 1, 2]
    assert earlier_matches(3, []).tolist() == [0, 0, 0]
    assert earlier_matches(0, []).tolist() == []


def test_expected_groups_hand_worked_and_edge_cases():
    # m = 4 with group sizes (2, 1, 1)
    labels = [0, 0, 1, 2]
    assert expected_groups(labels, 0) == 0.0
    assert expected_groups(labels, 1) == pytest.approx(1.0)
    assert expected_groups(labels, 2) == pytest.approx(11.0 / 6.0)
    assert expected_groups(labels, 3) == pytest.approx(2.5)
    assert expected_groups(labels, 4) == pytest.approx(3.0)
    assert expected_groups(labels, 5) is None

    # Non-contiguous labels give identical values
    assert expected_groups([10, 10, 20, 30], 2) == pytest.approx(11.0 / 6.0)

    # Empty labels
    assert expected_groups([], 1) is None
    assert expected_groups([], 0) == 0.0


def test_expected_groups_matches_exhaustive_enumeration():
    # N = 7 with a non-transitive chain 0-1-2-3, pair 4-5, singleton 6
    pairs = [(0, 1), (1, 2), (2, 3), (4, 5)]
    labels = groups(7, pairs)
    assert labels.tolist() == [0, 0, 0, 0, 1, 1, 2]

    for k in range(1, 8):
        got = expected_groups(labels, k)
        want = _brute_force_expected_groups(labels, k)
        assert got == pytest.approx(want, abs=1e-12)
    assert expected_groups(labels, 8) is None


@pytest.mark.parametrize(
    "counted",
    [
        None,
        np.array([True, True, False, True, True, False, True]),
        np.array([False, True, True, True, False, True, False]),
    ],
)
def test_uniqueness_curve_matches_exhaustive_enumeration(counted):
    # N = 7 with non-transitive chain 0-1-2-3, clique {4, 5}, isolated 6, plus cross-link 1-4
    pairs = [(0, 1), (1, 2), (2, 3), (4, 5), (1, 4)]
    earlier = earlier_matches(7, pairs)
    budgets = list(range(1, 8))

    got = uniqueness_curve(earlier, budgets, counted=counted)
    want = np.array(
        [_brute_force_uniqueness_rate(7, pairs, k, counted=counted) for k in budgets]
    )
    np.testing.assert_allclose(got, want, atol=1e-12, rtol=1e-12)


def test_uniqueness_curve_boundary_properties():
    # N = 7: item 6 is invalid (no matches, counted=False); items 0-1-2 form a chain; 3-4 match; 5 is unique
    pairs = [(0, 1), (1, 2), (3, 4)]
    earlier = earlier_matches(7, pairs)
    counted = np.array([True, True, True, True, True, True, False])

    rates = uniqueness_curve(earlier, [1, 7], counted=counted)
    # k = 1 gives the share counted (6 / 7)
    assert rates[0] == pytest.approx(6.0 / 7.0)
    # k = N gives the plain unique rate: items 0, 3, 5 have b_i == 0 and are counted -> 3 / 7
    assert rates[1] == pytest.approx(3.0 / 7.0)

    # No matches gives a flat curve equal to the share counted
    no_match_rates = uniqueness_curve(
        earlier_matches(7, []), [1, 2, 4, 7], counted=counted
    )
    np.testing.assert_allclose(no_match_rates, np.full(4, 6.0 / 7.0), atol=1e-12)

    # All uncounted gives all zeros; empty budgets gives empty float array
    np.testing.assert_array_equal(
        uniqueness_curve(earlier, [1, 4, 7], counted=np.zeros(7, dtype=bool)),
        np.zeros(3),
    )
    assert uniqueness_curve(earlier, []).tolist() == []


def test_transitive_equivalence_links_uniqueness_curve_and_expected_groups():
    # When matches form disjoint cliques and all items are counted, k * rate(k) == expected_groups(labels, k)
    pairs = [(0, 1), (0, 2), (1, 2), (3, 4)]
    labels = groups(6, pairs)
    earlier = earlier_matches(6, pairs)
    budgets = np.arange(1, 7)
    rates = uniqueness_curve(earlier, budgets)
    expected = np.array([expected_groups(labels, int(k)) for k in budgets])
    np.testing.assert_allclose(budgets * rates, expected, atol=1e-12)


def test_large_scale_numerical_stability_and_speed():
    n = 10_000
    budgets = np.linspace(1, n, 50, dtype=np.int64)
    assert budgets.size == 50 and budgets[0] == 1 and budgets[-1] == n

    # Worst case for uniqueness_curve: all N distinct b_i (complete clique of size N -> exact rate is 1/k)
    clique_earlier = np.arange(n, dtype=np.int64)
    t0 = time.perf_counter()
    rates = uniqueness_curve(clique_earlier, budgets)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert np.all(np.isfinite(rates))
    np.testing.assert_allclose(rates, 1.0 / budgets, rtol=1e-9, atol=1e-11)

    # 100 equal groups of 100: compare uniqueness_curve against expected_groups and check monotonicity
    labels = np.repeat(np.arange(100, dtype=np.int64), 100)
    block_earlier = np.tile(np.arange(100, dtype=np.int64), 100)
    block_rates = uniqueness_curve(block_earlier, budgets)
    assert np.all(np.isfinite(block_rates))
    assert np.all(np.diff(block_rates) <= 1e-12)
    assert block_rates[0] == pytest.approx(1.0, abs=1e-12)
    assert block_rates[-1] == pytest.approx(100.0 / n, abs=1e-12)

    eg_400 = expected_groups(labels, 400)
    assert eg_400 is not None and np.isfinite(eg_400)
    rate_400 = uniqueness_curve(block_earlier, [400])[0]
    assert eg_400 == pytest.approx(400.0 * rate_400, rel=1e-8)

    # All singletons at N = 10,000, k = 400 -> 400.0; all identical -> 1.0
    assert expected_groups(np.arange(n), 400) == pytest.approx(400.0, rel=1e-9)
    assert expected_groups(np.zeros(n, dtype=np.int64), 400) == pytest.approx(
        1.0, abs=1e-12
    )


def test_input_validation():
    with pytest.raises(ValueError):
        groups(-1, [])
    with pytest.raises(ValueError):
        groups(3, [(0, 3)])
    with pytest.raises(ValueError):
        earlier_matches(3, [(-1, 2)])
    with pytest.raises(ValueError):
        group_yield([0, 1], n_attempts=0)
    with pytest.raises(ValueError):
        expected_groups([0, 1], -1)
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [0])
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [3])
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [1], counted=[True])
