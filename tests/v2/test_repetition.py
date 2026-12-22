"""Tests for v2 repetition metrics."""

import itertools
import time

import numpy as np
import pytest

from lemat_genbench.v2.repetition import earlier_matches, uniqueness_curve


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

    # 100 equal groups of 100: check monotonicity
    block_earlier = np.tile(np.arange(100, dtype=np.int64), 100)
    block_rates = uniqueness_curve(block_earlier, budgets)
    assert np.all(np.isfinite(block_rates))
    assert np.all(np.diff(block_rates) <= 1e-12)
    assert block_rates[0] == pytest.approx(1.0, abs=1e-12)
    assert block_rates[-1] == pytest.approx(100.0 / n, abs=1e-12)


def test_input_validation():
    with pytest.raises(ValueError):
        earlier_matches(3, [(-1, 2)])
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [0])
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [3])
    with pytest.raises(ValueError):
        uniqueness_curve([0, 1], [1], counted=[True])
