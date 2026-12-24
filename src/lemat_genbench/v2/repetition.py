"""Repetition metrics computed from pairwise structure matches."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence

import numpy as np
from scipy.special import gammaln


def _iter_pairs(n: int, pairs: Iterable[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if isinstance(pairs, np.ndarray):
        pairs = pairs.tolist()
    for i, j in pairs:
        i, j = int(i), int(j)
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError(f"pair ({i}, {j}) out of range for n={n}")
        yield i, j


def earlier_matches(n: int, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    """Count of earlier items ``j < i`` that directly match each item ``i``.

    Only direct pairs count (no transitive closure); duplicate or reversed
    pairs are canonicalized and counted once.
    """
    seen: set[int] = set()
    counts = [0] * n
    for i, j in _iter_pairs(n, pairs):
        if i == j:
            continue
        if i > j:
            i, j = j, i
        key = i * n + j
        if key not in seen:
            seen.add(key)
            counts[j] += 1
    return np.array(counts, dtype=np.int64)


def uniqueness_curve(
    earlier: Sequence[int] | np.ndarray,
    budgets: Sequence[int] | np.ndarray,
    counted: Sequence[bool] | np.ndarray | None = None,
) -> np.ndarray:
    """Expected unique rate at each budget ``k`` in ``budgets``.

    Models taking a uniformly random subset of ``k`` of the ``N = len(earlier)``
    attempts while preserving their order. Item ``i`` is counted as unique in
    the subset when ``counted[i]`` is true, ``i`` is drawn, and none of its
    ``b_i = earlier[i]`` earlier matches is drawn:

        rate(k) = (1 / k) * sum_{counted i} C(N - 1 - b_i, k - 1) / C(N, k)
                = (1 / N) * sum_{counted i} C(N - 1 - b_i, k - 1) / C(N - 1, k - 1)

    ``counted`` optionally restricts the sum (e.g. to valid or novel items);
    ``None`` counts all items. Rates are returned as fractions of ``k``.
    """
    earlier_arr = np.asarray(earlier)
    if earlier_arr.ndim != 1:
        raise ValueError(f"earlier must be 1D, got shape {earlier_arr.shape}")
    if earlier_arr.size > 0 and not np.issubdtype(earlier_arr.dtype, np.integer):
        raise ValueError(
            f"earlier must contain integers, got dtype {earlier_arr.dtype}"
        )
    earlier_arr = earlier_arr.astype(np.int64, copy=False)
    n = int(earlier_arr.size)
    if n > 0 and (np.any(earlier_arr < 0) or np.any(earlier_arr >= n)):
        raise ValueError(f"earlier values must satisfy 0 <= b_i < {n}")

    if counted is not None:
        counted_arr = np.asarray(counted, dtype=bool)
        if counted_arr.ndim != 1 or counted_arr.size != n:
            raise ValueError(
                f"counted must be 1D of length {n}, got shape {counted_arr.shape}"
            )
        active = earlier_arr[counted_arr]
    else:
        active = earlier_arr

    budgets_raw = np.asarray(budgets)
    if budgets_raw.ndim != 1:
        raise ValueError(f"budgets must be 1D, got shape {budgets_raw.shape}")
    if budgets_raw.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.issubdtype(budgets_raw.dtype, np.integer):
        raise ValueError(
            f"budgets must contain integers, got dtype {budgets_raw.dtype}"
        )
    budgets_arr = budgets_raw.astype(np.int64, copy=False)
    if np.any(budgets_arr < 1) or np.any(budgets_arr > n):
        raise ValueError(f"budgets must satisfy 1 <= k <= {n}")

    if active.size == 0:
        return np.zeros(budgets_arr.size, dtype=np.float64)

    b_vals, b_counts = np.unique(active, return_counts=True)
    k = budgets_arr[:, None]
    b = b_vals[None, :]
    valid = b <= (n - k)
    b_safe = np.where(valid, b, 0)
    log_p = (gammaln(n - b_safe) - gammaln(n - b_safe - k + 1)) - (
        gammaln(n) - gammaln(n - k + 1)
    )
    probs = np.where(valid, np.exp(log_p), 0.0)
    return (probs @ b_counts) / n
