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


def groups(n: int, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    """Connected groups among ``n`` items linked by matching ``pairs``.

    Pairs joined through a chain belong to the same group (prototype-level
    grouping). Returns an integer array of length ``n`` with labels ``0..G-1``
    assigned in order of first appearance.
    """
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in _iter_pairs(n, pairs):
        ri, rj = find(i), find(j)
        if ri != rj:
            if rank[ri] < rank[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            if rank[ri] == rank[rj]:
                rank[ri] += 1

    remap: dict[int, int] = {}
    labels = [0] * n
    for idx in range(n):
        root = find(idx)
        label = remap.get(root)
        if label is None:
            label = len(remap)
            remap[root] = label
        labels[idx] = label
    return np.array(labels, dtype=np.int64)


def group_yield(labels: Sequence[int] | np.ndarray, n_attempts: int) -> float:
    """Percentage of ``n_attempts`` that yield a distinct group.

    Each distinct group present in ``labels`` counts once regardless of how
    many hits belong to it (equivalently, each hit in a group of size ``c``
    keeps weight ``1/c``), giving ``100 * n_groups / n_attempts``.
    """
    if n_attempts <= 0:
        raise ValueError(f"n_attempts must be positive, got {n_attempts}")
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels_arr.shape}")
    n_groups = int(np.unique(labels_arr).size)
    return 100.0 * n_groups / n_attempts


def expected_groups(labels: Sequence[int] | np.ndarray, k: int) -> float | None:
    """Expected number of distinct groups in a draw of ``k`` items without replacement.

    Equal to ``sum_t (1 - C(m - n_t, k) / C(m, k))`` over groups ``t`` of size
    ``n_t`` among ``m = len(labels)`` items, so runs with different hit counts
    can be compared at a common draw size (e.g. 400 hits). Returns ``None``
    when ``m < k``.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {labels_arr.shape}")
    m = int(labels_arr.size)
    if m < k:
        return None
    if k == 0:
        return 0.0

    _, counts = np.unique(labels_arr, return_counts=True)
    sizes, mults = np.unique(counts, return_counts=True)

    valid = (m - sizes) >= k
    prob_present = np.ones(sizes.size, dtype=np.float64)
    if np.any(valid):
        a = sizes[valid]
        log_absent = (gammaln(m - a + 1) - gammaln(m + 1)) - (
            gammaln(m - a - k + 1) - gammaln(m - k + 1)
        )
        prob_present[valid] = -np.expm1(log_absent)
    return float(np.dot(mults, prob_present))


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
