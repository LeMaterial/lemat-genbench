"""Expected kept counts in uniform random subsets of a set's attempts.

An item is an (attempt, blocking attempts) pair; in a subset it is kept when its
attempt is in the subset and none of its blocking attempts is. ``subset_moments``
gives the exact mean and variance of the kept count for every subset size of a
grid. ``duplicate_groups`` builds its unique, novel and UN curves on it, and the
hacking metrics their sample budgets. Only numpy and scipy are imported, so the
module loads fast.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def subset_moments(n_attempts, items, grid):
    """Mean and variance of the number of items kept in a uniform random subset
    of n of the attempts, for each n of the grid.

    An item is an (attempt, blocking attempts) pair; it is kept when its attempt
    is in the subset and none of its blocking attempts is. Several items may
    share an attempt (one per relaxed view). For two items x and y,
    E[I_x I_y] is 0 when one's attempt blocks the other, else
    C(N-k-u, n-k) / C(N, n) with k the distinct attempts of the two and u the
    size of the union of their blocking sets. Pairs in different connected
    components of the blocking graph have k = 2 and u = a_x + a_y and are summed
    from the histogram of blocking counts a; pairs within a component are
    counted exactly.
    """
    blocking = np.array([len(b) for _, b in items], dtype=np.int64)
    width = 2 * int(blocking.max(initial=0)) + 1
    histogram = np.bincount(blocking, minlength=width)
    # Ordered pairs (x, y), x != y, in different components by a_x + a_y.
    cross = np.convolve(histogram, histogram)[:width] - np.bincount(
        2 * blocking, minlength=width
    )
    # Ordered pairs within a component that do not block each other, by k and u.
    exact = {1: np.zeros(width, np.int64), 2: np.zeros(width, np.int64)}
    for component in _components(n_attempts, items):
        sizes = blocking[component]
        within = np.bincount(sizes)
        within = np.convolve(within, within) - np.bincount(2 * sizes)
        cross[: len(within)] -= within
        _exact_pairs([items[x] for x in component], exact)
    means, variances = [], []
    for n in grid:
        q1 = _kept_probability(n_attempts, n, 1, width)
        q2 = _kept_probability(n_attempts, n, 2, width)
        mean = float(histogram @ q1)
        second = mean + float(cross @ q2) + float(exact[1] @ q1) + float(exact[2] @ q2)
        means.append(mean)
        variances.append(max(second - mean * mean, 0.0))
    return means, variances


def _kept_probability(n_attempts, n, k, width):
    """C(N-k-u, n-k) / C(N, n) for u = 0 .. width-1, as products."""
    q = np.zeros(width)
    if n < k:
        return q
    size = min(width, n_attempts - k + 1)
    t = np.arange(size - 1)
    if k == 1:
        first = n / n_attempts
    else:
        first = n * (n - 1) / (n_attempts * (n_attempts - 1))
    ratios = (n_attempts - n - t) / (n_attempts - k - t)
    q[:size] = first * np.concatenate(([1.0], np.cumprod(ratios)))
    return q


def _components(n_attempts, items):
    """Item positions of each connected component of the blocking graph that holds
    more than one item."""
    edges = [(a, b) for a, blocking in items for b in blocking]
    graph = coo_matrix(
        (np.ones(len(edges)), ([a for a, _ in edges], [b for _, b in edges])),
        shape=(n_attempts, n_attempts),
    )
    labels = connected_components(graph, directed=False)[1]
    members = {}
    for x, (a, _) in enumerate(items):
        members.setdefault(labels[a], []).append(x)
    return [m for m in members.values() if len(m) > 1]


def _exact_pairs(items, exact):
    """Add the ordered pairs of one component whose attempts do not block each
    other, by k and u."""
    attempts = sorted({a for a, _ in items} | {b for _, bs in items for b in bs})
    local = {a: i for i, a in enumerate(attempts)}
    own = np.array([local[a] for a, _ in items])
    sizes = np.array([len(b) for _, b in items])
    blocks = np.zeros((len(items), len(attempts)), dtype=bool)
    for x, (_, blocking) in enumerate(items):
        blocks[x, [local[b] for b in blocking]] = True
    for x in range(len(items)):
        apart = ~(blocks[x, own] | blocks[:, own[x]])
        apart[x] = False
        others = np.flatnonzero(apart)
        if not others.size:
            continue
        shared = blocks[np.ix_(others, np.flatnonzero(blocks[x]))].sum(axis=1)
        union = sizes[x] + sizes[others] - shared
        same = own[others] == own[x]
        np.add.at(exact[1], union[same], 1)
        np.add.at(exact[2], union[~same], 1)
