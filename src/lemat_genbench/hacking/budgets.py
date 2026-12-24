"""SUN+MSUN at sample budgets of 2,500 and 10,000 attempts.

    python -m lemat_genbench.hacking.budgets --package DIR [--sets ID ...]
        [--count board|lemat] --out FILE

A model that repeats its own SUN and MSUN structures scores a higher rate on a
small sample than on a large one. The value at budget B is the expected SUN+MSUN
count of a uniform random subset of B of the N attempts, scored with the
leaderboard's rule inside the subset, divided by B. The rule keeps the first
member of each set of matching structures: an attempt counts when it qualifies
(SUN or MSUN apart from uniqueness) and no earlier structure of the subset that
takes part in the deduplication matches it. So with k_i the number of such
earlier structures that match qualifying attempt i,

    SUN+MSUN@B = (1/B) * sum_i (B/N) * C(N - 1 - k_i, B - 1) / C(N - 1, B - 1)

computed exactly with ``rarefaction.subset_moments``. At B = N it is the
leaderboard's count over N. The same moments give ``sd_at_B_pt``, the standard
deviation of the rate over those subsets, so the spread one sample of B attempts
would show.

Views: ``raw`` uses the raw pairs, deduplicates over the submitted structures
with an ensemble energy above hull and judges them by that energy; each energy
model m uses its own pairs, deduplicates over its relaxed-valid endpoints and
judges them by its relaxed flags and energy; ``relaxed`` is the mean of the
three models' rates. Counts: ``board`` (novel, within the plausibility limits,
energy above hull at most 0.1 eV/atom) uses the rule above. ``lemat`` reproduces
the older table of the inherited LeMat-GenBench count (novel, ensemble energy
above hull at most 0.1 eV/atom, no plausibility limits; raw view only): it counts
the connected groups of the raw pairs that hold a qualifying attempt, because
the stored pairs do not encode LeMat-GenBench's own deduplication, which runs
separately inside the stable and the metastable structures.
"""

import argparse
import math

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from lemat_genbench.hacking import package
from lemat_genbench.rarefaction import subset_moments

BUDGETS = (2500, 10000)
METASTABLE = 0.1  # eV/atom
Z95 = 1.96
COUNTS = ("board", "lemat")
COLUMNS = [
    "attempt_index",
    "novel",
    "e_above_hull_mean",
    "raw_reason",
    "sun",
    "msun",
    "raw_sun",
    "raw_msun",
    *(
        f"relaxed_{flag}_{m}"
        for m in package.MODELS
        for flag in ("valid", "novel", "reason", "e_above_hull", "sun", "msun")
    ),
]


def qualifying(table, view, count="board"):
    """Attempts that are SUN or MSUN in ``view`` apart from uniqueness.

    ``view`` is "raw" or an energy model; ``count`` is "board" or "lemat".
    """
    if count not in COUNTS:
        raise ValueError(f"count must be one of {COUNTS}")
    if view == "raw":
        energy = table["e_above_hull_mean"].to_numpy(dtype=float)
        hits = package.flag(table, "novel") & (energy <= METASTABLE)
        if count == "board":
            hits &= table["raw_reason"].isna().to_numpy()
        return hits
    if count == "lemat":
        raise ValueError("the LeMat count has only the raw view")
    energy = table[f"relaxed_e_above_hull_{view}"].to_numpy(dtype=float)
    return (
        package.flag(table, f"relaxed_valid_{view}")
        & package.flag(table, f"relaxed_novel_{view}")
        & table[f"relaxed_reason_{view}"].isna().to_numpy()
        & (energy <= METASTABLE)
    )


def deduplicated(table, view):
    """The structures the leaderboard deduplicates in ``view``: in the raw view
    those with a finite ensemble energy above hull, in a model's view its
    relaxed-valid endpoints."""
    if view == "raw":
        return np.isfinite(table["e_above_hull_mean"].to_numpy(dtype=float))
    return package.flag(table, f"relaxed_valid_{view}")


def credited(table, view, count="board"):
    """The stored SUN or MSUN flags of ``view``, duplicates removed by the
    scorer's own rule."""
    if view == "raw":
        prefix = "raw_" if count == "board" else ""
        return package.flag(table, f"{prefix}sun") | package.flag(
            table, f"{prefix}msun"
        )
    return package.flag(table, f"relaxed_sun_{view}") | package.flag(
        table, f"relaxed_msun_{view}"
    )


def keep_first_items(pairs, hits, members):
    """Items of ``subset_moments``: each hit with the earlier ``members`` it
    matches in ``pairs`` (attempt_a, attempt_b) of one geometry, in either order."""
    a = np.asarray(pairs["attempt_a"], dtype=np.int64)
    b = np.asarray(pairs["attempt_b"], dtype=np.int64)
    earlier, later = np.minimum(a, b), np.maximum(a, b)
    keep = members[earlier] & members[later] & hits[later]
    blocking = {}
    for e, x in zip(earlier[keep].tolist(), later[keep].tolist()):
        blocking.setdefault(x, set()).add(e)
    return [(int(x), tuple(sorted(blocking.get(x, ())))) for x in np.flatnonzero(hits)]


def group_items(n_attempts, pairs, hits):
    """Items whose kept count is the number of connected groups of ``pairs``
    with a hit in the subset: each hit is blocked by the earlier hits of its
    group. Used for the LeMat count only."""
    a = np.asarray(pairs["attempt_a"], dtype=np.int64)
    b = np.asarray(pairs["attempt_b"], dtype=np.int64)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n_attempts, n_attempts))
    labels = connected_components(graph, directed=False)[1]
    earlier, items = {}, []
    for x in np.flatnonzero(hits):
        members = earlier.setdefault(labels[x], [])
        items.append((int(x), tuple(members)))
        members.append(int(x))
    return items


def sun_msun_at_budgets(table, pairs, count="board", budgets=BUDGETS):
    """Rows of SUN+MSUN at each budget (and at B = N) for the views of ``count``.

    ``table`` is a per-attempt table with ``COLUMNS``; ``pairs`` the duplicate
    pairs of the set with their ``geometry``. Rates are percent of the budget; a
    budget above the number of attempts gives NaN. ``credited_pct`` is the
    scorer's own deduplicated SUN+MSUN count over N.
    """
    n = len(table)
    views = ["raw"] if count == "lemat" else ["raw", *package.MODELS]
    rows = []
    for view in views:
        hits = qualifying(table, view, count)
        geometry = pairs[pairs["geometry"] == view]
        if count == "lemat":
            items = group_items(n, geometry, hits)
        else:
            items = keep_first_items(geometry, hits, deduplicated(table, view))
        sizes = [b for b in budgets if b <= n] + [n]
        means, variances = subset_moments(n, items, sizes)
        means, sds = dict(zip(sizes, means)), dict(zip(sizes, np.sqrt(variances)))
        row = {"view": view, "count": count, "n_attempts": n, "n_hits": int(hits.sum())}
        for b in [*budgets, "n"]:
            size = n if b == "n" else b
            rate = means[size] / size if size in means else math.nan
            row[f"at_{b}_pct"] = 100 * rate
            row[f"ci95_at_{b}_pt"] = 100 * Z95 * math.sqrt(rate * (1 - rate) / n)
            row[f"sd_at_{b}_pt"] = 100 * sds[size] / size if size in sds else math.nan
        row["credited_pct"] = 100 * credited(table, view, count).sum() / n
        rows.append(row)
    if count == "board":
        rows.append(_mean_over_models(rows[1:], budgets, n))
    return rows


def _mean_over_models(rows, budgets, n):
    """The relaxed view: the mean of the energy models' rates and spreads."""
    row = {"view": "relaxed", "count": "board", "n_attempts": n}
    row["n_hits"] = float(np.mean([r["n_hits"] for r in rows]))
    for b in [*budgets, "n"]:
        rate = float(np.mean([r[f"at_{b}_pct"] for r in rows])) / 100
        row[f"at_{b}_pct"] = 100 * rate
        row[f"ci95_at_{b}_pt"] = 100 * Z95 * math.sqrt(rate * (1 - rate) / n)
        row[f"sd_at_{b}_pt"] = float(np.mean([r[f"sd_at_{b}_pt"] for r in rows]))
    row["credited_pct"] = float(np.mean([r["credited_pct"] for r in rows]))
    return row


def set_rows(root, set_id, count="board", budgets=BUDGETS):
    """``sun_msun_at_budgets`` of one set of the samples package."""
    table = package.per_attempt(root, set_id, columns=COLUMNS)
    rows = sun_msun_at_budgets(
        table, package.duplicate_pairs(root, set_id), count, budgets
    )
    return [{"set": set_id, **row} for row in rows]


# The grid of the board's sample-size curves, so SUN+MSUN joins them point for point
CURVE_SETTINGS = {
    "n_min": 100,
    "n_points": 60,
    "forced": [100, 250, 500, 1000, 2500, 5000, 10000],
    "z": 1.96,
}


def set_curves(root, set_id, settings=CURVE_SETTINGS):
    """SUN+MSUN of one set on the sample-size grid, per view and for the mean over the energy models."""
    table = package.per_attempt(root, set_id, columns=COLUMNS)
    pairs = package.duplicate_pairs(root, set_id)
    n = len(table)
    grid = sample_grid(n, settings)
    items = {
        view: keep_first_items(
            pairs[pairs["geometry"] == view],
            qualifying(table, view),
            deduplicated(table, view),
        )
        for view in ["raw", *package.MODELS]
    }
    curves = {view: _curve(n, xs, grid, 1, settings["z"]) for view, xs in items.items()}
    pooled = [x for m in package.MODELS for x in items[m]]
    curves["relaxed_mean"] = _curve(n, pooled, grid, len(package.MODELS), settings["z"])
    return grid, curves


# sample_grid and _curve are Materialite's duplicate_groups.py, unchanged


def sample_grid(n_attempts, settings):
    """About ``n_points`` sample counts on a log scale from ``n_min`` to the set
    size, with the forced counts up to the set size and the set size itself."""
    grid = {n_attempts} | {n for n in settings["forced"] if n <= n_attempts}
    if n_attempts > settings["n_min"]:
        points = np.geomspace(settings["n_min"], n_attempts, settings["n_points"])
        grid |= {int(round(p)) for p in points}
    return sorted(grid)


def _curve(n_attempts, items, grid, n_views, z):
    """Rates over all attempts in a subset of n, averaged over ``n_views`` views."""
    means, variances = subset_moments(n_attempts, items, [*grid, n_attempts - 1])
    # The fresh-batch spread at the full set is that at N - 1.
    last = math.sqrt(variances.pop()) / ((n_attempts - 1) * n_views)
    means.pop()
    curve = {key: [] for key in ("mean", "sd_subset", "sd_fresh", "lo", "hi")}
    for n, mean, variance in zip(grid, means, variances):
        rate = mean / (n * n_views)
        sd = math.sqrt(variance) / (n * n_views)
        m = n if n < n_attempts else n_attempts - 1
        fresh = (sd if n < n_attempts else last) * math.sqrt(
            (n_attempts - 1) / (n_attempts - m)
        )
        curve["mean"].append(rate)
        curve["sd_subset"].append(sd)
        curve["sd_fresh"].append(fresh)
        curve["lo"].append(min(max(rate - z * fresh, 0.0), 1.0))
        curve["hi"].append(min(max(rate + z * fresh, 0.0), 1.0))
    return curve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--package", required=True, help="samples package directory")
    parser.add_argument("--sets", nargs="+", help="set ids (default: every set)")
    parser.add_argument("--count", choices=COUNTS, default="board")
    parser.add_argument("--out", required=True, help="output CSV")
    args = parser.parse_args(argv)
    sets = args.sets or package.set_ids(args.package)
    rows = [row for s in sets for row in set_rows(args.package, s, args.count)]
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
