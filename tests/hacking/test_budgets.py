"""SUN+MSUN at budgets: the keep-first rule against hand counts and enumeration,
the group rule of the LeMat count against its closed form, the qualifying rules
of each count, and the command line."""

import math
from collections import Counter
from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from per_attempt_fixture import pairs, table, write_package

from lemat_genbench.hacking import budgets
from lemat_genbench.rarefaction import subset_moments

NAN = float("nan")


def keep_first_closed_form(n_attempts, blockers, budget):
    """(1/B) * sum_i (B/N) * C(N-1-k_i, B-1) / C(N-1, B-1), exact."""
    total = math.comb(n_attempts - 1, budget - 1)
    return (
        sum(
            Fraction(budget, n_attempts)
            * Fraction(math.comb(n_attempts - 1 - k, budget - 1), total)
            for k in blockers
        )
        / budget
    )


def group_closed_form(n_attempts, sizes, budget):
    """(1/B) * sum_g [1 - C(N - s_g, B) / C(N, B)], exact."""
    total = math.comb(n_attempts, budget)
    return (
        sum(
            count * Fraction(total - math.comb(n_attempts - s, budget), total)
            for s, count in Counter(sizes).items()
        )
        / budget
    )


def keep_first_enumerated(n_attempts, links, hits, members, budget):
    """Mean over every subset of size B of the leaderboard rule inside it, / B."""
    matches = {(min(a, b), max(a, b)) for a, b in links}
    counts = []
    for subset in combinations(range(n_attempts), budget):
        kept = 0
        for x in subset:
            if hits[x] and not any(
                members[e] and members[x] and (e, x) in matches for e in subset if e < x
            ):
                kept += 1
        counts.append(kept)
    return Fraction(sum(counts), len(counts) * budget)


def means(n_attempts, items, grid):
    return subset_moments(n_attempts, items, grid)[0]


def test_keep_first_hand_count():
    """Seven attempts: 0~1 and 1~2 but not 0~2 (a non-transitive chain), 3~4,
    5~6. Hits 0, 1, 2, 4, 6; 3 is no hit (say, above the cut-off) and 5 has no
    energy, so it takes no part in the deduplication and blocks nothing."""
    links = [(0, 1), (1, 2), (3, 4), (5, 6)]
    hits = np.array([1, 1, 1, 0, 1, 0, 1], dtype=bool)
    members = np.array([1, 1, 1, 1, 1, 0, 1], dtype=bool)
    items = budgets.keep_first_items(pairs([("raw", *p) for p in links]), hits, members)
    assert items == [(0, ()), (1, (0,)), (2, (1,)), (4, (3,)), (6, ())]
    # The relaxed views store pairs as (later, earlier): the same items.
    reverse = pairs([("orb", b, a) for a, b in links])
    assert budgets.keep_first_items(reverse, hits, members) == items
    # B = N: 0 and 6 are kept (2 is blocked by 1 although 1 is not kept).
    # B = 3: 2 * 3/7 for the free items, 3 * C(5,2)/C(7,3) = 3 * 2/7 for the others.
    got = means(7, items, [3, 7])
    assert got[0] == pytest.approx(12 / 7)
    assert got[1] == pytest.approx(2)
    for b in range(1, 8):
        assert got_rate(7, items, b) == pytest.approx(
            float(keep_first_enumerated(7, links, hits, members, b))
        )


def got_rate(n, items, b):
    return means(n, items, [b])[0] / b


@pytest.mark.parametrize("seed", range(5))
def test_keep_first_equals_closed_form_and_enumeration(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 10))
    links = [(a, b) for a, b in combinations(range(n), 2) if rng.random() < 0.2]
    hits = rng.random(n) < 0.6
    members = hits | (rng.random(n) < 0.5)
    items = budgets.keep_first_items(pairs([("raw", *p) for p in links]), hits, members)
    for b in range(1, n + 1):
        exact = keep_first_closed_form(n, [len(k) for _, k in items], b)
        assert exact == keep_first_enumerated(n, links, hits, members, b)
        assert got_rate(n, items, b) == pytest.approx(
            float(exact), rel=1e-12, abs=1e-15
        )


@pytest.mark.parametrize("seed", range(3))
def test_group_rule_equals_closed_form(seed):
    """The LeMat count: groups with a hit, every budget."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 11))
    links = [(a, b) for a, b in combinations(range(n), 2) if rng.random() < 0.15]
    hits = rng.random(n) < 0.6
    items = budgets.group_items(n, pairs([("raw", *p) for p in links]), hits)
    parent = list(range(n))
    for a, b in links:
        ra, rb = sorted((find(parent, a), find(parent, b)))
        parent[rb] = ra
    sizes = list(Counter(find(parent, x) for x in range(n) if hits[x]).values())
    for b in range(1, n + 1):
        exact = group_closed_form(n, sizes, b)
        assert got_rate(n, items, b) == pytest.approx(
            float(exact), rel=1e-12, abs=1e-15
        )


def find(parent, x):
    while parent[x] != x:
        x = parent[x]
    return x


def test_qualifying_rules():
    t = table(
        6,
        novel=[True, True, True, False, True, None],
        e_above_hull_mean=[-0.3, 0.1, 0.1001, 0.0, 0.05, NAN],
        raw_reason=[None, None, None, None, "too sparse", None],
        relaxed_valid=[True, True, True, True, False, True],
        relaxed_novel=[True, True, True, False, False, True],
        relaxed_reason=[None, "energy implausibly low", None, None, None, None],
        relaxed_e_above_hull=[0.0, -0.5, 0.1, 0.0, 0.0, 0.2],
    )
    assert budgets.qualifying(t, "raw", "lemat").tolist() == [1, 1, 0, 0, 1, 0]
    assert budgets.qualifying(t, "raw", "board").tolist() == [1, 1, 0, 0, 0, 0]
    assert budgets.qualifying(t, "orb", "board").tolist() == [1, 0, 1, 0, 0, 0]
    assert budgets.deduplicated(t, "raw").tolist() == [1, 1, 1, 1, 1, 0]
    assert budgets.deduplicated(t, "orb").tolist() == [1, 1, 1, 1, 0, 1]
    with pytest.raises(ValueError):
        budgets.qualifying(t, "orb", "lemat")
    with pytest.raises(ValueError):
        budgets.qualifying(t, "raw", "other")


def synthetic():
    """Eight attempts; 7 failed. The stored flags follow the keep-first rule."""
    t = table(
        8,
        novel=[True] * 7 + [None],
        e_above_hull_mean=[0.0, 0.05, 0.3, 0.08, 0.2, -0.1, 0.0, NAN],
        sun=[True, False, False, False, False, True, False, None],
        msun=[False, False, False, True, False, False, False, None],
        raw_sun=[True, False, False, False, False, True, False, None],
        raw_msun=[False, False, False, True, False, False, False, None],
        relaxed_valid=[True] * 7 + [False],
        relaxed_novel=[True] * 7 + [False],
        relaxed_e_above_hull=[0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, NAN],
        relaxed_sun_orb=[True, False, True, True, False, True, True, False],
        relaxed_sun_mace=[True, True, True, True, False, True, False, False],
        relaxed_sun_uma=[True, False, False, True, False, True, False, False],
    )
    p = pairs(
        [("raw", 0, 1), ("raw", 1, 2), ("raw", 5, 6)]
        + [("orb", 1, 0)]
        + [("mace", 6, 4)]
        + [("uma", 1, 0), ("uma", 2, 1), ("uma", 6, 5)]
    )
    return t, p


def test_views_and_mean_over_models():
    t, p = synthetic()
    rows = {r["view"]: r for r in budgets.sun_msun_at_budgets(t, p, "board", (4, 9))}
    assert list(rows) == ["raw", "orb", "mace", "uma", "relaxed"]
    # Raw hits 0, 1, 3, 5, 6; 1 is blocked by 0 and 6 by 5.
    assert rows["raw"]["n_hits"] == 5
    assert math.isnan(rows["raw"]["at_9_pct"])
    blockers = {
        "raw": [0, 1, 0, 0, 1],
        "orb": [0, 1, 0, 0, 0, 0],
        "mace": [0, 0, 0, 0, 0, 1],  # 6 is blocked by 4, which is no hit
        "uma": [0, 1, 1, 0, 0, 1],
    }
    for view, ks in blockers.items():
        r = rows[view]
        assert r["at_n_pct"] == pytest.approx(r["credited_pct"])
        assert r["at_4_pct"] == pytest.approx(
            100 * float(keep_first_closed_form(8, ks, 4))
        )
    mean = np.mean([rows[m]["at_4_pct"] for m in ("orb", "mace", "uma")])
    assert rows["relaxed"]["at_4_pct"] == pytest.approx(mean)
    r = mean / 100
    assert rows["relaxed"]["ci95_at_4_pt"] == pytest.approx(
        100 * 1.96 * math.sqrt(r * (1 - r) / 8)
    )


def test_spread_at_a_budget_matches_enumeration():
    t, p = synthetic()
    rows = {r["view"]: r for r in budgets.sun_msun_at_budgets(t, p, "board", (4,))}
    # Raw hits 0, 1, 3, 5, 6, all deduplicated, with 1 blocked by 0 and 6 by 5
    counts = [
        sum(x in s and not (x in (1, 6) and x - 1 in s) for x in (0, 1, 3, 5, 6))
        for s in map(set, combinations(range(8), 4))
    ]
    assert rows["raw"]["at_4_pct"] == pytest.approx(100 * np.mean(counts) / 4)
    assert rows["raw"]["sd_at_4_pt"] == pytest.approx(100 * np.std(counts) / 4)
    assert rows["relaxed"]["sd_at_4_pt"] == pytest.approx(
        np.mean([rows[m]["sd_at_4_pt"] for m in ("orb", "mace", "uma")])
    )


def test_curves_agree_with_the_budget_rows(tmp_path):
    t, p = synthetic()
    write_package(tmp_path / "pkg", "toy__mp20__fresh", t, p)
    settings = {"n_min": 2, "n_points": 3, "forced": [4], "z": 1.96}
    grid, curves = budgets.set_curves(tmp_path / "pkg", "toy__mp20__fresh", settings)
    rows = {r["view"]: r for r in budgets.sun_msun_at_budgets(t, p, "board", (4,))}
    assert grid == [2, 4, 8]
    for view, curve in curves.items():
        row = rows["relaxed" if view == "relaxed_mean" else view]
        assert curve["mean"][1] == pytest.approx(row["at_4_pct"] / 100)
        assert curve["mean"][2] == pytest.approx(row["at_n_pct"] / 100)
    assert curves["raw"]["sd_subset"][1] == pytest.approx(
        rows["raw"]["sd_at_4_pt"] / 100
    )


def test_lemat_count_counts_groups_in_the_raw_view_only():
    t, p = synthetic()
    rows = budgets.sun_msun_at_budgets(t, p, "lemat", (4,))
    assert [r["view"] for r in rows] == ["raw"]
    # Groups with a hit: {0, 1, 2}, {3}, {5, 6}.
    assert rows[0]["at_n_pct"] == pytest.approx(100 * 3 / 8)
    assert rows[0]["at_4_pct"] == pytest.approx(
        100 * float(group_closed_form(8, [2, 1, 2], 4))
    )


def test_command_line(tmp_path):
    t, p = synthetic()
    write_package(tmp_path / "pkg", "toy__mp20__fresh", t, p)
    out = tmp_path / "out.csv"
    budgets.main(["--package", str(tmp_path / "pkg"), "--out", str(out)])
    got = pd.read_csv(out)
    assert got["set"].unique().tolist() == ["toy__mp20__fresh"]
    assert got["view"].tolist() == ["raw", "orb", "mace", "uma", "relaxed"]
    assert got["at_2500_pct"].isna().all()
    assert got.loc[0, "at_n_pct"] == pytest.approx(37.5)
