import math

import pandas as pd
import pytest
from pymatgen.core import Lattice, Structure

from lemat_genbench.bundle.relaxed import endpoint_table, write_table
from lemat_genbench.hacking import prototypes
from lemat_genbench.hacking.prototypes import (
    candidate_pairs,
    matcher,
    prototype_pairs,
    prototype_stats,
    set_prototypes,
    set_types,
    types_among,
)


def rocksalt(a, cation="Na", anion="Cl"):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def zincblende(a, cation="Zn", anion="S"):
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def cscl(a, x="Cs", y="Cl"):
    return Structure(Lattice.cubic(a), [x, y], [[0, 0, 0], [0.5, 0.5, 0.5]])


def fluorite(a, cation="Ca", anion="F"):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def structures():
    shuffled = rocksalt(5.0, "Mg", "O").get_sorted_structure(reverse=True)
    shuffled.translate_sites(range(len(shuffled)), [0.1, 0.2, 0.3])
    return [
        rocksalt(5.6),  # 0
        rocksalt(6.6, "K", "Br"),  # 1: relabelled, scaled
        shuffled,  # 2: conventional cell, other site order and origin
        cscl(4.1),  # 3: same anonymous formula and primitive size, other motif
        zincblende(5.4),  # 4: same again
        fluorite(5.5),  # 5: AB2
        fluorite(5.9, "Sr", "Cl"),  # 6: AB2, relabelled
        zincblende(5.6, "Ga", "As"),  # 7
    ]


def direct_edges(items):
    """All pairs by direct matcher calls in both orders, no blocking."""
    sm = matcher()
    return sorted(
        (a, b)
        for a in range(len(items))
        for b in range(a + 1, len(items))
        if sm.fit_anonymous(items[a], items[b]) and sm.fit_anonymous(items[b], items[a])
    )


def test_relabelled_and_supercell_cells_match_other_motifs_do_not():
    found = prototype_pairs(structures())
    assert found["edges"] == [(0, 1), (0, 2), (1, 2), (4, 7), (5, 6)]
    assert found["one_direction"] == []
    assert found["n_errors"] == found["n_prepare_failed"] == 0


def test_blocking_loses_no_match():
    items = structures()
    assert prototype_pairs(items)["edges"] == direct_edges(items)
    # Only same-key pairs are compared: the three AB 2-site cells with each other
    # and the rock salt family, the two AB2 cells, the two zinc blendes.
    assert prototype_pairs(items)["n_candidate_pairs"] == 15 + 1


def test_element_aware_matcher_rejects_the_substitution():
    assert not matcher().fit(rocksalt(5.6), rocksalt(6.6, "K", "Br"))


def test_workers_give_the_same_edges():
    items = structures()
    assert prototype_pairs(items, jobs=2) == prototype_pairs(items, jobs=1)


def test_unkeyed_structure_is_compared_with_every_other():
    assert candidate_pairs([("k",), None, ("k",), ("j",)]) == [
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
    ]


def test_stats_by_hand():
    # A chain 0-1-2 plus an isolated hit: K = 2 pairs, G = 2 types.
    stats = prototype_stats(10, 4, [(0, 1), (1, 2)])
    assert stats["n_pairs"] == 2
    assert stats["n_types"] == 2
    assert stats["largest_type"] == 3
    assert stats["prototype_yield_pct"] == pytest.approx(20.0)
    assert stats["types_per_hit"] == pytest.approx(0.5)
    assert stats["pairs_per_400"] == pytest.approx(79_800 * 2 / 6)
    assert math.isnan(stats["types_among_400"])


def test_jackknife_matches_the_old_audit_formula():
    edges = [(0, 1), (1, 2), (3, 4)]
    m, k = 6, len(edges)
    degree = [1, 2, 1, 1, 1, 0]
    loo = [2 * (k - d) / ((m - 1) * (m - 2)) for d in degree]
    mean = sum(loo) / m
    se = math.sqrt((m - 1) / m * sum((v - mean) ** 2 for v in loo))
    assert prototype_stats(10, m, edges)["pairs_per_400_se"] == pytest.approx(
        79_800 * se
    )


def test_types_among_budget_by_hand():
    # Types of sizes 3, 2, 1 among m = 6 hits; budget 2 of C(6, 2) = 15 subsets.
    edges = [(0, 1), (1, 2), (3, 4)]
    expected = (1 - 3 / 15) + (1 - 6 / 15) + (1 - 10 / 15)
    assert types_among(6, edges, budget=2) == pytest.approx(expected)
    assert types_among(6, edges, budget=6) == pytest.approx(3)
    assert math.isnan(types_among(5, [], budget=6))


def test_types_among_matches_closed_form():
    sizes = [5, 3, 3, 1, 1, 1, 1, 2]
    edges, start = [], 0
    for size in sizes:
        edges += [(start + i, start + i + 1) for i in range(size - 1)]
        start += size
    m, budget = sum(sizes), 7
    closed = sum(1 - math.comb(m - s, budget) / math.comb(m, budget) for s in sizes)
    assert types_among(m, edges, budget=budget) == pytest.approx(closed)


def write_package(root):
    """Two-attempt-family toy set: 6 attempts, three relaxed SUN/MSUN per model."""
    items = structures()
    n = 6
    flags = {"attempt_index": list(range(n)), "sun": [True] * 3 + [False] * 3}
    flags["msun"] = [False] * 5 + [True]
    for model in ("orb", "mace", "uma"):
        flags[f"relaxed_sun_{model}"] = [True, True, False, True, False, False]
        flags[f"relaxed_msun_{model}"] = [False, False, True, False, False, None]
    (root / "per_attempt").mkdir()
    (root / "relaxed").mkdir()
    pd.DataFrame(flags).to_parquet(root / "per_attempt" / "toy.parquet")
    pd.DataFrame({"set": ["toy"]}).to_csv(root / "SETS.csv", index=False)
    endpoints = [
        (i, model, items[i], 10, True, -1.0)
        for model in ("orb", "mace", "uma")
        for i in range(n)
        if not (model == "uma" and i == 5)
    ]
    write_table(
        endpoint_table(endpoints), root / "relaxed" / "toy.relaxed_structures.parquet"
    )


def test_set_rows_per_model_and_mean(tmp_path):
    write_package(tmp_path)
    rows = set_prototypes(tmp_path, "toy")
    assert [r["model"] for r in rows] == ["orb", "mace", "uma", "mean"]
    orb = rows[0]
    # Hits 0, 1, 2 (rock salt family) and 3 (CsCl): two types, three pairs.
    assert (orb["n_hits"], orb["n_types"], orb["n_pairs"]) == (4, 2, 3)
    assert orb["prototype_yield_pct"] == pytest.approx(100 * 2 / 6)
    assert rows[-1]["prototype_yield_pct"] == pytest.approx(100 * 2 / 6)
    assert math.isnan(rows[-1]["types_among_400"])


def test_lemat_count_drops_hits_without_endpoint(tmp_path):
    write_package(tmp_path)
    rows = set_prototypes(tmp_path, "toy", count="lemat")
    # LeMat hits: attempts 0, 1, 2 and 5; uma has no endpoint for 5.
    assert [r["n_hits"] for r in rows[:3]] == [4, 4, 3]
    assert [r["n_hits_without_endpoint"] for r in rows[:3]] == [0, 0, 1]
    assert rows[2]["n_types"] == 1


def test_set_types_leave_swaps_out(tmp_path):
    write_package(tmp_path)
    # ORB hits 0, 1, 2 (rock salt family) and 3 (CsCl)
    assert set_types(tmp_path, "toy", "orb") == {0: 0, 1: 0, 2: 0, 3: 3}
    # With 0 a swap, the family is named by its next member
    assert set_types(tmp_path, "toy", "orb", swaps={0}) == {1: 1, 2: 1, 3: 3}


def test_unknown_count_is_refused(tmp_path):
    write_package(tmp_path)
    with pytest.raises(ValueError):
        set_prototypes(tmp_path, "toy", count="other")


def test_cli_writes_csv(tmp_path):
    write_package(tmp_path)
    out = tmp_path / "out.csv"
    prototypes.main(["--package", str(tmp_path), "--out", str(out)])
    table = pd.read_csv(out)
    assert list(table["model"]) == ["orb", "mace", "uma", "mean"]
