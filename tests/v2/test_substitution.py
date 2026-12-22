from itertools import combinations

from pymatgen.core import Lattice, Structure
from test_cross import cross_index, mixed
from test_matching import cscl, rocksalt, zincblende

from lemat_genbench.v2.prototypes import unique_prototypes
from lemat_genbench.v2.substitution import (
    COLUMNS,
    Cell,
    level,
    substitution_matches,
    substitution_unique,
)


def layers(*species):
    """fcc cell stacked along z, one element per layer, with N on the octahedral sites."""
    n = len(species)
    s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5), ["La", "N"], [[0, 0, 0], [0.5, 0.5, 0.5]]) * (1, 1, n // 2)
    for i, site in enumerate(s):
        if site.specie.symbol == "La":
            s.replace(i, species[round(site.frac_coords[2] * n) % n])
    return s


def test_columns_and_rare_earths_only():
    pairs = {frozenset(p) for p in combinations(COLUMNS, 2) if COLUMNS[p[0]] == COLUMNS[p[1]]}
    assert len(pairs) == 225
    assert {frozenset(p) for p in (("Na", "K"), ("O", "S"), ("Al", "Ga"), ("Sc", "La"), ("Zr", "Hf"))} <= pairs
    assert not {frozenset(p) for p in (("Cu", "Ni"), ("H", "Li"), ("He", "Ne"), ("Sr", "La"), ("Al", "Sc"))} & pairs
    assert not {"H", "Xe", "U", "Th"} & set(COLUMNS)


def test_level_of_a_match():
    def of(a, b):
        return level(Cell(a), Cell(b))

    assert of(rocksalt("K", "Br", 6.6), rocksalt()) == "swap"
    assert of(rocksalt("Mg", "S", 5.2), rocksalt("Mg", "O", 4.21)) == "swap"
    assert of(mixed("Na", "K", 6), rocksalt()) == "swap"  # both elements of a mixed sublattice swap
    assert of(layers("Ce", "Nd"), rocksalt("La", "N", 5.3)) == "swap"
    assert of(rocksalt("K", "Br", 6.6), cscl()) is None  # another arrangement
    # Al and K layers stacked in another order: the same sites and amounts, on different sites.
    assert of(layers("Al", "K", "Al", "K"), layers("Al", "Al", "K", "K")) == "shuffle"
    # Fe and Co are interchangeable, so the layers are the same once their columns are merged.
    assert of(layers("Fe", "Co", "Fe", "Co"), layers("Fe", "Fe", "Co", "Co")) == "similar"


def test_matches_name_the_reference_and_agree_across_workers():
    cross = cross_index([("nacl", rocksalt()), ("nio", rocksalt("Ni", "O", 4.17)), ("alk", layers("Al", "Al", "K", "K"))])
    queries = [rocksalt("Rb", "I", 7.3), rocksalt("Cu", "O", 4.2), None, zincblende("K", "Br", 7), layers("Al", "K", "Al", "K")]
    expected = [{"swap": "nacl"}, {}, {}, {}, {"shuffle": "alk"}]
    for jobs in (1, 2):
        found, failed = substitution_matches(queries, cross, jobs)
        assert found == expected and not failed.any()


def test_a_shuffle_of_a_kept_hit_is_logged_and_kept():
    cells = [layers("Al", "Al", "K", "K"), layers("Al", "K", "Al", "K"), layers("Ga", "K", "Ga", "K"), None]
    unique, kept_by, levels, failed = substitution_unique(cells, [0, 1, 2, 3], jobs=2)
    assert unique.tolist() == [True, True, False, False] and kept_by.tolist() == [-1, -1, 1, -1]
    assert levels[1] == {"shuffle"} and not failed.any()


def test_unique_prototypes_ignore_elements_and_column_mixes():
    rock = [rocksalt(), rocksalt("Mg", "O", 4.21), layers("Ce", "Nd")]  # a rare-earth mix on the sites of rocksalt
    assert unique_prototypes([rock, [*rock, cscl(), cscl("Cs")], []], jobs=2) == [1, 2, 0]
