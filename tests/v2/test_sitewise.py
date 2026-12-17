from test_cross import cross_index, mixed
from test_matching import cscl, rocksalt

from lemat_genbench.v2.sitewise import (
    DECORATION,
    decoration_matches,
    decoration_unique,
    feasible,
)


def witness(a, b):
    return DECORATION.witness(DECORATION.reduced(a), DECORATION.reduced(b))


def test_decorations_swap_exactly_the_differing_sites_along_pairs():
    nacl = rocksalt("Na", "Cl", 5.64)
    assert witness(rocksalt("Na", "Cl", 5.7), nacl) == {}  # the same material
    assert witness(rocksalt("K", "Br", 6.6), nacl) == {"K→Na": 1, "Br→Cl": 1}
    assert witness(mixed("Na", "K", 5.9), nacl) == {"K→Na": 1}  # half the Na sites, one in its primitive cell
    lan = rocksalt("La", "N", 5.3)
    cend = rocksalt("Ce", "N", 5.0)
    cend.replace(0, "Nd")
    assert witness(cend, lan) == {"Ce→La": 3, "Nd→La": 1}  # Ce3Nd: two rare earths onto one
    # Across groups, an anion swap and another arrangement are no decorations.
    assert witness(rocksalt("Cu", "O", 4.2), rocksalt("Ni", "O", 4.17)) is None
    assert witness(rocksalt("Mg", "S", 5.2), rocksalt("Mg", "O", 4.21)) is None
    assert witness(cscl("Na", "Cl", 3.5), nacl) is None


def test_feasible_needs_a_partner_for_every_surplus_site():
    assert feasible({"Na": 1, "K": 1, "Cl": 2}, {"Na": 1, "Cl": 1})
    assert not feasible({"Na": 1, "Cl": 1}, {"Na": 1, "Br": 2})  # counts cannot meet
    assert not feasible({"Cu": 1, "O": 1}, {"Ni": 1, "O": 1})
    assert feasible({"Ce": 1, "Nd": 1, "N": 2}, {"La": 1, "N": 1})


def test_decoration_matches_and_unique():
    cross = cross_index([("nacl", rocksalt("Na", "Cl", 5.64)), ("lan", rocksalt("La", "N", 5.3))])
    queries = [mixed("Na", "K", 5.9), rocksalt("Cu", "Cl", 5.4), None, rocksalt("Ce", "N", 5.0), cscl("Cs", "Cl", 4.1)]
    for jobs in (1, 2):
        found, failed = decoration_matches(queries, cross, jobs)
        assert found == [("nacl", {"K→Na": 1}), None, None, ("lan", {"Ce→La": 1}), None] and not failed.any()
    # KCl decorates the K/Na mix taken first, CsCl-type KCl does not.
    structures = [mixed("Na", "K", 5.9), rocksalt("K", "Cl", 6.3), cscl("K", "Cl", 3.7)]
    unique, kept_by, failed = decoration_unique(structures, [0, 1, 2])
    assert unique.tolist() == [True, False, True] and kept_by.tolist() == [-1, 0, -1] and not failed.any()
    unique, kept_by, _ = decoration_unique(structures, [1, 0, 2], jobs=2)
    assert unique.tolist() == [False, True, True] and kept_by.tolist() == [1, -1, -1]
