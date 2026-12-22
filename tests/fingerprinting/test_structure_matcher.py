from pymatgen.core import Lattice, Structure

from lemat_genbench.fingerprinting.utils import get_fingerprinter


def test_structure_matcher_treats_orderings_as_one_material():
    b2 = Structure(Lattice.cubic(2.86), ["Fe", "Co"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    layered = Structure(
        Lattice.tetragonal(2.86, 5.72),
        ["Fe", "Fe", "Co", "Co"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )
    rocksalt = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.6), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    matcher = get_fingerprinter("structure-matcher")
    assert matcher.is_equivalent(b2, layered)
    assert not matcher.is_equivalent(b2, rocksalt)
    b2.add_oxidation_state_by_element({"Fe": 2, "Co": 2})
    layered.add_oxidation_state_by_element({"Fe": 2, "Co": 2})
    assert matcher.is_equivalent(b2, layered)
