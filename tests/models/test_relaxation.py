"""Relaxing a structure says whether it reached the force threshold or stopped at the step limit."""

import pytest
from ase.calculators.emt import EMT
from pymatgen.core import Lattice, Structure

from lemat_genbench.models.base import BaseMLIPCalculator
from lemat_genbench.preprocess.multi_mlip_preprocess import (
    _process_single_mlip,
    _store_mlip_properties,
)


class Emt(BaseMLIPCalculator):
    """ASE's EMT potential, which runs in milliseconds."""

    def __init__(self):
        pass

    def _get_ase_calculator(self):
        return EMT()


Emt.__abstractmethods__ = frozenset()


@pytest.mark.parametrize("steps, converged", [(1, False), (150, True)])
def test_convergence_is_recorded(steps, converged):
    # Copper with one displaced atom, in a cell too large.
    structure = Structure(
        Lattice.cubic(3.8),
        ["Cu"] * 4,
        [[0.05, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    calculator = Emt()
    _, result = calculator.relax_structure(structure, fmax=0.02, steps=steps)
    assert result.metadata["relaxation_converged"] is converged
    assert result.metadata["relaxation_steps"] <= steps

    calculator.calculate_energy_forces = lambda s: result
    results = _process_single_mlip(
        structure,
        calculator,
        "orb",
        True,
        {"fmax": 0.02, "steps": steps},
        False,
        False,
        False,
    )
    _store_mlip_properties(structure, "orb", results)
    assert structure.properties["relaxation_converged_orb"] is converged
