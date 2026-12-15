"""Literal per-structure properties: upstream main's output plus each failed model's error."""

import time
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from lemat_genbench.preprocess import multi_mlip_preprocess as multi

CASES = [
    "all_succeed", "one_model_raises", "one_model_times_out", "relaxation_fails",
    "formation_energy_disabled", "energy_above_hull_disabled",
    "both_derived_energies_disabled",
]


class StubCalculator:
    model_type = "stub"

    def __init__(self, value, case):
        self.value, self.case = value, case

    def calculate_energy_forces(self, structure):
        if self.value == 3 and self.case == "one_model_raises":
            raise ValueError("stub calculation failed")
        if self.value == 3 and self.case == "one_model_times_out":
            time.sleep(0.5)
        return SimpleNamespace(energy=self.value, forces=np.full((2, 3), self.value))

    def calculate_formation_energy(self, structure):
        return -0.5

    def calculate_energy_above_hull(self, structure):
        return 0.25

    def extract_embeddings(self, structure):
        return SimpleNamespace(node_embeddings=np.ones((2, 1)), graph_embedding=np.ones(1))

    def relax_structure(self, structure, **kwargs):
        if self.value == 3 and self.case == "relaxation_fails":
            raise ValueError("stub relaxation failed")
        return structure.copy(), SimpleNamespace(energy=-2.0, metadata={"relaxation_steps": 2})


@pytest.mark.parametrize("case", CASES)
def test_per_structure_literal_properties(monkeypatch, case):
    calculators = {
        name: StubCalculator(value, case) for name, value in [("orb", 1.0), ("mace", 3.0)]
    }
    monkeypatch.setattr(multi, "_get_or_create_calculator", lambda name, _: calculators[name])
    formation = case not in ("formation_energy_disabled", "both_derived_energies_disabled")
    hull = case not in ("energy_above_hull_disabled", "both_derived_energies_disabled")
    preprocessor = multi.MultiMLIPStabilityPreprocessor(
        mlip_names=list(calculators), timeout=0.1 if case == "one_model_times_out" else 1,
        calculate_formation_energy=formation, calculate_energy_above_hull=hull,
    )
    assert preprocessor.config.execution_mode == "per_structure"
    structure = Structure(
        Lattice.cubic(4), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]],
        properties={"source": "upstream-parity"},
    )
    expected_structure = deepcopy(structure.as_dict())
    actual = preprocessor.process_structure(
        structure, **preprocessor._get_process_attributes()
    ).properties
    error = {"one_model_raises": "stub calculation failed", "one_model_times_out": "timeout"}.get(case)
    # Every property upstream main fbf1ba48 sets, ensemble statistics included. These
    # values were checked by running process_structure from main's module with the
    # same stub calculators and comparing all properties exactly.
    common = {
        "mlip_model": "StubCalculator", "model_config": "stub",
        "node_embeddings": np.array([[1.0], [1.0]]), "graph_embedding": np.array([1.0]),
    }
    scalars = {"relaxation_energy": -2.0, "relaxation_rmse": 0.0, "relaxation_steps": 2}
    if formation:
        scalars.update(formation_energy=-0.5, relaxed_formation_energy=-0.5)
    if hull:
        scalars.update(e_above_hull=0.25, relaxed_e_above_hull=0.25)
    expected = {"source": "upstream-parity"}
    if error:  # the one addition over upstream: the failed model's error text
        expected["mlip_error_mace"] = error
    for name, energy in [("orb", 1.0), ("mace", 3.0)]:
        if name == "mace" and error:
            continue
        failed = name == "mace" and case == "relaxation_fails"
        properties = {**common, "energy": energy, "forces": np.full((2, 3), energy)}
        properties.update({
            key: value for key, value in scalars.items()
            if not (failed and key.startswith("relax"))
        })
        if failed:
            properties.update(relaxation_failed=True, relaxation_error="stub relaxation failed")
        else:
            properties["relaxed_structure"] = expected_structure
        expected.update({f"{key}_{name}": value for key, value in properties.items()})
    for key, mean in {"energy": 1.0 if error else 2.0, **scalars}.items():
        missing = bool(error) or (case == "relaxation_fails" and key.startswith("relax"))
        expected.update({
            f"{key}_mean": float(mean),
            f"{key}_std": 1.0 if key == "energy" and not error else 0.0,
            f"{key}_n_mlips": 1 if missing else 2,
        })
    expected.update(
        forces_mean=np.full((2, 3), 1.0 if error else 2.0),
        forces_std=np.full((2, 3), 0.0 if error else 1.0), forces_n_mlips=1 if error else 2,
    )
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(actual[key], Structure):
            assert actual[key].as_dict() == value, key
        else:
            np.testing.assert_array_equal(actual[key], value, strict=True, err_msg=key)
