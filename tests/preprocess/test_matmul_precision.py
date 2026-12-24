"""The Multi-MLIP preprocessor sets the float32 matmul precision after loading the models."""

import pytest
import torch
from pymatgen.core import Lattice, Structure

from lemat_genbench.preprocess import multi_mlip_preprocess as multi
from lemat_genbench.preprocess.multi_mlip_preprocess import (
    MultiMLIPStabilityPreprocessor,
)


@pytest.fixture(autouse=True)
def restore_precision():
    before = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(before)


@pytest.fixture
def seen_precision(monkeypatch):
    """A model loader that switches TF32 on, as ORB does, and records the precision the models run with."""
    seen = []

    def load(mlip_name, mlip_config):
        torch.set_float32_matmul_precision("high")
        return object()

    def run(structure, calculator, *args):
        seen.append(torch.get_float32_matmul_precision())
        return {}

    monkeypatch.setattr(multi, "_get_or_create_calculator", load)
    monkeypatch.setattr(multi, "_process_single_mlip", run)
    return seen


def process(matmul_precision):
    structure = Structure(
        Lattice.cubic(3.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    MultiMLIPStabilityPreprocessor.process_structure(
        structure,
        mlip_names=["orb"],
        mlip_configs={},
        timeout=60,
        relax_structures=False,
        relaxation_config={},
        calculate_formation_energy=False,
        calculate_energy_above_hull=False,
        extract_embeddings=False,
        matmul_precision=matmul_precision,
    )


@pytest.mark.parametrize("precision", ["highest", "high"])
def test_precision_is_enforced_after_loading(seen_precision, monkeypatch, precision):
    # The loader leaves a third value, so the requested one is only seen if it is set.
    def load(mlip_name, mlip_config):
        torch.set_float32_matmul_precision("medium")
        return object()

    monkeypatch.setattr(multi, "_get_or_create_calculator", load)
    process(precision)
    assert seen_precision == [precision]


def test_none_keeps_what_the_loaders_set(seen_precision):
    torch.set_float32_matmul_precision("highest")
    process(None)
    assert seen_precision == ["high"]


def test_omitted_argument_keeps_what_the_loaders_set(seen_precision):
    torch.set_float32_matmul_precision("highest")
    structure = Structure(
        Lattice.cubic(3.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    MultiMLIPStabilityPreprocessor.process_structure(
        structure,
        mlip_names=["orb"],
        mlip_configs={},
        timeout=60,
        relax_structures=False,
        relaxation_config={},
        calculate_formation_energy=False,
        calculate_energy_above_hull=False,
        extract_embeddings=False,
    )
    assert seen_precision == ["high"]


def test_default_keeps_what_the_loaders_set():
    preprocessor = MultiMLIPStabilityPreprocessor(mlip_names=["orb"])
    assert preprocessor.config.matmul_precision is None


@pytest.mark.parametrize("precision", ["highest", "high", None])
def test_precision_reaches_worker_arguments(precision):
    preprocessor = MultiMLIPStabilityPreprocessor(
        mlip_names=["orb"], matmul_precision=precision
    )
    assert preprocessor._get_process_attributes()["matmul_precision"] == precision


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="matmul_precision"):
        MultiMLIPStabilityPreprocessor(mlip_names=["orb"], matmul_precision="medium")
