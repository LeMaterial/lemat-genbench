"""Tests for hull method selection and the PhaseDiagram computation."""

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from hull_helpers import (
    POOL,
    TOL,
    phase_diagram_e_above_hull,
    random_entries,
    random_target,
)
from pymatgen.core import Composition, Species

from lemat_genbench.preprocess import reference_energies
from lemat_genbench.preprocess.reference_energies import (
    HULL_METHODS,
    configure_hull_method,
    get_energy_above_hull,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("n_elements", [1, 2, 3, 4, 5])
def test_methods_agree_on_random_systems(patched_hull_data, n_elements):
    rng = np.random.default_rng(200 + n_elements)
    elements = [str(el) for el in rng.choice(POOL, n_elements, replace=False)]
    entries = random_entries(rng, elements, n_compounds=6 * n_elements)
    patched_hull_data(entries)
    for _ in range(10):
        composition = Composition(random_target(rng, elements))
        energy = composition.num_atoms * rng.normal(-3.3, 0.7)
        expected = phase_diagram_e_above_hull(entries, composition, energy)
        phase_diagram = get_energy_above_hull(
            energy, composition, method="phase_diagram"
        )
        linprog = get_energy_above_hull(energy, composition, method="linprog")
        assert phase_diagram == expected
        assert abs(linprog - phase_diagram) <= TOL


@pytest.mark.parametrize("energy", [-40.0, -38.0, np.float32(-37.123457)])
@pytest.mark.parametrize("charged", [False, True])
def test_phase_diagram_matches_upstream(patched_hull_data, energy, charged):
    entries = [({"Fe": 2}, -16.0), ({"O": 2}, -9.8), ({"Fe": 2, "O": 3}, -38.0)]
    patched_hull_data(entries)
    neutral = Composition("Fe2O3")
    composition = (
        Composition({Species("Fe", 3): 2, Species("O", -2): 3}) if charged else neutral
    )
    expected = phase_diagram_e_above_hull(entries, neutral, energy)
    result = get_energy_above_hull(energy, composition, method="phase_diagram")
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "entries, formula",
    [
        ([({"Fe": 1}, -8.0), ({"O": 2}, -9.8)], "LiFeO2"),
        ([({"Fe": 1}, -8.0), ({"Fe": 1, "O": 1}, -12.0)], "Fe3O4"),
    ],
)
def test_phase_diagram_matches_upstream_error(patched_hull_data, entries, formula):
    patched_hull_data(entries)
    composition = Composition(formula)
    with pytest.raises(ValueError) as upstream_error:
        phase_diagram_e_above_hull(entries, composition, -30.0)
    with pytest.raises(ValueError) as error:
        get_energy_above_hull(-30.0, composition, method="phase_diagram")
    assert str(error.value) == (
        f"Failed to compute energy above hull for {composition.formula}: "
        f"{upstream_error.value}"
    )
    assert str(error.value.__cause__) == str(upstream_error.value)


def test_phase_diagram_no_entries_error(patched_hull_data):
    patched_hull_data([({"Fe": 1}, -8.0)])
    composition = Composition("Li")
    with pytest.raises(ValueError) as error:
        get_energy_above_hull(-3.0, composition, method="phase_diagram")
    assert str(error.value) == (
        f"Failed to compute energy above hull for {composition.formula}: "
        "No entries found in dataset containing any of the elements in: "
        f"{composition.elements}"
    )


@pytest.mark.parametrize(
    "environment, method, selected",
    [
        (None, None, "phase_diagram"),
        ("linprog", None, "linprog"),
        ("phase_diagram", None, "phase_diagram"),
        ("linprog", "phase_diagram", "phase_diagram"),
        ("phase_diagram", "linprog", "linprog"),
        ("unknown", "phase_diagram", "phase_diagram"),
        ("unknown", "linprog", "linprog"),
    ],
)
def test_method_selection(
    monkeypatch, patched_hull_data, environment, method, selected
):
    if environment is None:
        monkeypatch.delenv("LEMAT_HULL_METHOD", raising=False)
    else:
        monkeypatch.setenv("LEMAT_HULL_METHOD", environment)
    patched_hull_data([({"Fe": 1}, -8.0)])
    with (
        patch.object(
            reference_energies, "PhaseDiagram", wraps=reference_energies.PhaseDiagram
        ) as phase_diagram,
        patch.object(
            reference_energies,
            "hull_energy_per_atom",
            wraps=reference_energies.hull_energy_per_atom,
        ) as linprog,
    ):
        assert get_energy_above_hull(-7.0, Composition("Fe"), method=method) == 1.0
    assert phase_diagram.call_count == (selected == "phase_diagram")
    assert linprog.call_count == (selected == "linprog")


def test_default_uses_phase_diagram_without_method(monkeypatch):
    monkeypatch.delenv("LEMAT_HULL_METHOD", raising=False)
    composition = Composition("Fe")
    with patch.object(
        reference_energies, "_get_energy_above_hull_phase_diagram", return_value=1.0
    ) as phase_diagram:
        assert get_energy_above_hull(-7.0, composition) == 1.0
    phase_diagram.assert_called_once_with(-7.0, composition, "dft", 0.001)


@pytest.mark.parametrize("invalid", ["unknown", "", "PhaseDiagram"])
@pytest.mark.parametrize("source", ["keyword", "environment"])
def test_unknown_method_raises(monkeypatch, invalid, source):
    monkeypatch.setenv(
        "LEMAT_HULL_METHOD", invalid if source == "environment" else "linprog"
    )
    method = invalid if source == "keyword" else None
    with pytest.raises(ValueError) as error:
        get_energy_above_hull(-7.0, Composition("Fe"), method=method)
    message = str(error.value)
    assert repr(invalid) in message
    for allowed in HULL_METHODS:
        assert allowed in message


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("run_benchmarks")


@pytest.mark.parametrize("method", ["linprog", "phase_diagram"])
def test_configure_hull_method_sets_environment(monkeypatch, method):
    monkeypatch.setenv("LEMAT_HULL_METHOD", "linprog")
    configure_hull_method({"preprocessor_config": {"hull_method": method}})
    assert os.environ["LEMAT_HULL_METHOD"] == method


@pytest.mark.parametrize("environment", [None, "linprog", "phase_diagram"])
def test_configure_hull_method_leaves_environment_without_key(monkeypatch, environment):
    if environment is None:
        monkeypatch.delenv("LEMAT_HULL_METHOD", raising=False)
    else:
        monkeypatch.setenv("LEMAT_HULL_METHOD", environment)
    configure_hull_method({"preprocessor_config": {}})
    configure_hull_method({})
    assert os.environ.get("LEMAT_HULL_METHOD") == environment


def test_configure_hull_method_rejects_unknown_method(monkeypatch):
    monkeypatch.delenv("LEMAT_HULL_METHOD", raising=False)
    with pytest.raises(ValueError, match="hull_method 'PhaseDiagram'") as error:
        configure_hull_method(
            {"preprocessor_config": {"hull_method": "PhaseDiagram"}}
        )
    assert "preprocessor_config.hull_method" in str(error.value)
    for allowed in HULL_METHODS:
        assert allowed in str(error.value)
    assert "LEMAT_HULL_METHOD" not in os.environ


def test_runner_calls_library_configure_hull_method(monkeypatch, runner):
    assert runner.configure_hull_method is configure_hull_method

    class ConfigurationLoaded(BaseException):
        """Stop main immediately after configuration, before any benchmark runs."""

    config = {"preprocessor_config": {"hull_method": "linprog"}}
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_benchmarks", "--csv", "unused.csv", "--config", "test", "--name", "test"],
    )
    with (
        patch.object(runner, "log_memory_usage"),
        patch.object(runner, "load_structures_from_wycoff_csv", return_value=[object()]),
        patch.object(runner, "load_benchmark_config", return_value=config) as load,
        patch.object(
            runner, "configure_hull_method", side_effect=ConfigurationLoaded
        ) as configure,
        pytest.raises(ConfigurationLoaded),
    ):
        runner.main()
    load.assert_called_once_with("test")
    configure.assert_called_once_with(config)


@pytest.mark.parametrize(
    "settings, expected",
    [
        ({}, None),
        ({"execution_mode": "batched"}, "highest"),
        ({"execution_mode": "batched", "matmul_precision": "high"}, "high"),
        ({"matmul_precision": None}, None),
    ],
)
def test_runner_preserves_mode_dependent_precision_default(
    monkeypatch, runner, settings, expected
):
    from lemat_genbench.preprocess.multi_mlip_preprocess import (
        MultiMLIPStabilityPreprocessor,
    )

    class Configured(BaseException):
        pass

    def capture(**kwargs):
        assert ("matmul_precision" in kwargs) == ("matmul_precision" in settings)
        assert (
            MultiMLIPStabilityPreprocessor(**kwargs).config.matmul_precision == expected
        )
        raise Configured

    monkeypatch.setattr(runner, "MultiMLIPStabilityPreprocessor", capture)
    monkeypatch.setattr(runner, "log_memory_usage", lambda *args, **kwargs: None)
    with pytest.raises(Configured):
        runner.run_remaining_preprocessors(
            [object()],
            {
                "fingerprint": False,
                "distribution": False,
                "stability": True,
                "embeddings": False,
            },
            {"preprocessor_config": settings},
            "precision-default-test",
        )
