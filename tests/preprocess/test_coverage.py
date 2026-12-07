"""Small, offline checks for preprocessing coverage and runner failure handling."""

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from lemat_genbench.preprocess import multi_mlip_preprocess
from lemat_genbench.preprocess.base import PreprocessorConfig, PreprocessorResult
from lemat_genbench.preprocess.coverage import (
    coverage_warnings,
    mlip_coverage,
    preprocessor_coverage,
)


def flags(relaxed, embeddings):
    return {
        "formation_energy": relaxed,
        "e_above_hull": relaxed,
        "relaxed": relaxed,
        "embeddings": embeddings,
    }


def structure(**properties):
    return Structure(Lattice.cubic(3), ["Li"], [[0, 0, 0]], properties=properties)


def result(structures, n_input=None, failed_indices=(), warnings=(), config=None):
    return PreprocessorResult(
        processed_structures=structures,
        config=config if config is not None else PreprocessorConfig(name="test"),
        computation_time=0.0,
        n_input_structures=len(structures) if n_input is None else n_input,
        failed_indices=list(failed_indices),
        warnings=list(warnings),
    )


def complete_structure(models):
    properties = {"e_above_hull_n_mlips": len(models)}
    for model in models:
        properties.update(
            {
                f"energy_{model}": 0.0,
                f"formation_energy_{model}": -1.0,
                f"e_above_hull_{model}": 0.0,
                f"relaxation_rmse_{model}": 0.1,
                f"relaxed_formation_energy_{model}": -1.1,
                f"relaxed_e_above_hull_{model}": 0.0,
                f"relaxation_failed_{model}": False,
                f"graph_embedding_{model}": [1.0, 2.0],
            }
        )
    return structure(**properties)


@pytest.fixture
def gappy_structures():
    structures = [complete_structure(["mace", "uma"]) for _ in range(4)]
    del structures[0].properties["energy_mace"]
    structures[0].properties["graph_embedding_mace"] = None
    del structures[0].properties["e_above_hull_n_mlips"]
    for index, reason in enumerate(
        ["CUDA out of memory\ntraceback", "solver failure", "CUDA out of memory\nmore"]
    ):
        structures[index].properties.update(
            relaxation_failed_uma=True,
            relaxation_error_uma=reason,
            relaxation_rmse_uma=None,
            relaxed_formation_energy_uma=None,
            relaxed_e_above_hull_uma=None,
        )
    structures[1].properties.update(
        mlip_error_mace="timeout\ntraceback",
        formation_energy_mace=None,
        e_above_hull_mace=None,
        e_above_hull_n_mlips=1,
    )
    structures[2].properties.update(energy_mace=np.nan)
    structures[3].properties.update(
        graph_embedding_uma=np.array([np.inf, -np.inf, np.nan])
    )
    return structures


def test_mlip_coverage_counts(gappy_structures):
    coverage = mlip_coverage(gappy_structures, ["mace", "uma"], **flags(True, True))
    assert coverage == {
        "n_structures": 4,
        "models": {
            "mace": {
                "energy": 3,
                "formation_energy": 3,
                "e_above_hull": 3,
                "relaxation_rmse": 4,
                "relaxed_formation_energy": 4,
                "relaxed_e_above_hull": 4,
                "graph_embedding": 3,
                "relaxation_failed": 0,
                "relaxation_errors": {},
                "model_errors": {"timeout": 1},
                "non_finite": {"energy": 1},
            },
            "uma": {
                "energy": 4,
                "formation_energy": 4,
                "e_above_hull": 4,
                "relaxation_rmse": 1,
                "relaxed_formation_energy": 1,
                "relaxed_e_above_hull": 1,
                "graph_embedding": 4,
                "relaxation_failed": 3,
                "relaxation_errors": {"CUDA out of memory": 2, "solver failure": 1},
                "model_errors": {},
                "non_finite": {"graph_embedding": 1},
            },
        },
        "e_above_hull_n_mlips": {"0": 0, "1": 1, "2": 2, "None": 1},
    }
    # Reading coverage must not replace or sanitize a metric's inputs.
    assert np.isnan(gappy_structures[2].properties["energy_mace"])
    assert np.isinf(gappy_structures[3].properties["graph_embedding_uma"][0])
    json.dumps(coverage, allow_nan=False)


def test_hull_without_relaxation(gappy_structures):
    coverage = mlip_coverage(
        gappy_structures,
        ["mace", "uma"],
        formation_energy=True,
        e_above_hull=True,
        relaxed=False,
        embeddings=False,
    )
    assert "e_above_hull_n_mlips" in coverage
    for counts in coverage["models"].values():
        assert set(counts) == {
            "energy",
            "formation_energy",
            "e_above_hull",
            "model_errors",
            "non_finite",
        }


def test_empty_graph_embedding_is_missing():
    structures = [
        structure(graph_embedding_mace=np.array([])),
        structure(graph_embedding_mace=np.array([0.0])),
    ]
    coverage = mlip_coverage(structures, ["mace"], **flags(False, True))
    assert coverage["models"]["mace"]["graph_embedding"] == 1
    assert coverage["models"]["mace"]["non_finite"] == {}
    assert (
        "[multi_mlip] mace: graph_embedding missing for 1 of 2 structures"
        in coverage_warnings({"multi_mlip": coverage})
    )


@pytest.mark.parametrize("relaxed", [False, True])
@pytest.mark.parametrize("embeddings", [False, True])
def test_requested_quantities_only(gappy_structures, relaxed, embeddings):
    coverage = mlip_coverage(
        gappy_structures, ["mace", "uma"], **flags(relaxed, embeddings)
    )
    assert ("e_above_hull_n_mlips" in coverage) == relaxed
    for counts in coverage["models"].values():
        expected = {"energy", "model_errors", "non_finite"}
        if relaxed:
            expected.update(
                {
                    "formation_energy",
                    "e_above_hull",
                    "relaxation_rmse",
                    "relaxed_formation_energy",
                    "relaxed_e_above_hull",
                    "relaxation_failed",
                    "relaxation_errors",
                }
            )
        if embeddings:
            expected.add("graph_embedding")
        assert set(counts) == expected
        assert ("graph_embedding" in counts["non_finite"]) <= embeddings


@pytest.mark.parametrize("formation_energy", [False, True])
@pytest.mark.parametrize("relaxed", [False, True])
def test_relaxed_formation_energy_flags(formation_energy, relaxed):
    structures = [
        structure(relaxed_formation_energy_mace=-1.0),
        structure(relaxed_formation_energy_mace=np.nan),
        structure(relaxed_formation_energy_mace=None),
        structure(),
    ]
    counts = mlip_coverage(
        structures,
        ["mace"],
        formation_energy=formation_energy,
        e_above_hull=False,
        relaxed=relaxed,
        embeddings=False,
    )["models"]["mace"]
    if relaxed and formation_energy:
        assert counts["relaxed_formation_energy"] == 2
        assert counts["non_finite"] == {"relaxed_formation_energy": 1}
    else:
        assert "relaxed_formation_energy" not in counts
        assert counts["non_finite"] == {}
    assert np.isnan(structures[1].properties["relaxed_formation_energy_mace"])


def test_hull_histogram_keeps_unexpected_values():
    values = [0, 1, None, None, -1, 3, 1.5, "unexpected", np.nan, np.inf]
    structures = [structure(e_above_hull_n_mlips=value) for value in values]
    coverage = mlip_coverage(structures, ["mace"], **flags(True, False))
    assert coverage["e_above_hull_n_mlips"] == {
        "0": 1,
        "1": 1,
        "None": 2,
        "-1": 1,
        "3": 1,
        "1.5": 1,
        "unexpected": 1,
        "nan": 1,
        "inf": 1,
    }
    # Logging the histogram must also tolerate its unexpected keys.
    messages = coverage_warnings({"multi_mlip": coverage})
    assert messages[-1] == (
        "[multi_mlip] e_above_hull from fewer than 1 models for "
        "1 of 10 structures (0: 1)"
    )
    json.dumps(coverage, allow_nan=False)


def test_error_reasons_are_short_first_lines():
    structures = [
        structure(
            mlip_error_mace="x" * 140 + "\ntraceback",
            relaxation_failed_mace=True,
            relaxation_error_mace="y" * 140 + "\r\ntraceback",
        ),
        structure(mlip_error_mace="x" * 120 + "different suffix"),
    ]
    counts = mlip_coverage(structures, ["mace"], **flags(True, False))["models"]["mace"]
    assert counts["model_errors"] == {"x" * 120: 2}
    assert counts["relaxation_errors"] == {"y" * 120: 1}


def test_coverage_redacts_paths_from_free_text():
    warning = 'FileNotFoundError: "/private/model files/weights" is missing\ntraceback'
    processed = result([], 1, [0], [warning])
    preview = preprocessor_coverage(processed)
    assert preview["warnings"] == ["FileNotFoundError: <path> is missing"]
    assert preview["empty_output_reason"] == preview["warnings"][0]
    assert processed.warnings == [warning]

    structures = [
        structure(
            mlip_error_mace="OSError: loading /private/model files/weights\ntraceback",
            relaxation_error_mace=r"ValueError: invalid 'C:\private files\input'",
            relaxation_failed_mace=True,
        )
    ]
    coverage = mlip_coverage(structures, ["mace"], **flags(True, False))
    assert coverage["models"]["mace"]["model_errors"] == {"OSError: loading <path>": 1}
    assert coverage["models"]["mace"]["relaxation_errors"] == {
        "ValueError: invalid <path>": 1
    }


@pytest.fixture
def model_calls(monkeypatch):
    load, run = Mock(), Mock()
    monkeypatch.setattr(multi_mlip_preprocess, "_get_or_create_calculator", load)
    monkeypatch.setattr(multi_mlip_preprocess, "func_timeout", run)
    monkeypatch.setattr(multi_mlip_preprocess, "_clear_worker_memory", Mock())
    return load, run


def process_models(original, models, *, hull=False):
    return multi_mlip_preprocess.MultiMLIPStabilityPreprocessor.process_structure(
        original,
        mlip_names=models,
        mlip_configs={},
        timeout=1,
        relax_structures=False,
        relaxation_config={},
        calculate_formation_energy=False,
        calculate_energy_above_hull=hull,
        extract_embeddings=False,
    )


def test_three_timeouts_record_zero_hull_contributors(model_calls):
    _, run = model_calls
    run.side_effect = multi_mlip_preprocess.FunctionTimedOut()
    models = ["orb", "mace", "uma"]
    processed = process_models(structure(), models, hull=True)
    assert run.call_count == 3
    assert processed.properties["energy_n_mlips"] == 0
    assert processed.properties["e_above_hull_n_mlips"] == 0
    assert "e_above_hull_mean" not in processed.properties
    assert "formation_energy_n_mlips" not in processed.properties
    assert "relaxed_e_above_hull_n_mlips" not in processed.properties

    coverage = mlip_coverage(
        [processed, structure()],
        models,
        formation_energy=False,
        e_above_hull=True,
        relaxed=False,
        embeddings=False,
    )
    assert coverage["e_above_hull_n_mlips"] == {
        "0": 1,
        "1": 0,
        "2": 0,
        "3": 0,
        "None": 1,
    }
    for model in models:
        assert coverage["models"][model]["model_errors"] == {"timeout": 1}
    messages = coverage_warnings({"multi_mlip": coverage})
    assert (
        "[multi_mlip] e_above_hull from fewer than 3 models for 1 of 2 structures (0: 1)"
        in messages
    )
    assert (
        "[multi_mlip] e_above_hull contributor count unknown for 1 of 2 structures"
        in messages
    )


def test_calculator_load_failure_reaches_coverage(model_calls):
    load, run = model_calls
    load.side_effect = [OSError("cannot open /private/model/weights"), Mock()]
    run.return_value = {"energy": -2.0}
    processed = process_models(structure(), ["mace", "uma"])
    run.assert_called_once()
    assert processed.properties["energy_n_mlips"] == 1
    counts = mlip_coverage([processed], ["mace", "uma"], **flags(False, False))[
        "models"
    ]
    assert counts["mace"]["model_errors"] == {
        "OSError: failed to load calculator: cannot open <path>": 1
    }
    assert counts["mace"]["energy"] == 0
    assert counts["uma"]["energy"] == 1
    assert counts["uma"]["model_errors"] == {}


@pytest.mark.parametrize(
    "failure,reason",
    [
        ({"error": "model failed\ntraceback"}, "model failed\ntraceback"),
        (
            RuntimeError("model failed\ntraceback"),
            "RuntimeError: model failed\ntraceback",
        ),
        (multi_mlip_preprocess.FunctionTimedOut(), "timeout"),
    ],
)
def test_mlip_errors_reach_structure_and_coverage(model_calls, failure, reason):
    _, run = model_calls
    run.side_effect = [failure, {"energy": -2.0}]
    original = structure()
    processed = process_models(original, ["mace", "uma"])
    assert original.properties["mlip_error_mace"] == reason
    assert processed.properties["mlip_error_mace"] == reason
    assert processed.properties["energy_uma"] == -2.0
    assert processed.properties["energy_mean"] == -2.0
    assert processed.properties["energy_n_mlips"] == 1
    counts = mlip_coverage([processed], ["mace", "uma"], **flags(False, False))[
        "models"
    ]
    assert counts["mace"]["model_errors"] == {reason.splitlines()[0]: 1}
    assert counts["uma"]["model_errors"] == {}


def test_preprocessor_coverage():
    processed = result([structure()], 3, [0, 2], ["failure one", "failure two"])
    assert preprocessor_coverage(processed) == {
        "n_input": 3,
        "n_output": 1,
        "failed_indices": [0, 2],
        "n_warnings": 2,
        "warnings": ["failure one", "failure two"],
    }


@pytest.mark.parametrize("n_warnings", [0, 20, 21, 41])
def test_preprocessor_warnings_are_capped_without_truncating_indices(n_warnings):
    warnings = [f"warning {index}" for index in range(n_warnings)]
    failed_indices = list(range(41))
    processed = result([], 41, failed_indices, warnings)
    coverage = preprocessor_coverage(processed)
    assert coverage["n_warnings"] == n_warnings
    assert coverage["warnings"] == warnings[:20]
    assert coverage["failed_indices"] == failed_indices
    assert processed.warnings == warnings
    assert processed.failed_indices == failed_indices


def test_coverage_warnings_one_per_gap(gappy_structures):
    coverage = {
        "validity": preprocessor_coverage(result(gappy_structures, 6, [1, 3])),
        "preprocessors": {
            "distribution": preprocessor_coverage(
                result(gappy_structures, 7, [0, 2, 4])
            ),
            "multi_mlip": preprocessor_coverage(
                result(gappy_structures, warnings=["same warning"] * 41)
            ),
        },
        "multi_mlip": mlip_coverage(
            gappy_structures, ["mace", "uma"], **flags(True, True)
        ),
    }
    messages = coverage_warnings(coverage)
    assert len(messages) == len(set(messages)) == 16
    assert set(messages) == {
        "[validity] 2 of 6 structures raised during the validity check",
        "[distribution] 3 of 7 structures dropped",
        "[multi_mlip] 41 preprocessor warnings",
        "[multi_mlip] mace: energy missing for 1 of 4 structures",
        "[multi_mlip] mace: formation_energy missing for 1 of 4 structures",
        "[multi_mlip] mace: e_above_hull missing for 1 of 4 structures",
        "[multi_mlip] mace: graph_embedding missing for 1 of 4 structures",
        "[multi_mlip] mace: model errors for 1 of 4 structures (timeout: 1)",
        "[multi_mlip] mace: energy non-finite for 1 of 4 structures",
        "[multi_mlip] uma: relaxation_rmse missing for 3 of 4 structures",
        "[multi_mlip] uma: relaxed_formation_energy missing for 3 of 4 structures",
        "[multi_mlip] uma: relaxed_e_above_hull missing for 3 of 4 structures",
        "[multi_mlip] uma: relaxation failed for 3 of 4 structures "
        "(CUDA out of memory: 2, solver failure: 1)",
        "[multi_mlip] uma: graph_embedding non-finite for 1 of 4 structures",
        "[multi_mlip] e_above_hull contributor count unknown for 1 of 4 structures",
        "[multi_mlip] e_above_hull from fewer than 2 models for 1 of 4 structures "
        "(1: 1)",
    }


@pytest.mark.parametrize("n_structures", [0, 2])
def test_clean_coverage_has_no_warnings(n_structures):
    structures = [complete_structure(["orb", "mace", "uma"])] * n_structures
    coverage = {
        "validity": preprocessor_coverage(result(structures)),
        "preprocessors": {"multi_mlip": preprocessor_coverage(result(structures))},
        "multi_mlip": mlip_coverage(
            structures, ["orb", "mace", "uma"], **flags(True, True)
        ),
    }
    assert coverage_warnings(coverage) == []
    assert coverage["multi_mlip"]["e_above_hull_n_mlips"] == {
        "0": 0,
        "1": 0,
        "2": 0,
        "3": n_structures,
    }


@pytest.fixture
def runner(monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_benchmarks.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("coverage_runner", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "logger", Mock())
    monkeypatch.setattr(module, "cleanup_after_preprocessor", Mock())
    monkeypatch.setattr(module, "clear_memory", Mock())
    monkeypatch.setattr(module, "clear_mlip_models", Mock())
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    return module


@pytest.fixture
def small_coverage():
    structures = [
        structure(energy_mace=np.nan, graph_embedding_mace=[1.0]),
        structure(mlip_error_mace="timeout"),
    ]
    return {
        "validity": preprocessor_coverage(result(structures)),
        "preprocessors": {"multi_mlip": preprocessor_coverage(result(structures))},
        "multi_mlip": mlip_coverage(structures, ["mace"], **flags(False, True)),
    }


def test_save_results_preserves_scores_and_writes_coverage(
    runner, monkeypatch, tmp_path, small_coverage
):
    monkeypatch.setattr(
        runner, "__file__", str(tmp_path / "scripts" / "run_benchmarks.py")
    )
    validity = {"score": 0.75, "total_structures": 4}
    remaining = {"stability": {"score": 1.25, "per_model": [0.5, 2.0]}}
    expected = deepcopy({"validity": validity, **remaining})
    path = runner.save_results(
        validity, remaining, {}, "test", "test", 4, coverage=small_coverage
    )
    assert path.parent == tmp_path / "results_final"
    saved = json.loads(path.read_text())
    assert saved["coverage"] == small_coverage
    assert saved["results"] == expected
    assert {"validity": validity, **remaining} == expected


@pytest.mark.parametrize("coverage_kwargs", [{}, {"coverage": None}, {"coverage": {}}])
@pytest.mark.parametrize(
    "provenance_kwargs", [{}, {"provenance": None}, {"provenance": {"config": {}}}]
)
def test_save_results_optional_metadata(
    runner, monkeypatch, tmp_path, coverage_kwargs, provenance_kwargs
):
    monkeypatch.setattr(
        runner, "__file__", str(tmp_path / "scripts" / "run_benchmarks.py")
    )
    timestamp = "20261112_120000"
    monkeypatch.setattr(
        runner,
        "datetime",
        Mock(now=Mock(return_value=Mock(strftime=Mock(return_value=timestamp)))),
    )
    path = runner.save_results(
        {"score": 0.75},
        {},
        {"valid_structures": 3},
        "test",
        "test",
        4,
        **coverage_kwargs,
        **provenance_kwargs,
    )
    expected = {
        "run_info": {
            "run_name": "test",
            "config_name": "test",
            "timestamp": timestamp,
            "n_structures": 4,
            "benchmark_families": ["validity"],
            "validity_mandatory": True,
        },
        "validity_filtering": {"valid_structures": 3},
        "results": {"validity": {"score": 0.75}},
    }
    if coverage_kwargs.get("coverage") is not None:
        expected["coverage"] = coverage_kwargs["coverage"]
    if provenance_kwargs.get("provenance") is not None:
        expected["run_info"]["provenance"] = provenance_kwargs["provenance"]
    assert path.read_text() == json.dumps(expected, indent=2, default=str)


@pytest.mark.parametrize("kwargs", [{}, {"return_preprocessor_result": True}])
def test_validity_preserves_default_three_item_return(runner, monkeypatch, kwargs):
    structures = [structure(overall_valid=True), structure(overall_valid=False)]
    processed = result(structures)
    scores = {"score": 0.5}
    validity = Mock(
        run=Mock(return_value=processed),
        generate_benchmark_result=Mock(return_value=scores),
    )
    monkeypatch.setattr(runner, "ValidityPreprocessor", Mock(return_value=validity))
    returned = runner.run_validity_preprocessing_and_filtering(
        structures, {}, False, **kwargs
    )
    if kwargs:
        benchmark, valid, metadata, preprocessor_result = returned
        assert preprocessor_result is processed
    else:
        benchmark, valid, metadata = returned
    assert benchmark is scores
    assert len(valid) == 1 and valid[0] is structures[0]
    assert metadata["total_input_structures"] == 2
    assert metadata["valid_structures"] == metadata["invalid_structures"] == 1
    assert metadata["validity_rate"] == 0.5
    validity.run.assert_called_once_with(
        structures, structure_sources=["structure_0", "structure_1"]
    )


@pytest.mark.parametrize("warnings", [[], ["worker crashed", "later warning"]])
@pytest.mark.parametrize(
    "name,constructor,flag",
    [
        ("fingerprint", "FingerprintPreprocessor", "fingerprint"),
        ("distribution", "DistributionPreprocessor", "distribution"),
        ("multi_mlip", "MultiMLIPStabilityPreprocessor", "stability"),
    ],
)
def test_runner_logs_empty_preprocessor_output_and_continues(
    runner, monkeypatch, name, constructor, flag, warnings
):
    processed = result([], 1, [0], warnings)
    preprocessor = Mock(return_value=processed)
    monkeypatch.setattr(runner, constructor, Mock(return_value=preprocessor))
    config = dict.fromkeys(
        ["fingerprint", "distribution", "stability", "embeddings"], False
    )
    config[flag] = True
    output, results = runner.run_remaining_preprocessors(
        [structure()], config, {}, "test"
    )
    assert output == []
    assert results == {name: processed}
    preprocessor.assert_called_once()
    reason = warnings[0] if warnings else "no warning provided"
    runner.logger.error.assert_called_once_with(
        f"Preprocessor {name} returned zero structures: {reason}"
    )
    assert preprocessor_coverage(processed) == {
        "n_input": 1,
        "n_output": 0,
        "failed_indices": [0],
        "n_warnings": len(warnings),
        "warnings": warnings,
        "empty_output_reason": reason,
    }


def test_runner_keeps_partial_output_order_and_results(runner, monkeypatch):
    structures = [structure(), structure(), structure()]
    processed = result([structures[0], structures[2]], 3, [1], ["failed"])
    monkeypatch.setattr(
        runner,
        "DistributionPreprocessor",
        Mock(return_value=Mock(return_value=processed)),
    )
    output, results = runner.run_remaining_preprocessors(
        structures,
        {
            "fingerprint": False,
            "distribution": True,
            "stability": False,
            "embeddings": False,
        },
        {},
        "test",
    )
    assert output is processed.processed_structures
    assert output[0] is structures[0] and output[1] is structures[2]
    assert results == {"distribution": processed}
    runner.logger.error.assert_not_called()


@pytest.mark.parametrize("empty_step", ["fingerprint", "distribution", "multi_mlip"])
def test_main_saves_json_after_empty_preprocessor_output(
    runner, monkeypatch, tmp_path, empty_step
):
    structures = [structure(overall_valid=True)]
    validity_scores = {"score": 1.0}
    validity = Mock(
        run=Mock(return_value=result(structures)),
        generate_benchmark_result=Mock(return_value=validity_scores),
    )
    monkeypatch.setattr(runner, "ValidityPreprocessor", Mock(return_value=validity))
    monkeypatch.setattr(runner, "load_structures_from_wycoff_csv", lambda _: structures)
    monkeypatch.setattr(runner, "load_benchmark_config", lambda _: {})
    monkeypatch.setattr(
        runner, "__file__", str(tmp_path / "scripts" / "run_benchmarks.py")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmarks",
            "--csv",
            "unused",
            "--config",
            "test",
            "--name",
            "test",
            "--families",
            "distribution",
            "novelty",
            "stability",
            "--fingerprint-method",
            "short-bawl",
        ],
    )
    expected = {}
    preprocessors = []
    current = structures
    for name, constructor in [
        ("fingerprint", "FingerprintPreprocessor"),
        ("distribution", "DistributionPreprocessor"),
        ("multi_mlip", "MultiMLIPStabilityPreprocessor"),
    ]:
        processed = result(
            [] if name == empty_step else current,
            n_input=len(current),
            failed_indices=[0] if name == empty_step else [],
            warnings=["worker crashed"] if name == empty_step else [],
            config=SimpleNamespace(
                mlip_names=["mace"],
                relax_structures=True,
                calculate_formation_energy=True,
                calculate_energy_above_hull=True,
                extract_embeddings=True,
            ),
        )
        preprocessor = Mock(return_value=processed)
        monkeypatch.setattr(runner, constructor, Mock(return_value=preprocessor))
        preprocessors.append((preprocessor, current))
        expected[name] = preprocessor_coverage(processed)
        current = processed.processed_structures
    benchmarks = Mock(wraps=runner.run_remaining_benchmarks)
    monkeypatch.setattr(runner, "run_remaining_benchmarks", benchmarks)

    assert runner.main() is None

    saved = json.loads(next((tmp_path / "results_final").glob("*.json")).read_text())
    assert saved["results"] == {"validity": validity_scores}
    assert saved["coverage"]["preprocessors"] == expected
    assert saved["coverage"]["preprocessors"][empty_step]["n_output"] == 0
    assert (
        saved["coverage"]["preprocessors"][empty_step]["empty_output_reason"]
        == "worker crashed"
    )
    for preprocessor, inputs in preprocessors:
        preprocessor.assert_called_once_with(inputs)
    benchmarks.assert_called_once_with([], ANY, ANY, False)
    runner.logger.error.assert_called_once_with(
        f"Preprocessor {empty_step} returned zero structures: worker crashed"
    )


@pytest.mark.parametrize("no_valid_structures", [False, True])
def test_main_writes_and_logs_coverage_and_provenance(
    runner, monkeypatch, tmp_path, no_valid_structures
):
    structures = [structure(overall_valid=not no_valid_structures)]
    validity_result = result(structures)
    validity_scores = {"score": 0.0 if no_valid_structures else 1.0}
    validity = SimpleNamespace(
        run=Mock(return_value=validity_result),
        generate_benchmark_result=Mock(return_value=validity_scores),
    )
    monkeypatch.setattr(runner, "ValidityPreprocessor", Mock(return_value=validity))
    monkeypatch.setattr(runner, "load_structures_from_wycoff_csv", lambda _: structures)
    config = runner.load_benchmark_config("comprehensive_multi_mlip_hull")
    assert config["version"] == "1.0.0"
    expected_config = deepcopy(config)
    expected_config["fingerprint_method"] = "bawl"
    monkeypatch.setattr(runner, "load_benchmark_config", lambda _: config)
    def collect_after_preprocessing(*args, **kwargs):
        # The CUDA query must not run before the preprocessing worker pools start.
        assert validity.run.called
        return runner_collect(*args, **kwargs)

    runner_collect = runner.collect_provenance
    collect = Mock(side_effect=collect_after_preprocessing)
    monkeypatch.setattr(runner, "collect_provenance", collect)
    save = Mock(wraps=runner.save_results)
    monkeypatch.setattr(runner, "save_results", save)
    monkeypatch.setattr(
        runner, "__file__", str(tmp_path / "scripts" / "run_benchmarks.py")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmarks",
            "--csv",
            "unused",
            "--config",
            "test",
            "--name",
            "test",
            "--fingerprint-method",
            "bawl",
        ],
    )
    mlip_result = result(
        structures,
        config=SimpleNamespace(
            mlip_names=["mace"],
            relax_structures=False,
            calculate_formation_energy=False,
            calculate_energy_above_hull=False,
            extract_embeddings=True,
        ),
    )
    remaining_preprocessors = Mock(
        return_value=(structures, {"multi_mlip": mlip_result})
    )
    monkeypatch.setattr(runner, "run_remaining_preprocessors", remaining_preprocessors)
    remaining_benchmarks = Mock(return_value={"distribution": {"score": 0.5}})
    monkeypatch.setattr(runner, "run_remaining_benchmarks", remaining_benchmarks)
    runner.main()
    saved = json.loads(next((tmp_path / "results_final").glob("*.json")).read_text())
    collect.assert_called_once_with(
        expected_config, runner_path=runner.__file__, torch_module=runner.torch
    )
    assert saved["run_info"]["provenance"]["config"] == expected_config
    assert save.call_args.kwargs["provenance"] == saved["run_info"]["provenance"]
    json.dumps(saved["run_info"]["provenance"], allow_nan=False)
    expected = {"validity": preprocessor_coverage(validity_result)}
    if no_valid_structures:
        remaining_preprocessors.assert_not_called()
        remaining_benchmarks.assert_not_called()
        assert saved["results"] == {"validity": validity_scores}
        runner.logger.info.assert_any_call(
            "Preprocessing coverage: no missing values or failures"
        )
    else:
        expected.update(
            preprocessors={"multi_mlip": preprocessor_coverage(mlip_result)},
            multi_mlip=mlip_coverage(structures, ["mace"], **flags(False, True)),
        )
        assert saved["results"] == {
            "validity": validity_scores,
            "distribution": {"score": 0.5},
        }
        assert [
            call.args[0] for call in runner.logger.warning.call_args_list
        ] == coverage_warnings(expected)
        remaining_benchmarks.assert_called_once_with(
            structures, ANY, expected_config, False
        )
    assert saved["coverage"] == expected
