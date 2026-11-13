"""Check YAML settings reach each constructed metric without evaluating data."""

import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from lemat_genbench.benchmarks.base import BaseBenchmark
from lemat_genbench.benchmarks.novelty_benchmark import NoveltyBenchmark
from lemat_genbench.benchmarks.sun_benchmark import SUNBenchmark
from lemat_genbench.benchmarks.uniqueness_benchmark import UniquenessBenchmark

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "benchmark_class", [NoveltyBenchmark, UniquenessBenchmark, SUNBenchmark]
)
def test_benchmark_defaults_to_legacy(benchmark_class):
    benchmark = benchmark_class(fingerprint_method="structure-matcher")
    for evaluator in benchmark.config.evaluator_configs.values():
        for metric in evaluator.metrics.values():
            assert metric.config.use_reference_index is False
            if hasattr(metric, "novelty_metric"):
                assert metric.novelty_metric._use_reference_index is False
                assert metric.uniqueness_metric._use_reference_index is False
            else:
                assert metric._use_reference_index is False


@pytest.mark.parametrize("settings", [None, False, True])
@pytest.mark.parametrize(
    "runner_name",
    [
        "run_benchmarks",
        "run_benchmarks_ssh",
        "run_benchmarks_legacy",
        "run_benchmarks_ssh_legacy",
        "run_benchmarks_single_mlip",
        "run_benchmarks_single_mlip_ssh",
    ],
)
def test_runner_matching_settings(monkeypatch, settings, runner_name):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    runner = importlib.import_module(runner_name)
    config = yaml.safe_load(
        (ROOT / "src/config/comprehensive_multi_mlip_hull.yaml").read_text()
    )
    assert config["use_reference_index"] is False
    families = ("novelty", "uniqueness", "sun")
    for family in families:
        assert "use_reference_index" not in config[f"{family}_settings"]
    if settings is None:
        del config["use_reference_index"]
    else:
        config["use_reference_index"] = settings

    constructed = {}

    def capture(family, benchmark_class):
        def construct(**kwargs):
            benchmark = benchmark_class(**kwargs)
            constructed[family] = benchmark
            return benchmark

        return construct

    for family, name in zip(
        families, ("NoveltyBenchmark", "UniquenessBenchmark", "SUNBenchmark")
    ):
        monkeypatch.setattr(runner, name, capture(family, getattr(runner, name)))
    evaluate = Mock(return_value="unevaluated")
    monkeypatch.setattr(BaseBenchmark, "evaluate", evaluate)
    monkeypatch.setattr(runner, "log_memory_usage", Mock())
    monkeypatch.setattr(runner, "cleanup_after_benchmark", Mock())
    if runner_name.endswith("legacy"):
        run = runner.run_benchmarks
    else:
        run = runner.run_remaining_benchmarks
    kwargs = {}
    if "single_mlip" in runner_name:
        kwargs["mlip_name"] = "orb"
    if runner_name == "run_benchmarks_single_mlip_ssh":
        kwargs["n_jobs"] = 1
    assert run([object()], list(families), config, **kwargs) == {
        family: "unevaluated" for family in families
    }
    assert evaluate.call_count == 3
    expected = False if settings is None else settings
    for family in families:
        for evaluator in constructed[family].config.evaluator_configs.values():
            for metric in evaluator.metrics.values():
                assert metric.config.use_reference_index is expected
                if family == "sun":
                    assert metric.novelty_metric.config.use_reference_index is expected
                    assert (
                        metric.uniqueness_metric.config.use_reference_index is expected
                    )
