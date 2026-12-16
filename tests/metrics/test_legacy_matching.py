"""Exercise indexed and legacy matching against the same small references."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset
from matching_structures import (
    bcc,
    cscl,
    queries,
    reference_rows,
    rocksalt,
    simple_cubic,
    tetragonal_mgo,
)
from pymatgen.analysis.structure_matcher import (
    ElementComparator,
    FrameworkComparator,
    SpeciesComparator,
    StructureMatcher,
)
from scipy.sparse import csr_matrix

from lemat_genbench.fingerprinting import reference_index
from lemat_genbench.fingerprinting.encode_compositions import one_hot_encode_composition
from lemat_genbench.fingerprinting.utils import get_fingerprinter
from lemat_genbench.metrics import novelty_metric
from lemat_genbench.metrics.novelty_metric import NoveltyMetric
from lemat_genbench.metrics.sun_metric import MetaSUNMetric, SUNMetric
from lemat_genbench.metrics.uniqueness_metric import UniquenessMetric

METHOD = "structure-matcher"


@pytest.fixture(
    params=[
        "element",
        "framework",
        "subset",
        "ignored",
        "missing",
        "unknown",
        "missing_setting",
        "subclass",
    ]
)
def unsafe_fingerprinter(request):
    fingerprinter = get_fingerprinter(METHOD)
    if request.param == "element":
        fingerprinter.matcher = StructureMatcher(comparator=ElementComparator())
    elif request.param == "framework":
        fingerprinter.matcher = StructureMatcher(comparator=FrameworkComparator())
    elif request.param == "subset":
        fingerprinter.matcher = StructureMatcher(allow_subset=True)
    elif request.param == "ignored":
        fingerprinter.matcher = StructureMatcher(ignored_species=["Li"])
    elif request.param == "missing":
        del fingerprinter.matcher
    elif request.param == "unknown":
        fingerprinter = SimpleNamespace(matcher=StructureMatcher())
    elif request.param == "missing_setting":
        del fingerprinter.matcher._ignored_species
    else:

        class CustomComparator(SpeciesComparator):
            pass

        fingerprinter.matcher = StructureMatcher(comparator=CustomComparator())
    return fingerprinter


def test_unsafe_matchers_disable_pruning(unsafe_fingerprinter):
    assert not reference_index.pruning_is_exact(unsafe_fingerprinter)


@pytest.mark.parametrize("metric_class", [NoveltyMetric, UniquenessMetric, SUNMetric])
@pytest.mark.parametrize("use_reference_index", [True, False])
def test_unsafe_matchers_use_legacy_on_each_evaluation(
    unsafe_fingerprinter, metric_class, use_reference_index, monkeypatch
):
    metric = metric_class(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    checked_metric = (
        metric.uniqueness_metric if isinstance(metric, SUNMetric) else metric
    )
    checked_metric.fingerprinter = unsafe_fingerprinter
    guard = Mock(wraps=reference_index.pruning_is_exact)
    monkeypatch.setattr(f"{checked_metric.__module__}.pruning_is_exact", guard)
    warning = Mock()
    monkeypatch.setattr(reference_index.logger, "warning", warning)
    if isinstance(metric, NoveltyMetric):
        load_legacy = Mock(return_value={})
        load_indexed = Mock()
        monkeypatch.setattr(metric, "_load_reference_dataset_legacy", load_legacy)
        monkeypatch.setattr(metric, "_load_reference_dataset_indexed", load_indexed)
        legacy = Mock(return_value=1.0)
        indexed = Mock()
        monkeypatch.setattr(NoveltyMetric, "_compute_structure_legacy", legacy)
        monkeypatch.setattr(NoveltyMetric, "_compute_structure_indexed", indexed)
        run = metric.compute
    elif isinstance(metric, UniquenessMetric):
        legacy = Mock(return_value=(1, []))
        indexed = Mock()
        monkeypatch.setattr(metric, "_compute_uniqueness_legacy", legacy)
        monkeypatch.setattr(metric, "_compute_uniqueness_indexed", indexed)
        run = metric.compute
    else:
        legacy = Mock(return_value=[0])
        indexed = Mock()
        monkeypatch.setattr(metric, "_compute_uniqueness_within_set_legacy", legacy)
        monkeypatch.setattr(metric, "_compute_uniqueness_within_set_indexed", indexed)
        run = metric._compute_uniqueness_within_set
    for _ in range(2):
        run([simple_cubic(3, "Na")])
    assert legacy.call_count == 2
    indexed.assert_not_called()
    if isinstance(metric, NoveltyMetric):
        assert load_legacy.call_count == 2
        load_indexed.assert_not_called()
    assert guard.call_count == (2 if use_reference_index else 0)
    assert warning.call_count == int(use_reference_index)
    if use_reference_index:
        message = warning.call_args.args[0]
        assert "legacy" in message and "SpeciesComparator" in message
        assert "allow_subset=False" in message and "no ignored species" in message


@pytest.fixture
def reference(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    dataset = Dataset.from_list(reference_rows())
    loader = Mock(return_value=dataset)
    monkeypatch.setattr(novelty_metric, "load_dataset", loader)
    monkeypatch.setattr(
        novelty_metric,
        "get_all_compositions",
        lambda: csr_matrix(
            [one_hot_encode_composition(row["elements"]) for row in dataset]
        ),
    )
    index_loader = Mock(return_value=dataset)
    monkeypatch.setattr(reference_index, "load_reference_dataset", index_loader)
    reference_index.clear_reference_caches()
    yield dataset, loader, index_loader
    reference_index.clear_reference_caches()


@pytest.mark.parametrize(
    "metric_class", [NoveltyMetric, UniquenessMetric, SUNMetric, MetaSUNMetric]
)
def test_default_uses_legacy_path(reference, metric_class, monkeypatch):
    metric = metric_class(fingerprint_method=METHOD)
    assert metric.config.use_reference_index is False
    assert type(metric.config)().use_reference_index is False
    structure = simple_cubic(3.0, "Au")
    structure.properties["e_above_hull"] = -0.01
    checked = (
        [metric.novelty_metric, metric.uniqueness_metric]
        if isinstance(metric, SUNMetric)
        else [metric]
    )
    for component in checked:
        assert component.config.use_reference_index is False
        assert component._use_reference_index is False
    if isinstance(metric, NoveltyMetric):
        legacy_name = "_load_reference_dataset_legacy"
        indexed_name = "_load_reference_dataset_indexed"
    elif isinstance(metric, UniquenessMetric):
        legacy_name = "_compute_uniqueness_legacy"
        indexed_name = "_compute_uniqueness_indexed"
    else:
        legacy_name = "_compute_uniqueness_within_set_legacy"
        indexed_name = "_compute_uniqueness_within_set_indexed"
        info = metric.novelty_metric._load_reference_dataset()
        assert "reference_index" not in info
        assert "dataset" in info
    legacy = Mock(wraps=getattr(metric, legacy_name))
    indexed = Mock(side_effect=AssertionError("Index requires an explicit opt-in"))
    monkeypatch.setattr(metric, legacy_name, legacy)
    monkeypatch.setattr(metric, indexed_name, indexed)
    result = metric.compute([structure])
    assert result.failed_indices == []
    legacy.assert_called()
    indexed.assert_not_called()


@pytest.mark.parametrize(
    "metric_class", [NoveltyMetric, UniquenessMetric, SUNMetric, MetaSUNMetric]
)
def test_matching_paths_agree(reference, metric_class):
    structures = queries()
    structures += [structures[0].copy(), tetragonal_mgo(1.1), tetragonal_mgo(1.2)]
    for i, structure in enumerate(structures):
        structure.properties["e_above_hull"] = [0.0, 0.05, 0.2][i % 3]
    indexed = metric_class(fingerprint_method=METHOD, use_reference_index=True)
    legacy = metric_class(fingerprint_method=METHOD, use_reference_index=False)
    result = indexed.compute(structures)
    expected = legacy.compute(structures)
    np.testing.assert_array_equal(result.individual_values, expected.individual_values)
    assert result.metrics == expected.metrics
    assert result.uncertainties == expected.uncertainties
    assert result.failed_indices == expected.failed_indices
    assert result.warnings == expected.warnings
    if isinstance(indexed, SUNMetric):
        for attribute in (
            "sun_indices",
            "msun_indices",
            "stable_indices",
            "metastable_indices",
            "stable_unique_indices",
            "metastable_unique_indices",
        ):
            assert getattr(result, attribute) == getattr(expected, attribute)
        assert not legacy.novelty_metric.config.use_reference_index
        assert not legacy.uniqueness_metric.config.use_reference_index
    if isinstance(indexed, UniquenessMetric):
        # Standalone structure matching gives each structure 1.0 if unique, else 0.0.
        assert len(result.individual_values) == len(structures)


@pytest.mark.parametrize("metric_class", [NoveltyMetric, UniquenessMetric, SUNMetric])
def test_replacing_matcher_rechecks_index_eligibility(reference, metric_class):
    # Identical site positions with different species. The K-only reference row
    # also passes the legacy metadata subset filter for the KBr query.
    structures = [cscl(5.23, "K", "Br"), bcc(5.23, "K")]
    for structure in structures:
        structure.properties["e_above_hull"] = 0.0
    reused = metric_class(fingerprint_method=METHOD, use_reference_index=True)
    first = reused.compute(structures)

    legacy = metric_class(fingerprint_method=METHOD)
    components = [reused, legacy]
    if metric_class is SUNMetric:
        components = [
            component
            for metric in (reused, legacy)
            for component in (metric.uniqueness_metric, metric.novelty_metric)
        ]
    for component in components:
        component.fingerprinter.matcher = StructureMatcher(
            primitive_cell=False, comparator=FrameworkComparator()
        )
    expected = legacy.compute(structures)
    second = reused.compute(structures)
    assert second.failed_indices == expected.failed_indices == []
    assert second.metrics == expected.metrics
    assert second.metrics != first.metrics
    np.testing.assert_array_equal(second.individual_values, expected.individual_values)

    # Switching back must also replace any retained legacy reference data.
    for component in components:
        component.fingerprinter = get_fingerprinter(METHOD)
    assert reused.compute(structures).metrics == first.metrics
    if metric_class is not UniquenessMetric:
        novelty = reused.novelty_metric if metric_class is SUNMetric else reused
        assert "reference_index" in novelty._dataset_information


@pytest.mark.parametrize("limit", [0, 1, 5])
def test_max_reference_size_preserves_legacy_nan(reference, limit):
    structures = [rocksalt(5.64), simple_cubic(3.0, "Au")]
    legacy = NoveltyMetric(
        fingerprint_method=METHOD, max_reference_size=limit, use_reference_index=False
    ).compute(structures)
    indexed = NoveltyMetric(
        fingerprint_method=METHOD, max_reference_size=limit, use_reference_index=True
    ).compute(structures)
    # The legacy path intentionally keeps upstream's full-mask/truncated-frame mismatch.
    assert all(np.isnan(value) for value in legacy.individual_values)
    assert np.isnan(legacy.metrics["novelty_score"])
    assert legacy.metrics["total_structures_evaluated"] == 0
    assert indexed.individual_values == ([1.0, 1.0] if limit == 0 else [0.0, 1.0])
    assert indexed.metrics["total_structures_evaluated"] == 2
    assert indexed.metrics["novelty_score"] == (1.0 if limit == 0 else 0.5)


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_novelty_exception_after_match(reference, use_reference_index):
    metric = NoveltyMetric(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    metric.fingerprinter.is_equivalent = Mock(
        side_effect=[True, ValueError("later row")]
    )
    result = metric.compute([rocksalt(5.64)])
    if use_reference_index:
        assert result.individual_values == [0.0]
        assert metric.fingerprinter.is_equivalent.call_count == 1
    else:
        assert np.isnan(result.individual_values[0])
        assert np.isnan(result.metrics["novelty_score"])
        assert metric.fingerprinter.is_equivalent.call_count == 2


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_novelty_failed_checks_are_retried(reference, use_reference_index):
    metric = NoveltyMetric(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    metric.fingerprinter.is_equivalent = Mock(side_effect=ValueError("failed"))
    structures = [rocksalt(5.64)]
    assert np.isnan(metric.compute(structures).individual_values[0])
    assert np.isnan(metric.compute(structures).individual_values[0])
    assert metric.fingerprinter.is_equivalent.call_count == 2


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_successful_novelty_cache(reference, use_reference_index):
    metric = NoveltyMetric(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    metric.fingerprinter.is_equivalent = Mock(return_value=False)
    structures = [rocksalt(5.64)]
    assert metric.compute(structures).individual_values == [1.0]
    first_calls = metric.fingerprinter.is_equivalent.call_count
    assert metric.compute(structures).individual_values == [1.0]
    assert metric.fingerprinter.is_equivalent.call_count == first_calls * (
        1 if use_reference_index else 2
    )


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_reference_dataset_selection(reference, use_reference_index):
    _, loader, index_loader = reference
    metric = NoveltyMetric(
        fingerprint_method=METHOD,
        reference_dataset="custom/reference",
        reference_config="custom_config",
        use_reference_index=use_reference_index,
    )
    metric._load_reference_dataset()
    if use_reference_index:
        index_loader.assert_called_once_with("custom/reference", "custom_config")
        loader.assert_not_called()
    else:
        assert loader.call_args_list[0].args == ("custom/reference", "custom_config")
        assert loader.call_args_list[1].args == (
            "LeMaterial/LeMat-Bulk",
            "compatible_pbe",
        )
        index_loader.assert_not_called()


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_reference_cache_scope(reference, use_reference_index):
    _, loader, index_loader = reference
    for _ in range(2):
        metric = NoveltyMetric(
            fingerprint_method=METHOD,
            cache_reference=False,
            use_reference_index=use_reference_index,
        )
        metric._load_reference_dataset()
        metric._load_reference_dataset()
        assert metric._dataset_information is None
        assert not metric._reference_loaded
    if use_reference_index:
        index_loader.assert_called_once()
        loader.assert_not_called()
    else:
        assert loader.call_count == 8
        index_loader.assert_not_called()


def test_clear_shared_answers_with_instance_cache_disabled(reference, fit_calls):
    _, _, index_loader = reference
    metric = NoveltyMetric(
        fingerprint_method=METHOD, use_reference_index=True, cache_reference=False
    )
    query = [rocksalt(5.64)]
    assert metric.compute(query).individual_values == [0.0]
    assert fit_calls
    fit_calls.clear()
    assert metric.compute(query).individual_values == [0.0]
    assert not fit_calls
    index_loader.assert_called_once()

    reference_index.clear_reference_caches()
    assert metric.compute(query).individual_values == [0.0]
    assert fit_calls
    assert index_loader.call_count == 2


@pytest.mark.parametrize("metric_class", [NoveltyMetric, UniquenessMetric, SUNMetric])
@pytest.mark.parametrize("use_reference_index", [True, False])
def test_composition_pruning_skips_incompatible_comparisons(
    reference, metric_class, use_reference_index
):
    metric = metric_class(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    if isinstance(metric, SUNMetric):
        matcher = metric.uniqueness_metric.fingerprinter
    else:
        matcher = metric.fingerprinter

    def compare(first, second):
        if (
            first.composition.reduced_composition
            != second.composition.reduced_composition
        ):
            raise ValueError("incompatible composition")
        return False

    matcher.is_equivalent = Mock(side_effect=compare)
    structures = [rocksalt(5.64), bcc(4.29, "Na")]
    if isinstance(metric, SUNMetric):
        # SUN catches comparison errors and keeps checking the remaining pairs.
        assert metric._compute_uniqueness_within_set(structures) == [0, 1]
        assert matcher.is_equivalent.call_count == (0 if use_reference_index else 1)
    else:
        result = metric.compute(
            structures[:1] if isinstance(metric, NoveltyMetric) else structures
        )
        if use_reference_index:
            assert result.failed_indices == []
            assert not any(np.isnan(value) for value in result.metrics.values())
        else:
            assert np.isnan(result.metrics[result.primary_metric])
            assert all(np.isnan(value) for value in result.individual_values)


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_uniqueness_error_handling_after_match(use_reference_index):
    structure = simple_cubic(3.0, "Na")
    structures = [structure, structure.copy(), structure.copy()]
    metric = UniquenessMetric(
        fingerprint_method=METHOD, use_reference_index=use_reference_index
    )
    metric.fingerprinter.is_equivalent = Mock(side_effect=[True, ValueError("failed")])
    result = metric.compute(structures)
    assert result.failed_indices == [0, 1, 2]
    assert all(np.isnan(value) for value in result.individual_values)
    assert metric.fingerprinter.is_equivalent.call_count == 2

    sun = SUNMetric(fingerprint_method=METHOD, use_reference_index=use_reference_index)
    sun.uniqueness_metric.fingerprinter.is_equivalent = Mock(
        side_effect=[ValueError("failed"), False, True]
    )
    assert sun._compute_uniqueness_within_set(structures) == [0, 1]
    assert sun.uniqueness_metric.fingerprinter.is_equivalent.call_count == 3


@pytest.mark.parametrize("use_reference_index", [True, False])
def test_parallel_novelty_matches_serial(reference, monkeypatch, use_reference_index):
    # Spawn avoids inheriting Arrow's worker threads from the parent process.
    monkeypatch.setattr(
        "lemat_genbench.metrics.base.ProcessPoolExecutor",
        partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("spawn")),
    )
    structures = [rocksalt(5.64), simple_cubic(3.0, "Au")]
    settings = {
        "fingerprint_method": METHOD,
        "use_reference_index": use_reference_index,
    }
    serial = NoveltyMetric(**settings).compute(structures)
    parallel = NoveltyMetric(**settings, n_jobs=2).compute(structures)
    assert parallel.individual_values == serial.individual_values == [0.0, 1.0]
    assert parallel.metrics == serial.metrics
    assert parallel.failed_indices == serial.failed_indices == []


def test_nontruncating_reference_limit_matches(reference):
    dataset, _, _ = reference
    structures = [rocksalt(5.64), simple_cubic(3.0, "Au")]
    for use_reference_index in (True, False):
        result = NoveltyMetric(
            fingerprint_method=METHOD,
            max_reference_size=len(dataset),
            use_reference_index=use_reference_index,
        ).compute(structures)
        assert result.individual_values == [0.0, 1.0]
