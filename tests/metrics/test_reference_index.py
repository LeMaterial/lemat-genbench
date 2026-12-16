"""The composition index must give exactly the novelty, uniqueness and SUN results of the exhaustive loops.

Every expected value comes from an oracle that repeats the loops the metrics used before the index existed:
novelty compares against every reference row whose ``elements`` are a subset of the structure's elements,
standalone uniqueness compares each structure with every later one, and SUN uniqueness compares each structure
with every earlier one in its subset and stops at the first match.
"""

import itertools
import multiprocessing
import pickle
import random
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from datasets import Dataset, concatenate_datasets
from matching_structures import (
    cscl,
    disordered,
    fe2o3,
    fe4o6,
    mixed_valence,
    nakcl2,
    oracle_novelty,
    oracle_unique_count,
    oracle_unique_in_set,
    queries,
    rocksalt,
    simple_key,
    sun_structures,
    tetragonal_mgo,
    uniqueness_set,
    with_hull,
)
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from lemat_genbench.fingerprinting import reference_index
from lemat_genbench.fingerprinting.utils import get_fingerprinter
from lemat_genbench.metrics.novelty_metric import NoveltyMetric
from lemat_genbench.metrics.sun_metric import MetaSUNMetric, SUNMetric
from lemat_genbench.metrics.uniqueness_metric import UniquenessMetric

METHOD = "structure-matcher"


def test_default_pruning_is_exact():
    assert reference_index.pruning_is_exact(get_fingerprinter(METHOD))


@pytest.mark.parametrize(
    "primitive_cell,scale,attempt_supercell", itertools.product([False, True], repeat=3)
)
def test_cell_settings_preserve_exact_pruning(primitive_cell, scale, attempt_supercell):
    fingerprinter = get_fingerprinter(METHOD)
    fingerprinter.matcher = StructureMatcher(
        primitive_cell=primitive_cell, scale=scale, attempt_supercell=attempt_supercell
    )
    assert reference_index.pruning_is_exact(fingerprinter)


def test_fixture_cases_are_meaningful():
    """Guard the fixtures themselves: the chain is non-transitive and the oxidation-state case is asymmetric."""
    matcher = StructureMatcher(ltol=0.1)
    a, b, c = (tetragonal_mgo(r) for r in (1.0, 1.1, 1.2))
    assert matcher.fit(a, b) and matcher.fit(b, c) and not matcher.fit(a, c)
    plain, decorated = rocksalt(5.64), rocksalt(5.64, "Na+", "Cl-")
    assert matcher.fit(plain, decorated) and not matcher.fit(decorated, plain)


def test_match_key():
    key = reference_index.match_key
    assert key(fe2o3()) == key(fe4o6()) is not None
    assert (
        key(rocksalt(5.64))
        == key(cscl(3.2))
        == key(rocksalt(5.64, "Na+", "Cl-"))
        is not None
    )
    assert key(rocksalt(4.3, "Fe", "O")) != key(fe2o3())
    assert key(disordered(0.5)) == key(nakcl2()) is not None
    assert key(disordered(0.3)) is None
    assert key(mixed_valence()) is None


def test_novelty_matches_oracle(reference, fit_calls):
    rows, loads = reference
    structures = queries()
    expected = oracle_novelty(structures, rows)
    assert expected.count(0.0) >= 6 and expected.count(1.0) >= 5
    fit_calls.clear()
    result = NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    np.testing.assert_array_equal(result.individual_values, expected)
    assert result.failed_indices == []
    assert len(loads) == 1


def test_novelty_compares_only_matching_compositions(reference, fit_calls):
    metric = NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True)
    fit_calls.clear()
    assert metric.compute([rocksalt(6.6, "K", "Br")]).individual_values == [1.0]
    assert fit_calls == []
    # Row 0 is the first NaCl row and matches: one comparison, then stop.
    assert metric.compute(
        [rocksalt(5.64).get_primitive_structure()]
    ).individual_values == [0.0]
    assert len(fit_calls) == 1


def test_novelty_max_reference_size(reference):
    rows, _ = reference
    structures = queries()
    for limit in (1, 4, 9):
        reference_index.clear_reference_caches()
        result = NoveltyMetric(
            fingerprint_method=METHOD,
            use_reference_index=True,
            max_reference_size=limit,
        ).compute(structures)
        np.testing.assert_array_equal(
            result.individual_values, oracle_novelty(structures, rows, limit)
        )


def test_novelty_shared_across_metrics(reference, fit_calls):
    rows, loads = reference
    structures = queries()
    first = NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    fit_calls.clear()
    second = NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        list(reversed(structures))
    )
    assert fit_calls == []
    assert second.individual_values == list(reversed(first.individual_values))
    # SUN and MetaSUN reuse the index and the novelty answers: copies with hull energies differ only in
    # properties, so every comparison they make is between two of their own input structures.
    hulls = [
        with_hull(s, e)
        for s, e in zip(structures, np.linspace(-0.05, 0.12, len(structures)))
    ]
    for metric_class in (SUNMetric, MetaSUNMetric):
        fit_calls.clear()
        metric_class(fingerprint_method=METHOD, use_reference_index=True).compute(hulls)
        inputs = {id(s) for s in hulls}
        assert all(
            id(struct1) in inputs and id(struct2) in inputs
            for struct1, struct2 in fit_calls
        )
    assert len(loads) == 1


def test_novelty_pool_matches_serial(reference, fit_calls):
    rows, _ = reference
    structures = queries()
    result = NoveltyMetric(
        fingerprint_method=METHOD, use_reference_index=True, n_jobs=2
    ).compute(structures)
    np.testing.assert_array_equal(
        result.individual_values, oracle_novelty(structures, rows)
    )
    fit_calls.clear()
    NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    assert fit_calls == []


def test_index_rebuilt_for_another_reference(reference, monkeypatch):
    rows, _ = reference
    structures = queries()
    NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    other_rows = list(reversed(rows))[:7]
    other = Dataset.from_list(other_rows)
    monkeypatch.setattr(
        reference_index, "load_reference_dataset", lambda name, config: other
    )
    reference_index.clear_reference_caches()
    result = NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    np.testing.assert_array_equal(
        result.individual_values, oracle_novelty(structures, other_rows)
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_uniqueness_matches_oracle(seed, fit_calls):
    structures = uniqueness_set()
    random.Random(seed).shuffle(structures)
    expected = oracle_unique_count(structures)
    fit_calls.clear()
    result = UniquenessMetric(
        fingerprint_method=METHOD, use_reference_index=True
    ).compute(structures)
    assert result.metrics["unique_structures_count"] == expected
    assert result.metrics["duplicate_structures_count"] == len(structures) - expected
    assert result.metrics["total_structures_evaluated"] == len(structures)
    for struct1, struct2 in fit_calls:
        k1, k2 = simple_key(struct1), simple_key(struct2)
        assert k1 is None or k2 is None or k1 == k2, (k1, k2)
    assert len(fit_calls) < len(structures) * (len(structures) - 1) // 4


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_sun_uniqueness_within_set_matches_oracle(seed):
    structures = uniqueness_set()
    random.Random(seed).shuffle(structures)
    metric = SUNMetric(fingerprint_method=METHOD, use_reference_index=True)
    assert metric._compute_uniqueness_within_set(structures) == oracle_unique_in_set(
        structures
    )


def test_chain_order_rules():
    """Standalone uniqueness keeps only the last of a chain, SUN only the first."""
    chain = [tetragonal_mgo(r) for r in (1.0, 1.1, 1.2)]
    assert (
        UniquenessMetric(fingerprint_method=METHOD, use_reference_index=True)
        .compute(chain)
        .metrics["unique_structures_count"]
        == 1
    )
    assert SUNMetric(
        fingerprint_method=METHOD, use_reference_index=True
    )._compute_uniqueness_within_set(chain) == [0]


@pytest.mark.parametrize("metric_class", [SUNMetric, MetaSUNMetric])
def test_sun_matches_oracle(reference, metric_class):
    rows, _ = reference
    structures = sun_structures()
    metric = metric_class(fingerprint_method=METHOD, use_reference_index=True)
    stable_threshold = metric.config.stability_threshold
    meta_threshold = metric.config.metastability_threshold
    hull = [s.properties["e_above_hull_mean"] for s in structures]
    stable = [i for i, e in enumerate(hull) if e <= stable_threshold]
    metastable = [
        i for i, e in enumerate(hull) if stable_threshold < e <= meta_threshold
    ]
    expected = np.zeros(len(structures))
    for subset, value in ((stable, 1.0), (metastable, 0.5)):
        unique = [
            subset[i] for i in oracle_unique_in_set([structures[i] for i in subset])
        ]
        novelty = oracle_novelty([structures[i] for i in unique], rows)
        for index, novel in zip(unique, novelty):
            if novel == 1.0:
                expected[index] = value
    assert expected.max() > 0
    result = metric.compute(structures)
    np.testing.assert_array_equal(result.individual_values, expected)


def test_structures_are_not_modified(reference):
    structures = queries()
    before = [s.as_dict() for s in structures]
    NoveltyMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    UniquenessMetric(fingerprint_method=METHOD, use_reference_index=True).compute(
        structures
    )
    assert [s.as_dict() for s in structures] == before


def test_pairs_cover_every_ordering():
    """The pair rule is direction-aware: plain-then-decorated matches, decorated-then-plain does not."""
    plain, decorated = rocksalt(5.64), rocksalt(5.64, "Na+", "Cl-")
    for order in itertools.permutations([plain, decorated, cscl(3.2)]):
        order = list(order)
        assert UniquenessMetric(
            fingerprint_method=METHOD, use_reference_index=True
        ).compute(order).metrics["unique_structures_count"] == oracle_unique_count(
            order
        )
        assert SUNMetric(
            fingerprint_method=METHOD, use_reference_index=True
        )._compute_uniqueness_within_set(order) == oracle_unique_in_set(order)


def _row(species, elements):
    return {
        "species_at_sites": species,
        "elements": elements,
        "lattice_vectors": np.eye(3).tolist(),
        "cartesian_site_positions": np.zeros((len(species), 3)).tolist(),
    }


@pytest.fixture
def cached_reference(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    dataset = Dataset.from_list([_row(["Na", "Cl"], ["Na", "Cl"])])
    loader = Mock(return_value=dataset)
    monkeypatch.setattr(reference_index, "load_reference_dataset", loader)
    reference_index.clear_reference_caches()
    yield loader
    reference_index.clear_reference_caches()


def test_loader_preserves_column_cache(monkeypatch):
    loader = Mock()
    monkeypatch.setattr(reference_index, "load_dataset", loader)
    reference_index.load_reference_dataset("custom/reference", "config")
    loader.assert_called_once_with(
        "custom/reference",
        "config",
        split="train",
        columns=[
            "elements",
            "immutable_id",
            "chemical_formula_descriptive",
            "energy",
            "species_at_sites",
            "cartesian_site_positions",
            "lattice_vectors",
        ],
    )


def test_clear_reference_caches_clears_loader_and_indexes(cached_reference):
    index = reference_index.get_reference_index("test/reference", "config", None)
    index.novelty_cache["answer"] = 0.0
    reference_index.clear_reference_caches()
    assert not reference_index._REFERENCE_INDEXES
    assert reference_index.get_reference_index.cache_info().currsize == 0
    restored = reference_index.get_reference_index("test/reference", "config", None)
    assert restored is not index
    assert restored.novelty_cache == {}
    assert cached_reference.call_count == 2


def test_reference_identities_isolate_memoized_answers(cached_reference):
    index = reference_index.get_reference_index("test/reference", "config", None)
    index.novelty_cache["answer"] = 0.0
    cached_reference.return_value = Dataset.from_list([_row(["K", "Br"], ["K", "Br"])])
    changed = reference_index.get_reference_index("test/other", "config", None)
    assert changed is not index
    assert changed.novelty_cache == {}
    assert (
        reference_index.get_reference_index("test/reference", "config", None) is index
    )
    assert cached_reference.call_count == 2


def test_unnamed_index_pickle_stays_in_memory(cached_reference):
    index = reference_index.ReferenceIndex(cached_reference.return_value)
    restored = pickle.loads(pickle.dumps(index))
    assert restored._identity is None
    np.testing.assert_array_equal(restored.candidates(index.structure(0)), [0])
    assert not Path("data").exists()


def test_composition_hash_collision_adds_candidates(cached_reference, monkeypatch):
    monkeypatch.setattr(reference_index, "_mix", lambda values: np.zeros_like(values))
    cached_reference.return_value = Dataset.from_list(
        [_row(["Na"], ["Na"]), _row(["Na", "Cl"], ["Na", "Cl"])]
    )
    index = reference_index.get_reference_index("test/reference", "config", None)
    query = index.structure(1)
    np.testing.assert_array_equal(index.candidates(query), [0, 1])
    matcher = get_fingerprinter("structure-matcher")
    assert not matcher.is_equivalent(query, index.structure(0))
    assert (
        NoveltyMetric.compute_structure(query, {"reference_index": index}, matcher)
        == 0.0
    )


def test_novelty_spawn_matches_serial(cached_reference):
    row = _row(["Na", "Cl"], ["Na", "Cl"])
    row["cartesian_site_positions"] = [[0, 0, 0], [0.5, 0.5, 0.5]]
    cached_reference.return_value = Dataset.from_list([row])
    structures = [
        Structure(Lattice.cubic(1), species, row["cartesian_site_positions"])
        for species in (["Na", "Cl"], ["K", "Br"])
    ]
    settings = {
        "fingerprint_method": "structure-matcher",
        "use_reference_index": True,
        "reference_dataset": "test/reference",
        "reference_config": "config",
    }
    serial = NoveltyMetric(**settings).compute(structures)
    assert serial.individual_values == [0.0, 1.0]
    reference_index.clear_reference_caches()
    previous = multiprocessing.get_start_method(allow_none=True)
    try:
        multiprocessing.set_start_method("spawn", force=True)
        parallel = NoveltyMetric(**settings, n_jobs=2).compute(structures)
    finally:
        multiprocessing.set_start_method(previous, force=True)
    np.testing.assert_array_equal(parallel.individual_values, serial.individual_values)
    assert parallel.failed_indices == []
    assert cached_reference.call_count == 2


def test_chunked_rows_metadata_and_fallback(monkeypatch):
    original_iter = Dataset.iter

    def small_batches(self, batch_size):
        return original_iter(self, batch_size=2)

    monkeypatch.setattr(Dataset, "iter", small_batches)
    first = Dataset.from_list([_row(["Na", "Cl"], ["Na", "Cl"]), _row(["Na"], [])])
    second = Dataset.from_list([_row(["Na", "Cl"], ["K"]), _row(["Au"], ["Au"])])
    dataset = concatenate_datasets([first, second]).select([3, 0, 2, 1])
    index = reference_index.ReferenceIndex(dataset)
    assert index.disagreement_count == 2
    np.testing.assert_array_equal(index.candidates(index.structure(0)), [0])
    np.testing.assert_array_equal(index.candidates(index.structure(1)), [1])
    disordered = Structure(Lattice.cubic(3), [{"Na": 0.3, "Cl": 0.7}], [[0, 0, 0]])
    np.testing.assert_array_equal(index.candidates(disordered), [1, 3])
    empty = reference_index.ReferenceIndex(dataset, 0)
    assert len(empty.candidates(disordered)) == 0
    assert len(empty.candidates(index.structure(1))) == 0


def test_oversized_reference_rows_remain_ordered_candidates(monkeypatch):
    monkeypatch.setattr(reference_index, "_SITE_COUNT_LIMIT", 3)
    dataset = Dataset.from_list(
        [
            _row(["Na"] * 3, ["Na"]),  # at the limit, different hash
            _row(["Na", "Cl"], ["Na", "Cl"]),  # keyed query
            _row(["Na"] * 2, ["Na"]),  # below the limit, different hash
            _row(["K"] * 3, ["K"]),  # metadata excludes this fallback
            _row(["Na", "Cl"] * 2, ["Na", "Cl"]),  # oversized with the query hash
            _row(["Cl"] * 4, ["Cl"]),  # above the limit, different hash
        ]
    )
    index = reference_index.ReferenceIndex(dataset)
    assert reference_index.match_key(index.structure(0)) is None
    np.testing.assert_array_equal(index.candidates(index.structure(1)), [0, 1, 4, 5])


def test_cache_distinguishes_content_and_matcher_settings(cached_reference):
    index = reference_index.get_reference_index("test/reference", "config", None)
    structure = index.structure(0)
    fingerprinter = get_fingerprinter("structure-matcher")
    fingerprinter.is_equivalent = Mock(return_value=False)
    info = {"reference_index": index}
    assert NoveltyMetric.compute_structure(structure, info, fingerprinter) == 1.0
    copied = structure.copy()
    copied.properties["e_above_hull_mean"] = 0.0
    assert NoveltyMetric.compute_structure(copied, info, fingerprinter) == 1.0
    assert fingerprinter.is_equivalent.call_count == 1

    changed = structure.copy()
    changed.translate_sites([0], [0.01, 0, 0])
    NoveltyMetric.compute_structure(changed, info, fingerprinter)
    changed = structure.copy()
    changed.scale_lattice(2)
    NoveltyMetric.compute_structure(changed, info, fingerprinter)
    changed = structure.copy()
    changed.add_oxidation_state_by_element({"Na": 1, "Cl": -1})
    NoveltyMetric.compute_structure(changed, info, fingerprinter)
    assert fingerprinter.is_equivalent.call_count == 4

    fingerprinter.matcher.ltol = 0.2
    fingerprinter.is_equivalent.side_effect = ValueError("comparison failed")
    assert np.isnan(NoveltyMetric.compute_structure(structure, info, fingerprinter))
    # A failed check is not cached: it is retried and logged again, as before.
    assert np.isnan(NoveltyMetric.compute_structure(structure, info, fingerprinter))
    assert fingerprinter.is_equivalent.call_count == 6


def test_uniqueness_failure_semantics():
    structure = Structure(Lattice.cubic(3), ["Na"], [[0, 0, 0]])
    structures = [structure, structure.copy(), structure.copy()]
    metric = UniquenessMetric(
        fingerprint_method="structure-matcher", use_reference_index=True
    )
    metric.fingerprinter.is_equivalent = Mock(side_effect=[True, ValueError("failed")])
    result = metric.compute(structures)
    assert result.failed_indices == [0, 1, 2]
    assert all(np.isnan(value) for value in result.individual_values)
    assert metric.fingerprinter.is_equivalent.call_count == 2

    sun = SUNMetric(fingerprint_method="structure-matcher", use_reference_index=True)
    sun.uniqueness_metric.fingerprinter.is_equivalent = Mock(
        side_effect=[ValueError("failed"), False, True]
    )
    assert sun._compute_uniqueness_within_set(structures) == [0, 1]
    assert sun.uniqueness_metric.fingerprinter.is_equivalent.call_count == 3


def test_shared_index_pickle_rebuilds_from_parent_dataset(
    cached_reference, monkeypatch
):
    index = reference_index.get_reference_index("test/reference", "config", None)
    restore, arguments = index.__reduce__()
    assert restore is reference_index._index_for
    assert arguments[0] is index.dataset
    assert arguments[1:] == (None, ("test/reference", "config", None))
    payload = pickle.dumps(index)
    assert pickle.loads(payload) is index
    assert (
        reference_index.get_reference_index("test/reference", "config", None) is index
    )
    cached_reference.assert_called_once()
    index.novelty_cache["answer"] = 0.0
    reference_index.clear_reference_caches()
    cached_reference.side_effect = AssertionError("Restoring must not load a dataset")
    builds = []
    original = reference_index.ReferenceIndex._build

    def build(self):
        builds.append(self)
        original(self)

    monkeypatch.setattr(reference_index.ReferenceIndex, "_build", build)
    restored = pickle.loads(payload)
    assert restored is not index
    assert restored.dataset.to_list() == index.dataset.to_list()
    np.testing.assert_array_equal(restored.candidates(index.structure(0)), [0])
    assert restored.novelty_cache == {}
    assert pickle.loads(payload) is restored
    assert builds == [restored]
    assert not Path("data").exists()
