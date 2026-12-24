"""End-to-end CPU test: the batched Multi-MLIP stage gives the per-structure stage's properties.

Fake ORB, MACE and UMA models built on ASE's EMT run through both paths: LeMat's calculator
interface for ``per_structure`` and the ``BatchedModel`` interface for ``batched``. The fakes copy
the habits of the real wrappers that matter here: MACE's ``calculate_energy_forces`` returns None
instead of raising (models/mace/calculator.py), UMA's clears ``atoms.info`` before a single point
(models/uma/calculator.py) and fairchem's calculator writes charge and spin defaults into the
atoms it evaluates, and loading a model switches TF32 on, as ORB's loader does. The batched
workers are forked in this test so that the patches reach them.

GPU memory is emulated: ``stage._device_memory`` reports a configurable free and total memory and
``stage._limit_memory`` only records the share a worker gets. A worker held to a share raises the
memory errors seen on real cards (PyTorch out-of-memory, a cuSOLVER handle failure, a cuBLAS
allocation failure) for marked structures and for calls above an atom limit; a worker without a
share does not, unless the fault is marked as permanent.
"""

import json
import multiprocessing
import os
import pickle
from copy import deepcopy

import numpy as np
import pytest
import torch
from pymatgen.core import Structure
from stage_fakes import (
    BATCH_LOG,
    BATCHED,
    CRASH,
    CRASH_MARKED,
    EMBEDDING_FAULT,
    GIB,
    HULL_GAP,
    HULL_TYPE,
    MEMORY,
    MLIPS,
    RELAX_FAULT,
    SCALE,
    SINGLE_POINT_FAULT,
    STEPS,
    TOL,
    TOLERANT_PREFIXES,
    FakeBatchedModel,
    _mace_config,
    make_structures,
    memory_calls,
    record_worker_events,
    recorded_limits,
)

from lemat_genbench.batched import stage
from lemat_genbench.batched.checkpoint import Checkpoint
from lemat_genbench.preprocess import multi_mlip_preprocess
from lemat_genbench.preprocess.multi_mlip_preprocess import (
    MultiMLIPStabilityPreprocessor,
    MultiMLIPStabilityPreprocessorConfig,
)

pytestmark = pytest.mark.filterwarnings("ignore:logm result may be inaccurate")


def run(structures, mode, stability=True, embeddings=True, **batched):
    preprocessor = MultiMLIPStabilityPreprocessor(
        mlip_names=MLIPS,
        mlip_configs={
            name: {"device": "cpu", "hull_type": HULL_TYPE[name]} for name in MLIPS
        },
        relax_structures=stability,
        relaxation_config={"fmax": 0.02, "steps": STEPS},
        calculate_formation_energy=stability,
        calculate_energy_above_hull=stability,
        extract_embeddings=embeddings,
        timeout=300,
        n_jobs=1,
        execution_mode=mode,
        **({"matmul_precision": "highest"} if mode == "per_structure" else {}),
        batched={**BATCHED, **batched},
    )
    if mode == "batched":
        # Workers must load their own models and set the precision themselves.
        multi_mlip_preprocess._PROCESS_MODEL_CACHE.clear()
        torch.set_float32_matmul_precision("high")
    return preprocessor(structures)


def assert_same(a, b, key):
    assert type(a) is type(b), (key, type(a), type(b))
    if isinstance(a, Structure):
        assert np.array_equal(a.lattice.matrix, b.lattice.matrix), key
        assert [str(s) for s in a.species] == [str(s) for s in b.species], key
        assert np.array_equal(a.frac_coords, b.frac_coords), key
        assert_same(a.site_properties, b.site_properties, f"{key}.site_properties")
        assert_same(dict(a.properties), dict(b.properties), f"{key}.properties")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, key
        assert np.array_equal(a, b), key
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), (key, sorted(a.keys() ^ b.keys()))
        for k in a:
            assert_same(a[k], b[k], f"{key}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), key
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{key}[{i}]")
    elif isinstance(a, (float, np.floating)) and key.rsplit(".", 1)[-1].startswith(
        TOLERANT_PREFIXES
    ):
        assert abs(a - b) <= TOL, (key, a, b)
    else:
        assert a == b, (key, a, b)


def assert_same_results(reference, result):
    assert result.n_input_structures == reference.n_input_structures
    assert result.failed_indices == reference.failed_indices
    assert len(result.processed_structures) == len(reference.processed_structures)
    for i, (ref, got) in enumerate(
        zip(reference.processed_structures, result.processed_structures)
    ):
        assert_same(ref, got, f"structure {i}")


def assert_reference_is_informative(result, structures, stability, embeddings):
    """The fakes exercise what they should: every fault, convergence and the step cap."""
    assert result.failed_indices == []
    steps = []
    hull_gaps = 0
    for structure, processed in zip(structures, result.processed_structures):
        props = processed.properties
        elements = {el.symbol for el in structure.composition.elements}
        for name in MLIPS:
            keys = {k for k in props if k.endswith(f"_{name}")}
            if SINGLE_POINT_FAULT.get(name) in elements and name != "mace":
                # The model's whole result is dropped; only the reason is kept.
                assert keys == {f"mlip_error_{name}"}, (name, keys)
                continue
            single_point_ok = SINGLE_POINT_FAULT.get(name) not in elements
            hull_ok = HULL_GAP.get(name) not in elements
            hull_gaps += stability and not hull_ok
            assert (f"energy_{name}" in props) == single_point_ok
            assert (f"forces_{name}" in props) == single_point_ok
            assert (f"formation_energy_{name}" in props) == (
                single_point_ok and stability
            )
            assert (f"e_above_hull_{name}" in props) == (
                single_point_ok and stability and hull_ok
            )
            embedded = embeddings and EMBEDDING_FAULT.get(name) not in elements
            assert (f"graph_embedding_{name}" in props) == embedded
            if not stability:
                assert f"relaxation_steps_{name}" not in props
                assert f"relaxation_failed_{name}" not in props
            elif not single_point_ok:
                assert props[f"relaxation_error_{name}"] == (
                    f"fake {name} cannot evaluate {SINGLE_POINT_FAULT[name]}"
                )
            elif structure is structures[RELAX_FAULT]:
                assert props[f"relaxation_error_{name}"] == "fake relaxation fault"
            else:
                assert f"relaxation_failed_{name}" not in props, name
                # a hull failure leaves the relaxation itself in place
                assert f"relaxation_rmse_{name}" in props
                assert f"relaxed_formation_energy_{name}" in props
                assert (f"relaxed_e_above_hull_{name}" in props) == hull_ok
                relaxed = props[f"relaxed_structure_{name}"]
                assert isinstance(relaxed, Structure)
                if name == "uma":  # written into the relaxing atoms by fairchem
                    assert relaxed.properties["spin"] == 0
                steps.append(props[f"relaxation_steps_{name}"])
    if stability:
        assert STEPS in steps and min(steps) < STEPS, steps  # capped and converged runs
        assert hull_gaps
    charged = result.processed_structures[RELAX_FAULT].properties
    # 0.01 eV charge shift: LeMat's ORB and MACE single points see atoms.info, UMA's do not.
    orb_without_charge = charged["energy_orb"] - 0.01
    assert abs(charged["energy_uma"] - SCALE["uma"] * orb_without_charge) < 1e-9


@pytest.mark.parametrize(
    "stability, embeddings",
    [(True, True), (True, False), (False, True)],
    ids=["all", "stability_only", "embeddings_only"],
)
def test_batched_matches_per_structure(fakes, tmp_path, stability, embeddings):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure", stability, embeddings)
    assert_reference_is_informative(reference, structures, stability, embeddings)

    inputs = deepcopy(structures)
    BATCH_LOG["path"] = tmp_path / "batches.txt"
    result = run(inputs, "batched", stability, embeddings)
    assert_same_results(reference, result)
    calls = [line.split() for line in BATCH_LOG["path"].read_text().splitlines()]
    for name in MLIPS:
        sizes = [(int(n), int(a)) for mlip, n, a in calls if mlip == name]
        assert max(n for n, _ in sizes) > 1, f"{name} was never batched"
        assert max(n for n, _ in sizes) <= BATCHED["structures_per_worker"]
        assert all(a <= BATCHED["max_atoms_per_worker"] for n, a in sizes if n > 1)
        assert any(a > BATCHED["max_atoms_per_worker"] for n, a in sizes if n == 1)
    for original, given in zip(structures, inputs):
        assert_same(
            original, given, "input"
        )  # the caller's structures are not modified


def test_selective_dynamics_matches_per_structure(fakes):
    structure = make_structures()[1]  # strained and rattled four-site Cu cell
    mobile = np.array([[False] * 3, [False, True, False], [True] * 3, [True] * 3])
    structure.add_site_property("selective_dynamics", mobile.tolist())
    reference = run([deepcopy(structure)], "per_structure", embeddings=False)
    batched = run([deepcopy(structure)], "batched", embeddings=False)
    expected = reference.processed_structures[0].properties
    actual = batched.processed_structures[0].properties
    for suffix in [*MLIPS, "mean", "std"]:
        key = f"forces_{suffix}"
        np.testing.assert_array_equal(actual[key], expected[key], strict=True)
        assert np.all(actual[key][~mobile] == 0)
        assert np.any(actual[key][mobile] != 0)
    for name in MLIPS:
        steps = f"relaxation_steps_{name}"
        assert actual[steps] == expected[steps] > 0
        key = f"relaxed_structure_{name}"
        assert_same(expected[key], actual[key], key)
        np.testing.assert_array_equal(
            actual[key].site_properties["selective_dynamics"], mobile
        )


def test_relaxation_request_cap_is_applied(fakes):
    structures = make_structures()
    result = run(deepcopy(structures), "batched", max_requests=1)
    assert result.failed_indices == []
    for structure, processed in zip(structures, result.processed_structures):
        elements = {el.symbol for el in structure.composition.elements}
        for name in MLIPS:
            if SINGLE_POINT_FAULT.get(name) in elements:
                continue
            assert processed.properties[f"relaxation_failed_{name}"] is True
            assert (
                processed.properties[f"relaxation_error_{name}"]
                == "max_requests (1) exceeded"
            )
            assert f"energy_{name}" in processed.properties


@pytest.mark.parametrize(
    "kind, sighting",
    [("exit", 1), ("exit", 2), ("cuda", 1), ("cuda", 2), ("embedding", 1)],
)
def test_dead_worker_is_replaced_once(fakes, tmp_path, kind, sighting):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    CRASH.update(flag=tmp_path / "crashed", kind=kind, sighting=sighting)
    result = run(deepcopy(structures), "batched")
    assert CRASH["flag"].exists(), "no worker crashed"
    assert_same_results(reference, result)
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("kind", ["exit", "cuda", "embedding"])
def test_repeated_structure_death_sets_aside_only_culprit(fakes, tmp_path, kind):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    CRASH.update(flag=tmp_path / "crashed", persistent=True, kind=kind, sighting=1)
    result = run(deepcopy(structures), "batched")
    assert CRASH["flag"].exists(), "no worker crashed"
    assert result.failed_indices == []
    for index, (expected, actual) in enumerate(
        zip(reference.processed_structures, result.processed_structures)
    ):
        if index != CRASH_MARKED:
            assert_same(expected, actual, f"structure {index}")
        else:
            props = actual.properties
            assert {k for k in props if k.endswith("_orb")} == {"mlip_error_orb"}
            assert "set aside after killing two workers" in props["mlip_error_orb"]
            for name in ("mace", "uma"):
                for key, value in expected.properties.items():
                    if key.endswith(f"_{name}"):
                        assert_same(value, props[key], key)
    lost = [w for w in result.warnings if "set aside" in w]
    assert len(lost) == 3
    assert all(w.startswith(f"[orb] structure {CRASH_MARKED}:") for w in lost)
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("where", ["loader", "adapter"])
def test_repeated_startup_death_is_fatal(fakes, monkeypatch, where):
    def die(*args, **kwargs):
        import os

        os._exit(3)

    if where == "loader":
        monkeypatch.setattr(multi_mlip_preprocess, "_get_or_create_calculator", die)
    else:
        monkeypatch.setattr(stage.batched_models, "make_batched_model", die)
    with pytest.raises(
        RuntimeError,
        match="orb.*Repeated worker deaths without an attributable structure",
    ):
        run(make_structures(), "batched")
    assert multiprocessing.active_children() == []


def test_defaults():
    config = MultiMLIPStabilityPreprocessor().config
    assert config.execution_mode == "per_structure"
    assert config.matmul_precision is None
    assert (
        multi_mlip_preprocess.MultiMLIPStabilityPreprocessorConfig().matmul_precision
        is None
    )
    assert (
        multi_mlip_preprocess.MultiMLIPStabilityPreprocessorConfig(
            execution_mode="batched"
        ).matmul_precision
        == "highest"
    )
    with pytest.raises(ValueError, match="matmul_precision"):
        multi_mlip_preprocess.MultiMLIPStabilityPreprocessorConfig(
            execution_mode="batched", matmul_precision=None
        )
    assert (
        MultiMLIPStabilityPreprocessor(execution_mode="batched").config.matmul_precision
        == "highest"
    )
    assert (
        MultiMLIPStabilityPreprocessor(
            execution_mode="batched", matmul_precision="high"
        ).config.matmul_precision
        == "high"
    )
    assert config.batched == {
        "workers_per_model": 8,
        "structures_per_worker": 16,
        "max_atoms_per_worker": "auto",
        "uma_fixes": True,
        "max_requests": 1000,
    }


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"execution_mode": "fast"}, "execution_mode"),
        ({"matmul_precision": "low"}, "matmul_precision"),
        ({"batched": {"workers": 2}}, "workers"),
        ({"batched": {"workers_per_model": 0}}, "workers_per_model"),
        ({"batched": {"structures_per_worker": 1.5}}, "structures_per_worker"),
        ({"batched": {"max_atoms_per_worker": 0}}, "max_atoms_per_worker"),
        ({"batched": {"max_atoms_per_worker": "big"}}, "max_atoms_per_worker"),
        ({"batched": {"max_requests": True}}, "max_requests"),
        ({"batched": {"uma_fixes": "yes"}}, "uma_fixes"),
        (
            {"execution_mode": "batched", "mlip_names": ["orb", "equiformer"]},
            "equiformer",
        ),
        (
            {"execution_mode": "batched", "matmul_precision": None},
            "matmul_precision",
        ),
    ],
)
def test_invalid_settings_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MultiMLIPStabilityPreprocessor(**kwargs)
    with pytest.raises(ValueError, match=match):
        MultiMLIPStabilityPreprocessorConfig(**kwargs)


def test_partial_batched_settings_merge_at_both_entry_points():
    override = {"workers_per_model": 1}
    kwargs = {"execution_mode": "batched", "batched": override}
    config = MultiMLIPStabilityPreprocessorConfig(**kwargs)
    preprocessor = MultiMLIPStabilityPreprocessor(**kwargs)
    expected = {**MultiMLIPStabilityPreprocessorConfig().batched, **override}
    assert config.batched == preprocessor.config.batched == expected
    assert override == {"workers_per_model": 1}


def test_batched_config_round_trip():
    config = MultiMLIPStabilityPreprocessorConfig(
        name="custom",
        description="single model",
        n_jobs=2,
        mlip_names=["orb"],
        mlip_configs={"orb": {"device": "cpu"}},
        relax_structures=False,
        relaxation_config={"steps": 3},
        calculate_formation_energy=False,
        calculate_energy_above_hull=False,
        extract_embeddings=False,
        timeout=7,
        execution_mode="batched",
        matmul_precision="high",
        batched={"workers_per_model": 3},
    )
    restored = MultiMLIPStabilityPreprocessorConfig(**config.to_dict())
    assert MultiMLIPStabilityPreprocessor.from_config(restored).config == config


def by_id(result):
    return {s.properties["id"]: s for s in result.processed_structures}


LOST = "lost after retrying with the whole GPU"
FAULTS = ("oom", "cusolver", "cublas")


def test_memory_errors_are_recovered(fakes, tmp_path):
    """Every memory error in a worker held to its share is retried; no value is lost."""
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    # 12 atoms: structure 14; 8 atoms: structure 9; 2 atoms: structures 2 and 4.
    MEMORY.update(
        device=(40 * GIB, 48 * GIB),
        faults={12: "oom", 8: "cusolver", 2: "cublas"},
        atom_limit=8,
        dir=tmp_path,
    )
    result = run(deepcopy(structures), "batched")
    assert_same_results(reference, result)
    assert not any(LOST in warning for warning in result.warnings)
    calls = memory_calls()
    for name in MLIPS:
        mine = [c for c in calls if c[1] == name]
        # The faults fired in workers held to a share; the structures then ran without one.
        fired = {
            n for _, _, capped, ns, ev in mine if capped and ev in FAULTS for n in ns
        }
        assert {12, 8, 2} <= fired, (name, fired)
        free = {
            n for _, _, capped, ns, ev in mine if not capped and ev == "ok" for n in ns
        }
        assert {12, 8, 2} <= free, (name, free)
        # After running out of memory a worker stops sending calls that are too large.
        for pid in {c[0] for c in mine}:
            over = [c for c in mine if c[0] == pid and c[4] == "atom_limit"]
            assert len(over) <= 3, (name, pid, len(over))
    assert multiprocessing.active_children() == []


def test_lost_values_are_reported(fakes, tmp_path):
    """A structure that runs out of memory even with the whole GPU is reported."""
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    MEMORY.update(device=(40 * GIB, 48 * GIB), faults={12: "always"}, dir=tmp_path)
    result = run(deepcopy(structures), "batched")
    lost = [warning for warning in result.warnings if LOST in warning]
    for name in MLIPS:
        assert any(w.startswith(f"[{name}] structure 14:") for w in lost), (name, lost)
    assert all(w.split(":")[0].endswith("structure 14") for w in lost), lost
    got = by_id(result)
    for ref in reference.processed_structures:
        i = ref.properties["id"]
        if i != 14:
            assert_same(ref, got[i], f"structure {i}")


def test_workers_that_cannot_load_the_model_are_dropped(fakes, tmp_path):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    MEMORY.update(device=(40 * GIB, 48 * GIB), load_failures=2, dir=tmp_path)
    result = run(deepcopy(structures), "batched", workers_per_model=3)
    assert_same_results(reference, result)


def test_one_worker_without_a_share_when_none_can_load(fakes, tmp_path):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    MEMORY.update(device=(40 * GIB, 48 * GIB), load_failures=2, dir=tmp_path)
    result = run(deepcopy(structures), "batched", workers_per_model=2)
    assert_same_results(reference, result)
    assert any(fraction is None for _, fraction in recorded_limits())


def test_model_that_never_loads_fails_the_run(fakes, tmp_path):
    MEMORY.update(device=(40 * GIB, 48 * GIB), load_failures=3, dir=tmp_path)
    with pytest.raises(RuntimeError, match="orb"):
        run(make_structures(), "batched", workers_per_model=2)
    assert multiprocessing.active_children() == []


def test_memory_share_and_atom_budget(fakes, tmp_path, monkeypatch):
    """Workers, share and atom budget follow from the free memory and the model constants."""
    per_atom = 100 * 2**20
    monkeypatch.setattr(stage, "MEMORY_MODEL", {name: (0, per_atom) for name in MLIPS})
    monkeypatch.setattr(stage, "MIN_ATOM_BUDGET", 12)
    free, total = 13 * GIB, 20 * GIB
    MEMORY.update(device=(free, total), dir=tmp_path)
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    result = run(
        deepcopy(structures),
        "batched",
        workers_per_model=8,
        max_atoms_per_worker="auto",
    )
    assert_same_results(reference, result)

    reserve = max(stage.MEMORY_RESERVE_MIN, stage.MEMORY_RESERVE_FRACTION * total)

    def budget(workers):
        share = (free - reserve) / workers - stage.CUDA_CONTEXT_BYTES
        return share, int(share // (stage.ATOM_MARGIN * per_atom))

    workers = 8
    while budget(workers)[1] < 12:
        workers -= 1
    share, atoms = budget(workers)
    assert (workers, atoms) == (6, 12)
    # Single points that fail in a capped worker are retried by at most one final
    # worker per model, without a share and without an atom budget.
    limits = [fraction for _, fraction in recorded_limits()]
    capped = [fraction for fraction in limits if fraction is not None]
    assert capped and all(f == pytest.approx(share / total) for f in capped), limits
    assert limits.count(None) <= len(MLIPS), limits
    capped_calls = [call for call in memory_calls() if call[2]]
    assert max(sum(counts) for _, _, _, counts, _ in capped_calls) <= atoms
    for name in MLIPS:
        pids = {call[0] for call in capped_calls if call[1] == name}
        assert 1 < len(pids) <= workers, (name, pids)


@pytest.mark.parametrize("workers", [1, 2])
def test_startup_self_check_agrees_once_per_model(fakes, monkeypatch, workers):
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    result = stage.run_batched_stage(
        make_structures()[:4], _mace_config(workers=workers)
    )
    checks = [m for m in messages if "Startup self-check" in m]
    assert len(checks) == 1
    assert "[mace]" in checks[0] and "passed on 2 structures" in checks[0]
    assert result.failed_indices == []
    assert all("energy_mace" in s.properties for s in result.processed_structures)


@pytest.mark.parametrize("interrupt", ["exit", "load_oom"])
def test_interrupted_self_check_is_reassigned(fakes, monkeypatch, tmp_path, interrupt):
    interrupted = tmp_path / "interrupted"
    compare = stage.batched_models.compare_predictions

    def interrupt_once(*args):
        if not interrupted.exists():
            interrupted.touch()
            if interrupt == "exit":
                os._exit(3)
            raise torch.OutOfMemoryError("worker out of memory")
        return compare(*args)

    monkeypatch.setattr(stage.batched_models, "compare_predictions", interrupt_once)
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    result = stage.run_batched_stage(make_structures()[:2], _mace_config())
    assert interrupted.exists()
    (check,) = [m for m in messages if "Startup self-check" in m]
    assert "passed on" in check
    assert result.failed_indices == []
    assert all("energy_mace" in s.properties for s in result.processed_structures)


@pytest.mark.parametrize(
    "name, package",
    [("orb", "orb-models"), ("mace", "mace-torch"), ("uma", "fairchem-core")],
)
def test_startup_self_check_disagreement_is_fatal(fakes, monkeypatch, name, package):
    original = FakeBatchedModel.predict

    def predict(self, atoms):
        predictions = original(self, atoms)
        for prediction, geometry in zip(predictions, atoms):
            prediction.energy += len(geometry)
        return predictions

    monkeypatch.setattr(FakeBatchedModel, "predict", predict)
    monkeypatch.setattr(
        stage.importlib_metadata, "version", lambda library: "test-version"
    )
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    config = MultiMLIPStabilityPreprocessor(
        mlip_names=[name],
        execution_mode="batched",
        extract_embeddings=False,
        calculate_energy_above_hull=False,
        batched=BATCHED,
    ).config
    with pytest.raises(RuntimeError) as error:
        stage.run_batched_stage(make_structures()[:2], config)
    assert str(error.value) == (
        f"[{name}] Startup self-check ({package} test-version) failed: "
        "structure 0: energy max absolute difference 1 eV/atom "
        "(tolerance 2e-05 eV/atom); execution_mode: per_structure avoids this adapter disagreement."
    )
    assert [m for m in messages if "Startup self-check" in m] == [str(error.value)]
    assert multiprocessing.active_children() == []


def test_self_check_references_precede_adapter_patches(fakes, monkeypatch):
    original = FakeBatchedModel.__init__

    def patch_shared_model(self, name, calculator, **kwargs):
        original(self, name, calculator, **kwargs)

        def patched_calculate(*args, **kwargs):
            raise AssertionError("reference was computed after adapter construction")

        calculator.ase_calc.calculate = patched_calculate

    monkeypatch.setattr(FakeBatchedModel, "__init__", patch_shared_model)
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    stage.run_batched_stage(make_structures()[:2], _mace_config())
    assert any("passed on 2 structures" in message for message in messages)


@pytest.mark.parametrize(
    "count, budget, compared, skipped", [(4, 10, 3, 0), (2, 10, 2, 0), (1, 1, 0, 1)]
)
def test_self_check_sample_limit_and_atom_budget(
    fakes, monkeypatch, count, budget, compared, skipped
):
    config = _mace_config()
    config.batched.update(structures_per_worker=4, max_atoms_per_worker=budget)
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    # The first structure has four atoms, so budget=1 skips the check but runs it normally.
    stage.run_batched_stage(make_structures()[1 : 1 + count], config)
    (message,) = [m for m in messages if "Startup self-check" in m]
    assert (
        f"passed on {compared} structures"
        if compared
        else "skipped (no evaluable structures)"
    ) in message
    assert message.endswith(f"{skipped} skipped")


def test_self_check_is_not_repeated_after_worker_death_or_memory_retry(
    fakes, monkeypatch, tmp_path
):
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    CRASH.update(flag=tmp_path / "crashed", kind="exit", sighting=1)
    MEMORY.update(device=(40 * GIB, 48 * GIB), faults={12: "oom"})
    result = run(make_structures(), "batched", workers_per_model=1)
    assert result.failed_indices == []
    assert CRASH["flag"].exists()
    for name in MLIPS:
        assert (
            len([m for m in messages if m.startswith(f"[{name}] Startup self-check")])
            == 1
        )


@pytest.mark.parametrize(
    "source, value, selected",
    [
        ("default", None, "linprog"),
        ("environment", "phase_diagram", "phase_diagram"),
        ("environment", "linprog", "linprog"),
        ("yaml", "phase_diagram", "phase_diagram"),
        ("keyword", "phase_diagram", "phase_diagram"),
        ("keyword", "linprog", "linprog"),
    ],
)
def test_batched_hull_method_reaches_both_energies(
    fakes, monkeypatch, source, value, selected
):
    calls, warnings = [], []
    config = _mace_config(hull=True)
    config.relax_structures = True
    config.relaxation_config = {"steps": 0}
    kwargs = {}
    if source == "environment":
        monkeypatch.setenv("LEMAT_HULL_METHOD", value)
    elif source == "yaml":
        stage.reference_energies.configure_hull_method(
            {"preprocessor_config": {"hull_method": value}}
        )
    elif source == "keyword":
        monkeypatch.setenv(
            "LEMAT_HULL_METHOD", "phase_diagram" if value == "linprog" else "linprog"
        )
        kwargs["hull_method"] = value
    environment = stage.os.environ.get("LEMAT_HULL_METHOD")

    def hull(energy, composition, hull_type, *, method):
        calls.append((hull_type, method))
        return 0.5

    monkeypatch.setattr(stage.reference_energies, "get_energy_above_hull", hull)
    monkeypatch.setattr(stage.logger, "warning", warnings.append)
    result = stage.run_batched_stage(make_structures()[:1], config, **kwargs)
    assert calls == [(HULL_TYPE["mace"], selected)] * 2
    assert stage.os.environ.get("LEMAT_HULL_METHOD") == environment
    props = result.processed_structures[0].properties
    assert props["e_above_hull_mace"] == props["relaxed_e_above_hull_mace"] == 0.5
    assert warnings == (
        [
            "PhaseDiagram has no timeout in batched mode and can block the stage on structures with many elements."
        ]
        if selected == "phase_diagram"
        else []
    )


def test_multiple_culprits_in_one_batch_are_isolated(fakes, monkeypatch):
    original = FakeBatchedModel.predict

    def predict(self, atoms):
        if any(a.info["id"] in (1, 2) for a in atoms):
            import os

            os._exit(3)
        return original(self, atoms)

    monkeypatch.setattr(FakeBatchedModel, "predict", predict)
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    config = _mace_config()
    config.batched.update(structures_per_worker=4, max_atoms_per_worker=None)
    result = stage.run_batched_stage(make_structures()[:4], config)
    assert result.failed_indices == []
    for index, structure in enumerate(result.processed_structures):
        if index in (1, 2):
            assert "set aside" in structure.properties["mlip_error_mace"]
            assert "energy_mace" not in structure.properties
        else:
            assert "energy_mace" in structure.properties
    assert len(result.warnings) == 2
    assert len([m for m in messages if "Startup self-check" in m]) == 1
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("failure", ["transient", "culprit", "isolation_oom"])
def test_normal_pool_resumes_after_resolving_held_structures(
    fakes, monkeypatch, tmp_path, failure
):
    events = record_worker_events(monkeypatch)
    messages = []
    monkeypatch.setattr(stage.logger, "info", messages.append)
    original = FakeBatchedModel.predict
    crashed = tmp_path / "death.json"
    culprit = 5

    def predict(self, atoms):
        indices = [a.info["id"] for a in atoms]
        self.calls = getattr(self, "calls", 0) + 1
        should_die = culprit in indices if failure == "culprit" else self.calls == 3
        if should_die:
            try:
                token = os.open(crashed, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if failure == "culprit":
                    os._exit(3)
            else:
                with os.fdopen(token, "w") as log:
                    json.dump({"pid": os.getpid(), "indices": indices}, log)
                os._exit(3)
        if (
            failure == "isolation_oom"
            and len(atoms) == 1
            and crashed.exists()
            and stage.MEMORY_FRACTION is not None
            and indices[0] in json.loads(crashed.read_text())["indices"]
        ):
            raise torch.OutOfMemoryError("isolated structure needs the whole GPU")
        return original(self, atoms)

    monkeypatch.setattr(FakeBatchedModel, "predict", predict)
    # Memory sizing reduces four configured workers to two; restoration must use
    # that sized count and preserve its share and atom budget.
    MEMORY["device"] = (4 * GIB, 8 * GIB)
    config = _mace_config(workers=4)
    config.batched.update(structures_per_worker=4, max_atoms_per_worker=8)
    template = make_structures()[0]
    structures = [deepcopy(template) for _ in range(40)]
    for index, structure in enumerate(structures):
        structure.properties["id"] = index
    result = stage.run_batched_stage(structures, config)
    assert result.failed_indices == []
    assert config.batched["workers_per_model"] == 4
    assert config.batched["structures_per_worker"] == 4
    death = json.loads(crashed.read_text())
    starts = [e for e in events if e["kind"] == "start"]
    assignments = {
        e["pid"]: e["assignment"] for e in events if e["kind"] == "assignment"
    }
    original_assignment = assignments[starts[0]["pid"]]
    assert original_assignment == (0.125, 8, 2)
    first_isolated = next(
        i for i, e in enumerate(starts) if e["settings"]["structures_per_worker"] == 1
    )
    restored = next(
        i
        for i in range(first_isolated + 1, len(starts))
        if starts[i]["settings"]["structures_per_worker"] == 4
    )
    isolated_workers = starts[first_isolated:restored]
    resumed_workers = starts[restored:]
    assert len(resumed_workers) == original_assignment[2]
    assert all(assignments[e["pid"]] == original_assignment for e in resumed_workers)
    assert all(e["settings"] == config.batched for e in resumed_workers)
    assert assignments[isolated_workers[0]["pid"]] == (*original_assignment[:2], 1)
    isolated_pids = {e["pid"] for e in isolated_workers}
    isolated_tasks = [
        e
        for e in events
        if e["kind"] == "tasks" and e["pid"] in isolated_pids and e["indices"]
    ]
    assert all(len(e["indices"]) == 1 for e in isolated_tasks)
    assert {e["indices"][0] for e in isolated_tasks} == set(death["indices"])
    resumed_pids = {e["pid"] for e in resumed_workers}
    resumed_tasks = [
        e
        for e in events
        if e["kind"] == "tasks" and e["pid"] in resumed_pids and e["indices"]
    ]
    assert any(len(e["indices"]) == 4 for e in resumed_tasks)
    assert not set(death["indices"]) & {
        index for e in resumed_tasks for index in e["indices"]
    }
    if failure == "isolation_oom":
        assert any(assignments[e["pid"]] == (None, None, 1) for e in isolated_workers)
    received = [e["index"] for e in events if e["kind"] == "result"]
    for index, structure in enumerate(result.processed_structures):
        if failure == "culprit" and index == culprit:
            assert "set aside" in structure.properties["mlip_error_mace"]
        else:
            assert "energy_mace" in structure.properties
            assert received.count(index) == 1
    assert len(result.warnings) == (1 if failure == "culprit" else 0)
    assert len([m for m in messages if "Startup self-check" in m]) == 1
    assert multiprocessing.active_children() == []


def test_restarted_run_continues_from_its_checkpoint(fakes, tmp_path, monkeypatch):
    structures = make_structures()
    reference = run(deepcopy(structures), "per_structure")
    checkpoint = tmp_path / "checkpoint"
    monkeypatch.setattr(MultiMLIPStabilityPreprocessor, "checkpoint", checkpoint)
    calls = []

    def pass_or_stop(*args):
        calls.append(args[1])
        if len(calls) == 3:
            raise KeyboardInterrupt  # stopped before the third model
        return model_pass(*args)

    model_pass = stage._run_model_pass
    monkeypatch.setattr(stage, "_run_model_pass", pass_or_stop)
    with pytest.raises(KeyboardInterrupt):
        run(deepcopy(structures), "batched")

    # Cut off the last entry of the second model, as a kill in the middle of a write does.
    [first] = checkpoint.glob(f"{MLIPS[0]}-*.pkl")
    [second] = checkpoint.glob(f"{MLIPS[1]}-*.pkl")
    kept = {p.name: count_entries(p) for p in (first, second)}
    assert 1 < kept[second.name] < len(structures), "failed structures must not be kept"
    second.write_bytes(second.read_bytes()[:-20])

    monkeypatch.setattr(stage, "_run_model_pass", model_pass)
    result = run(deepcopy(structures), "batched")
    assert_same_results(reference, result)
    retried = {name: 0 for name in MLIPS}
    for path in set(checkpoint.glob("*.pkl")) - {first, second}:
        retried[path.name.split("-")[0]] += count_entries(path)
    assert retried[MLIPS[0]] == 0 and retried[MLIPS[1]] == 1 and retried[MLIPS[2]] > 1

    # Other settings must not reuse any of it.
    config = MultiMLIPStabilityPreprocessorConfig(
        name="other", description="", n_jobs=1, execution_mode="batched",
        relaxation_config={"fmax": 0.02, "steps": STEPS + 1},
    )
    assert Checkpoint(checkpoint, MLIPS[0], config, "linprog").load(structures) == {}


def count_entries(path):
    entries = 0
    with path.open("rb") as file:
        while file.peek(1):
            pickle.load(file)
            entries += 1
    return entries
