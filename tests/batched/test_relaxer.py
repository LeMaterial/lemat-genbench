"""CPU tests for the batched relaxer, ``lemat_genbench.batched.relaxer.relax_stream``.

The reference is LeMat's own protocol (``BaseMLIPCalculator.relax_structure``): ASE
``BFGSLineSearch(FrechetCellFilter(atoms))`` run to fmax for at most ``steps`` steps, with the endpoint energy read
afterwards. The reference calculator below evaluates every request through the same ``EMTModel.predict`` that the
batched relaxer calls, and that function is stateless, so the batched relaxer must reproduce the reference bit for
bit: every endpoint, energy, step count and number of model calls.
"""

import threading

import numpy as np
import pytest
from ase.build import bulk
from relaxer_fakes import (
    BAD_SHAPE_KEY,
    NAN_KEY,
    RAISE_KEY,
    TIMEOUT,
    EMTModel,
    _key,
    _perturb,
    assert_matches_reference,
    by_index,
    make_fault_structure,
    reference_relax,
    run_relaxer,
)

from lemat_genbench.batched.relaxer import relax_stream

pytestmark = pytest.mark.filterwarnings("ignore:logm result may be inaccurate")


@pytest.mark.parametrize("max_in_flight", [1, 4, 64])
@pytest.mark.parametrize("order", ["forward", "reversed"])
def test_bit_identical_to_serial_protocol(structures, references, max_in_flight, order):
    # arbitrary, non-contiguous job indices
    indices = [10 * i + 3 for i in range(len(structures))]
    jobs = list(zip(indices, structures))
    if order == "reversed":
        jobs = jobs[::-1]
    model = EMTModel()
    outcomes = by_index(
        run_relaxer(jobs, model, fmax=0.02, steps=50, max_in_flight=max_in_flight)
    )
    assert sorted(outcomes) == sorted(indices)
    for idx, ref in zip(indices, references):
        assert_matches_reference(outcomes[idx], ref)
        assert _key(outcomes[idx].atoms) == _key(structures[indices.index(idx)])
    assert max(n for n, _ in model.calls) <= max_in_flight
    if max_in_flight > 1:
        # requests from different structures share calls; refill keeps the calls full
        assert len(model.calls) < sum(r["calls"] for r in references)
        assert max(n for n, _ in model.calls) == min(max_in_flight, len(structures))


def test_defaults_are_lemat_protocol(structures, references):
    outcomes = by_index(run_relaxer(list(enumerate(structures)), EMTModel()))
    for i, ref in enumerate(references):
        assert_matches_reference(outcomes[i], ref)


@pytest.mark.parametrize("steps", [0, 1, 8])
def test_step_cap(structures, steps):
    """Capped relaxations keep their unconverged endpoints, as in LeMat."""
    refs = [reference_relax(a, EMTModel(), steps=steps) for a in structures]
    if steps == 8:
        assert any(r["converged"] for r in refs) and not all(
            r["converged"] for r in refs
        )
    outcomes = by_index(
        run_relaxer(
            list(enumerate(structures)), EMTModel(), steps=steps, max_in_flight=4
        )
    )
    for i, ref in enumerate(refs):
        assert_matches_reference(outcomes[i], ref)
        assert outcomes[i].steps <= steps


def test_inputs_not_modified_and_outputs_independent(structures):
    before = [(a.positions.copy(), a.cell.array.copy()) for a in structures]
    outcomes = run_relaxer(list(enumerate(structures)), EMTModel(), max_in_flight=8)
    for a, (pos, cell) in zip(structures, before):
        assert np.array_equal(a.positions, pos)
        assert np.array_equal(a.cell.array, cell)
    for o in outcomes:
        assert o.atoms is not structures[o.index]


def test_empty_input():
    assert run_relaxer([], EMTModel()) == []


def test_jobs_are_pulled_lazily(structures):
    pulled = []

    def jobs():
        for i, a in enumerate(structures):
            pulled.append(i)
            yield i, a

    first_seen = []
    out = []

    def target():
        for o in relax_stream(jobs(), EMTModel(), max_in_flight=4):
            if not first_seen:
                first_seen.append(len(pulled))
            out.append(o)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(TIMEOUT)
    assert not thread.is_alive(), "relax_stream did not finish (deadlock?)"
    assert len(out) == len(structures)
    assert first_seen[0] <= 8, (
        f"{first_seen[0]} jobs were pulled before the first outcome"
    )


def test_failures_are_isolated(structures, references):
    """A model error, a NaN prediction and an error inside ASE each end only their own relaxation."""
    faults = [
        make_fault_structure(RAISE_KEY, 1),
        make_fault_structure(NAN_KEY, 2),
        make_fault_structure(BAD_SHAPE_KEY, 3),
    ]

    def fault_model():
        return EMTModel(
            raise_after={RAISE_KEY: 3},
            nan_after={NAN_KEY: 3},
            bad_shape={BAD_SHAPE_KEY},
        )

    raise_ref = reference_relax(faults[0], fault_model())
    shape_ref = reference_relax(faults[2], fault_model())
    assert raise_ref["error"] == "fake model failure" and raise_ref["calls"] == 3
    assert shape_ref["error"] is not None and shape_ref["calls"] == 1
    # the NaN arrives mid-relaxation
    assert reference_relax(faults[1], EMTModel())["calls"] > 4

    n = len(structures)
    jobs = list(enumerate(structures[:5])) + [
        (n, faults[0]),
        (n + 1, faults[1]),
        (n + 2, faults[2]),
    ]
    jobs += [(i, a) for i, a in enumerate(structures) if i >= 5]
    outcomes = by_index(run_relaxer(jobs, fault_model(), max_in_flight=6))
    assert len(outcomes) == n + 3

    for i, ref in enumerate(references):
        assert_matches_reference(outcomes[i], ref)

    for idx, ref in [(n, raise_ref), (n + 2, shape_ref)]:
        o = outcomes[idx]
        assert o.error == ref["error"]
        assert o.model_calls == ref["calls"]
    nan = outcomes[n + 1]
    assert nan.error is not None and nan.model_calls == 4
    for idx in (n, n + 1, n + 2):
        o = outcomes[idx]
        assert o.atoms is None and o.energy is None and not o.converged


def test_out_of_memory_splits_the_call(structures, references):
    # 72 atoms, more than the fake memory holds
    big = bulk("Cu", "fcc", cubic=True).repeat((3, 3, 2))
    big = _perturb(big, np.random.default_rng(7))
    n = len(structures)
    jobs = list(enumerate(structures)) + [(n, big)]
    model = EMTModel(oom_atoms=40)
    outcomes = by_index(run_relaxer(jobs, model, max_in_flight=16))
    for i, ref in enumerate(references):
        assert_matches_reference(outcomes[i], ref)
    assert "fake OOM" in outcomes[n].error
    assert outcomes[n].atoms is None and outcomes[n].model_calls == 0
    assert any(n_atoms > 40 for _, n_atoms in model.calls)  # the split was needed


def test_atom_budget_limits_calls(structures, references):
    big = bulk("Cu", "fcc", cubic=True).repeat((2, 2, 2))  # 32 atoms
    big = _perturb(big, np.random.default_rng(8))
    big_ref = reference_relax(big, EMTModel())
    n = len(structures)
    jobs = (
        list(enumerate(structures[:8]))
        + [(n, big)]
        + [(i, a) for i, a in enumerate(structures) if i >= 8]
    )
    model = EMTModel()
    outcomes = by_index(run_relaxer(jobs, model, max_in_flight=16, max_atoms=20))
    for i, ref in enumerate(references):
        assert_matches_reference(outcomes[i], ref)
    assert_matches_reference(outcomes[n], big_ref)
    # a structure over the budget runs alone
    for n_structures, n_atoms in model.calls:
        assert n_atoms <= 20 or n_structures == 1


def test_request_cap_is_a_relaxation_error(structures, references):
    cap = int(np.median([r["calls"] for r in references]))
    assert any(r["calls"] <= cap for r in references) and any(
        r["calls"] > cap for r in references
    )
    outcomes = by_index(
        run_relaxer(
            list(enumerate(structures)), EMTModel(), max_in_flight=8, max_requests=cap
        )
    )
    for i, ref in enumerate(references):
        o = outcomes[i]
        if ref["calls"] <= cap:
            assert_matches_reference(o, ref)
        else:
            assert o.error is not None and "max_requests" in o.error
            assert o.atoms is None and o.model_calls == cap
