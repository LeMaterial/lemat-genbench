"""Run sequential MLIP passes with independent, refillable batched workers."""

import multiprocessing
import os
import time
import traceback
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from math import floor, isfinite
from multiprocessing.connection import Connection, wait

import torch
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from lemat_genbench.batched import models as batched_models
from lemat_genbench.batched import relaxer
from lemat_genbench.batched.checkpoint import Checkpoint
from lemat_genbench.batched.memory import MemoryBudget, memory_error
from lemat_genbench.models.base import (
    get_formation_energy_per_atom_from_total_energy,
)
from lemat_genbench.preprocess import multi_mlip_preprocess as multi
from lemat_genbench.preprocess import reference_energies
from lemat_genbench.preprocess.base import PreprocessorResult
from lemat_genbench.utils.logging import logger

START_METHOD = "spawn"
SILENCE_WARNING = 600  # seconds without a message from a worker before a warning
_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
# Per-worker model memory ≈ F + k·A: F is fixed model memory and A is the number
# of atoms in the largest model call.
# k is the 95th-percentile MiB/atom, fitted on RTX 6000 Ada with fairchem 2.3.0
# (r² 0.99 over 7.5k–13.7k model calls, up to about 900 atoms); stored in bytes.
# CUDA_CONTEXT_BYTES reserves non-allocator context memory per worker.
# ATOM_MARGIN inflates k for headroom; MIN_ATOM_BUDGET reduces the worker count
# until each budget fits at least that many atoms and the largest input, if possible.
MEMORY_MODEL = {
    "orb": (150 * 2**20, 4.16 * 2**20),
    "mace": (150 * 2**20, 4.59 * 2**20),
    "uma": (700 * 2**20, 5.38 * 2**20),
}
CUDA_CONTEXT_BYTES = 512 * 2**20
MEMORY_RESERVE_MIN = 2**30
MEMORY_RESERVE_FRACTION = 0.05
ATOM_MARGIN = 1.25
MIN_ATOM_BUDGET = 150
MEMORY_FRACTION = None  # assigned only in child processes


def _cpu_count():
    """Count CPUs available to this process, including affinity restrictions."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _device_memory(device) -> tuple[int, int] | None:
    if torch.device(device).type != "cuda":
        return None
    return torch.cuda.mem_get_info(device)


def _limit_memory(device, fraction):
    if fraction is not None:
        # The allocator cap needs a device index; a bare "cuda" is the current device.
        index = torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(fraction, index)


def _request(connection, phase, memory):
    connection.send(("request", phase, memory.max_atoms))
    return connection.recv()


def _defer_failure(phase, error, final, is_memory=False):
    return not final and (
        is_memory
        or memory_error(error)
        or (
            error is not None
            and MEMORY_FRACTION is not None
            and phase in ("single_point", "embedding")
        )
    )


def _send_result(connection, phase, index, result, final):
    error = result.get("_error", result.get("error"))
    defer = _defer_failure(phase, error, final, result.get("_memory_error", False))
    kind = "deferred" if defer else "result"
    connection.send((kind, phase, index, multi._detach_tensors(result)))


def _raise_if_cuda_error(error):
    """A CUDA runtime failure can poison the worker; out-of-memory is not fatal."""
    if "CUDA error" in str(error) and not memory_error(error):
        raise RuntimeError(str(error))


def _single_points(
    connection, name, calculator, model, memory, final, initial_tasks=None
):
    tasks = (
        _request(connection, "single_point", memory)
        if initial_tasks is None
        else initial_tasks
    )
    while tasks:
        valid_tasks, failures = [], []
        for index, structure in tasks:
            try:
                atoms = structure.to_ase_atoms()
                if name == "uma":
                    atoms.info = {}
                valid_tasks.append((index, structure, atoms))
            except Exception as exc:
                _raise_if_cuda_error(exc)
                memory.record_error(exc)
                failures.append((index, structure, None, exc))
        geometries = [atoms for _, _, atoms in valid_tasks]
        predictions = relaxer._evaluate(model, geometries, memory)
        evaluated = [
            (*task, prediction) for task, prediction in zip(valid_tasks, predictions)
        ]
        for index, structure, atoms, prediction in evaluated + failures:
            error = prediction if isinstance(prediction, Exception) else None
            _raise_if_cuda_error(error)
            if _defer_failure("single_point", error, final):
                _send_result(
                    connection,
                    "single_point",
                    index,
                    {"error": str(error), "_memory_error": memory_error(error)},
                    final,
                )
                continue
            try:
                if error is not None:
                    # Match wrapper semantics, including MACE's energy=None result.
                    prediction = calculator.calculate_energy_forces(structure)
                result = multi._detach_tensors(
                    {"energy": prediction.energy, "forces": prediction.forces}
                )
                if error is None and atoms.constraints:
                    # Match Atoms.get_forces() on raw predictions. The fallback
                    # calculator already applied these constraints.
                    forces = result["forces"].copy()
                    for constraint in atoms.constraints:
                        constraint.adjust_forces(atoms, forces)
                    result["forces"] = forces
                # Retain swallowed wrapper failures for main-process OOM accounting.
                if error is not None and prediction.energy is None:
                    result["_error"] = str(error)
                    result["_memory_error"] = memory_error(error)
            except Exception as exc:
                _raise_if_cuda_error(exc)
                memory.record_error(exc)
                result = {"error": str(exc), "_memory_error": memory_error(exc)}
            _send_result(connection, "single_point", index, result, final)
        tasks = _request(connection, "single_point", memory)


def _embeddings(connection, calculator, memory, final):
    while tasks := _request(connection, "embedding", memory):
        index, structure = tasks[0]
        try:
            embeddings = calculator.extract_embeddings(structure)
            result = multi._detach_tensors(
                {
                    "node_embeddings": embeddings.node_embeddings,
                    "graph_embedding": embeddings.graph_embedding,
                }
            )
        except Exception as exc:
            _raise_if_cuda_error(exc)
            memory.record_error(exc)
            result = {
                "node_embeddings": None,
                "graph_embedding": None,
                "_error": str(exc),
                "_memory_error": memory_error(exc),
            }
        _send_result(connection, "embedding", index, result, final)


def _relaxations(connection, name, calculator, model, config, memory, final):
    def jobs():
        while tasks := _request(connection, "relaxation", memory):
            index, structure = tasks[0]
            try:
                # Unlike UMA single points, LeMat relaxations preserve atoms.info.
                atoms = structure.to_ase_atoms()
                if name == "uma":
                    # Preserve fairchem's charge/spin defaults on the relaxing atoms.
                    calculator.ase_calc._validate_charge_and_spin(atoms)
            except Exception as exc:
                _raise_if_cuda_error(exc)
                memory.record_error(exc)
                _send_result(
                    connection,
                    "relaxation",
                    index,
                    {
                        "error": str(exc),
                        "_memory_error": memory_error(exc),
                        "converged": False,
                    },
                    final,
                )
                continue
            yield index, atoms

    settings = config.batched
    for outcome in relaxer.relax_stream(
        jobs(),
        model,
        fmax=config.relaxation_config.get("fmax", 0.02),
        steps=config.relaxation_config.get("steps", 50),
        max_in_flight=settings["structures_per_worker"],
        memory=memory,
        max_requests=settings["max_requests"],
    ):
        if not outcome.memory_error:
            _raise_if_cuda_error(outcome.error)
        # Only plain data crosses the pipe; in particular no calculator or model.
        if outcome.atoms is not None:
            outcome.atoms.calc = None
        _send_result(
            connection,
            "relaxation",
            outcome.index,
            {
                "atoms": outcome.atoms,
                "energy": outcome.energy,
                "steps": outcome.steps,
                "converged": outcome.converged,
                "error": outcome.error,
                "_memory_error": outcome.memory_error,
            },
            final,
        )


class _SelfCheckError(RuntimeError):
    """Adapter and calculator disagree before the model pass starts."""


def _checked_model(name, calculator, config, tasks, memory, connection, check):
    """Capture calculator references before the adapter can patch the shared model."""
    atoms, references, skipped = [], [], 0
    if check:
        for _, structure in tasks[:3]:
            if memory.max_atoms is not None and len(structure) > memory.max_atoms:
                skipped += 1
                continue
            try:
                geometry = structure.to_ase_atoms()
                if name == "uma":
                    geometry.info = {}
                reference = batched_models.reference_predictions(
                    calculator.ase_calc, [geometry]
                )[0]
            except Exception as exc:
                _raise_if_cuda_error(exc)
                memory.record_error(exc)
                skipped += 1
                continue
            atoms.append(geometry)
            references.append(reference)
    connection.send(("building_adapter",))
    model = batched_models.make_batched_model(
        name, calculator, uma_fixes=config.batched["uma_fixes"]
    )
    connection.send(("adapter_ready",))
    if check:
        actual, expected, geometries = [], [], []
        predictions = relaxer._evaluate(model, atoms, memory) if atoms else []
        for geometry, prediction, reference in zip(atoms, predictions, references):
            if isinstance(prediction, Exception):
                _raise_if_cuda_error(prediction)
                skipped += 1
                continue
            actual.append(prediction)
            expected.append(reference)
            geometries.append(geometry)
        disagreement = batched_models.compare_predictions(actual, expected, geometries)
        package = {"orb": "orb-models", "mace": "mace-torch", "uma": "fairchem-core"}[
            name
        ]
        try:
            version = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            version = "unknown"
        label = f"[{name}] Startup self-check ({package} {version})"
        if disagreement:
            raise _SelfCheckError(
                f"{label} failed: {disagreement}; "
                "execution_mode: per_structure avoids this adapter disagreement."
            )
        result = (
            f"passed on {len(actual)} structures"
            if actual
            else "skipped (no evaluable structures)"
        )
        connection.send(("self_check", f"{label}: {result}; {skipped} skipped"))
    return model


def _worker(connection, parent_connection, name, config, assignment, final):
    global MEMORY_FRACTION
    parent_connection.close()
    try:
        model_config = multi._merge_model_config(
            name, config.mlip_configs.get(name, {})
        )
        device = model_config["device"]
        if assignment is None:
            try:
                device_memory = _device_memory(device)
            except Exception:
                # Even a failed probe is a worker with no allocator share.
                _limit_memory(device, None)
                MEMORY_FRACTION = None
                raise
            connection.send(("memory", device_memory))
            assignment = connection.recv()
        fraction, atom_budget, n_workers = assignment
        n_cpus = _cpu_count()
        torch.set_num_threads(max(1, n_cpus // n_workers))
        _limit_memory(device, fraction)
        MEMORY_FRACTION = fraction
        memory = MemoryBudget(atom_budget, adaptive=not final)

        def phase_memory(phase):
            memory.on_error = lambda error: connection.send(
                ("memory_error", phase, str(error))
            )

        calculator = multi._get_or_create_calculator(name, model_config)
        # Loaders can enable TF32; enforce the chosen precision after loading.
        torch.set_float32_matmul_precision(config.matmul_precision)
        connection.send(
            (
                "ready",
                {
                    "mlip_model": calculator.__class__.__name__,
                    "model_config": getattr(calculator, "model_type", "unknown"),
                    "hull_type": calculator.hull_type,
                },
            )
        )
        if config.extract_embeddings:
            phase_memory("embedding")
            _embeddings(connection, calculator, memory, final)
        # The first assignment supplies the self-check samples and is then evaluated normally.
        phase_memory("single_point")
        connection.send(("startup", memory.max_atoms))
        tasks, check = connection.recv()
        # UMA fixes patch the shared model, so embeddings and references come first.
        model = _checked_model(
            name, calculator, config, tasks, memory, connection, check
        )
        _single_points(connection, name, calculator, model, memory, final, tasks)
        if config.relax_structures:
            phase_memory("relaxation")
            _relaxations(connection, name, calculator, model, config, memory, final)
        connection.send(("done",))
    except BaseException as exc:
        try:
            if isinstance(exc, _SelfCheckError):
                connection.send(("self_check_failed", str(exc)))
            elif memory_error(exc):
                connection.send(("load_oom", str(exc)))
            else:
                message = next(iter(str(exc).splitlines()), "")
                reason = type(exc).__name__
                if message:
                    reason += f": {message}"
                connection.send(("fatal", reason, traceback.format_exc()))
        except (EOFError, OSError):
            pass
    finally:
        connection.close()


@dataclass
class _WorkerState:
    process: multiprocessing.Process
    connection: Connection
    # A phase/index stays held until its result has arrived, including any job
    # prefetched by relax_stream for the atom budget but not yet evaluated.
    held: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    attributable: bool = True
    checking: bool = False
    last_message: float = field(default_factory=time.monotonic)


def _start_worker(context, name, config, assignment=None, final=False):
    parent, child = context.Pipe(duplex=True)
    process = context.Process(
        target=_worker,
        args=(child, parent, name, config, assignment, final),
        daemon=True,
    )
    previous = {key: os.environ.get(key) for key in _THREAD_ENV}
    try:
        os.environ.update(dict.fromkeys(_THREAD_ENV, "1"))
        process.start()
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return _WorkerState(process, parent)


def _close_worker(worker, terminate=False):
    if terminate and worker.process.is_alive():
        worker.process.terminate()
    worker.process.join(timeout=5)
    if worker.process.is_alive():
        worker.process.kill()
        worker.process.join()
    worker.connection.close()
    worker.process.close()


def _energy_properties(
    result, energy, composition, hull_type, config, report, hull_method, prefix=""
):
    """Hull reference tables and all derived energies stay in the main process."""
    if config.calculate_formation_energy:
        try:
            result[prefix + "formation_energy"] = multi._detach_tensors(
                get_formation_energy_per_atom_from_total_energy(energy, composition)
            )
        except Exception as exc:
            result[prefix + "formation_energy"] = None
            report(prefix + "formation_energy", exc)
        else:
            if result[prefix + "formation_energy"] is None:
                report(prefix + "formation_energy", "calculation returned None")
    if config.calculate_energy_above_hull:
        try:
            result[prefix + "e_above_hull"] = multi._detach_tensors(
                reference_energies.get_energy_above_hull(
                    energy, composition, hull_type=hull_type, method=hull_method
                )
            )
        except Exception as exc:
            result[prefix + "e_above_hull"] = None
            report(prefix + "e_above_hull", exc)
        else:
            if result[prefix + "e_above_hull"] is None:
                report(prefix + "e_above_hull", "calculation returned None")


def _relaxation_properties(structure, outcome, hull_type, config, report, hull_method):
    result = {}
    try:
        if outcome["error"] is not None:
            raise RuntimeError(outcome["error"])
        relaxed = AseAtomsAdaptor.get_structure(outcome["atoms"])
        rmse = multi._calculate_rmse(structure, relaxed)
        result["relaxed_structure"] = multi._create_clean_structure_copy(relaxed)
        result["relaxation_rmse"] = rmse
        result["relaxation_energy"] = outcome["energy"]
        result["relaxation_steps"] = outcome["steps"]
        result["relaxation_converged"] = outcome["converged"]
        # Reuse the endpoint energy instead of evaluating after a pymatgen round
        # trip. UMA can differ for non-default charge/spin, which its single-point
        # wrapper clears before evaluation.
        _energy_properties(
            result,
            outcome["energy"],
            relaxed.composition,
            hull_type,
            config,
            report,
            hull_method,
            prefix="relaxed_",
        )
    except Exception as exc:
        result["relaxation_failed"] = True
        result["relaxation_error"] = outcome["error"] or str(exc)
        report("relaxation", exc)
    return result


def _take_tasks(pending, phase, structures, settings, max_atoms):
    tasks, atom_count = [], 0
    limit = settings["structures_per_worker"] if phase == "single_point" else 1
    while pending and len(tasks) < limit:
        index = pending[0]
        count = len(structures[index])
        if tasks and max_atoms is not None and atom_count + count > max_atoms:
            break
        pending.popleft()
        tasks.append((index, structures[index]))
        atom_count += count
    return tasks


def _size_pass(device_memory, structures, name, settings):
    workers = min(settings["workers_per_model"], len(structures))
    budget = settings["max_atoms_per_worker"]
    fraction = share = None
    free = total = None
    if device_memory is not None:
        free, total = device_memory
        reserve = max(MEMORY_RESERVE_MIN, MEMORY_RESERVE_FRACTION * total)
        resident, per_atom = MEMORY_MODEL[name]
        minimum = max(MIN_ATOM_BUDGET, max(map(len, structures)))
        while True:
            share = (free - reserve) / workers - CUDA_CONTEXT_BYTES
            atoms = floor((share - resident) / (ATOM_MARGIN * per_atom))
            if workers == 1 or atoms >= minimum:
                break
            workers -= 1
        # Zero available allocator memory must fail as OOM, not as an invalid cap.
        share = max(0.0, share)
        fraction = share / total
        if budget == "auto":
            budget = max(1, atoms)
    elif budget == "auto":
        budget = None
    memory_info = (
        "no CUDA device"
        if device_memory is None
        else f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free"
    )
    share_info = "none" if share is None else f"{share / 2**30:.1f} GiB"
    logger.info(
        f"[{name}] Memory: {memory_info}, {workers} workers, "
        f"share {share_info}, atom budget {budget}"
    )
    return workers, (fraction, budget, workers)


def _run_model_pass(
    structures, name, config, warnings, hull_method, done=None, save=None
):
    """One model over every structure that is not in done, the results of an earlier run by index.

    save(index, result) is called for each structure once all its phases succeeded.
    """
    start = time.monotonic()
    done = done or {}
    if len(done) == len(structures):
        logger.info(f"[{name}] All {len(done)} structures were finished by an earlier run")
        return [done[index] for index in range(len(structures))]
    if done:
        logger.info(f"[{name}] {len(done)}/{len(structures)} structures were finished by an earlier run")
    settings = config.batched
    n_workers = min(settings["workers_per_model"], len(structures) - len(done))
    # Independent queues let workers request enabled phases in any order.
    phases = ["single_point"]
    if config.extract_embeddings:
        phases.append("embedding")
    if config.relax_structures:
        phases.append("relaxation")
    todo = [index for index in range(len(structures)) if index not in done]
    pending = {phase: deque(todo) for phase in phases}
    deferred = {phase: {} for phase in phases}
    outcomes = {phase: {} for phase in phases}
    # Keep the first cause for each missing phase/quantity and emit it once,
    # after retries and any whole-model drops have reached their final outcome.
    failures = {}
    completed = dict.fromkeys(phases, len(done))
    next_progress = dict.fromkeys(phases, 10)
    results = [done.get(index, {}) for index in range(len(structures))]
    context = multiprocessing.get_context(START_METHOD)
    workers = []
    unattributed_deaths = relaxation_errors = request_caps = 0
    remaining = None
    resume_assignment = None
    resume_final = False
    isolated_deferred = {phase: deque() for phase in phases}
    set_aside = {}
    worker_config = config
    check_reported = False
    oom_errors = dict.fromkeys(("single_point", "embedding", "relaxation", "load"), 0)
    deferred_count = recovered = unconverged = 0
    assignment = None
    final = False
    hull_warmed = False

    fields_by_phase = {
        "single_point": ("energy", "forces"),
        "embedding": ("node_embeddings", "graph_embedding"),
        "relaxation": ("relaxed_structure", "relaxation_energy"),
    }

    def missing_fields(index, phase):
        return [key for key in fields_by_phase[phase] if results[index].get(key) is None]

    def save_if_complete(index):
        # A structure with any failure is left out, so a restarted run tries it again.
        result = results[index]
        if (
            all(index in outcomes[p] and not missing_fields(index, p) for p in phases)
            and isfinite(result["energy"])
            and not result.get("relaxation_failed")
            and not any(failed == index for failed, _ in failures)
        ):
            save(index, result)

    def report(index, quantity, error, is_memory=False, after_retry=False):
        failures.setdefault(
            (index, quantity),
            (str(error), is_memory or memory_error(error), after_retry),
        )

    def warm_hull():
        nonlocal hull_warmed
        if hull_warmed or not config.calculate_energy_above_hull:
            return
        hull_type = multi._merge_model_config(
            name, config.mlip_configs.get(name, {})
        ).get("hull_type", "dft")
        try:
            reference_energies._retrieve_df(hull_type)
            reference_energies._retrieve_matrix(hull_type)
        except Exception as exc:
            raise RuntimeError(
                f"[{name}] Could not load hull table {hull_type}: {exc}"
            ) from exc
        hull_warmed = True

    def requeue(worker):
        for phase, indices in worker.held.items():
            pending[phase].extendleft(
                index for index in reversed(indices) if index not in set_aside
            )

    def replace(worker, reason):
        nonlocal unattributed_deaths, worker_config, assignment, pending, remaining
        nonlocal resume_assignment, resume_final
        held = {
            phase: list(indices) for phase, indices in worker.held.items() if indices
        }
        indices = (
            {index for values in held.values() for index in values}
            if worker.attributable
            else set()
        )
        _close_worker(worker, terminate=True)
        workers.remove(worker)
        if not indices:
            unattributed_deaths += 1
            if unattributed_deaths >= 2:
                raise RuntimeError(
                    f"[{name}] Repeated worker deaths without an attributable structure "
                    f"(worker startup or idle failure): {reason}"
                )
            requeue(worker)
            workers.append(
                _start_worker(context, name, worker_config, assignment, final)
            )
            logger.warning(
                f"[{name}] Restarting worker after unattributed death: {reason}"
            )
            return
        if remaining is not None and len(indices) == 1:
            index = next(iter(indices))
            phase = next(iter(held))
            error = (
                f"set aside after killing two workers (isolated retry of {phase} "
                f"for structure {index}): {reason}"
            )
            set_aside[index] = error
            results[index] = {"error": error}
            for phase in phases:
                for queues in (pending, remaining, isolated_deferred):
                    queues[phase] = deque(i for i in queues[phase] if i != index)
                deferred[phase].pop(index, None)
                if index not in outcomes[phase]:
                    completed[phase] += 1
                outcomes[phase][index] = (error, False, False)
        if remaining is None:
            # Pause the pool, keeping received results and returning healthy
            # workers' held tasks to the normal queues. Only the dead worker's
            # unfinished tasks enter isolation.
            for other in list(workers):
                requeue(other)
                _close_worker(other, terminate=True)
                workers.remove(other)
            remaining = pending
            pending = {phase: deque() for phase in phases}
            resume_assignment, resume_final = assignment, final
            worker_config = deepcopy(config)
            worker_config.batched["structures_per_worker"] = 1
            worker_config.batched["workers_per_model"] = 1
            assignment = (*assignment[:2], 1)
        requeue(worker)
        logger.warning(
            f"[{name}] Restarting with isolated structures after worker death, "
            f"holding structures {held}: {reason}"
        )

    try:
        # Only this child probes CUDA; it waits for its share before loading.
        workers.append(_start_worker(context, name, config))
        while True:
            if not workers and remaining is not None:
                if not any(pending.values()) and any(isolated_deferred.values()):
                    # Resolve memory failures among the suspects before resuming
                    # normal batches; the uncapped retry still runs in isolation.
                    for phase, indices in isolated_deferred.items():
                        pending[phase].extend(indices)
                        indices.clear()
                    final = True
                    assignment = (None, None, 1)
                if any(pending.values()):
                    workers.append(
                        _start_worker(context, name, worker_config, assignment, final)
                    )
                else:
                    pending, remaining = remaining, None
                    worker_config = config
                    assignment, final = resume_assignment, resume_final
                    logger.info(
                        f"[{name}] Isolation complete; resuming {assignment[2]} workers "
                        f"with up to {settings['structures_per_worker']} structures each"
                    )
                    if any(pending.values()):
                        for _ in range(assignment[2]):
                            workers.append(
                                _start_worker(context, name, config, assignment, final)
                            )
            if not workers:
                if final:
                    break
                for phase, indices in deferred.items():
                    pending[phase].extend(
                        i for i in indices if i not in outcomes[phase]
                    )
                if not any(pending.values()):
                    break
                final = True
                assignment = (None, None, 1)
                workers.append(_start_worker(context, name, config, assignment, final))
                # A failed memory probe never reached the normal warm-up.
                warm_hull()
            ready = wait(
                [worker.connection for worker in workers]
                + [worker.process.sentinel for worker in workers],
                timeout=60,
            )
            now = time.monotonic()
            for worker in workers:
                # No timeouts in this mode; only make a stalled worker visible.
                if now - worker.last_message > SILENCE_WARNING:
                    held = {p: list(i) for p, i in worker.held.items() if i}
                    logger.warning(
                        f"[{name}] Worker silent for {now - worker.last_message:.0f} s, "
                        f"holding structures {held}"
                    )
                    worker.last_message = now
            for worker in list(workers):
                if worker not in workers:
                    continue
                # Drain buffered replies before acting on an exit sentinel. This
                # preserves received results even when the process then dies.
                if worker.connection in ready:
                    try:
                        message = worker.connection.recv()
                        worker.last_message = time.monotonic()
                    except (EOFError, OSError) as exc:
                        replace(
                            worker,
                            f"pipe closed ({exc}); exitcode={worker.process.exitcode}",
                        )
                        continue
                    kind = message[0]
                    if kind == "memory":
                        n_workers, assignment = _size_pass(
                            message[1], structures, name, worker_config.batched
                        )
                        try:
                            worker.connection.send(assignment)
                        except (EOFError, OSError) as exc:
                            replace(worker, f"sending memory share: {exc}")
                        for _ in range(n_workers - 1):
                            workers.append(
                                _start_worker(context, name, worker_config, assignment)
                            )
                        # Workers have their shares and can load during warm-up.
                        warm_hull()
                    elif kind == "ready":
                        worker.metadata = message[1]
                    elif kind in ("building_adapter", "adapter_ready"):
                        worker.attributable = kind == "adapter_ready"
                    elif kind == "memory_error":
                        oom_errors[message[1]] += 1
                    elif kind in ("request", "startup"):
                        if kind == "startup":
                            phase, atom_budget = "single_point", message[1]
                        else:
                            _, phase, atom_budget = message
                        needs_check = not check_reported and not any(
                            w.checking for w in workers
                        )
                        if needs_check and (kind, phase) == ("request", "single_point"):
                            # Leave interrupted samples for a fresh adapter to check.
                            tasks = []
                        else:
                            tasks = _take_tasks(
                                pending[phase],
                                phase,
                                structures,
                                worker_config.batched,
                                atom_budget,
                            )
                        held = worker.held.setdefault(phase, {})
                        held.update(dict.fromkeys(index for index, _ in tasks))
                        try:
                            if kind == "startup":
                                worker.checking = needs_check and bool(tasks)
                                worker.connection.send((tasks, worker.checking))
                            else:
                                worker.connection.send(tasks)
                        except (EOFError, OSError) as exc:
                            replace(worker, f"sending {phase} work: {exc}")
                    elif kind in ("self_check", "self_check_failed"):
                        worker.checking = False
                        check_reported = True
                        logger.info(message[1])
                        if kind == "self_check_failed":
                            raise RuntimeError(message[1])
                    elif kind in ("result", "deferred"):
                        _, phase, index, data = message
                        del worker.held[phase][index]
                        if index in set_aside:
                            continue
                        result = results[index]
                        metadata = worker.metadata
                        error = data.pop("_error", None)
                        if error is None:
                            error = data.get("error")
                        is_oom = data.pop("_memory_error", False) or memory_error(error)
                        if kind == "deferred":
                            deferred[phase][index] = error
                            deferred_count += 1
                            if remaining is not None:
                                isolated_deferred[phase].append(index)
                            continue
                        outcomes[phase][index] = (error, is_oom, final)

                        def report_property(quantity, exc):
                            report(
                                index,
                                quantity,
                                exc,
                                is_memory=is_oom if quantity == phase else False,
                                after_retry=final if quantity == phase else False,
                            )

                        if phase == "relaxation":
                            request_caps += bool(
                                error and error.startswith("max_requests (")
                            )
                            unconverged += bool(
                                error is None
                                and data.get("atoms") is not None
                                and data.get("energy") is not None
                                and not data["converged"]
                                and data["steps"]
                                >= config.relaxation_config.get("steps", 50)
                            )
                        # A dropped model result needs no relaxation properties.
                        if phase == "relaxation" and "error" not in result:
                            data = _relaxation_properties(
                                structures[index],
                                data,
                                metadata["hull_type"],
                                config,
                                report_property,
                                hull_method,
                            )
                            relaxation_errors += bool(data.get("relaxation_failed"))
                        if "error" not in result:
                            if "error" in data:
                                results[index] = data
                            else:
                                result.update(
                                    {
                                        key: metadata[key]
                                        for key in ("mlip_model", "model_config")
                                    }
                                )
                                result.update(data)
                                if phase == "single_point":
                                    _energy_properties(
                                        result,
                                        data["energy"],
                                        structures[index].composition,
                                        metadata["hull_type"],
                                        config,
                                        report_property,
                                        hull_method,
                                    )
                        completed[phase] += 1
                        if save:
                            save_if_complete(index)
                        percent = 100 * completed[phase] // len(structures)
                        if percent >= next_progress[phase]:
                            logger.info(
                                f"[{name}] {phase}: {completed[phase]}/{len(structures)}"
                            )
                            next_progress[phase] = (percent // 10 + 1) * 10
                    elif kind == "fatal":
                        logger.error(f"[{name}] Fatal worker error:\n{message[2]}")
                        replace(worker, message[1])
                    elif kind == "load_oom":
                        oom_errors["load"] += 1
                        requeue(worker)
                        _close_worker(worker)
                        workers.remove(worker)
                        if final:
                            raise RuntimeError(
                                f"[{name}] Could not load model with the whole GPU: {message[1]}"
                            )
                        if remaining is not None:
                            final = True
                            assignment = (None, None, 1)
                        if assignment is None:
                            n_workers = 1
                            logger.info(
                                f"[{name}] Memory: unavailable, 1 worker, "
                                "share none, atom budget None"
                            )
                        logger.warning(
                            f"[{name}] Dropping worker after model load memory error: {message[1]}"
                        )
                    elif kind == "done":
                        _close_worker(worker)
                        workers.remove(worker)
                elif worker.process.sentinel in ready:
                    # A pipe may become readable after wait returned its snapshot.
                    if not worker.connection.poll():
                        replace(
                            worker,
                            f"process exited with code {worker.process.exitcode}",
                        )
        if any(completed[phase] != len(structures) for phase in phases):
            raise RuntimeError(f"[{name}] Workers exited with unfinished structures")
    finally:
        for worker in workers:
            _close_worker(worker, terminate=True)

    if not check_reported:
        logger.info(
            f"[{name}] Startup self-check skipped (no worker completed the comparison)."
        )

    for index in todo:
        result = results[index]
        for phase in phases:
            missing = missing_fields(index, phase)
            if not missing and not (
                phase == "relaxation" and result.get("relaxation_failed")
            ):
                recovered += index in deferred[phase]
                continue
            error, is_oom, after_retry = outcomes[phase][index]
            if error is None and "error" in result:
                # Dropping a model also discards its other phase values, even
                # when those calls succeeded. Preserve the cause of that loss.
                error, is_oom, after_retry = outcomes["single_point"][index]
                error = result["error"]
            if error is None:
                error = f"missing {', '.join(missing)}"
            report(index, phase, error, is_oom, after_retry)
        energy = result.get("energy")
        if energy is not None and not isfinite(energy):
            warning = f"[{name}] structure {index}: single_point energy is not finite: {energy}"
            warnings.append(warning)
            logger.warning(warning)

    for (index, quantity), (error, is_oom, after_retry) in failures.items():
        reason = (
            "lost after retrying with the whole GPU"
            if is_oom and after_retry
            else "failed"
        )
        warning = f"[{name}] structure {index}: {quantity} {reason}: {error}"
        warnings.append(warning)
        logger.warning(warning)
    lost = len(failures)
    memory_lost = sum(is_oom for _, is_oom, _ in failures.values())
    elapsed = time.monotonic() - start
    log = logger.warning if deferred_count or lost else logger.info
    log(
        f"[{name}] Batched pass: {n_workers} workers, {elapsed:.2f}s, "
        f"{len(todo) / elapsed:.2f} structures/s, "
        f"{relaxation_errors} relaxation errors, {request_caps} max_requests hits, "
        f"out-of-memory errors: {oom_errors['single_point']} single points, "
        f"{oom_errors['embedding']} embeddings, {oom_errors['relaxation']} relaxations; "
        f"retries={sum(oom_errors.values())}, deferred={deferred_count}, "
        f"recovered={recovered}, lost={lost}, memory_lost={memory_lost}, "
        f"unconverged={unconverged}"
    )
    return results


def run_batched_stage(
    structures: list[Structure],
    config: multi.MultiMLIPStabilityPreprocessorConfig,
    *,
    hull_method=None,
    checkpoint=None,
    on_batch=None,
) -> PreprocessorResult:
    """Evaluate one model at a time, then apply the shared property merge in order.

    Start at most one daemon worker per structure, up to workers_per_model.
    Workers extract embeddings before applying UMA fixes. CUDA runtime errors
    kill the worker. Capped workers defer failed single points and embeddings;
    relaxation failures are deferred only for memory errors. A final worker runs
    deferred phases without a share. Every remaining loss becomes a result warning.
    After a worker death, held structures are retried individually; a structure
    that kills another worker is set aside. Once those tasks are resolved, the
    sized worker pool and configured batches resume. Repeated unattributed deaths
    stop the run. Empty input starts no processes and loads no models. The hull method
    keyword overrides LEMAT_HULL_METHOD; the batched default is linprog.

    With a checkpoint directory, each structure is written there as soon as a model
    has finished it, and a later run with the same settings skips it. on_batch
    receives the structures merged so far after each model.
    """
    start = time.monotonic()
    mlip_results = [{} for _ in structures]
    warnings = []
    if hull_method is None:
        hull_method = os.environ.get("LEMAT_HULL_METHOD", "linprog")
    if hull_method not in reference_energies.HULL_METHODS:
        raise ValueError(f"Unknown hull method {hull_method!r}")
    if config.calculate_energy_above_hull and hull_method == "phase_diagram":
        logger.warning(
            "PhaseDiagram has no timeout in batched mode and can block the stage "
            "on structures with many elements."
        )
    if structures:
        for name in config.mlip_names:
            if checkpoint is None:
                results = _run_model_pass(structures, name, config, warnings, hull_method)
            else:
                with Checkpoint(checkpoint, name, config, hull_method) as kept:
                    results = _run_model_pass(
                        structures, name, config, warnings, hull_method,
                        kept.load(structures), kept.save,
                    )
            for combined, result in zip(mlip_results, results):
                combined[name] = result
            if on_batch and name != config.mlip_names[-1]:
                on_batch(_merged(structures, mlip_results, config)[0])
    processed, failed, merge_warnings = _merged(structures, mlip_results, config)
    return PreprocessorResult(
        processed_structures=processed,
        config=config,
        computation_time=time.monotonic() - start,
        n_input_structures=len(structures),
        failed_indices=failed,
        warnings=warnings + merge_warnings,
    )


def _merged(structures, mlip_results, config):
    processed, failed, warnings = [], [], []
    for index, (structure, results) in enumerate(zip(structures, mlip_results)):
        try:
            processed.append(multi._merge_mlip_results(deepcopy(structure), results))
        except Exception as exc:
            failed.append(index)
            warnings.append(f"Failed to process structure {index}: {exc}")
            logger.warning(
                f"Failed to process structure {index} for {config.name}", exc_info=True
            )
    return processed, failed, warnings
