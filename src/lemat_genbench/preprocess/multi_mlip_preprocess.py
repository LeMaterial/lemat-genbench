"""Multi-MLIP stability preprocessor for robust metric calculation.

This module implements a preprocessor that uses multiple MLIPs (Machine Learning
Interatomic Potentials) to calculate stability-related properties for structures.
It provides ensemble statistics and uncertainty quantification by combining
results from multiple MLIPs.
"""

import gc
import multiprocessing
import warnings
from dataclasses import asdict, dataclass, field
from numbers import Integral
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from func_timeout import FunctionTimedOut, func_timeout
from pymatgen.core import Structure

from lemat_genbench.preprocess.base import (
    BasePreprocessor,
    PreprocessorConfig,
    PreprocessorResult,
)
from lemat_genbench.utils.logging import logger

multiprocessing.set_start_method("spawn", force=True)

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _detach_tensors(obj):
    """Recursively detach PyTorch tensors to make them serializable for multiprocessing."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    elif isinstance(obj, dict):
        return {key: _detach_tensors(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_detach_tensors(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(_detach_tensors(item) for item in obj)
    elif hasattr(obj, "properties") and hasattr(obj.properties, "items"):
        # Handle pymatgen Structure objects
        for key, value in obj.properties.items():
            obj.properties[key] = _detach_tensors(value)
        return obj
    else:
        return obj


def _create_clean_structure_copy(structure):
    """Create a clean copy of a Structure object without any tensors."""

    # Use pymatgen's built-in copy method for safety
    clean_structure = structure.copy()

    # Only clean the properties, leave everything else intact
    if hasattr(clean_structure, "properties") and clean_structure.properties:
        clean_structure.properties = _detach_tensors(clean_structure.properties)

    return clean_structure


def _clear_worker_memory():
    """Clear memory in worker processes."""
    # Run garbage collection
    gc.collect()

    # Clear PyTorch cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Note: We do NOT clear the model cache here to maintain caching across structures
    # The models should persist in memory for the lifetime of the worker process


def _clear_model_cache():
    """Clear the process-local model cache (use sparingly)."""
    global _PROCESS_MODEL_CACHE
    _PROCESS_MODEL_CACHE.clear()
    logger.debug("🧹 Model cache cleared")


warnings.filterwarnings("ignore", category=DeprecationWarning)

# Process-local model cache (each worker process gets its own models)
_PROCESS_MODEL_CACHE = {}


def _get_process_model_cache():
    """Get the process-local model cache."""
    return _PROCESS_MODEL_CACHE


def _get_or_create_calculator(mlip_name: str, mlip_config: Dict[str, Any]):
    """Get calculator from process cache or create if not exists."""
    from lemat_genbench.models.registry import get_calculator

    cache = _get_process_model_cache()

    cache_key = f"{mlip_name}_{hash(str(mlip_config))}"

    if cache_key not in cache:
        logger.info(f"Loading {mlip_name} model in worker process...")
        cache[cache_key] = get_calculator(mlip_name, **mlip_config)
        logger.info(f"✅ {mlip_name} model loaded in worker")
    else:
        logger.debug(f"Using cached {mlip_name} model in worker")

    return cache[cache_key]


_BATCHED_DEFAULTS = {
    "workers_per_model": 8,
    "structures_per_worker": 16,
    "max_atoms_per_worker": "auto",
    "uma_fixes": True,
    "max_requests": 1000,
}


def _merge_model_config(mlip_name, mlip_config):
    """Apply the same model defaults for logging and both execution modes."""
    defaults = {
        "mace": {"model_type": "mp", "device": "cpu"},
        "orb": {"model_type": "orb_v3_conservative_inf_omat", "device": "cpu"},
        "uma": {"task": "omat", "device": "cpu"},
    }
    return {**defaults.get(mlip_name, {"device": "cpu"}), **mlip_config}


def _validate_execution_settings(execution_mode, matmul_precision, batched):
    """Validate execution settings and their compatibility.

    Parameters
    ----------
    execution_mode : str
        Per-structure or batched execution mode.
    matmul_precision : str or None
        Requested float32 matrix multiplication precision.
    batched : dict
        Batched settings merged with the defaults.
    """
    if execution_mode not in ("per_structure", "batched"):
        raise ValueError("execution_mode must be 'per_structure' or 'batched'")
    if matmul_precision not in MATMUL_PRECISIONS:
        raise ValueError("matmul_precision must be 'highest', 'high' or None")
    if execution_mode == "batched" and matmul_precision is None:
        raise ValueError("batched mode requires matmul_precision='highest' or 'high'")
    unknown = batched.keys() - _BATCHED_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown batched keys: {', '.join(map(str, unknown))}")
    for key in (
        "workers_per_model",
        "structures_per_worker",
        "max_requests",
        "max_atoms_per_worker",
    ):
        value = batched[key]
        if key == "max_atoms_per_worker" and (value is None or value == "auto"):
            continue
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(batched["uma_fixes"], bool):
        raise ValueError("uma_fixes must be a bool")


def _initialize_worker_models(
    mlip_names: List[str], mlip_configs: Dict[str, Dict[str, Any]]
):
    """Initialize models in the main process (for logging only)."""
    logger.info("Models will be loaded in each worker process as needed...")

    for mlip_name in mlip_names:
        try:
            final_config = _merge_model_config(
                mlip_name, mlip_configs.get(mlip_name, {})
            )

            logger.info(f"Will load {mlip_name} with config: {final_config}")

        except Exception as e:
            logger.error(f"Failed to configure {mlip_name} model: {str(e)}")

    logger.info(f"✅ Model configuration ready for {len(mlip_names)} models")


# Float32 matmul precision set after the models are loaded; None keeps what the loaders set.
DEFAULT_MATMUL_PRECISION = None
MATMUL_PRECISIONS = ("highest", "high", None)
_UNSET_MATMUL_PRECISION = object()


@dataclass
class MultiMLIPStabilityPreprocessorConfig(PreprocessorConfig):
    """Configuration for the Multi-MLIP Stability Preprocessor.

    Parameters
    ----------
    mlip_names : List[str]
        List of MLIP names to use ("orb", "mace", "uma")
    mlip_configs : Dict[str, Dict[str, Any]]
        Configuration for each specific MLIP
    relax_structures : bool
        Whether to relax structures during preprocessing
    relaxation_config : Dict[str, Any]
        Configuration for structure relaxation
    calculate_formation_energy : bool
        Whether to calculate formation energy
    calculate_energy_above_hull : bool
        Whether to calculate energy above hull
    extract_embeddings : bool
        Whether to extract embeddings
    timeout : int
        Timeout per structure per MLIP (seconds) in per_structure mode
    execution_mode : str
        per_structure (default) or batched model passes
    matmul_precision : str or None
        Float32 matmul precision enforced after loading the models: "highest"
        (TF32 off) or "high" (TF32 on). Defaults to "highest" in batched mode,
        which rejects None. Per-structure mode defaults to None, leaving whatever
        the loaders set; loading ORB sets "high" for the whole process.
    batched : Dict[str, Any]
        Worker, batch and relaxation request settings
    """

    mlip_names: List[str] = field(default_factory=lambda: ["orb", "mace", "uma"])
    mlip_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    relax_structures: bool = True
    relaxation_config: Dict[str, Any] = field(
        default_factory=lambda: {"fmax": 0.02, "steps": 50}
    )
    calculate_formation_energy: bool = True
    calculate_energy_above_hull: bool = True
    extract_embeddings: bool = True
    timeout: int = 300
    execution_mode: str = "per_structure"
    matmul_precision: Optional[str] = _UNSET_MATMUL_PRECISION
    batched: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.matmul_precision is _UNSET_MATMUL_PRECISION:
            self.matmul_precision = (
                "highest"
                if self.execution_mode == "batched"
                else DEFAULT_MATMUL_PRECISION
            )
        overrides = self.batched if self.batched is not None else {}
        self.batched = {**_BATCHED_DEFAULTS, **overrides}
        _validate_execution_settings(
            self.execution_mode, self.matmul_precision, self.batched
        )
        if self.execution_mode == "batched":
            for mlip_name in self.mlip_names:
                if mlip_name not in ("orb", "mace", "uma"):
                    raise ValueError(f"Unknown batched MLIP: {mlip_name!r}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize all settings for this preprocessor."""
        return asdict(self)


class MultiMLIPStabilityPreprocessor(BasePreprocessor):
    """Multi-MLIP stability preprocessor for ensemble predictions.

    This preprocessor can use multiple MLIPs simultaneously to calculate
    stability metrics and provide statistical robustness through ensemble
    predictions and uncertainty quantification.

    Parameters
    ----------
    mlip_names : List[str]
        List of MLIP names to use
    mlip_configs : Dict[str, Dict[str, Any]]
        Configuration for each specific MLIP
    relax_structures : bool
        Whether to relax structures
    relaxation_config : Dict[str, Any]
        Configuration for relaxation (fmax, steps, etc.)
    calculate_formation_energy : bool
        Whether to calculate formation energy
    calculate_energy_above_hull : bool
        Whether to calculate energy above hull
    extract_embeddings : bool
        Whether to extract embeddings
    timeout : int
        Timeout per structure per MLIP (seconds) in per_structure mode
    execution_mode : str
        per_structure (default) or batched model passes
    matmul_precision : str or None
        Float32 matmul precision enforced after loading the models: "highest"
        (TF32 off) or "high" (TF32 on). Defaults to "highest" in batched mode,
        which rejects None. Per-structure mode defaults to None, leaving whatever
        the loaders set; loading ORB sets "high" for the whole process.
    batched : Dict[str, Any]
        Worker, batch and relaxation request settings
    name : str, optional
        Custom name for the preprocessor
    description : str, optional
        Description of what the preprocessor does
    n_jobs : int, default=1
        Number of parallel jobs to run
    """

    def __init__(
        self,
        mlip_names: List[str] = None,
        mlip_configs: Dict[str, Dict[str, Any]] = None,
        relax_structures: bool = True,
        relaxation_config: Dict[str, Any] = None,
        calculate_formation_energy: bool = True,
        calculate_energy_above_hull: bool = True,
        extract_embeddings: bool = True,
        timeout: int = 300,
        name: str = None,
        description: str = None,
        n_jobs: int = 4,  # Use 4 cores to balance speed and memory
        *,
        execution_mode: str = "per_structure",
        matmul_precision: Optional[str] = _UNSET_MATMUL_PRECISION,
        batched: Dict[str, Any] = None,
    ):
        # Set defaults
        if mlip_names is None:
            mlip_names = ["orb", "mace", "uma"]
        if mlip_configs is None:
            mlip_configs = {}
        if relaxation_config is None:
            relaxation_config = {"fmax": 0.02, "steps": 50}

        # Handle n_jobs=-1 to use all CPU cores
        if n_jobs == -1:
            n_jobs = multiprocessing.cpu_count()
            logger.info(f"Using all available CPU cores: {n_jobs}")

        super().__init__(
            name=name or f"MultiMLIPStabilityPreprocessor_{'-'.join(mlip_names)}",
            description=description
            or f"Multi-MLIP stability preprocessing using {', '.join(mlip_names)}",
            n_jobs=n_jobs,
        )

        self.config = MultiMLIPStabilityPreprocessorConfig(
            name=self.config.name,
            description=self.config.description,
            n_jobs=self.config.n_jobs,
            mlip_names=mlip_names,
            mlip_configs=mlip_configs,
            relax_structures=relax_structures,
            relaxation_config=relaxation_config,
            calculate_formation_energy=calculate_formation_energy,
            calculate_energy_above_hull=calculate_energy_above_hull,
            extract_embeddings=extract_embeddings,
            timeout=timeout,
            execution_mode=execution_mode,
            matmul_precision=matmul_precision,
            batched=batched,
        )

        # Configure models (will be loaded in each worker process)
        _initialize_worker_models(self.config.mlip_names, self.config.mlip_configs)

    @classmethod
    def from_config(cls, config: PreprocessorConfig):
        """Restore the Multi-MLIP settings when supplied a model-specific config."""
        if isinstance(config, MultiMLIPStabilityPreprocessorConfig):
            return cls(**config.to_dict())
        return super().from_config(config)

    # Directory where batched mode keeps each finished structure, to continue from after a restart.
    checkpoint = None

    def run(self, structures: list[Structure]) -> PreprocessorResult:
        """Process structures using the configured per-structure or batched mode.

        Parameters
        ----------
        structures : list[Structure]
            Input structures to preprocess.
        """
        if self.config.execution_mode == "batched":
            from lemat_genbench.batched.stage import run_batched_stage

            return run_batched_stage(
                structures,
                self.config,
                checkpoint=self.checkpoint,
                on_batch=self.on_batch,
            )
        if self.checkpoint is not None:
            raise ValueError("Only execution_mode: batched can continue from a checkpoint")
        return super().run(structures)

    def _get_process_attributes(self) -> Dict[str, Any]:
        """Get the attributes for the process_structure method."""
        return {
            "mlip_names": self.config.mlip_names,
            "mlip_configs": self.config.mlip_configs,
            "timeout": self.config.timeout,
            "relax_structures": self.config.relax_structures,
            "relaxation_config": self.config.relaxation_config,
            "calculate_formation_energy": self.config.calculate_formation_energy,
            "calculate_energy_above_hull": self.config.calculate_energy_above_hull,
            "extract_embeddings": self.config.extract_embeddings,
            "matmul_precision": self.config.matmul_precision,
        }

    @staticmethod
    def process_structure(
        structure: Structure,
        mlip_names: List[str],
        mlip_configs: Dict[str, Dict[str, Any]],
        timeout: int,
        relax_structures: bool,
        relaxation_config: Dict[str, Any],
        calculate_formation_energy: bool,
        calculate_energy_above_hull: bool,
        extract_embeddings: bool,
        matmul_precision: Optional[str] = DEFAULT_MATMUL_PRECISION,
    ) -> Structure:
        """Process a single structure using multiple MLIPs.

        Parameters
        ----------
        structure : Structure
            A pymatgen Structure object to process
        mlip_names : List[str]
            List of MLIP names to use
        mlip_configs : Dict[str, Dict[str, Any]]
            Configuration for each MLIP
        timeout : int
            Timeout per MLIP calculation
        relax_structures : bool
            Whether to relax the structure
        relaxation_config : Dict[str, Any]
            Configuration for relaxation
        calculate_formation_energy : bool
            Whether to calculate formation energy
        calculate_energy_above_hull : bool
            Whether to calculate energy above hull
        extract_embeddings : bool
            Whether to extract embeddings
        matmul_precision : str or None
            Float32 matmul precision to restore after obtaining all calculators;
            None leaves the setting as the model loaders left it

        Returns
        -------
        Structure
            The processed Structure with calculated properties from all MLIPs
        """
        try:
            # Create calculators locally to avoid pickling issues
            calculators = {}
            for mlip_name in mlip_names:
                try:
                    final_config = _merge_model_config(
                        mlip_name, mlip_configs.get(mlip_name, {})
                    )

                    calculators[mlip_name] = _get_or_create_calculator(
                        mlip_name, final_config
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to get calculator for {mlip_name}: {str(e)}"
                    )
                    continue

            # Model loaders (including ORB) may change this process-global setting.
            if matmul_precision is not None:
                torch.set_float32_matmul_precision(matmul_precision)

            # Storage for results from each MLIP
            mlip_results = {}

            # Process with each MLIP
            for mlip_name, calculator in calculators.items():
                logger.debug(f"Processing {structure.formula} with {mlip_name}")

                try:
                    # Run MLIP-specific calculations with timeout
                    mlip_result = func_timeout(
                        timeout,
                        _process_single_mlip,
                        args=[
                            structure,
                            calculator,
                            mlip_name,
                            relax_structures,
                            relaxation_config,
                            calculate_formation_energy,
                            calculate_energy_above_hull,
                            extract_embeddings,
                        ],
                    )

                    mlip_results[mlip_name] = mlip_result

                except FunctionTimedOut:
                    logger.warning(
                        f"Timeout processing {structure.formula} with {mlip_name}"
                    )
                    mlip_results[mlip_name] = {"error": "timeout"}
                except Exception as e:
                    logger.warning(
                        f"Error processing {structure.formula} with {mlip_name}: {str(e)}"
                    )
                    mlip_results[mlip_name] = {"error": str(e)}

            clean_structure = _merge_mlip_results(structure, mlip_results)

            # Clear memory in worker process
            _clear_worker_memory()

            return clean_structure

        except Exception as e:
            logger.error(f"Failed to process structure {structure.formula}: {str(e)}")
            raise


def _merge_mlip_results(
    structure: Structure, mlip_results: Dict[str, Any]
) -> Structure:
    """Store model properties and ensemble statistics in model insertion order."""
    scalar_metrics = {
        "energy": [],
        "formation_energy": [],
        "e_above_hull": [],
        "relaxation_energy": [],
        "relaxation_rmse": [],
        "relaxation_steps": [],
        "relaxed_formation_energy": [],
        "relaxed_e_above_hull": [],
    }
    vector_metrics = {"forces": []}
    for mlip_name, result in mlip_results.items():
        if "error" in result:
            structure.properties[f"mlip_error_{mlip_name}"] = result["error"]
            continue
        for metric_name in scalar_metrics:
            if metric_name in result and result[metric_name] is not None:
                scalar_metrics[metric_name].append(result[metric_name])
        if result.get("forces") is not None:
            vector_metrics["forces"].append(result["forces"])
        _store_mlip_properties(structure, mlip_name, result)
    _calculate_ensemble_statistics(structure, scalar_metrics, vector_metrics)
    return _create_clean_structure_copy(structure)


def _process_single_mlip(
    structure: Structure,
    calculator: Any,
    mlip_name: str,
    relax_structures: bool,
    relaxation_config: Dict[str, Any],
    calculate_formation_energy: bool,
    calculate_energy_above_hull: bool,
    extract_embeddings: bool,
) -> Dict[str, Any]:
    """Process structure with a single MLIP and return results."""

    results = {}

    try:
        # Store model information
        results["mlip_model"] = calculator.__class__.__name__
        results["model_config"] = getattr(calculator, "model_type", "unknown")

        # Calculate basic energy and forces
        energy_result = calculator.calculate_energy_forces(structure)
        results["energy"] = _detach_tensors(energy_result.energy)
        results["forces"] = _detach_tensors(energy_result.forces)

        # Calculate formation energy if requested
        if calculate_formation_energy:
            try:
                formation_energy = calculator.calculate_formation_energy(structure)
                results["formation_energy"] = _detach_tensors(formation_energy)
                logger.debug(
                    f"[{mlip_name}] Formation energy: {formation_energy:.3f} eV/atom for {structure.formula}"
                )
            except Exception as e:
                logger.warning(
                    f"[{mlip_name}] Failed to compute formation_energy for {structure.formula}: {str(e)}"
                )
                results["formation_energy"] = None

        # Calculate energy above hull if requested
        if calculate_energy_above_hull:
            try:
                e_above_hull = calculator.calculate_energy_above_hull(structure)
                results["e_above_hull"] = _detach_tensors(e_above_hull)
                logger.debug(
                    f"[{mlip_name}] E_above_hull: {e_above_hull:.3f} eV/atom for {structure.formula}"
                )
            except Exception as e:
                logger.warning(
                    f"[{mlip_name}] Failed to compute e_above_hull for {structure.formula}: {str(e)}"
                )
                results["e_above_hull"] = None

        # Extract embeddings if requested
        if extract_embeddings:
            try:
                embeddings = calculator.extract_embeddings(structure)
                results["node_embeddings"] = _detach_tensors(embeddings.node_embeddings)
                results["graph_embedding"] = _detach_tensors(embeddings.graph_embedding)
            except Exception as e:
                logger.warning(
                    f"[{mlip_name}] Failed to extract embeddings for {structure.formula}: {str(e)}"
                )
                results["node_embeddings"] = None
                results["graph_embedding"] = None

        # Relax structure if requested
        if relax_structures:
            try:
                relaxed_structure, relaxation_result = calculator.relax_structure(
                    structure, **relaxation_config
                )

                # Calculate RMSE between original and relaxed positions
                rmse = _calculate_rmse(structure, relaxed_structure)

                # Store relaxation results - create clean copy of relaxed structure
                relaxed_structure_clean = _create_clean_structure_copy(
                    relaxed_structure
                )
                results["relaxed_structure"] = relaxed_structure_clean
                results["relaxation_rmse"] = rmse
                results["relaxation_energy"] = _detach_tensors(relaxation_result.energy)
                results["relaxation_steps"] = relaxation_result.metadata.get(
                    "relaxation_steps", None
                )
                results["relaxation_converged"] = relaxation_result.metadata.get(
                    "relaxation_converged", None
                )

                logger.debug(
                    f"[{mlip_name}] Relaxation RMSE: {rmse:.3f} Å for {structure.formula}"
                )

                # Calculate properties for relaxed structure if requested
                if calculate_formation_energy:
                    try:
                        relaxed_formation_energy = (
                            calculator.calculate_formation_energy(relaxed_structure)
                        )
                        results["relaxed_formation_energy"] = _detach_tensors(
                            relaxed_formation_energy
                        )
                    except Exception as e:
                        logger.warning(
                            f"[{mlip_name}] Failed to compute relaxed formation_energy: {str(e)}"
                        )
                        results["relaxed_formation_energy"] = None

                if calculate_energy_above_hull:
                    try:
                        relaxed_e_above_hull = calculator.calculate_energy_above_hull(
                            relaxed_structure
                        )
                        results["relaxed_e_above_hull"] = _detach_tensors(
                            relaxed_e_above_hull
                        )
                    except Exception as e:
                        logger.warning(
                            f"[{mlip_name}] Failed to compute relaxed e_above_hull: {str(e)}"
                        )
                        results["relaxed_e_above_hull"] = None

            except Exception as e:
                logger.warning(
                    f"[{mlip_name}] Failed to relax structure {structure.formula}: {str(e)}"
                )
                results["relaxation_failed"] = True
                results["relaxation_error"] = str(e)

        return results

    except Exception as e:
        logger.error(
            f"[{mlip_name}] Failed to process structure {structure.formula}: {str(e)}"
        )
        raise


def _store_mlip_properties(
    structure: Structure, mlip_name: str, results: Dict[str, Any]
) -> None:
    """Store MLIP-specific properties in the structure."""

    # Scalar properties
    scalar_props = [
        "energy",
        "formation_energy",
        "e_above_hull",
        "relaxation_energy",
        "relaxation_rmse",
        "relaxation_steps",
        "relaxation_converged",
        "relaxed_formation_energy",
        "relaxed_e_above_hull",
    ]

    for prop in scalar_props:
        if prop in results and results[prop] is not None:
            structure.properties[f"{prop}_{mlip_name}"] = results[prop]

    # Vector properties
    if "forces" in results and results["forces"] is not None:
        structure.properties[f"forces_{mlip_name}"] = results["forces"]

    # Embedding properties
    if "node_embeddings" in results and results["node_embeddings"] is not None:
        structure.properties[f"node_embeddings_{mlip_name}"] = results[
            "node_embeddings"
        ]

    if "graph_embedding" in results and results["graph_embedding"] is not None:
        structure.properties[f"graph_embedding_{mlip_name}"] = results[
            "graph_embedding"
        ]

    # Structure objects
    if "relaxed_structure" in results and results["relaxed_structure"] is not None:
        structure.properties[f"relaxed_structure_{mlip_name}"] = results[
            "relaxed_structure"
        ]

    # String/metadata properties
    if "mlip_model" in results:
        structure.properties[f"mlip_model_{mlip_name}"] = results["mlip_model"]

    if "model_config" in results:
        structure.properties[f"model_config_{mlip_name}"] = results["model_config"]

    # Boolean/error properties
    if "relaxation_failed" in results:
        structure.properties[f"relaxation_failed_{mlip_name}"] = results[
            "relaxation_failed"
        ]

    if "relaxation_error" in results:
        structure.properties[f"relaxation_error_{mlip_name}"] = results[
            "relaxation_error"
        ]


def _calculate_ensemble_statistics(
    structure: Structure,
    scalar_metrics: Dict[str, List[float]],
    vector_metrics: Dict[str, List[np.ndarray]],
) -> None:
    """Calculate ensemble statistics and store in structure properties."""

    # Calculate statistics for scalar metrics
    for metric_name, values in scalar_metrics.items():
        if values:  # Only calculate if we have values
            values_array = np.array([v for v in values if v is not None])

            if len(values_array) > 0:
                # Store mean and std
                structure.properties[f"{metric_name}_mean"] = float(
                    np.mean(values_array)
                )
                structure.properties[f"{metric_name}_std"] = float(np.std(values_array))

                # Store number of MLIPs that contributed
                structure.properties[f"{metric_name}_n_mlips"] = len(values_array)
            else:
                structure.properties[f"{metric_name}_mean"] = None
                structure.properties[f"{metric_name}_std"] = None
                structure.properties[f"{metric_name}_n_mlips"] = 0

    # Calculate averages for vector metrics
    for metric_name, arrays in vector_metrics.items():
        if arrays:  # Only calculate if we have arrays
            # Filter out None values
            valid_arrays = [arr for arr in arrays if arr is not None]

            if valid_arrays:
                # Check that all arrays have the same shape
                shapes = [arr.shape for arr in valid_arrays]
                if len(set(shapes)) == 1:  # All shapes are the same
                    # Calculate mean across MLIPs
                    stacked_arrays = np.stack(valid_arrays, axis=0)
                    mean_array = np.mean(stacked_arrays, axis=0)
                    std_array = np.std(stacked_arrays, axis=0)

                    structure.properties[f"{metric_name}_mean"] = mean_array
                    structure.properties[f"{metric_name}_std"] = std_array
                    structure.properties[f"{metric_name}_n_mlips"] = len(valid_arrays)
                else:
                    logger.warning(f"Inconsistent shapes for {metric_name}: {shapes}")
                    structure.properties[f"{metric_name}_mean"] = None
                    structure.properties[f"{metric_name}_std"] = None
                    structure.properties[f"{metric_name}_n_mlips"] = 0


def _calculate_rmse(original: Structure, relaxed: Structure) -> float:
    """Calculate RMSE between atomic positions of original and relaxed structures.

    Parameters
    ----------
    original : Structure
        Original structure
    relaxed : Structure
        Relaxed structure

    Returns
    -------
    float
        RMSE in Angstroms
    """
    if len(original) != len(relaxed):
        raise ValueError("Structures must have the same number of atoms")

    mse = 0.0
    for i in range(len(original)):
        original_coords = original[i].coords
        relaxed_coords = relaxed[i].coords
        mse += np.linalg.norm(original_coords - relaxed_coords) ** 2

    mse /= len(original)
    return np.sqrt(mse)


# Factory functions for common configurations
def create_multi_mlip_preprocessor(
    mlip_names: List[str] = None, relax_structures: bool = True, **kwargs
) -> MultiMLIPStabilityPreprocessor:
    """Factory function to create multi-MLIP preprocessor with common configurations.

    Parameters
    ----------
    mlip_names : List[str], optional
        List of MLIP names to use. Defaults to ["orb", "mace", "uma"]
    relax_structures : bool
        Whether to relax structures
    **kwargs
        Additional arguments for the preprocessor

    Returns
    -------
    MultiMLIPStabilityPreprocessor
        Configured multi-MLIP preprocessor
    """
    if mlip_names is None:
        mlip_names = ["orb", "mace", "uma"]

    # Default configurations for each MLIP (matching your specifications)
    default_configs = {
        "mace": {"model_type": "mp", "device": "cpu"},
        "orb": {"model_type": "orb_v3_conservative_inf_omat", "device": "cpu"},
        "uma": {"task": "omat", "device": "cpu"},
    }

    # Use provided configs or defaults
    mlip_configs = kwargs.pop("mlip_configs", {})
    for mlip_name in mlip_names:
        if mlip_name not in mlip_configs:
            mlip_configs[mlip_name] = default_configs.get(mlip_name, {"device": "cpu"})

    return MultiMLIPStabilityPreprocessor(
        mlip_names=mlip_names,
        mlip_configs=mlip_configs,
        relax_structures=relax_structures,
        **kwargs,
    )


def create_orb_mace_uma_preprocessor(**kwargs) -> MultiMLIPStabilityPreprocessor:
    """Create preprocessor using ORB, MACE, and UMA with default configurations."""
    return create_multi_mlip_preprocessor(mlip_names=["orb", "mace", "uma"], **kwargs)


def create_all_mlip_preprocessor(**kwargs) -> MultiMLIPStabilityPreprocessor:
    """Create preprocessor using ORB, MACE, and UMA (no Equiformer)."""
    return create_multi_mlip_preprocessor(mlip_names=["orb", "mace", "uma"], **kwargs)
