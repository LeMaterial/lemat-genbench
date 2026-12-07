"""Novelty metrics for evaluating material structures.

This module implements novelty metrics that measure how many generated
structures are not present in a reference dataset of known materials.
Uses LeMat-Bulk dataset and BAWL fingerprinting.
"""

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from datasets import load_dataset
from pymatgen.core import Structure
from tqdm import tqdm

from lemat_genbench.fingerprinting.encode_compositions import (
    filter_df,
    get_all_compositions,
    lematbulk_item_to_structure,
)
from lemat_genbench.fingerprinting.reference_index import (
    get_reference_index,
    novelty_cache_key,
    pruning_is_exact,
)
from lemat_genbench.fingerprinting.utils import get_fingerprint, get_fingerprinter
from lemat_genbench.metrics.base import BaseMetric, MetricConfig, MetricResult
from lemat_genbench.utils.logging import logger

warnings.filterwarnings("ignore", message="No oxidation states specified on sites!")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings(
    "ignore", category=DeprecationWarning, message=r".*__array__.*copy.*"
)


@dataclass
class NoveltyConfig(MetricConfig):
    """Configuration for the Novelty metric.

    Parameters
    ----------
    reference_dataset : str, default="LeMaterial/LeMat-Bulk"
        HuggingFace dataset name to use as reference for known materials.
    reference_config : str, default="compatible_pbe"
        Configuration/subset of the reference dataset to use.
    use_reference_index : bool, default=False
        Opt into composition-indexed matching; the default uses upstream matching.
    fingerprint_method : str, default="bawl"
        Method to use for structure fingerprinting. Currently supports "bawl".
    cache_reference : bool, default=True
        Retain reference data on this metric instance. Indexed matching also
        shares the reference index and successful novelty answers per process.
    max_reference_size : int | None, default=None
        Maximum number of structures to load from reference dataset.
        If None, loads all structures.
    """

    reference_dataset: str = "LeMaterial/LeMat-Bulk"
    reference_config: str = "compatible_pbe"
    fingerprint_method: str = "bawl"
    cache_reference: bool = True
    max_reference_size: Optional[int] = None
    use_reference_index: bool = False


class NoveltyMetric(BaseMetric):
    """Evaluate novelty of structures compared to a reference dataset.

    This metric computes the fraction of generated structures that are NOT
    present in a reference dataset of known materials, using BAWL structure
    fingerprinting to determine uniqueness.

    The novelty score is defined as:
    N = |{x ∈ G | x ∉ T}| / |G|

    where G is the set of generated structures and T is the set of known materials.

    Indexed structure matching loads only the reference columns ``elements``,
    ``immutable_id``, ``chemical_formula_descriptive``, ``energy``,
    ``species_at_sites``, ``cartesian_site_positions``, and ``lattice_vectors``.

    Parameters
    ----------
    reference_dataset : str, default="LeMaterial/LeMat-Bulk"
        HuggingFace dataset name to use as reference.
    reference_config : str, default="compatible_pbe"
        Configuration/subset of the reference dataset to use.
    use_reference_index : bool, default=False
        Opt into composition-indexed matching; the default uses upstream matching.
    fingerprint_method : str, default="bawl"
        Method to use for structure fingerprinting.
    cache_reference : bool, default=True
        Retain reference data on this metric instance. With indexed matching,
        even False reuses the process-wide index and successful novelty answers.
        Call ``lemat_genbench.fingerprinting.reference_index.clear_reference_caches()``
        to clear the shared caches for subsequent loads.
    max_reference_size : int | None, default=None
        Maximum number of structures to load from reference dataset.
    name : str, optional
        Custom name for the metric.
    description : str, optional
        Description of what the metric measures.
    lower_is_better : bool, default=False
        Higher novelty values indicate more novel structures.
    n_jobs : int, default=1
        Number of parallel jobs to run.
    """

    def __init__(
        self,
        reference_dataset: str = "LeMaterial/LeMat-Bulk",
        reference_config: str = "compatible_pbe",
        fingerprint_method: str = "bawl",
        cache_reference: bool = True,
        max_reference_size: Optional[int] = None,
        name: str | None = None,
        description: str | None = None,
        lower_is_better: bool = False,
        n_jobs: int = 1,
        verbose: bool = False,
        use_reference_index: bool = False,
    ):
        super().__init__(
            name=name or "Novelty",
            description=description
            or "Measures fraction of structures not present in reference dataset",
            lower_is_better=lower_is_better,
            n_jobs=n_jobs,
            verbose=verbose,
        )

        self.config = NoveltyConfig(
            name=self.config.name,
            description=self.config.description,
            lower_is_better=self.config.lower_is_better,
            n_jobs=self.config.n_jobs,
            reference_dataset=reference_dataset,
            reference_config=reference_config,
            fingerprint_method=fingerprint_method,
            use_reference_index=use_reference_index,
            cache_reference=cache_reference,
            max_reference_size=max_reference_size,
        )

        # Initialize fingerprinting method
        self._init_fingerprinter()

        # Cache for reference fingerprints
        self._dataset_information: Optional[dict[str, Any]] = None
        self._reference_loaded = False
        self._reference_was_indexed = False
        self._warned_legacy_fallback = False

    def _init_fingerprinter(self) -> None:
        """Initialize the fingerprinting method."""

        try:
            self.fingerprinter = get_fingerprinter(self.config.fingerprint_method)
        except ValueError as e:
            raise ValueError(
                f"Unknown fingerprint method: {self.config.fingerprint_method}. "
                "Currently supported: 'bawl', 'short-bawl', 'structure-matcher'"
            ) from e

    @property
    def _use_reference_index(self) -> bool:
        """Check whether the current matcher supports composition pruning."""
        if (
            not self.config.use_reference_index
            or self.config.fingerprint_method.lower() != "structure-matcher"
        ):
            return False
        if pruning_is_exact(self.fingerprinter):
            return True
        if not self._warned_legacy_fallback:
            logger.warning(
                f"{self.name}: using legacy matching because exact composition pruning "
                "requires an inspectable PymatgenStructureSimilarity/StructureMatcher "
                "with SpeciesComparator, allow_subset=False, and no ignored species."
            )
            self._warned_legacy_fallback = True
        return False

    def _load_reference_dataset(self) -> dict[str, Any]:
        """Load reference data for the configured matching path."""
        use_index = self._use_reference_index
        if use_index != self._reference_was_indexed:
            self._dataset_information = None
            self._reference_loaded = False
            self._reference_was_indexed = use_index

        if use_index:
            return self._load_reference_dataset_indexed()
        return self._load_reference_dataset_legacy()

    def _load_reference_dataset_indexed(self) -> dict[str, Any]:
        """Load the composition index for structure matching."""
        if self._dataset_information is not None and self._reference_loaded:
            return self._dataset_information

        logger.info(
            f"Loading reference dataset: {self.config.reference_dataset} "
            f"(config: {self.config.reference_config})"
        )
        try:
            dataset_information = {
                "reference_index": get_reference_index(
                    self.config.reference_dataset,
                    self.config.reference_config,
                    self.config.max_reference_size,
                )
            }
            if self.config.cache_reference:
                self._dataset_information = dataset_information
                self._reference_loaded = True
            return dataset_information
        except Exception as e:
            logger.error(f"Failed to load reference dataset: {str(e)}")
            raise

    def _load_reference_dataset_legacy(self) -> dict[str, Any]:
        """Load and fingerprint the reference dataset.

        Returns
        -------
        dict[str, Any]
            Dictionary containing reference dataset information.
        """
        if self._dataset_information is not None and self._reference_loaded:
            return self._dataset_information

        logger.info(
            f"Loading reference dataset: {self.config.reference_dataset} "
            f"(config: {self.config.reference_config})"
        )

        dataset_information = {}
        try:
            # Load the dataset
            dataset = load_dataset(
                self.config.reference_dataset,
                self.config.reference_config,
                split="train",
            )

            # Limit dataset size if specified
            if self.config.max_reference_size is not None:
                dataset = dataset.select(
                    range(min(len(dataset), self.config.max_reference_size))
                )

            logger.info(f"Loaded {len(dataset)} structures from reference dataset")

            # Check if fingerprints are already available in the dataset
            if (
                "entalpic_fingerprint" in dataset.column_names
                and "bawl" in self.config.fingerprint_method.lower()
            ):
                logger.info("Using pre-computed BAWL fingerprints from dataset")
                fingerprints = set(dataset["entalpic_fingerprint"])
                # Filter out any None or empty fingerprints
                fingerprints = {fp for fp in fingerprints if fp and fp.strip()}

                if "short" in self.config.fingerprint_method.lower():
                    fingerprints = {
                        f"{fp.split('_')[0]}_{fp.split('_')[2]}" for fp in fingerprints
                    }

                dataset_information["fingerprints"] = fingerprints

                logger.info(
                    f"Loaded {len(fingerprints)} unique fingerprints from reference dataset"
                )

            elif self.config.fingerprint_method.lower() in ["structure-matcher"]:
                df = dataset.select_columns(
                    ["immutable_id", "chemical_formula_descriptive"]
                ).to_pandas()
                df = df.set_index("immutable_id")
                df["index_number"] = np.arange(len(df))

                dataset = load_dataset(
                    "LeMaterial/LeMat-Bulk",
                    "compatible_pbe",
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

                all_compositions = get_all_compositions()

                dataset_information["dataset_dataframe"] = df
                dataset_information["all_compositions"] = all_compositions
                dataset_information["dataset"] = dataset

            elif hasattr(self.fingerprinter, "get_material_hash"):
                logger.info("Computing fingerprints for reference dataset structures")
                fingerprints = set()

                for i, row in tqdm(enumerate(dataset)):
                    try:
                        # Convert dataset row to pymatgen Structure
                        structure = self._row_to_structure(row)
                        fingerprint = get_fingerprint(structure, self.fingerprinter)
                        if fingerprint:
                            fingerprints.add(fingerprint)
                    except Exception as e:
                        logger.warning(
                            f"Failed to process reference structure {i}: {str(e)}"
                        )

                    if (i + 1) % 1000 == 0:
                        logger.info(
                            f"Processed {i + 1}/{len(dataset)} reference structures"
                        )

                dataset_information["fingerprints"] = fingerprints

                logger.info(
                    f"Loaded {len(fingerprints)} unique fingerprints from reference dataset"
                )

            if self.config.cache_reference:
                self._dataset_information = dataset_information
                self._reference_loaded = True

            return dataset_information

        except Exception as e:
            logger.error(f"Failed to load reference dataset: {str(e)}")
            raise

    def _row_to_structure(self, row: Dict[str, Any]) -> Structure:
        """Convert a dataset row to a pymatgen Structure.

        Parameters
        ----------
        row : dict
            Row from the reference dataset.

        Returns
        -------
        Structure
            Pymatgen Structure object.
        """
        # Extract lattice vectors and convert to numpy array
        lattice = np.array(row["lattice_vectors"])

        # Extract species and positions
        species = row["species_at_sites"]
        positions = np.array(row["cartesian_site_positions"])

        # Create structure (positions are already in cartesian coordinates)
        structure = Structure(
            lattice=lattice,
            species=species,
            coords=positions,
            coords_are_cartesian=True,
        )

        return structure

    def _get_compute_attributes(self) -> Dict[str, Any]:
        """Get the attributes for the compute_structure method."""
        # Load reference fingerprints once
        dataset_information = self._load_reference_dataset()

        return {
            "dataset_information": dataset_information,
            "fingerprinter": self.fingerprinter,
            "verbose": self.verbose,
        }

    def compute(self, structures: list[Structure], **compute_args: Any) -> MetricResult:
        """Compute novelty and retain results produced by worker processes.

        Parameters
        ----------
        structures : list[Structure]
            Structures to evaluate.
        **compute_args : Any
            Additional arguments accepted by the base metric.

        Returns
        -------
        MetricResult
            Novelty values and aggregate metrics.
        """
        result = super().compute(structures, **compute_args)
        if self.config.n_jobs > 1 and self._reference_was_indexed:
            index = self._load_reference_dataset_indexed()["reference_index"]
            failed = set(result.failed_indices)
            for i, value in enumerate(result.individual_values):
                if i not in failed and not np.isnan(value):
                    key = novelty_cache_key(structures[i], self.fingerprinter)
                    index.novelty_cache[key] = value
        return result

    @staticmethod
    def compute_structure(
        structure: Structure,
        dataset_information: dict[str, Any],
        fingerprinter: Any,
        verbose: bool = False,
    ) -> float:
        """Check if a structure is novel compared to the reference dataset.

        Parameters
        ----------
        structure : Structure
            A pymatgen Structure object to evaluate.
        dataset_information : dict[str, Any]
            Reference index, or upstream-format reference fingerprints and data.
        fingerprinter : Any
            Fingerprinting method object.
        verbose: bool
            If True, print detailed information about the novelty check process.

        Returns
        -------
        float
            1.0 if the structure is novel (not in reference), 0.0 otherwise.
        """
        if "reference_index" in dataset_information:
            return NoveltyMetric._compute_structure_indexed(
                structure, dataset_information, fingerprinter, verbose
            )
        return NoveltyMetric._compute_structure_legacy(
            structure, dataset_information, fingerprinter, verbose
        )

    @staticmethod
    def _compute_structure_indexed(
        structure: Structure,
        dataset_information: dict[str, Any],
        fingerprinter: Any,
        verbose: bool = False,
    ) -> float:
        """Check if a structure is novel compared to the reference dataset.

        Parameters
        ----------
        structure : Structure
            A pymatgen Structure object to evaluate.
        dataset_information : dict[str, Any]
            Dictionary containing the reference composition index.
        fingerprinter : Any
            Fingerprinting method object.
        verbose: bool
            If True, print detailed information about the novelty check process.

        Returns
        -------
        float
            1.0 if the structure is novel (not in reference), 0.0 otherwise.
        """
        try:
            index = dataset_information["reference_index"]
            cache_key = novelty_cache_key(structure, fingerprinter)
            if cache_key in index.novelty_cache:
                return index.novelty_cache[cache_key]
            is_novel = True
            for row in tqdm(index.candidates(structure), disable=not verbose):
                ref_structure = index.structure(row)
                if fingerprinter.is_equivalent(structure, ref_structure):
                    is_novel = False
                    break
            index.novelty_cache[cache_key] = 1.0 if is_novel else 0.0

            return 1.0 if is_novel else 0.0

        except Exception as e:
            # Log the specific error and structure details for debugging
            logger.warning(
                f"Error computing novelty for structure {structure.composition.reduced_formula}: {str(e)}"
            )
            # Return NaN for failed fingerprinting, but don't crash
            return float("nan")

    @staticmethod
    def _compute_structure_legacy(
        structure: Structure,
        dataset_information: dict[str, Any],
        fingerprinter: Any,
        verbose: bool = False,
    ) -> float:
        """Check if a structure is novel compared to the reference dataset.

        Parameters
        ----------
        structure : Structure
            A pymatgen Structure object to evaluate.
        dataset_information : dict[str, Any]
            Dictionary of fingerprints from the reference dataset.
        fingerprinter : Any
            Fingerprinting method object.
        verbose: bool
            If True, print detailed information about the novelty check process.

        Returns
        -------
        float
            1.0 if the structure is novel (not in reference), 0.0 otherwise.
        """
        try:
            # Get fingerprint for the structure, using cached value if available
            fingerprint = get_fingerprint(structure, fingerprinter)

            if hasattr(fingerprinter, "get_material_hash"):
                if not fingerprint:
                    logger.warning("Could not compute fingerprint for structure")
                    return float("nan")

                # Check if fingerprint is in reference set
                is_novel = fingerprint not in dataset_information["fingerprints"]

            else:
                # For comparison-based matchers
                df_filtered = filter_df(
                    dataset_information["dataset_dataframe"],
                    dataset_information["all_compositions"],
                    structure,
                )
                dataset_select = dataset_information["dataset"].select(
                    dataset_information["dataset_dataframe"].loc[df_filtered.index][
                        "index_number"
                    ]
                )
                is_equivalent = False

                for item in tqdm(dataset_select, disable=not verbose):
                    ref_structure = lematbulk_item_to_structure(item)
                    _is_equivalent = fingerprinter.is_equivalent(
                        structure, ref_structure
                    )
                    is_equivalent = is_equivalent or _is_equivalent

                is_novel = not is_equivalent

            return 1.0 if is_novel else 0.0

        except Exception as e:
            # Log the specific error and structure details for debugging
            logger.warning(
                f"Error computing novelty for structure {structure.composition.reduced_formula}: {str(e)}"
            )
            # Return NaN for failed fingerprinting, but don't crash
            return float("nan")

    def aggregate_results(self, values: List[float]) -> Dict[str, Any]:
        """Aggregate results into final metric values.

        Parameters
        ----------
        values : list[float]
            Novelty values for each structure (1.0 for novel, 0.0 for known).

        Returns
        -------
        dict
            Dictionary with aggregated metrics.
        """
        # Filter out NaN values
        valid_values = [v for v in values if not np.isnan(v)]

        if not valid_values:
            return {
                "metrics": {
                    "novelty_score": float("nan"),
                    "novel_structures_count": 0,
                    "total_structures_evaluated": 0,
                },
                "primary_metric": "novelty_score",
                "uncertainties": {},
            }

        # Calculate novelty metrics
        novel_count = sum(valid_values)
        total_count = len(valid_values)
        novelty_score = novel_count / total_count if total_count > 0 else 0.0

        return {
            "metrics": {
                "novelty_score": novelty_score,
                "novel_structures_count": int(novel_count),
                "total_structures_evaluated": total_count,
            },
            "primary_metric": "novelty_score",
            "uncertainties": {
                "novelty_score": {
                    "std": np.std(valid_values) if len(valid_values) > 1 else 0.0
                }
            },
        }
