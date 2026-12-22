"""Results a batched run has finished, kept on disk so that a restarted run continues from them."""

import hashlib
import json
import os
import pickle
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from lemat_genbench.preprocess import multi_mlip_preprocess as multi
from lemat_genbench.utils.logging import logger

PACKAGES = ("torch", "ase", "orb-models", "mace-torch", "fairchem-core")


def _version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


class Checkpoint:
    """One model's finished structures, looked up by their atoms and by every setting that changes a result.

    Each run appends to a file of its own, so a run that was killed can only leave a cut-off last entry, and
    two runs sharing a directory cannot damage each other's. Results saved with other settings are ignored.
    """

    def __init__(self, directory, name, config, hull_method):
        self.directory, self.name = Path(directory), name
        self.directory.mkdir(parents=True, exist_ok=True)
        model = multi._merge_model_config(name, config.mlip_configs.get(name, {}))
        self.settings = json.dumps(
            {
                "model": {k: v for k, v in model.items() if k != "device"},
                "relaxation": config.relaxation_config if config.relax_structures else None,
                "embeddings": config.extract_embeddings,
                "formation_energy": config.calculate_formation_energy,
                "hull": hull_method if config.calculate_energy_above_hull else None,
                "matmul_precision": config.matmul_precision,
                "uma_fixes": config.batched["uma_fixes"],
                "max_requests": config.batched["max_requests"],
                "packages": {package: _version(package) for package in PACKAGES},
            },
            sort_keys=True,
            default=str,
        )

    def _key(self, structure):
        atoms = {k: v for k, v in structure.as_dict().items() if k != "properties"}
        text = self.settings + json.dumps(atoms, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()

    def load(self, structures):
        """The saved result of each structure that has one, by its position in the list."""
        saved = {}
        for path in sorted(self.directory.glob(f"{self.name}-*.pkl")):
            with path.open("rb") as file:
                while True:
                    try:
                        key, result = pickle.load(file)
                    except (EOFError, pickle.UnpicklingError):
                        break  # the end, or an entry cut off when the run was killed
                    saved[key] = result
        self.keys = [self._key(structure) for structure in structures]
        return {i: saved[key] for i, key in enumerate(self.keys) if key in saved}

    def __enter__(self):
        self.file = (self.directory / f"{self.name}-{os.urandom(6).hex()}.pkl").open("xb")
        return self

    def save(self, index, result):
        try:
            pickle.dump((self.keys[index], result), self.file)
            self.file.flush()
        except OSError as error:  # a full disk must not stop the run
            logger.error(f"[{self.name}] Could not save structure {index}: {error!r}")

    def __exit__(self, *_):
        self.file.close()
