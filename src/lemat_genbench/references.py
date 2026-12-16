"""Hugging Face references for the inherited-0 benchmark protocol.

Pins match the cached inputs of the inherited runs. Updating one is a protocol
change; see docs/REFERENCES.md. Model checkpoints are recorded separately.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Reference:
    repo_id: str
    revision: str
    config: str | None
    files: tuple[str, ...]
    purpose: str


LEMAT_BULK = Reference(
    repo_id="LeMaterial/LeMat-Bulk",
    revision="0dc17eea904b860ad7288141e9870f67f8e6bb2c",
    config="compatible_pbe",
    files=(),
    purpose="Novelty and SUN structures; PBE elemental reference generation",
)
HULL_TABLE_FILENAME = "threshold_{threshold}/{hull_type}_above_hull_dataset.parquet"
HULL_MATRIX_FILENAME = (
    "threshold_{threshold}/{hull_type}_above_hull_composition_matrix.npz"
)
MLIP_HULL = Reference(
    repo_id="LeMaterial/LeMat-Bulk-MLIP-Hull",
    revision="70d505bb294c16658a9551e2b81ace69a28d9790",
    config=None,
    files=(HULL_TABLE_FILENAME, HULL_MATRIX_FILENAME),
    purpose="Model-specific hull energies and matching composition matrices",
)
REFERENCES = (LEMAT_BULK, MLIP_HULL)


def reference_revision(repo_id: str) -> str | None:
    """Resolve known references; preserve custom dataset callers without a pin."""
    return next((ref.revision for ref in REFERENCES if ref.repo_id == repo_id), None)


def reference_records() -> list[dict]:
    """Return detached, JSON-compatible records of the protocol's references."""
    return [{**asdict(ref), "files": list(ref.files)} for ref in REFERENCES]
