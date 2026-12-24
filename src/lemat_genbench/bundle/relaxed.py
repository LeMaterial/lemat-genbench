"""relaxed_structures.parquet: the relaxed endpoint of every (attempt, model)."""

import math
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pymatgen.core import Lattice, Structure

from lemat_genbench.bundle import schema

COMPRESSION = "zstd"


def endpoint_table(endpoints) -> pa.Table:
    """Table of (attempt index, model, relaxed Structure, steps, converged, energy)."""
    rows = [
        {
            "attempt_index": attempt_index,
            "model": model,
            "lattice": structure.lattice.matrix.tolist(),
            "species": [str(species) for species in structure.species],
            "frac_coords": structure.frac_coords.tolist(),
            "relaxation_steps": None if steps is None else int(steps),
            "relaxation_converged": None if converged is None else bool(converged),
            "relaxation_energy": (
                float(energy) if energy is not None and math.isfinite(energy) else None
            ),
        }
        for attempt_index, model, structure, steps, converged, energy in endpoints
    ]
    columns = schema.RELAXED_STRUCTURE_COLUMNS
    return pa.Table.from_pylist(rows, schema=schema.arrow_schema(columns))


def write_table(table: pa.Table, path) -> None:
    """Compressed, with the bundle schema version; replaced atomically."""
    path = Path(path)
    metadata = {"materialite_bundle_schema_version": str(schema.SCHEMA_VERSION)}
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        pq.write_table(
            table.replace_schema_metadata(metadata), temporary, compression=COMPRESSION
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_table(path) -> pa.Table:
    """Read the file, refusing columns or types other than the schema's."""
    table = pq.read_table(path)
    expected = schema.arrow_schema(schema.RELAXED_STRUCTURE_COLUMNS)
    if not table.schema.remove_metadata().equals(expected):
        raise ValueError(f"{path}: columns differ from the relaxed structure schema")
    return table


def read_relaxed_structures(path, model: str) -> dict[int, Structure]:
    """Relaxed endpoints of one energy model as Structures, keyed by attempt_index.

    ``path`` is a relaxed_structures.parquet file. Lattice and fractional
    coordinates are the float64 values the relaxation stage held.
    """
    table = read_table(path).filter(pc.field("model") == model)
    return {
        row["attempt_index"]: Structure(
            Lattice(row["lattice"]), row["species"], row["frac_coords"]
        )
        for row in table.select(
            ["attempt_index", "lattice", "species", "frac_coords"]
        ).to_pylist()
    }
