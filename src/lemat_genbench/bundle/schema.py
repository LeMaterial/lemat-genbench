"""Column and key definitions of the result bundle."""

from dataclasses import dataclass

import pyarrow as pa

SCHEMA_VERSION = 2

ARROW_TYPES = {
    "int32": pa.int32(),
    "float64": pa.float64(),
    "bool": pa.bool_(),
    "string": pa.string(),
    "float64[3,3]": pa.list_(pa.list_(pa.float64(), 3), 3),
    "list<string>": pa.list_(pa.string()),
    "list<float64[3]>": pa.list_(pa.list_(pa.float64(), 3)),
}


@dataclass(frozen=True)
class Field:
    """One column or key: name, type, unit and meaning."""

    name: str
    dtype: str
    unit: str
    description: str


def arrow_schema(columns) -> pa.Schema:
    """Arrow schema of structures.parquet, or of another column list, in order."""
    return pa.schema([pa.field(c.name, ARROW_TYPES[c.dtype]) for c in columns])


RELAXED_STRUCTURE_COLUMNS = (
    Field("attempt_index", "int32", "", "attempt_index of the relaxed attempt"),
    Field("model", "string", "", "energy model that relaxed it"),
    Field("lattice", "float64[3,3]", "Å", "lattice vectors a, b, c as rows"),
    Field("species", "list<string>", "", "species of each site, in site order"),
    Field("frac_coords", "list<float64[3]>", "", "fractional coordinates per site"),
    Field("relaxation_steps", "int32", "", "optimizer steps"),
    Field("relaxation_converged", "bool", "", "relaxation converged"),
    Field("relaxation_energy", "float64", "eV", "total energy at the endpoint"),
)
