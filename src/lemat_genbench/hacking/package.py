"""Read one set of the Materialite samples package.

Layout (one file per set, keyed by ``attempt_index``, the 0-based attempt position)::

    SETS.csv                                   one row per set
    per_attempt/<set>.parquet                  every per-attempt value, raw and relaxed views
    duplicates/<set>.duplicate_pairs.parquet   matched pairs: geometry, attempt_a, attempt_b
    summary/<set>.summary.json                 the scores of the set
    raw/<set>.csv.gz                           submitted structures (pymatgen JSON, blank if failed)
    relaxed/<set>.relaxed_structures.parquet   relaxed endpoints, one row per attempt and model
"""

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from pymatgen.core import Structure

from lemat_genbench.bundle.relaxed import read_relaxed_structures

MODELS = ("orb", "mace", "uma")


def set_ids(root) -> list[str]:
    """Set ids in the order of SETS.csv."""
    return pd.read_csv(Path(root) / "SETS.csv", usecols=["set"])["set"].tolist()


def sets_table(root) -> pd.DataFrame:
    return pd.read_csv(Path(root) / "SETS.csv", keep_default_na=False)


def per_attempt(root, set_id, columns=None) -> pd.DataFrame:
    """The per-attempt table; row k is attempt k."""
    table = pd.read_parquet(
        Path(root) / "per_attempt" / f"{set_id}.parquet", columns=columns
    )
    if columns is None or "attempt_index" in columns:
        if not (table["attempt_index"].to_numpy() == range(len(table))).all():
            raise ValueError(f"{set_id}: per-attempt rows are not in attempt order")
    return table


def duplicate_pairs(root, set_id, geometry=None) -> pd.DataFrame:
    """Matched pairs (attempt_a, attempt_b), optionally of one geometry (e.g. 'raw')."""
    filters = None if geometry is None else [("geometry", "=", geometry)]
    path = Path(root) / "duplicates" / f"{set_id}.duplicate_pairs.parquet"
    return pq.read_table(path, filters=filters).to_pandas()


def summary(root, set_id) -> dict:
    return json.loads((Path(root) / "summary" / f"{set_id}.summary.json").read_text())


def raw_structures(root, set_id) -> dict[int, Structure]:
    """Submitted structures keyed by attempt_index; failed attempts are absent."""
    table = pd.read_csv(Path(root) / "raw" / f"{set_id}.csv.gz", keep_default_na=False)
    return {
        index: Structure.from_dict(json.loads(text))
        for index, text in enumerate(table["structure"])
        if text
    }


def relaxed_structures(root, set_id, model) -> dict[int, Structure]:
    """Relaxed endpoints of one energy model keyed by attempt_index."""
    return read_relaxed_structures(
        Path(root) / "relaxed" / f"{set_id}.relaxed_structures.parquet", model
    )


def flag(table, column):
    """A nullable boolean column as a numpy bool array; null counts as False."""
    return table[column].astype("boolean").fillna(False).to_numpy(dtype=bool)
