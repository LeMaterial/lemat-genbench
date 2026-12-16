"""Hand-built per-attempt tables and packages for the hacking-metric tests."""

import pandas as pd

from lemat_genbench.hacking.package import MODELS

DEFAULTS = {
    "unique": None,
    "novel": None,
    "e_above_hull_mean": float("nan"),
    "raw_reason": None,
    "sun": None,
    "msun": None,
    "raw_sun": None,
    "raw_msun": None,
}
for _m in MODELS:
    DEFAULTS |= {
        f"relaxed_valid_{_m}": False,
        f"relaxed_novel_{_m}": False,
        f"relaxed_unique_{_m}": False,
        f"relaxed_reason_{_m}": None,
        f"relaxed_e_above_hull_{_m}": float("nan"),
        f"relaxed_sun_{_m}": False,
        f"relaxed_msun_{_m}": False,
    }


def table(n, **columns):
    """A per-attempt table of n attempts; unnamed columns take ``DEFAULTS``.
    A column named ``relaxed_<flag>`` without a model applies to every model."""
    for name in [c for c in columns if c.startswith("relaxed_")]:
        if not name.endswith(MODELS):
            values = columns.pop(name)
            for m in MODELS:
                columns.setdefault(f"{name}_{m}", values)
    data = {"attempt_index": list(range(n))}
    for name, default in DEFAULTS.items():
        data[name] = list(columns.pop(name, [default] * n))
    if columns:
        raise KeyError(f"unknown columns {sorted(columns)}")
    return pd.DataFrame(data)


def pairs(rows):
    """Duplicate pairs from (geometry, attempt_a, attempt_b) tuples."""
    return pd.DataFrame(rows, columns=["geometry", "attempt_a", "attempt_b"]).astype(
        {"attempt_a": "int32", "attempt_b": "int32"}
    )


def write_package(root, set_id, attempts, duplicate_pairs):
    """The files of one set that the hacking modules read."""
    for sub in ("per_attempt", "duplicates"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"set": [set_id]}).to_csv(root / "SETS.csv", index=False)
    attempts.to_parquet(root / "per_attempt" / f"{set_id}.parquet")
    duplicate_pairs.to_parquet(
        root / "duplicates" / f"{set_id}.duplicate_pairs.parquet"
    )
