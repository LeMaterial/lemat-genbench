"""Rediscoveries on a hand-built package."""

import json

import pandas as pd
from pymatgen.core import Lattice, Structure

from lemat_genbench.bundle.relaxed import endpoint_table, write_table
from lemat_genbench.hacking import package, rediscoveries


def rocksalt(a, cation, anion):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def test_known_structure_absent_from_training_is_a_rediscovery(tmp_path):
    # NaCl is in training, KBr is not, MgO is novel, so only KBr counts
    raw = [
        rocksalt(5.6, "Na", "Cl"),
        rocksalt(6.6, "K", "Br"),
        rocksalt(4.2, "Mg", "O"),
    ]
    flags = {
        "attempt_index": [0, 1, 2],
        "valid": [True] * 3,
        "unique": [True] * 3,
        "novel": [False, False, True],
        "e_above_hull_mean": [0.0, 0.05, 0.0],
    }
    for m in package.MODELS:
        for k in ("valid", "unique", "novel", "stable", "metastable"):
            flags[f"relaxed_{k}_{m}"] = [False] * 3
    for name in ("per_attempt", "raw", "relaxed"):
        (tmp_path / name).mkdir()
    pd.DataFrame(flags).to_parquet(tmp_path / "per_attempt" / "s.parquet")
    pd.DataFrame({"structure": [json.dumps(s.as_dict()) for s in raw]}).to_csv(
        tmp_path / "raw" / "s.csv.gz", index=False
    )
    write_table(
        endpoint_table([]), tmp_path / "relaxed" / "s.relaxed_structures.parquet"
    )
    training = pd.DataFrame({"pretty_formula": ["NaCl"], "cif": [raw[0].to(fmt="cif")]})
    training.to_csv(tmp_path / "train.csv", index=False)

    found, n = rediscoveries.set_rediscoveries(tmp_path, "s", [tmp_path / "train.csv"])
    assert n == 3
    assert found == {"raw": [1], "orb": [], "mace": [], "uma": []}


def test_training_split_reads_sodium_nitride_as_a_formula(tmp_path):
    # Its formula, NaN, is a blank in the Alex-MP-20 files
    cif = rocksalt(5.0, "Na", "N").to(fmt="cif")
    for name, formula in (("blank", ""), ("written", "NaN")):
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"reduced_formula": [formula], "cif": [cif]}).to_csv(path, index=False)
        assert set(rediscoveries.training_structures([path], {"NaN"})) == {"NaN"}
