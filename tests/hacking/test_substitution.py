"""Substitution-aware SUN+MSUN on a hand-built reference and samples package."""

import json

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset
from pymatgen.core import Lattice, Structure

from lemat_genbench.bundle.relaxed import endpoint_table, write_table
from lemat_genbench.hacking import package
from lemat_genbench.hacking import substitution as sub
from lemat_genbench.hacking import substitution_index as si


def rocksalt(a, cation, anion):
    return Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def zincblende(a, cation, anion):
    return Structure.from_spacegroup(
        "F-43m", Lattice.cubic(a), [cation, anion], [[0, 0, 0], [0.25, 0.25, 0.25]]
    )


def item(structure):
    return {
        "species_at_sites": [site.specie.symbol for site in structure],
        "cartesian_site_positions": structure.cart_coords.tolist(),
        "lattice_vectors": structure.lattice.matrix.tolist(),
    }


REFERENCES = [
    rocksalt(5.6, "Na", "Cl"),
    rocksalt(5.2, "La", "N"),
    zincblende(5.4, "Ga", "As"),
]
# Expected matches per map (M0, M1, M2), counted by hand from the groups.
TARGETS = {
    "NaCl rock salt, other cell size": (rocksalt(5.9, "Na", "Cl"), (1, 1, 1)),
    "KBr rock salt (alkali, halide)": (rocksalt(6.6, "K", "Br"), (0, 0, 1)),
    "CeN rock salt (lanthanide)": (rocksalt(5.0, "Ce", "N"), (0, 1, 1)),
    "ScN rock salt (Sc only in M2)": (rocksalt(4.5, "Sc", "N"), (0, 0, 1)),
    "NaCl zinc blende": (zincblende(5.6, "Na", "Cl"), (0, 0, 0)),
    "InSb zinc blende (Al, As groups)": (zincblende(6.5, "In", "Sb"), (0, 0, 1)),
    "MgO rock salt (no reference)": (rocksalt(4.2, "Mg", "O"), (0, 0, 0)),
}


@pytest.fixture(scope="module")
def index_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("index")
    si.build_index(
        Dataset.from_list([item(s) for s in REFERENCES]), path, jobs=2, chunk=2
    )
    return path


@pytest.fixture(scope="module")
def index(index_path):
    return si.SubstitutionIndex(index_path)


def test_groups_are_fixed():
    assert len(si.GROUPS["M2"]) == 15
    assert si.MAPS["M1"]["Y"] == "La" and "Sc" not in si.MAPS["M1"]
    assert si.MAPS["M2"]["Sc"] == "La" and si.MAPS["M2"]["Au"] == "Cu"
    members = [e for group in si.GROUPS["M2"] for e in group]
    assert len(members) == len(set(members))
    for mapping in si.MAPS.values():  # a label is a member of its own group
        assert all(mapping[label] == label for label in mapping.values())


def test_index_metadata(index):
    assert index.meta["n_rows"] == 3
    assert index.meta["rows_without_cell"] == {"M0": 0, "M1": 0, "M2": 0}
    assert index.nsites[:, 0].tolist() == [2, 2, 2]


@pytest.mark.parametrize("jobs", [1, 2])
def test_matches_by_hand(index, jobs):
    structures = [s for s, _ in TARGETS.values()]
    expected = np.array([e for _, e in TARGETS.values()], dtype=bool)
    assert (sub.substitution_matches(structures, index, jobs) == expected).all()


def test_same_as_direct_fit(index):
    """The indexed path gives the answer of fit on mapped primitive cells over all references."""
    for structure, _ in TARGETS.values():
        got = sub.substitution_matches([structure], index)[0]
        for j, mapping in enumerate(si.MAPS.values()):
            target = si.mapped(structure, mapping).get_primitive_structure()
            direct = any(
                si.MATCHER.fit(
                    target, si.mapped(ref, mapping).get_primitive_structure()
                )
                for ref in REFERENCES
            )
            assert got[j] == direct


def test_lattice_filter_keeps_matches_and_drops_far_cells():
    cell = si.reduced_cell(rocksalt(5.6, "Na", "Cl").get_primitive_structure())
    same = si.reduced_cell(rocksalt(6.0, "Na", "Cl").get_primitive_structure())
    long = Structure(
        Lattice.tetragonal(3.0, 9.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    lattices = np.array([same.lattice.matrix, long.lattice.matrix])
    assert sub.lattice_possible(cell, lattices).tolist() == [True, False]


def test_index_refuses_other_pymatgen(tmp_path):
    si.build_index(Dataset.from_list([item(REFERENCES[0])]), tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    (tmp_path / "meta.json").write_text(json.dumps({**meta, "pymatgen": "0.0"}))
    with pytest.raises(ValueError, match="rebuild"):
        si.SubstitutionIndex(tmp_path)


def test_index_refuses_other_lemat_bulk_revision(tmp_path):
    si.build_index(Dataset.from_list([item(REFERENCES[0])]), tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    reference = {**meta["reference"], "revision": "other"}
    (tmp_path / "meta.json").write_text(json.dumps({**meta, "reference": reference}))
    with pytest.raises(ValueError, match="LeMat-Bulk other"):
        si.SubstitutionIndex(tmp_path)


@pytest.fixture
def samples(tmp_path):
    """Six attempts; attempt 2 failed. Flags chosen so every count differs."""
    raw = [
        rocksalt(6.6, "K", "Br"),  # 0: M2 analogue of NaCl
        zincblende(5.6, "Na", "Cl"),  # 1: no analogue
        None,  # 2: no structure
        rocksalt(5.0, "Ce", "N"),  # 3: M1 and M2 analogue of LaN
        rocksalt(4.2, "Mg", "O"),  # 4: no analogue
        zincblende(5.4, "Ga", "As"),  # 5: known (M0)
    ]
    flags = {
        "raw_sun": [1, 0, 0, 0, 0, 1],
        "raw_msun": [0, 1, 0, 0, 1, 0],
        "sun": [1, 0, 0, 1, 0, 0],
        "msun": [0, 1, 0, 0, 0, 0],
    }
    for model in package.MODELS:
        flags[f"relaxed_sun_{model}"] = [0, 0, 0, 0, 1, 0]
        flags[f"relaxed_msun_{model}"] = [0, 1, 0, 0, 0, 0]
    table = pd.DataFrame({k: pd.array(v, dtype="boolean") for k, v in flags.items()})
    table.insert(0, "attempt_index", np.arange(6, dtype="int32"))
    table.loc[2, ["raw_sun", "raw_msun", "sun", "msun"]] = pd.NA
    for name in ("per_attempt", "raw", "relaxed"):
        (tmp_path / name).mkdir()
    table.to_parquet(tmp_path / "per_attempt" / "s.parquet")
    pd.DataFrame({"set": ["s"]}).to_csv(tmp_path / "SETS.csv", index=False)
    pd.DataFrame(
        {
            "sample_id": [f"s_{k:07d}" for k in range(6)],
            "structure": ["" if s is None else json.dumps(s.as_dict()) for s in raw],
        }
    ).to_csv(tmp_path / "raw" / "s.csv.gz", index=False)
    # Relaxed endpoints: attempt 1 relaxes onto NaCl rock salt (known) in orb only.
    endpoints = []
    for model in package.MODELS:
        moved = rocksalt(5.7, "Na", "Cl") if model == "orb" else raw[1]
        endpoints += [
            (1, model, moved, 10, True, -1.0),
            (4, model, raw[4], 10, True, -1.0),
        ]
    write_table(
        endpoint_table(endpoints), tmp_path / "relaxed" / "s.relaxed_structures.parquet"
    )
    return tmp_path


def test_set_counts_by_hand(samples, index):
    n, rows = sub.substitution_set(samples, "s", index, count="board", relaxed=True)
    frame = sub.summarize("s", n, rows, "board", relaxed=True).set_index(
        ["view", "map"]
    )
    # raw, board count: attempts 0, 1, 4, 5; matched M0 {5}, M1 {5}, M2 {0, 5}.
    assert frame.loc[("raw", "M0"), ["sun_msun", "matched", "kept"]].tolist() == [
        4,
        1,
        3,
    ]
    assert frame.loc[("raw", "M2"), ["matched", "kept"]].tolist() == [2, 2]
    assert frame.loc[("raw", "M2"), "subst_sun_msun_pct"] == pytest.approx(100 * 2 / 6)
    # relaxed: attempts 1 and 4 in every model; orb's endpoint of 1 is known NaCl.
    assert frame.loc[("orb", "M0"), ["sun_msun", "matched", "kept"]].tolist() == [
        2,
        1,
        1,
    ]
    assert frame.loc[("mace", "M0"), ["matched", "kept"]].tolist() == [0, 2]
    assert frame.loc[("relaxed", "M0"), "kept"] == pytest.approx(5 / 3)
    assert frame.loc[("relaxed", "M0"), "subst_sun_msun_pct"] == pytest.approx(
        100 * 5 / 18
    )


def test_relaxed_view_checks_the_endpoint_only(samples, index):
    # Attempt 0's submitted KBr is an M2 analogue of NaCl, its orb endpoint is not
    table = pd.read_parquet(samples / "per_attempt" / "s.parquet")
    table.loc[0, "relaxed_sun_orb"] = True
    table.to_parquet(samples / "per_attempt" / "s.parquet")
    endpoints = [
        (a, m, s, 10, True, -1.0)
        for m in package.MODELS
        for a, s in package.relaxed_structures(samples, "s", m).items()
    ]
    endpoints.append((0, "orb", zincblende(5.6, "Na", "Cl"), 10, True, -1.0))
    write_table(
        endpoint_table(endpoints), samples / "relaxed" / "s.relaxed_structures.parquet"
    )
    _, rows = sub.substitution_set(samples, "s", index, relaxed=True)
    pick = (rows["attempt"] == 0) & (rows["map"] == "M2")
    assert rows[pick & (rows["view"] == "raw")]["matched"].item()
    assert not rows[pick & (rows["view"] == "orb")]["matched"].item()


def test_lemat_count(samples, index):
    n, rows = sub.substitution_set(samples, "s", index, count="lemat")
    frame = sub.summarize("s", n, rows, "lemat").set_index("map")
    # attempts 0, 1, 3; matched M0 {}, M1 {3}, M2 {0, 3}.
    assert frame["sun_msun"].tolist() == [3, 3, 3]
    assert frame["matched"].tolist() == [0, 1, 2]


def test_cli(samples, index_path, tmp_path):
    out, rows = tmp_path / "out.csv", tmp_path / "rows.csv"
    sub.main(
        [
            "--package",
            str(samples),
            "--index",
            str(index_path),
            "--out",
            str(out),
            "--rows",
            str(rows),
            "--jobs",
            "2",
        ]
    )
    frame = pd.read_csv(out)
    assert frame["view"].unique().tolist() == ["raw"]
    assert frame["kept"].tolist() == [3, 3, 2]
    assert len(pd.read_csv(rows)) == 12
