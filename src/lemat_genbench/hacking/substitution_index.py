"""LeMat-Bulk index for substitution-aware novelty.

Each element map merges chemically similar elements into one label. For every map and every
reference row the index stores what the matcher would otherwise recompute for each scored set:
a hash of the mapped reduced composition, the site count of the mapped primitive cell, and the
Niggli cell of that primitive cell, exactly as ``StructureMatcher.fit`` builds it before
matching. ``fit(a, b)`` then equals ``fit(cell(a), cell(b), skip_structure_reduction=True)``.

Build once per LeMat-Bulk revision and pymatgen version::

    python -m lemat_genbench.hacking.substitution_index --index DIR [--jobs N]

The full index takes about 1.0 GB on disk, 14 CPU-hours and 9 GB of memory to build.
"""

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import pymatgen.core
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Lattice, Structure

from lemat_genbench.fingerprinting.encode_compositions import (
    lematbulk_item_to_structure,
)
from lemat_genbench.fingerprinting.reference_index import (
    _key_hash,
    load_reference_dataset,
    match_key,
)
from lemat_genbench.references import LEMAT_BULK

PROTOCOL_PYMATGEN = "2025.6.14"
LANTHANIDES = (
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
)  # fmt: skip
# The first element of a group is its label.
GROUPS = {
    "M0": (),
    "M1": (LANTHANIDES + ("Y",),),
    "M2": (
        LANTHANIDES + ("Y", "Sc"),
        ("Na", "K", "Rb", "Cs"),
        ("Ca", "Sr", "Ba"),
        ("Cl", "Br", "I"),
        ("S", "Se", "Te"),
        ("Al", "Ga", "In"),
        ("Ti", "Zr", "Hf"),
        ("Nb", "Ta"),
        ("Mo", "W"),
        ("Ru", "Os"),
        ("Rh", "Ir"),
        ("Pd", "Pt"),
        ("Cu", "Ag", "Au"),
        ("As", "Sb", "Bi"),
        ("Ge", "Sn"),
    ),
}
MAPS = {
    name: {element: group[0] for group in groups for element in group}
    for name, groups in GROUPS.items()
}
MATCHER = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=False)
_COLUMNS = ["species_at_sites", "cartesian_site_positions", "lattice_vectors"]
_DATASET = None  # the reference rows, shared with forked build workers


def check_pymatgen() -> None:
    """Warn when pymatgen is not the protocol version; matching results depend on it."""
    if pymatgen.core.__version__ != PROTOCOL_PYMATGEN:
        print(
            f"warning: pymatgen {pymatgen.core.__version__} is not the protocol version "
            f"{PROTOCOL_PYMATGEN}; matches can differ from the published values",
            file=sys.stderr,
        )


def mapped(structure: Structure, mapping: dict) -> Structure:
    """A copy of the structure with every element replaced by its group label."""
    present = {species.symbol for species in structure.species}
    replace = {element: mapping[element] for element in present if element in mapping}
    if not replace:
        return structure
    out = structure.copy()
    out.replace_species(replace)
    return out


def composition_hash(structure: Structure) -> int:
    """Hash of the reduced integer composition, the candidate key of the index."""
    key = match_key(structure)
    if key is None:
        raise ValueError("structure has no reduced integer composition")
    return int(_key_hash(key))


def reduced_cell(primitive: Structure) -> Structure:
    """The Niggli cell StructureMatcher.fit matches on, for a primitive cell."""
    return MATCHER._get_reduced_structure(primitive, False, True)


def _cell_arrays(cell: Structure):
    return (
        np.array(cell.lattice.matrix),
        np.array(cell.atomic_numbers, dtype=np.uint8),
        np.array(cell.frac_coords),
    )


def _index_chunk(bounds):
    """Composition hash, primitive site count and Niggli cell of each row and map."""
    start, stop = bounds
    columns = _DATASET[start:stop]
    n, n_maps = stop - start, len(MAPS)
    hashes = np.zeros((n, n_maps), dtype=np.uint64)
    nsites = np.zeros((n, n_maps), dtype=np.int32)  # 0: never a candidate
    cell = np.full((n, n_maps), -1, dtype=np.int64)  # local cell id
    lattices, numbers, fracs = [], [], []
    failed = np.zeros(n_maps, dtype=np.int64)
    for row in range(n):
        item = {name: columns[name][row] for name in _COLUMNS}
        first = None
        for j, mapping in enumerate(MAPS.values()):
            if j and not mapping.keys() & set(item["species_at_sites"]):
                hashes[row, j], nsites[row, j] = hashes[row, 0], nsites[row, 0]
                cell[row, j] = cell[row, 0]
                continue
            try:
                structure = mapped(lematbulk_item_to_structure(item), mapping)
                hashes[row, j] = composition_hash(structure)
                primitive = structure.get_primitive_structure()
                arrays = _cell_arrays(reduced_cell(primitive))
            except Exception:
                failed[j] += 1
                continue
            nsites[row, j] = len(primitive)
            if j == 0:
                first = arrays
            elif (
                first is not None
                and np.array_equal(arrays[0], first[0])
                and np.array_equal(arrays[2], first[2])
                and np.array_equal(arrays[1], _Z_MAPS[j][first[1]])
            ):
                cell[row, j] = cell[row, 0]  # the M0 cell relabelled: share it
                continue
            cell[row, j] = len(lattices)
            lattices.append(arrays[0])
            numbers.append(arrays[1])
            fracs.append(arrays[2])
    counts = np.array([len(z) for z in numbers], dtype=np.int64)
    lattice = np.array(lattices).reshape(-1, 3, 3)
    z = np.concatenate(numbers or [np.zeros(0, np.uint8)])
    frac = np.concatenate(fracs or [np.zeros((0, 3))])
    return hashes, nsites, cell, lattice, counts, z, frac, failed


def _z_map(mapping):
    table = np.arange(119, dtype=np.uint8)
    for element, label in mapping.items():
        table[Element(element).Z] = Element(label).Z
    return table


_Z_MAPS = [_z_map(mapping) for mapping in MAPS.values()]


def build_index(dataset, path, jobs: int = 1, chunk: int = 4000) -> dict:
    """Index every row of a LeMat-Bulk-format dataset for each map in MAPS.

    Parameters
    ----------
    dataset : datasets.Dataset
        Reference rows with species_at_sites, cartesian_site_positions, lattice_vectors.
    path : str or Path
        Directory to write; meta.json is written last.
    jobs : int
        Forked worker processes.

    Returns
    -------
    dict
        The metadata written to meta.json.
    """
    global _DATASET
    start_time = time.time()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    _DATASET = dataset.select_columns(_COLUMNS)
    n = len(_DATASET)
    bounds = [(a, min(a + chunk, n)) for a in range(0, n, chunk)]
    names = ("hashes", "nsites", "cell", "lattice", "counts", "z", "frac")
    parts = {name: [] for name in names}
    failed, n_cells = np.zeros(len(MAPS), dtype=np.int64), 0
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        for *arrays, bad in pool.imap(_index_chunk, bounds):
            chunk_parts = dict(zip(names, arrays))
            cell = chunk_parts["cell"]
            chunk_parts["cell"] = np.where(cell >= 0, cell + n_cells, -1)
            for name in names:
                parts[name].append(chunk_parts[name])
            failed += bad
            n_cells += len(chunk_parts["counts"])
    _DATASET = None
    arrays = {name: np.concatenate(parts.pop(name)) for name in names}
    for j, name in enumerate(MAPS):
        order = np.argsort(arrays["hashes"][:, j], kind="stable")
        np.save(path / f"hash_{name}.npy", arrays["hashes"][order, j])
        np.save(path / f"rows_{name}.npy", order.astype(np.int32))
    offsets = np.concatenate([[0], np.cumsum(arrays["counts"])]).astype(np.int64)
    np.save(path / "offsets.npy", offsets)
    for name in ("nsites", "cell", "lattice", "z", "frac"):
        np.save(path / f"{name}.npy", arrays[name])
    meta = {
        "reference": {
            "repo_id": LEMAT_BULK.repo_id,
            "config": LEMAT_BULK.config,
            "revision": LEMAT_BULK.revision,
        },
        "pymatgen": pymatgen.core.__version__,
        "groups": GROUPS,
        "n_rows": n,
        "n_cells": n_cells,
        "rows_without_cell": dict(zip(MAPS, failed.tolist())),
        "build_seconds": round(time.time() - start_time, 1),
        "jobs": jobs,
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


class SubstitutionIndex:
    """Memory-mapped index written by build_index.

    Raises ValueError when the index was built with other groups, from another LeMat-Bulk
    revision or with another pymatgen version (its cells are pymatgen's reductions, which fit
    must reproduce).
    """

    def __init__(self, path):
        path = Path(path)
        self.meta = json.loads((path / "meta.json").read_text())
        groups = {name: [list(g) for g in gs] for name, gs in GROUPS.items()}
        if self.meta["groups"] != groups:
            raise ValueError(f"{path}: built with other element groups")
        if self.meta["reference"]["revision"] != LEMAT_BULK.revision:
            raise ValueError(
                f"{path}: built from LeMat-Bulk {self.meta['reference']['revision']}, "
                f"the protocol pins {LEMAT_BULK.revision}; rebuild the index"
            )
        if self.meta["pymatgen"] != pymatgen.core.__version__:
            raise ValueError(
                f"{path}: built with pymatgen {self.meta['pymatgen']}, "
                f"running {pymatgen.core.__version__}; rebuild the index"
            )

        def load(name):
            return np.load(path / f"{name}.npy", mmap_mode="r")

        self.hashes = [load(f"hash_{name}") for name in MAPS]
        self.rows = [load(f"rows_{name}") for name in MAPS]
        self.nsites, self.cell = load("nsites"), load("cell")
        self.lattice, self.offsets = load("lattice"), load("offsets")
        self.z, self.frac = load("z"), load("frac")

    def candidates(self, j: int, key_hash: int) -> np.ndarray:
        """Rows whose mapped composition (map number j) has this hash, increasing."""
        h = np.uint64(key_hash)
        lo = np.searchsorted(self.hashes[j], h, side="left")
        hi = np.searchsorted(self.hashes[j], h, side="right")
        return np.sort(self.rows[j][lo:hi])

    def lattices(self, j: int, rows: np.ndarray) -> np.ndarray:
        """Niggli lattice matrices of these rows under map j, shape (n, 3, 3)."""
        return self.lattice[self.cell[rows, j]]

    def structure(self, j: int, row: int) -> Structure:
        """Niggli cell of the mapped primitive cell of one row."""
        e = int(self.cell[row, j])
        a, b = int(self.offsets[e]), int(self.offsets[e + 1])
        numbers = _Z_MAPS[j][self.z[a:b]]
        return Structure(
            Lattice(np.array(self.lattice[e])),
            [Element.from_Z(int(z)) for z in numbers],
            np.array(self.frac[a:b]),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--index", required=True, help="directory to write")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    check_pymatgen()
    dataset = load_reference_dataset(
        LEMAT_BULK.repo_id, LEMAT_BULK.config, revision=LEMAT_BULK.revision
    )
    meta = build_index(dataset, args.index, args.jobs)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
