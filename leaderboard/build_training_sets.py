# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas>=2", "pymatgen>=2024.1", "spglib>=2.5", "huggingface_hub", "pyarrow"]
# ///
"""Build training_sets.json: the MP-20 and Alex-MP-20 train splits, binned as the statistics page bins a run.

Per structure: the elements it contains, its sites in the cell and in the primitive cell, its distinct elements, and its space group at 0.1 and 0.01 Å with
``Structure.get_space_group_info``, the call the evaluator labels submitted structures with, plus its anonymous formula
and Wyckoff prototype, labelled by the build's own ``prototype``. Inputs are the public
train splits, MP-20 from CDVAE (``data/mp_20/train.csv``) and Alex-MP-20 from MatterGen (``datasets/alex_mp_20.zip``).

It also writes the counts drift needs (structures, per element, per number of elements and per space group at 0.1 Å) to
the package's ``v2/training_sets.json``, for these two sets and for LeMat-Bulk (``compatible_pbe``, from the Hub).
A model trained on another set needs its counts there, under the name ``score_submission.py --training`` takes.

    uv run build_training_sets.py mp_20/train.csv alex_mp_20/train.csv
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The board's own labelling, so runs and training sets match.
from build_data import prototype

OUT = Path(__file__).with_name("local") / "training_sets.json"
DRIFT = Path(__file__).parents[1] / "src/lemat_genbench/v2/training_sets.json"
SETS = {"MP-20": "mp-20", "Alex-MP-20": "alex-mp-20"}  # the board's group names, in the order of the paths given, and the manifest's
DRIFT_KEYS = ("n", "elements", "n_elements", "space_group")


def labels(cif):
    """Elements, sites in the cell and in the primitive cell, and space groups at 0.1 and 0.01 Å of one structure; a space group is None where spglib fails."""
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    s = Structure.from_str(cif, fmt="cif")
    sg = []
    for tol in (0.1, 0.01):
        try:
            sg.append(s.get_space_group_info(symprec=tol)[1])
        except ValueError:
            sg.append(None)
    try:
        primitive = len(SpacegroupAnalyzer(s, symprec=0.1).find_primitive() or s)
    except ValueError:
        primitive = None
    cell = (s.lattice.matrix.flatten().tolist(), s.frac_coords.flatten().tolist(), [e.symbol for e in s.species])
    return sorted({e.symbol for e in s.composition}), len(s), primitive, *sg, s.composition.anonymized_formula, prototype(cell)


def bulk_space_group(row):
    """Space group at 0.1 Å of one LeMat-Bulk row, as ``labels`` finds it; None where spglib fails."""
    from pymatgen.core import Lattice, Structure

    lattice, species, positions = row
    try:
        return Structure(Lattice(lattice), species, positions, coords_are_cartesian=True).get_space_group_info(symprec=0.1)[1]
    except ValueError:
        return None


def lemat_bulk(pool):
    """Drift counts over LeMat-Bulk, one parquet shard at a time."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("LeMaterial/LeMat-Bulk", repo_type="dataset", allow_patterns="compatible_pbe/*"))
    els, sg = [], []
    for shard in sorted(root.glob("compatible_pbe/*.parquet")):
        t = pq.read_table(shard, columns=["elements", "lattice_vectors", "species_at_sites", "cartesian_site_positions"]).to_pydict()
        els += t["elements"]
        sg += pool.map(bulk_space_group, zip(t["lattice_vectors"], t["species_at_sites"], t["cartesian_site_positions"]), chunksize=512)
        print(f"{shard.name}: {len(els):,} structures", flush=True)
    return binned(zip(els, sg), drift=True)


def binned(rows, drift=False):
    """Structures per element, and counts of each value k at index k - 1 for sites, elements and space groups."""
    def hist(xs, size=None):
        k = Counter(x for x in xs if x is not None)
        return [k.get(v, 0) for v in range(1, (size or max(k)) + 1)]

    if drift:  # elements and space groups only
        els, sg = zip(*rows)
        return {"n": len(els), "elements": dict(Counter(e for x in els for e in x).most_common()), "n_elements": hist(map(len, els)), "space_group": hist(sg, 230)}
    els, sites, primitive, sg, sg001, anon, proto = zip(*rows)
    return {"n": len(rows), "elements": dict(Counter(e for x in els for e in x).most_common()), "sites": hist(sites), "sites_primitive": hist(primitive), "n_elements": hist(map(len, els)), "space_group": hist(sg, 230), "space_group_001": hist(sg001, 230), "formula_types": dict(Counter(anon).most_common()), "prototypes": dict(Counter(x for x in proto if x).most_common())}


def main():
    import pandas as pd

    out = {"_comment": "The MP-20 (CDVAE) and Alex-MP-20 (MatterGen) train splits, binned by build_training_sets.py."}
    with ProcessPoolExecutor() as pool:
        for name, path in zip(SETS, sys.argv[1:]):
            out[name] = binned(list(pool.map(labels, pd.read_csv(path, usecols=["cif"]).cif, chunksize=256)))
            print(f"{name}: {out[name]['n']:,} structures")
        drift = {SETS[name]: {k: v[k] for k in DRIFT_KEYS} for name, v in out.items() if name in SETS}
        drift["lemat-bulk"] = lemat_bulk(pool)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    comment = "Training sets drift compares a run with, by build_training_sets.py: structures, structures per element, and per number of elements and space group at 0.1 Å."
    DRIFT.write_text(json.dumps({"_comment": comment, **drift}) + "\n")


if __name__ == "__main__":
    main()
