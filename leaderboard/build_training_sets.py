# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas>=2", "pymatgen>=2024.1", "spglib>=2.5"]
# ///
"""Build training_sets.json: the MP-20 and Alex-MP-20 train splits, binned as the statistics page bins a run.

Per structure: the elements it contains, its sites in the cell and in the primitive cell, its distinct elements, and its space group at 0.1 and 0.01 Å with
``Structure.get_space_group_info``, the call the evaluator labels submitted structures with, plus its anonymous formula
and Wyckoff prototype, labelled by the build's own ``prototype``. Inputs are the public
train splits, MP-20 from CDVAE (``data/mp_20/train.csv``) and Alex-MP-20 from MatterGen (``datasets/alex_mp_20.zip``).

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
SETS = ["MP-20", "Alex-MP-20"]  # the board's group names, in the order of the paths given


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


def binned(rows):
    """Structures per element, and counts of each value k at index k - 1 for sites, elements and space groups."""
    def hist(xs, size=None):
        k = Counter(x for x in xs if x is not None)
        return [k.get(v, 0) for v in range(1, (size or max(k)) + 1)]

    els, sites, primitive, sg, sg001, anon, proto = zip(*rows)
    return {"n": len(rows), "elements": dict(Counter(e for x in els for e in x).most_common()), "sites": hist(sites), "sites_primitive": hist(primitive), "n_elements": hist(map(len, els)), "space_group": hist(sg, 230), "space_group_001": hist(sg001, 230), "formula_types": dict(Counter(anon).most_common()), "prototypes": dict(Counter(x for x in proto if x).most_common())}


def main():
    import pandas as pd

    out = {"_comment": "The MP-20 (CDVAE) and Alex-MP-20 (MatterGen) train splits, binned by build_training_sets.py."}
    with ProcessPoolExecutor() as pool:
        for name, path in zip(SETS, sys.argv[1:]):
            out[name] = binned(list(pool.map(labels, pd.read_csv(path, usecols=["cif"]).cif, chunksize=256)))
            print(f"{name}: {out[name]['n']:,} structures")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
