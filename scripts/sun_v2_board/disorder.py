"""Disorder-aware novelty and a parent-compound test on the board's protocol-v2 runs, from the geometry package.

Candidates: structures that get SUN v2 credit (relaxed unique, relaxed novel, all three relaxations
valid) with mean relaxed E_hull <= 0.1 eV/atom.
For each, on the UMA-relaxed structure:
- known_mg: MatterGen's disorder-aware match against same-formula LeMat-Bulk entries (sv.matches_known);
- parent: collapse each substitution group (MatterGen's rule) onto one of its elements; the formula of the
  first collapsed structure that matches (sv.ORDERED) a LeMat-Bulk entry of that formula, i.e. the
  structure is a known compound with interchangeable elements decorated onto its sites. Without
  attempt_supercell the matcher needs equal site counts after its primitive/Niggli reduction, so
  references are reduced once and only those with the collapsed structure's site count are fitted;
- vpa: volume per atom (A^3).

python disorder.py BOARD_DIR PACKAGE_DIR STUDY_OUT disorder.parquet   (STUDY_OUT: sun_study.py's output with the
LeMat-Bulk index; an existing disorder.parquet is extended, not recomputed)
"""

import itertools
import multiprocessing as mp
import signal
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common import board_runs, energies, sv, unique_novel
from pymatgen.core import Structure

# isort: split
import sun_study as ss  # importable once common has set sys.path

B, PKG, STUDY, OUT = map(Path, sys.argv[1:5])
ECUT, TIMEOUT, MAXTRY = 0.1, 120, 24


def collapsed(s):
    """(formula, structure) for every way of collapsing each substitution group onto one member that changes the formula."""
    groups = [
        sorted(g) for g in sv.substitution_groups(s.composition.elements) if len(g) > 1
    ]
    out = []
    for reps in itertools.islice(itertools.product(*groups), MAXTRY):
        c = s.copy()
        c.replace_species(
            {el: rep for g, rep in zip(groups, reps) for el in g if el != rep}
        )
        if c.composition.reduced_formula != s.composition.reduced_formula:
            out.append((c.composition.reduced_formula, c))
    return out


def load(d):
    return Structure(d["lattice"], d["species"], d["frac_coords"])


def reduce(s):
    """The matcher's own primitive + Niggli reduction, as a compact dict. Arrays, so forked workers that
    read the shared references do not copy their pages (refcounts touch only the array headers)."""
    r = sv.ORDERED._get_reduced_structure(s, True, True)
    return len(r), {
        "lattice": r.lattice.matrix,
        "species": tuple(str(x) for x in r.species),
        "frac_coords": r.frac_coords,
    }


def needs(item):
    warnings.filterwarnings("ignore")
    s = load(item[1])
    return s.composition.reduced_formula, {f for f, _ in collapsed(s)}


def reduce_ref(d):
    warnings.filterwarnings("ignore")
    try:
        return reduce(
            Structure(
                d["lattice_vectors"],
                d["species_at_sites"],
                d["cartesian_site_positions"],
                coords_are_cartesian=True,
            )
        )
    except Exception:  # noqa: BLE001 - an unreadable reference is skipped
        return 0, None


SAME, PARENT, CACHE = (
    {},
    {},
    {},
)  # formula -> LeMat-Bulk dicts; formula -> [(sites, reduced dict)]; per-worker Structures


def same_refs(f):
    if f not in CACHE:
        CACHE[f] = [
            Structure(
                d["lattice_vectors"],
                d["species_at_sites"],
                d["cartesian_site_positions"],
                coords_are_cartesian=True,
            )
            for d in SAME.get(f, [])
        ]
    return CACHE[f]


def parent_refs(f, n):
    if (f, n) not in CACHE:
        CACHE[f, n] = [load(d) for m, d in PARENT.get(f, []) if m == n]
    return CACHE[f, n]


def fit_reduced(a, b):
    try:
        return sv.ORDERED.fit(a, b, skip_structure_reduction=True)
    except TimeoutError:
        raise
    except Exception:  # noqa: BLE001 - a matcher failure counts as no match
        return False


def alarm(*_):
    raise TimeoutError


def check(item):
    warnings.filterwarnings("ignore")
    key, d = item
    s = load(d)
    row = {
        "key": key,
        "vpa": s.volume / len(s),
        "known_mg": None,
        "parent": None,
        "timeout": False,
    }
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(TIMEOUT)
    try:
        f = s.composition.reduced_formula
        row["known_mg"] = (
            bool(same_refs(f)) and sv.matches_known(s, same_refs(f)) is not None
        )
        for pf, c in collapsed(s):
            if PARENT.get(pf):
                n, rc = reduce(c)
                if any(fit_reduced(load(rc), r) for r in parent_refs(pf, n)):
                    row["parent"] = pf
                    break
    except TimeoutError:
        row["timeout"] = True
    finally:
        signal.alarm(0)
    return row


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    items = []
    for _, r, sid in board_runs(B):
        t = pq.read_table(PKG / "per_attempt" / f"{sid}.parquet").to_pandas()
        erel = energies(t)[1]
        cand = set(
            t["attempt_index"][unique_novel(t) & (erel <= ECUT)]
        )  # erel is inf unless all three relaxations are valid
        rel = pq.read_table(
            PKG / "relaxed" / f"{sid}.relaxed_structures.parquet"
        ).to_pandas()
        rel = rel[rel["attempt_index"].isin(cand)]
        rel = (
            rel.assign(o=rel["model"].map({"uma": 0, "orb": 1, "mace": 2}))
            .sort_values("o")
            .drop_duplicates("attempt_index")
        )
        items += [
            (
                (sid, int(a)),
                {
                    "lattice": np.stack(L).tolist(),
                    "species": list(sp),
                    "frac_coords": np.stack(fc).tolist(),
                },
            )
            for a, L, sp, fc in zip(
                rel["attempt_index"], rel["lattice"], rel["species"], rel["frac_coords"]
            )
        ]
        print(sid, len(cand), "candidates", flush=True)
    done = (
        pd.read_parquet(OUT)
        if OUT.exists()
        else pd.DataFrame(columns=["set", "attempt_index"])
    )
    have = set(zip(done["set"], done["attempt_index"]))
    items = [x for x in items if x[0] not in have]
    if not items:
        print(f"{OUT} already covers every candidate")
        sys.exit()
    with mp.get_context("fork").Pool(20) as pool:
        need = pool.map(needs, items, chunksize=16)
    same, parents = {f for f, _ in need}, set().union(*(ks for _, ks in need))
    raw = ss.reference_structures(STUDY, same | parents)
    SAME.update((f, raw[f]) for f in same if f in raw)
    pairs = [(f, d) for f in parents for d in raw.get(f, [])]
    with mp.get_context("fork").Pool(20) as pool:
        for (f, _), r in zip(
            pairs, pool.imap(reduce_ref, [d for _, d in pairs], chunksize=64)
        ):
            PARENT.setdefault(f, []).append(r)
    del raw, pairs
    print(
        len(items),
        "structures;",
        len(same),
        "formulas with",
        sum(map(len, SAME.values())),
        "references;",
        len(parents),
        "parent formulas with",
        sum(map(len, PARENT.values())),
        "reduced references",
        flush=True,
    )
    items.sort(
        key=lambda x: -len(x[1]["species"])
    )  # big cells first so the pool's tail is short
    rows = []
    with mp.get_context("fork").Pool(20) as pool:
        for k, row in enumerate(pool.imap_unordered(check, items, chunksize=4)):
            rows.append(row)
            if k % 2000 == 0:
                print(k, flush=True)
    df = pd.DataFrame(rows)
    df[["set", "attempt_index"]] = pd.DataFrame(df.pop("key").tolist(), index=df.index)
    df = pd.concat([done, df], ignore_index=True)
    df.to_parquet(OUT)
    print(
        df.groupby("set")[["known_mg", "timeout"]].mean().round(3),
        "\nparent share",
        df["parent"].notna().mean(),
    )
