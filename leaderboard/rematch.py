# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.30", "numpy", "pandas>=2", "pyarrow>=15", "pymatgen==2025.6.14", "scipy", "spglib>=2.5"]
# ///
"""Re-score stored protocol v2 runs with the evaluator's disorder-aware matcher.

    uv run --script leaderboard/rematch.py [RUN ...]

The stored runs were scored with the ordinary matcher, where two orderings of the same interchangeable elements
are two materials. This finds the matches that only appear once those elements share their sites
(``same_material`` in src/lemat_genbench/metrics/sun_variants.py): each structure against the LeMat-Bulk entries of
its formula and against the rest of its run, as submitted and in each energy model's relaxed cell. Those structures
lose novelty or uniqueness, and the counts are taken again; energies and every other field stay as stored.

Writes local/rematched/<submission_id>/ (the run's files with the new flags and counts), which build_data.py
uses in place of the stored run. Every run first has to give back its stored counts with the ordinary matcher.
"""

import gc
import json
import math
import re
import shutil
import sys
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from build_data import (
    BUNDLES,
    ENERGY_MODELS,
    JOBS,
    REMATCHED,
    V2_REPO,
    package_geometry,
)
from huggingface_hub import snapshot_download
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/lemat_genbench/metrics"))
import sun_variants as sv

BULK, BULK_REVISION = "LeMaterial/LeMat-Bulk", "0dc17eea904b860ad7288141e9870f67f8e6bb2c"  # the scorer's revision
VIEWS = ("raw", *ENERGY_MODELS)
REFERENCES = {}  # formula -> [(immutable_id, lattice, species, cartesian positions)], shared with the forked workers


def formula(species):
    """The reduced formula as LeMat-Bulk writes it: elements in alphabetical order."""
    counts = Counter(species)
    d = math.gcd(*counts.values())
    return "".join(f"{el}{n // d if n > d else ''}" for el, n in sorted(counts.items()))


def has_disorder(f):
    """Whether some elements of the formula can share sites; without any, only the ordinary matcher applies."""
    return bool(sv.substitution_groups(re.findall(r"[A-Z][a-z]?", f)))


def load_references(formulas):
    root = Path(snapshot_download(BULK, repo_type="dataset", revision=BULK_REVISION, allow_patterns=["compatible_pbe/*"]))
    for path in sorted((root / "compatible_pbe").glob("*.parquet")):
        names = pq.read_table(path, columns=["chemical_formula_reduced"])[0].to_pylist()
        rows = [i for i, f in enumerate(names) if f in formulas]
        t = pq.read_table(path, columns=["immutable_id", "lattice_vectors", "species_at_sites", "cartesian_site_positions"]).take(rows).to_pydict()
        for i, *cell in zip(rows, *t.values()):
            REFERENCES.setdefault(names[i], []).append((cell[0], np.array(cell[1]), cell[2], np.array(cell[3])))


def match_formula(task):
    """For the structures of one formula in one view, [(attempt, lattice, species, frac_coords, novel)] in attempt
    order: the LeMat-Bulk entry each novel one matches once disordered, and the matching pairs of either kind."""
    warnings.filterwarnings("ignore")
    f, view, cells = task
    structures = {a: Structure(np.reshape(cell, (3, 3)), sp, np.reshape(x, (-1, 3))) for a, cell, sp, x, _ in cells}
    mixed = {a: sv.disorder(s) for a, s in structures.items()} if has_disorder(f) else {}
    references = [(i, Structure(cell, sp, x, coords_are_cartesian=True)) for i, cell, sp, x in REFERENCES.get(f, ())] if mixed else []
    known = {}
    for a, *_, novel in cells:
        if novel and mixed:
            match = next((i for i, r in references if sv.DISORDERED.fit(mixed[a], r)), None)
            if match:
                known[a] = match
    ordered, disordered = [], []
    for a, b in combinations(structures, 2):
        if sv.ORDERED.fit(structures[a], structures[b]):
            ordered.append((a, b))
        elif mixed and sv.DISORDERED.fit(mixed[b], structures[a]):
            disordered.append((a, b))
    return view, known, ordered, disordered


def flag(df, column):
    return df[column].fillna(False).to_numpy(bool)


def unique_among(members, pairs, keep="first"):
    """Members that match no earlier member (no later one for keep="last")."""
    out = members.copy()
    for a, b in pairs:
        if members[a] and members[b]:
            out[b if keep == "first" else a] = False
    return out


def score(df, known, pairs):
    """The flags and counts the scorer derives from novelty and uniqueness, given the structures that are known after
    all ({view: {attempt: entry}}) and each view's matching pairs. Same rules as the scorer's."""
    n = len(df)
    flags, counts = {}, {}
    no = {view: ~df.attempt_index.isin(known[view]).to_numpy() for view in VIEWS}
    novel = flags["novel"] = flag(df, "novel") & no["raw"]
    e = df.e_above_hull_mean.to_numpy(float)
    flags["unique"] = unique_among(flag(df, "valid"), pairs["raw"], keep="last")
    # The submitted structures' SUN removes duplicates once, the older count within the stable and the metastable ones.
    first = unique_among(np.isfinite(e), pairs["raw"]) & novel & df.raw_reason.isna().to_numpy()
    windows = {"sun": ("stable", e <= 0), "msun": ("metastable", (e > 0) & (e <= 0.1))}
    for k, (window, inside) in windows.items():
        flags[f"raw_{k}"] = first & inside
        alone = unique_among(inside, pairs["raw"])
        flags[k] = alone & novel
        counts[f"sun_unique_in_{window}_count"] = int(alone.sum())
    flags["raw_metasun"] = flags["raw_sun"] | flags["raw_msun"]
    flags["metasun"] = unique_among(e <= 0.1, pairs["raw"]) & novel
    for m in ENERGY_MODELS:
        e = df[f"relaxed_e_above_hull_{m}"].to_numpy(float)
        flags[f"relaxed_unique_{m}"] = unique_among(flag(df, f"relaxed_valid_{m}"), pairs[m])
        flags[f"relaxed_novel_{m}"] = flag(df, f"relaxed_novel_{m}") & novel & no[m]
        found = flags[f"relaxed_unique_{m}"] & flags[f"relaxed_novel_{m}"] & df[f"relaxed_reason_{m}"].isna().to_numpy()
        flags[f"relaxed_sun_{m}"], flags[f"relaxed_msun_{m}"] = found & (e <= 0), found & (e > 0) & (e <= 0.1)
        flags[f"relaxed_metasun_{m}"] = found & (e <= 0.1)
    counts |= {"novelty_count": int(novel.sum()), "uniqueness_count": int(flags["unique"].sum())}
    counts |= {f"{k}_count": int(flags[k].sum()) for p in ("", "raw_") for k in (f"{p}sun", f"{p}msun", f"{p}metasun")}
    for k, field in {"unique": "uniqueness_ratio", "novel": "novelty_ratio", "sun": "sun_rate", "msun": "msun_rate", "metasun": "metasun_rate"}.items():
        per = {m: int(flags[f"relaxed_{k}_{m}"].sum()) for m in ENERGY_MODELS}
        stem = f"relaxed_{field.rsplit('_', 1)[0]}_count"
        counts |= {f"{stem}_{m}": c for m, c in per.items()} | {f"relaxed_{field}_{m}": c / n for m, c in per.items()}
        counts[f"relaxed_{field}"] = sum(per.values()) / len(per) / n
    return flags, counts


def rescore(sub, known, ordered, disordered):
    """Write one run's files with the new flags and counts."""
    folder, summary = sub["folder"], json.loads((sub["folder"] / "summary.json").read_text())
    df = pd.read_parquet(folder / "structures.parquet").sort_values("attempt_index", ignore_index=True)
    none = {v: {} for v in VIEWS}
    flags, counts = score(df, none, ordered)
    wrong = {k: (c, summary[k]) for k, c in counts.items() if summary.get(k) is not None and abs(c - summary[k]) > 1e-9}
    wrong |= {k: int((f != flag(df, k)).sum()) for k, f in flags.items() if k in df and (f != flag(df, k)).any()}
    print(f"{sub['submission_id']}: ordinary matcher {'gives the stored counts' if not wrong else f'differs from the stored ones: {wrong}'}")
    flags, counts = score(df, known, {v: ordered[v] + disordered[v] for v in VIEWS})
    for k, f in flags.items():
        if k in df:
            df[k] = df[k].where(df[k].isna(), f)
    for k in ("unique", "novel", "sun", "msun", "metasun"):
        if f"relaxed_{k}_fraction" in df:
            df[f"relaxed_{k}_fraction"] = np.mean([flags[f"relaxed_{k}_{m}"] for m in ENERGY_MODELS], axis=0)
    for v in VIEWS:
        df[f"disordered_match_{v}"] = df.attempt_index.map(known[v])
    old = {k: summary.get(k) for k in counts}
    summary.update({k: c for k, c in counts.items() if k in summary})
    for field, count, total in (("novelty_ratio", "novelty_count", "novelty_n_evaluated"), ("uniqueness_ratio", "uniqueness_count", "uniqueness_n_evaluated"), *((f"raw_{k}_rate", f"raw_{k}_count", "n_attempts") for k in ("sun", "msun", "metasun")), *((f"{k}_rate", f"{k}_count", "sun_n_evaluated") for k in ("sun", "msun", "metasun")), *((f"sun_unique_in_{w}_rate", f"sun_unique_in_{w}_count", f"sun_{w}_count") for w in ("stable", "metastable"))):
        if summary.get(field) is not None and summary.get(total):
            summary[field] = summary[count] / summary[total]
    if summary.get("sun_plus_msun_rate") is not None:
        summary["sun_plus_msun_rate"] = summary["sun_rate"] + summary["msun_rate"]
    if "uniqueness_duplicate_count" in summary:
        summary["uniqueness_duplicate_count"] = summary["uniqueness_n_evaluated"] - summary["uniqueness_count"]
    # Spreads between blocks of attempts and between energy models are not taken again, so the old ones go.
    summary = {k: v for k, v in summary.items() if k != "relaxed_hit_agreement" and not (k.startswith("block") and re.search("novel|uniq|sun", k))}
    out = REMATCHED / sub["submission_id"]
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "structures.parquet")
    (out / "summary.json").write_text(json.dumps(summary))
    for name in ("run.json", "sample_size_curves.json"):
        if (folder / name).exists():
            shutil.copyfile(folder / name, out / name)
    pd.DataFrame([(v, a, b, kind) for kind, p in (("ordinary", ordered), ("disordered", disordered)) for v in VIEWS for a, b in p[v]], columns=["view", "attempt_a", "attempt_b", "match"]).to_parquet(out / "pairs.parquet")
    n = len(df)

    def both(c, p):
        return 100 * ((c[f"{p}sun_rate"] or 0) + (c[f"{p}msun_rate"] or 0)) if p == "relaxed_" else 100 * (c["raw_sun_count"] + c["raw_msun_count"]) / n

    print(f"    (m)SUN relaxed {both(old, 'relaxed_'):.2f} -> {both(counts, 'relaxed_'):.2f}, raw {both(old, 'raw_'):.2f} -> {both(counts, 'raw_'):.2f}", flush=True)


def tasks(sub):
    df = pd.read_parquet(sub["folder"] / "structures.parquet").sort_values("attempt_index", ignore_index=True)
    if "lattice" not in df:
        package_geometry(df, sub["folder"].name)
    for view in VIEWS:
        p = "" if view == "raw" else "relaxed_"
        s = "" if view == "raw" else f"_{view}"
        groups = defaultdict(list)
        # A relaxed structure is novel only when the submitted one is, which is checked in the raw view.
        for a, ok, lattice, species, frac, novel in zip(df.attempt_index, flag(df, f"{p}valid{s}"), df[f"{p}lattice{s}"], df.species, df[f"{p}frac_coords{s}"], flag(df, f"{p}novel{s}")):
            if ok:
                groups[formula(species)].append((a, np.asarray(lattice, float), list(species), np.asarray(frac, float), novel))
        for f, cells in groups.items():
            if len(cells) > 1 or (cells[0][-1] and has_disorder(f)):
                yield f, view, cells


def main():
    root = Path(snapshot_download(V2_REPO, repo_type="space", allow_patterns=["data/index.json", "data/*/summary.json", "data/*/run.json", "data/*/sample_size_curves.json", "data/*/structures.parquet"])) / "data"
    folders = {s["submission_id"]: root / s["path"] for s in json.loads((root / "index.json").read_text())["submissions"]}
    folders |= {p.name: p for p in sorted(BUNDLES.iterdir())}
    runs = [{"submission_id": i, "folder": p} for i, p in folders.items() if not sys.argv[1:] or i in sys.argv[1:]]
    work = {r["submission_id"]: list(tasks(r)) for r in runs}
    need = {f for ts in work.values() for f, _, cells in ts if any(c[-1] for c in cells) and has_disorder(f)}
    load_references(need)
    print(f"{len(runs)} runs, {sum(map(len, work.values()))} groups of one formula, {sum(map(len, REFERENCES.values()))} LeMat-Bulk entries of {len(REFERENCES)} of the {len(need)} formulas", flush=True)
    gc.freeze()
    with get_context("fork").Pool(JOBS) as pool:
        for sub in runs:
            known, ordered, disordered = ({v: {} for v in VIEWS}, {v: [] for v in VIEWS}, {v: [] for v in VIEWS})
            for view, k, o, d in pool.imap_unordered(match_formula, work[sub["submission_id"]], chunksize=8):
                known[view] |= k
                ordered[view] += o
                disordered[view] += d
            rescore(sub, known, ordered, disordered)


if __name__ == "__main__":
    main()
