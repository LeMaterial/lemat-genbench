"""Rescore scored runs with the SUN variants in ``lemat_genbench.metrics.sun_variants``.

Needs no MLIP: it reuses the energies and relaxed structures in each job's
``structures.jsonl.gz`` and the LeMat-Bulk / LeMat-Bulk-MLIP-Hull parquets.

    python scripts/sun_study.py index OUT            # label LeMat-Bulk (formula, space group, Wyckoff template)
    python scripts/sun_study.py features OUT JOB...  # per-structure matches and labels of each run
    python scripts/sun_study.py score OUT            # every variant for every featured run -> OUT/scores.json
"""

import csv
import gzip
import json
import sys
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from pymatgen.core import Composition, Element, Structure
from scipy.stats import kendalltau, spearmanr

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src" / "lemat_genbench" / "metrics")
)
import sun_variants as sv

STRUCTURE = ["species_at_sites", "lattice_vectors", "cartesian_site_positions"]
Z = {}


def lematbulk():
    root = snapshot_download(
        "LeMaterial/LeMat-Bulk",
        repo_type="dataset",
        allow_patterns=["compatible_pbe/*"],
    )
    return sorted((Path(root) / "compatible_pbe").glob("*.parquet"))


def number(symbol):
    if symbol not in Z:
        Z[symbol] = Element(symbol).Z
    return Z[symbol]


def label_file(args):
    path, out = args
    if out.exists():
        return out
    f = pq.ParquetFile(path)
    cols = {
        k: []
        for k in (
            "immutable_id",
            "formula",
            "chemsys",
            "sg",
            "template",
            "prototype",
            "fingerprint",
        )
    }
    for rg in range(f.num_row_groups):
        t = f.read_row_group(
            rg, columns=["immutable_id", "entalpic_fingerprint"] + STRUCTURE
        ).to_pydict()
        for i, sp in enumerate(t["species_at_sites"]):
            lat = np.array(t["lattice_vectors"][i])
            frac = np.array(t["cartesian_site_positions"][i]) @ np.linalg.inv(lat)
            sg, template, prototype = sv.symmetry_labels(
                lat, frac, [number(s) for s in sp]
            )
            cols["immutable_id"].append(t["immutable_id"][i])
            cols["formula"].append(Composition(Counter(sp)).reduced_formula)
            cols["chemsys"].append("-".join(sorted(set(sp))))
            cols["sg"].append(sg)
            cols["template"].append(template)
            cols["prototype"].append(prototype)
            cols["fingerprint"].append(t["entalpic_fingerprint"][i])
    pq.write_table(pa.table(cols), out)
    return out


def index(out, workers=12):
    (out / "lematbulk_index").mkdir(parents=True, exist_ok=True)
    tasks = [(p, out / "lematbulk_index" / p.name) for p in lematbulk()]
    with Pool(workers) as pool:
        for done in pool.imap_unordered(label_file, tasks):
            print("labelled", done.name, flush=True)


def records(job_dir):
    """Every submitted structure; unreadable ones have no properties and count as invalid."""
    with gzip.open(job_dir / "structures.jsonl.gz", "rt") as f:
        recs = [json.loads(line) for line in f]
    for r in recs:
        r.setdefault("properties", {})
        r.setdefault("metrics", {})
    return recs


def relaxed_structure(props):
    """UMA-relaxed structure, else the first other MLIP's."""
    for m in ("uma", "orb", "mace"):
        if props.get(f"relaxed_structure_{m}"):
            return props[f"relaxed_structure_{m}"]
    return None


def reference_structures(out, formulas):
    """LeMat-Bulk structures with one of ``formulas``, as plain dicts, by reduced formula."""
    refs = defaultdict(list)
    for path in lematbulk():
        f = pq.read_table(out / "lematbulk_index" / path.name, columns=["formula"])[
            "formula"
        ].to_numpy(zero_copy_only=False)
        # np.isin on object arrays is O(n·m)
        rows = np.flatnonzero([x in formulas for x in f])
        if rows.size:
            t = pq.read_table(path, columns=STRUCTURE).take(rows).to_pydict()
            for k, row in enumerate(rows):
                refs[f[row]].append({c: t[c][k] for c in STRUCTURE})
    return refs


def fit(matcher, a, b):
    try:
        return matcher.fit(a, b)
    except Exception:  # noqa: BLE001 - the matcher fails on degenerate lattices; count as no match
        return False


def match_formula(task):
    """Novelty against LeMat-Bulk and duplicates within each run, for one reduced formula.

    ``u``/``r`` = unrelaxed/relaxed. ``novel_*`` uses the benchmark's matcher; ``known_mg_r`` is
    MatterGen's disorder-aware match of the relaxed structure (ordered, then interchangeable
    elements on mixed sites)."""
    warnings.filterwarnings("ignore")
    ref_dicts, items = task
    refs = [
        Structure(
            d["lattice_vectors"],
            d["species_at_sites"],
            d["cartesian_site_positions"],
            coords_are_cartesian=True,
        )
        for d in ref_dicts
    ]
    out, seen = [], defaultdict(list)
    for job, i, u, r in items:
        u, r = sv.as_structure(u), r and sv.as_structure(r)
        row = {
            "job": job,
            "i": i,
            "novel_u": not any(fit(sv.BENCHMARK, u, x) for x in refs),
            "novel_r": None,
            "known_mg_r": None,
            "dup_u": [],
            "dup_r": [],
        }
        if r is not None:
            row["novel_r"] = not any(fit(sv.BENCHMARK, r, x) for x in refs)
            row["known_mg_r"] = sv.matches_known(r, refs) is not None if refs else False
        for j, uj, rj in seen[job]:
            if fit(sv.BENCHMARK, u, uj):
                row["dup_u"].append(j)
            if r is not None and rj is not None and fit(sv.BENCHMARK, r, rj):
                row["dup_r"].append(j)
        seen[job].append((i, u, r))
        out.append(row)
    return out


def features(out, jobs, workers=12):
    """Per valid structure: matches (novelty, duplicates) and symmetry labels, one parquet per job."""
    dest = out / "features"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [
        Path(j)
        for j in jobs
        if (Path(j) / "structures.jsonl.gz").exists()
        and not (dest / f"{Path(j).name}.parquet").exists()
    ]
    by_formula, labels = defaultdict(list), {}
    for job in jobs:
        for i, rec in enumerate(records(job)):
            if rec["properties"].get("overall_valid"):
                u, r = rec["input"], relaxed_structure(rec["properties"])
                by_formula[sv.as_structure(u).composition.reduced_formula].append(
                    (job.name, i, u, r)
                )
                s = sv.as_structure(r) if r else None
                labels[job.name, i] = sv.structure_labels(sv.as_structure(u))[:1] + (
                    sv.structure_labels(s) if s else (0, "", "")
                )
    print(
        f"{len(jobs)} jobs, {sum(map(len, by_formula.values()))} valid structures, {len(by_formula)} formulas",
        flush=True,
    )
    refs = reference_structures(out, set(by_formula))
    print(
        f"{sum(map(len, refs.values()))} same-formula references for {len(refs)} formulas",
        flush=True,
    )
    tasks = sorted(
        ((refs.get(f, []), items) for f, items in by_formula.items()),
        key=lambda t: -len(t[0]) * len(t[1]),
    )
    rows = defaultdict(list)
    with Pool(workers) as pool:
        for k, part in enumerate(pool.imap_unordered(match_formula, tasks)):
            for row in part:
                row["sg_u"], row["sg_r"], row["template_r"], row["prototype_r"] = (
                    labels[row["job"], row["i"]]
                )
                rows[row.pop("job")].append(row)
            if k % 500 == 0:
                print(f"matched {k}/{len(tasks)} formulas", flush=True)
    for job, part in rows.items():
        pq.write_table(
            pa.Table.from_pylist(sorted(part, key=lambda r: r["i"])),
            dest / f"{job}.parquet",
        )
        print("featurized", job, len(part), flush=True)


HULL_SPLITS = {"orb": "orb_conserv_inf", "mace": "mace_mp", "uma": "uma"}
DISCOVERY_TOL = (
    1e-6  # eV/atom; exact duplicates sit at 0 up to float noise on the discovery hull
)


RELAXED = "sun-relax-jobs"  # sun_study_relax.py results, one relax-<mlip>/relaxed.jsonl per MLIP


def relaxed_energies(out):
    """{mlip: {row id: row}} from sun_study_relax.py, or None until every MLIP's file is in."""
    files = {m: out / RELAXED / f"relax-{m}" / "relaxed.jsonl" for m in sv.MLIPS}
    if not all(f.exists() for f in files.values()):
        return None
    return {
        m: {r["id"]: r for r in map(json.loads, f.open()) if "error" not in r}
        for m, f in files.items()
    }


def gain(row, steps):
    """Energy a sun_study_relax.py row lost over ``steps`` steps (<= 0), or 0 without one."""
    return min(0.0, row[f"e_{steps}"] - row["e_0"]) if row and f"e_{steps}" in row else 0.0


def hulls(relaxed=None, steps=50):
    """Each MLIP's reference hull, from its energies at the DFT geometry.

    With ``relaxed`` (from relaxed_energies), each reference relaxed by sun_study_relax.py is lowered
    by what ``steps`` relaxation steps gained. Only the gain is used: the relaxation's calculator need
    not reproduce the dataset's energy at the DFT geometry.
    """
    out = {}
    for m, split in HULL_SPLITS.items():
        path = hf_hub_download(
            "LeMaterial/LeMat-Bulk-MLIP-Hull",
            f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset",
        )
        t = pq.read_table(
            path, columns=["immutable_id", "species_at_sites", "energy"]
        ).to_pydict()
        energy = t["energy"]
        if relaxed:
            r = relaxed[m]
            energy = [
                e + gain(r.get("ref:" + i), steps)
                for i, e in zip(t["immutable_id"], energy)
            ]
        out[m] = sv.Hull(t["species_at_sites"], energy)
    return out


def table(job_dir, feat, hull, relaxed=None, relaxed_hulls=None):
    """Per-structure arrays over every submitted structure (invalid ones never count)."""
    recs = records(job_dir)
    n, f = len(recs), {r["i"]: r for r in feat}
    valid = np.array([i in f for i in range(n)])

    def get(k, default=None):
        return [f[i][k] if i in f else default for i in range(n)]

    def prop(k):
        return np.array(
            [
                np.nan if r["properties"].get(k) is None else r["properties"][k]
                for r in recs
            ],
            float,
        )

    comps = [
        Composition(Counter(r["input"]["species"])) if valid[i] else None
        for i, r in enumerate(recs)
    ]
    t = {
        "n": n,
        "valid": valid,
        "formula": [c and c.reduced_formula for c in comps],
        "chemsys": [c and c.chemical_system for c in comps],
        "n_el": np.array([len(c.elements) if c else 0 for c in comps]),
        "novel_rec": valid
        & np.array([r["metrics"].get("novelty.novelty.novelty") == 1 for r in recs]),
        "sun_rec": np.array(
            [r["metrics"].get("sun.sun.sun.sun_indices") == 1 for r in recs]
        ),
        "novel_u": valid & np.array(get("novel_u", False), bool),
        "novel_r": valid & np.array(get("novel_r", False), bool),
        "known_mg_r": np.array(get("known_mg_r", False), bool),
        "dup_u": dict(zip(range(n), get("dup_u", []))),
        "dup_r": dict(zip(range(n), get("dup_r", []))),
        "sg_r": np.array(get("sg_r", 0)),
        "template_r": get("template_r", ""),
        "prototype_r": get("prototype_r", ""),
        "e_u": np.array([prop(f"e_above_hull_{m}") for m in sv.MLIPS]).T,
        "e_r": np.array([prop(f"relaxed_e_above_hull_{m}") for m in sv.MLIPS]).T,
        "e_u_mean": np.where(valid, prop("e_above_hull_mean"), np.nan),
        "e_r_mean": np.where(valid, prop("relaxed_e_above_hull_mean"), np.nan),
    }
    t["density"] = np.array(
        [hull["uma"].density(c.chemical_system.split("-")) if c else 0 for c in comps]
    )
    # SUN v2's uniqueness uses its novelty check (sv.matches_known) within the run, lowest energy
    # first, so each set of orderings of one lattice counts its best member once.
    t["dup_v2"] = {i: list(t["dup_r"].get(i, [])) for i in range(n)}
    keep = [
        (i, sv.as_structure(r))
        for i in np.argsort(t["e_r_mean"], kind="stable")
        if valid[i] and (r := relaxed_structure(recs[i]["properties"]))
    ]
    for (i, _), j in zip(keep, sv.duplicates([s for _, s in keep])):
        if j is not None:
            t["dup_v2"][i].append(keep[j][0])
    # Did relaxation keep the structure the model generated, or replace it?
    t["kept_r"] = np.zeros(n, bool)
    for i in np.flatnonzero(valid & (t["e_r_mean"] <= 0)):
        r = relaxed_structure(recs[i]["properties"])
        t["kept_r"][i] = r is not None and fit(
            sv.BENCHMARK, sv.as_structure(recs[i]["input"]), sv.as_structure(r)
        )
    # Discovery hull: each relaxed entry against the references and the run's other entries. It can
    # only raise E_hull, so only structures within 0.1 eV/atom (or stable on two MLIPs) need it.
    near = valid & ((t["e_r_mean"] <= 0.1) | ((t["e_r"] <= 0).sum(1) >= 2))
    t["e_d"] = (
        np.array(
            [
                hull[m].e_above_hull(
                    comps,
                    prop(f"relaxation_energy_{m}"),
                    with_generated=True,
                    mask=near,
                )
                for m in sv.MLIPS
            ]
        ).T
        - DISCOVERY_TOL
    )
    t["e_d_mean"] = np.nanmean(
        np.where(np.isnan(t["e_d"]).all(1, keepdims=True), np.inf, t["e_d"]), 1
    )
    # Relaxed references can only raise E_hull, and only near-hull candidates that hit the 50-step
    # cap were relaxed further, so structures outside ``near`` stay out of reach of the hull.
    # e_rr: references relaxed for 50 steps, as the candidates are. e_rr150: both sides relaxed
    # for up to 150 steps, as in the v2 protocol.
    if relaxed_hulls:
        for key, steps in (("e_rr", 50), ("e_rr150", 150)):
            e = []
            for m in sv.MLIPS:
                energy = prop(f"relaxation_energy_{m}")
                if steps == 150:
                    energy = energy + [
                        gain(relaxed[m].get(f"cand:{job_dir.name}:{i}"), 100)
                        for i in range(n)
                    ]
                e.append(relaxed_hulls[steps][m].e_above_hull(comps, energy, mask=near))
            t[key] = np.array(e).T
            t[key + "_mean"] = np.full(n, np.inf)
            t[key + "_mean"][near] = np.nanmean(t[key][near], 1)
    return t


def variants(t, ref_templates, ref_prototypes):
    """Indicator (or soft weight) per structure for every SUN variant."""
    sun, meta = sv.sun_mask, lambda e: (e > 0) & (e <= 0.1)
    v = {
        "SUN": sun(t["e_u_mean"] <= 0, t["dup_u"], t["novel_rec"]),
        "MSUN": sun(meta(t["e_u_mean"]), t["dup_u"], t["novel_rec"]),
    }
    v["SUN, matcher recomputed"] = sun(t["e_u_mean"] <= 0, t["dup_u"], t["novel_u"])
    v["SUN, >=2 elements"] = v["SUN"] & (t["n_el"] >= 2)
    v["SUN, dense hull"] = v["SUN"] & (t["density"] >= sv.SPARSE_HULL)
    v["SUN, 2/3 MLIPs"] = sun((t["e_u"] <= 0).sum(1) >= 2, t["dup_u"], t["novel_rec"])
    v["SUN, 3/3 MLIPs"] = sun((t["e_u"] <= 0).all(1), t["dup_u"], t["novel_rec"])
    v["SUN, 10 meV margin"] = sun(t["e_u_mean"] <= -0.01, t["dup_u"], t["novel_rec"])
    v["relaxed SUN"] = rs = sun(t["e_r_mean"] <= 0, t["dup_r"], t["novel_r"])
    v["relaxed MSUN"] = sun(meta(t["e_r_mean"]), t["dup_r"], t["novel_r"])
    v["relaxed SUN, 3/3 MLIPs"] = sun((t["e_r"] <= 0).all(1), t["dup_r"], t["novel_r"])
    v["relaxed SUN, discovery hull"] = sun(t["e_d_mean"] <= 0, t["dup_r"], t["novel_r"])
    v["S.S.U.N. (relaxed, sg > 1)"] = rs & (t["sg_r"] > 1)
    v["relaxed SUN, disorder-aware novel"] = rs & ~t["known_mg_r"]
    # SUN v2: everything on the relaxed structures; stability as the probability of being on the
    # hull given MLIP error; novel and unique also under MatterGen's disorder-aware matcher.
    novel_v2 = t["novel_r"] & ~t["known_mg_r"]

    def v2_soft(e, sigma=sv.SOFT_SIGMA):
        return sun(sv.soft_stability(e, sigma), t["dup_v2"], novel_v2)

    v["SUN v2 (proposed)"] = v2_soft(t["e_r_mean"])
    v["SUN v2, sigma 20 meV"] = v2_soft(t["e_r_mean"], 0.02)
    v["SUN v2, sigma 50 meV"] = v2_soft(t["e_r_mean"], 0.05)
    v["SUN v2, <= 4 elements"] = v["SUN v2 (proposed)"] * (t["n_el"] <= 4)
    v["SUN v2, >= 2 elements"] = v["SUN v2 (proposed)"] * (t["n_el"] >= 2)
    v["SUN v2, plausibility guards"] = v["SUN v2 (proposed)"] * sv.plausible(t["e_r"])
    v["SUN v2, hard cut"] = v2 = sun(t["e_r_mean"] <= 0, t["dup_v2"], novel_v2)
    v["SUN v2 + ½ MSUN v2"] = v2 + 0.5 * (
        sun(meta(t["e_r_mean"]), t["dup_v2"], novel_v2)
    )
    v["SUN v2, still matches input"] = v2 & t["kept_r"]
    no_mace = [sv.MLIPS.index("orb"), sv.MLIPS.index("uma")]
    v["relaxed SUN, ORB+UMA mean"] = sun(
        t["e_r"][:, no_mace].mean(1) <= 0, t["dup_r"], t["novel_r"]
    )
    if "e_rr" in t:
        v["relaxed SUN, relaxed references"] = sun(
            t["e_rr_mean"] <= 0, t["dup_r"], t["novel_r"]
        )
        v["SUN v2, relaxed references"] = v2_soft(t["e_rr_mean"])
        v["SUN v2, hard cut, relaxed references"] = sun(
            t["e_rr_mean"] <= 0, t["dup_v2"], novel_v2
        )
        v["relaxed SUN, 150 steps both sides"] = sun(
            t["e_rr150_mean"] <= 0, t["dup_r"], t["novel_r"]
        )
    v["relaxed SUN, new prototype"] = rs & np.array(
        [p not in ref_prototypes for p in t["prototype_r"]]
    )
    v["relaxed SUN, new template"] = rs & np.array(
        [p not in ref_templates for p in t["template_r"]]
    )
    unique_r = sun(t["valid"], t["dup_r"], np.ones(t["n"], bool))
    v["soft SUN (cS, relaxed)"] = (
        sv.continuous_stability(t["e_r_mean"]) * unique_r * t["novel_r"]
    )
    v["relaxed SUN, all guards"] = sun(
        (t["e_d_mean"] <= 0) & ((t["e_d"] <= 0).sum(1) >= 2),
        t["dup_r"],
        t["novel_r"] & ~t["known_mg_r"],
    ) & (t["sg_r"] > 1)
    return v


def score(out, boot=2000, seed=0):
    runs = json.loads((out / "runs.json").read_text())
    runs = {
        job: info
        for job, info in runs.items()
        if (out / "features" / f"{Path(job).name}.parquet").exists()
    }
    idx = pq.read_table(out / "lematbulk_index", columns=["template", "prototype"])
    ref_templates, ref_prototypes = (
        set(idx["template"].to_pylist()),
        set(idx["prototype"].to_pylist()),
    )
    del idx
    hull = hulls()
    relaxed = relaxed_energies(out)
    relaxed_hulls = relaxed and {s: hulls(relaxed, s) for s in (50, 150)}
    rng = np.random.default_rng(seed)
    result, per_structure, per_structure_x4 = {}, {}, {}
    for job, info in runs.items():
        t = table(
            Path(job),
            pq.read_table(out / "features" / f"{Path(job).name}.parquet").to_pylist(),
            hull,
            relaxed,
            relaxed_hulls,
        )
        v = variants(t, ref_templates, ref_prototypes)
        V = np.array([x.astype(float) for x in v.values()]).T
        w = rng.multinomial(
            t["n"], np.full(t["n"], 1 / t["n"]), size=boot
        )  # bootstrap over submitted structures
        per_structure[info["name"]] = (w @ V) / t["n"]
        # Same structure distribution, 4x the sample: would 10,000 structures resolve more pairs?
        w = rng.multinomial(4 * t["n"], np.full(t["n"], 1 / t["n"]), size=boot)
        per_structure_x4[info["name"]] = (w @ V) / (4 * t["n"])
        rs = v["relaxed SUN"]
        sun = v["SUN"]
        result[info["name"]] = {
            "job": Path(job).name,
            "board": info.get("board"),  # run_name of the leaderboard row, if any
            "ranked": info["ranked"],
            "gaming": info.get("gaming", False),
            "pre_relaxed": info.get("relaxed"),
            "n": t["n"],
            "valid": int(t["valid"].sum()),
            "count": {k: float(x.sum()) for k, x in v.items()},
            "rate": {k: float(x.sum() / t["n"]) for k, x in v.items()},
            "ci": {
                k: np.percentile(
                    per_structure[info["name"]][:, j], [2.5, 97.5]
                ).tolist()
                for j, k in enumerate(v)
            },
            "checks": {
                "record SUN": int(t["sun_rec"].sum()),
                "novelty agreement (recomputed vs record)": float(
                    np.mean(t["novel_u"][t["valid"]] == t["novel_rec"][t["valid"]])
                ),
                "novel (record)": float(t["novel_rec"][t["valid"]].mean()),
                "novel (relaxed)": float(t["novel_r"][t["valid"]].mean()),
            },
            "diagnostics": {
                "SUN kept after relaxation": float(
                    (sun & rs).sum() / max(sun.sum(), 1)
                ),
                "relaxed SUN still matching its input": float(
                    (rs & t["kept_r"]).sum() / max(rs.sum(), 1)
                ),
                "SUN with MLIP sign disagreement": int(
                    ((t["e_u"][sun] <= 0).any(1) & (t["e_u"][sun] > 0).any(1)).sum()
                ),
                "SUN on sparse hull": int(
                    (sun & (t["density"] < sv.SPARSE_HULL)).sum()
                ),
                "SUN within 10 meV/atom of the hull": int(
                    (sun & (t["e_u_mean"] > -0.01)).sum()
                ),
                "SUN with one MLIP only": [
                    int(
                        sv.sun_mask(
                            t["e_u"][:, k] <= 0, t["dup_u"], t["novel_rec"]
                        ).sum()
                    )
                    for k in range(len(sv.MLIPS))
                ],
                "median relaxation gain (eV/atom)": float(
                    np.nanmedian((t["e_u_mean"] - t["e_r_mean"])[t["valid"]])
                ),
                "relaxed SUN in P1": int((rs & (t["sg_r"] == 1)).sum()),
                "relaxed SUN known up to disorder": int((rs & t["known_mg_r"]).sum()),
                "relaxed SUN beaten by own run (discovery hull)": int(
                    (rs & ~(t["e_d_mean"] <= 0)).sum()
                ),
                "relaxed SUN formulas": len(
                    {t["formula"][i] for i in np.flatnonzero(rs)}
                ),
                "relaxed SUN chemical systems": len(
                    {t["chemsys"][i] for i in np.flatnonzero(rs)}
                ),
                "relaxed SUN prototypes": len(
                    {t["prototype_r"][i] for i in np.flatnonzero(rs)}
                ),
                "relaxed SUN, prototype seen in LeMat-Bulk": float(
                    np.mean(
                        [
                            t["prototype_r"][i] in ref_prototypes
                            for i in np.flatnonzero(rs)
                        ]
                    )
                )
                if rs.any()
                else None,
            },
        }
        print(
            f"{info['name']:24} "
            + " ".join(
                f"{k.split(',')[0][:10]}={x.sum():.0f}" for k, x in list(v.items())[:3]
            ),
            flush=True,
        )
    names = list(v)
    ranked = [r for r in result if result[r]["ranked"]]
    point = np.array([[result[r]["rate"][k] for k in names] for r in ranked])
    boots = np.array([per_structure[r] for r in ranked])  # runs x boot x variants
    boots_x4 = np.array([per_structure_x4[r] for r in ranked])
    base = names.index("SUN")
    rankings = {}

    def resolved(order, pairs):
        """Share of run pairs whose order holds in >= 95% of bootstrap replicates."""
        return float(
            np.mean(
                [
                    max(np.mean(order[a] > order[b]), np.mean(order[b] > order[a]))
                    >= 0.95
                    for a, b in pairs
                ]
            )
            if pairs
            else 0.0
        )

    for j, k in enumerate(names):
        tau = kendalltau(point[:, base], point[:, j]).statistic
        taus = [
            kendalltau(boots[:, b, base], boots[:, b, j]).statistic
            for b in range(0, boot, 10)
        ]
        order = boots[:, :, j]
        pairs = [
            (a, b)
            for a in range(len(ranked))
            for b in range(a + 1, len(ranked))
            if point[a, j] != point[b, j]
        ]
        ranks = (-order).argsort(0).argsort(0) + 1
        rankings[k] = {
            "kendall_tau_vs_SUN": float(tau),
            "tau_ci": np.nanpercentile(taus, [2.5, 97.5]).tolist(),
            "pairs_resolved_95": resolved(order, pairs),
            "pairs_resolved_95_at_4x": resolved(boots_x4[:, :, j], pairs),
            "rank": {
                r: int(x)
                for r, x in zip(ranked, (-point[:, j]).argsort().argsort() + 1)
            },
            "rank_ci": {
                r: np.percentile(ranks[i], [2.5, 97.5]).astype(int).tolist()
                for i, r in enumerate(ranked)
            },
        }
    # Does unrelaxed SUN penalise runs whose structures were not relaxed before submission?
    gain = [
        result[r]["diagnostics"]["median relaxation gain (eV/atom)"] for r in ranked
    ]
    lift = [
        (result[r]["count"]["relaxed SUN"] + 1) / (result[r]["count"]["SUN"] + 1)
        for r in ranked
    ]
    rho = spearmanr(gain, lift)
    bias = {"spearman": float(rho.statistic), "p": float(rho.pvalue)}
    (out / "scores.json").write_text(
        json.dumps(
            {
                "variants": names,
                "runs": result,
                "rankings": rankings,
                "relaxation_bias": bias,
            },
            indent=1,
        )
    )
    # Preview columns for the leaderboard Space, keyed by its run_name.
    columns = {
        "relaxed_sun_count": "relaxed SUN",
        "sun_v2_count": "SUN v2, hard cut",
        "new_prototype_sun_count": "relaxed SUN, new prototype",
    }
    with open(out / "board.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run_name",
                "n",
                "rescored_sun_count",
                *columns,
                "sun_v2_low",
                "sun_v2_high",
            ]
        )
        for r in result.values():
            if r["board"]:
                w.writerow(
                    [r["board"], r["n"], int(r["count"]["SUN"])]
                    + [int(r["count"][v]) for v in columns.values()]
                    + [round(x * r["n"], 1) for x in r["ci"]["SUN v2, hard cut"]]
                )
    print("wrote", out / "scores.json", "and board.csv")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "index":
        index(out)
    elif cmd == "features":
        features(out, sys.argv[3:])
    elif cmd == "score":
        score(out)
