"""Write a protocol v2 board bundle from one or more scored blocks of attempts.

    python scripts/score_v2.py OUT JOB_DIR [JOB_DIR ...] [--jobs N] [--training NAME]

Each JOB_DIR holds the ``structures.jsonl.gz`` and ``embeddings.npz`` that ``run_benchmarks.py --live-records``
wrote with the ``leaderboard_v2`` config; blocks of one run are joined in source order. OUT gets
``structures.parquet`` (one row per attempt), ``summary.json`` (counts, set-level metrics, rankings) and
``sample_size_curves.json``. The summary also gets the fields of the first JOB_DIR's ``submission.json``, if it has one,
and Composition and Symmetry drift against the training set NAME, by default the ``training_set`` of that file.
"""

import argparse
import gzip
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pymatgen.core import Composition, Structure

sys.path.insert(0, str(Path(__file__).parent))
from extract_benchmark_metrics import extract_metrics_from_results  # noqa: E402
from run_benchmarks import load_benchmark_config, run_remaining_benchmarks  # noqa: E402

from lemat_genbench.fingerprinting.reference_index import (
    get_reference_index,  # noqa: E402
)
from lemat_genbench.metrics.distribution_metrics import JSDistance  # noqa: E402
from lemat_genbench.preprocess.validity_preprocess import (
    ValidityPreprocessor,  # noqa: E402
)
from lemat_genbench.utils.distribution_utils import (  # noqa: E402
    compute_frechetdist_with_cache,
    load_reference_stats_cache,
    map_space_group_to_crystal_system,
    one_hot_encode_composition,
)
from lemat_genbench.v2.cross import CrossIndex  # noqa: E402
from lemat_genbench.v2.drift import band_tabs, training_sets  # noqa: E402
from lemat_genbench.v2.score import (  # noqa: E402
    MODELS,
    score,
    structure,
)

CONFIG = "leaderboard_v2"
FAMILIES = ["distribution", "diversity", "hhi", "stability"]
# The RMSD statistic leaves out relaxations this far off (Å), which have failed rather than relaxed.
MAX_RMSE = 15


def load(dirs):
    """Every attempt's record, block by block in source order, and the graph embeddings of the scored ones.

    Blocks can reuse source names, so embeddings are keyed by the attempt's position in the run.
    """
    records, embeddings = [], {}
    for d in dirs:
        block = sorted((json.loads(line) for line in gzip.open(d / "structures.jsonl.gz", "rt")), key=lambda r: r["source"])
        if (d / "embeddings.npz").exists():
            at = {r["source"]: len(records) + i for i, r in enumerate(block)}
            with np.load(d / "embeddings.npz") as npz:
                for k in npz.files:
                    source, _, model = k.partition(".graph_embedding_")
                    if model and source in at:
                        embeddings[at[source], model] = npz[k]
        records += block
    unfinished = {r["stage"] for r in records} - {"unreadable", "invalid", "dropped", "scored"}
    assert not unfinished, f"unfinished stages: {unfinished}"
    return records, embeddings


def validity(config):
    """The scorer's three validity checks, for endpoints."""
    v = config["validity_settings"]
    check = ValidityPreprocessor(
        charge_tolerance=v["charge_tolerance"], distance_scaling_factor=v["distance_scaling"],
        plausibility_min_atomic_density=v["min_atomic_density"], plausibility_max_atomic_density=v["max_atomic_density"],
        plausibility_min_mass_density=v["min_mass_density"], plausibility_max_mass_density=v["max_mass_density"],
        plausibility_check_format=v["check_format"], plausibility_check_symmetry=v["check_symmetry"],
    )

    def run(structures):
        if not structures:
            return []
        result = check.run(structures, structure_sources=[str(i) for i in range(len(structures))])
        ok = {s.properties["original_source"]: bool(s.properties.get("overall_valid")) for s in result.processed_structures}
        return [ok.get(str(i), False) for i in range(len(structures))]

    return run


def js_distance(structures, groups, config):
    """JS distance with the space groups (and crystal systems) given, as the distribution benchmark computes it."""
    copies = []
    for s, sg in zip(structures, groups):
        c, dist = s.copy(), s.properties["distribution_properties"]
        if sg is not None:
            dist = {**dist, "SpaceGroup": sg, "CrystalSystem": map_space_group_to_crystal_system(sg)}
        c.properties = {**s.properties, "distribution_properties": dist}
        copies.append(c)
    metric = JSDistance(reference_distributions_file=config["js_distributions_file"])
    return metric.compute(copies).metrics["Average_Jensen_Shannon_Distance"]


def set_level(records, embeddings, df, config):
    """Distribution, diversity, HHI and stability metrics over the scored structures, as the scoring job extracts
    them, with symmetry at 0.1 Å and the FID of each energy model over the structures that have its embedding."""
    scored = np.flatnonzero(df.status == "scored")
    S = []
    for i in scored:
        s = structure(records[i]["input"])
        found = {m: embeddings.get((i, m)) for m in MODELS}
        s.properties = {**records[i]["properties"], **{f"graph_embedding_{m}": e for m, e in found.items() if e is not None}}
        S.append(s)
    if not S:
        return {}
    results = run_remaining_benchmarks(S, FAMILIES, config)
    failed = {f: r["error"] for f, r in results.items() if isinstance(r, dict) and "error" in r}
    assert len(results) == len(FAMILIES) and not failed, f"benchmarks failed: {failed}"
    m = extract_metrics_from_results(json.loads(json.dumps({"results": results}, default=str)))
    stats = load_reference_stats_cache(config.get("cache_dir", "./data"), list(MODELS))
    found = {k: [s.properties[f"graph_embedding_{k}"] for s in S if f"graph_embedding_{k}" in s.properties] for k in MODELS}
    fid = {k: float(compute_frechetdist_with_cache(stats[k]["mu"], stats[k]["sigma"], e)) if len(e) > 1 else None
           for k, e in found.items()}
    rmse = df.loc[scored, [f"relaxation_rmse_{k}" for k in MODELS]].to_numpy(float)
    rmse = np.nanmean(np.where(rmse > MAX_RMSE, np.nan, rmse), axis=1)
    groups = [None if g is None or g != g else int(g) for g in df.loc[scored, "space_group_number_symprec0p1"]]
    return {
        "stability_e_above_hull_mean": m["stability_mean_above_hull"], "stability_e_above_hull_std": m["stability_std_e_above_hull"],
        "stability_ensemble_std_mean": m["stability_mean_ensemble_std"],
        "stability_formation_energy_mean": m["mean_formation_energy"], "stability_formation_energy_std": m["formation_energy_std"],
        "completed_relaxation_rmse_mean": float(np.nanmean(rmse)), "completed_relaxation_rmse_std": float(np.nanstd(rmse)),
        "distribution_js_distance": m["JSDistance"], "distribution_js_distance_symprec0p1": js_distance(S, groups, config),
        "distribution_mmd": m["MMD"], "distribution_frechet_distance": None if None in fid.values() else float(np.mean(list(fid.values()))),
        **{f"distribution_frechet_distance_{k}": v for k, v in fid.items()},
        "diversity_element_coverage": m["element_diversity"], "diversity_space_group_coverage": m["space_group_diversity"],
        "diversity_space_group_coverage_symprec0p1": len(set(groups) - {None}) / 230,
        "diversity_site_number_vendi": m["site_diversity"], "diversity_physical_size": m["physical_size_diversity"],
        **{f"hhi_{k}_mean": m[f"hhi_{k}_mean"] for k in ("production", "reserve", "combined")},
    }


def relaxed_level(df, config):
    """Each energy model's relaxed metrics (``relaxed_<metric>_<model>``) and their mean over the models. Ratios are over
    every attempt; the others over the valid endpoints of the model."""
    ratios = {"validity_ratio": "valid", "uniqueness_ratio": "unique", "novelty_ratio": "novel",
              "stability_stable_ratio": "stable", "stability_metastable_ratio": "metastable",
              "sun_rate": "sun", "msun_rate": "msun", "metasun_rate": "metasun"}
    out = {}
    for m in MODELS:
        ends = df[df[f"relaxed_valid_{m}"].astype(bool)]
        found = {key: float(df[f"relaxed_{column}_{m}"].mean()) for key, column in ratios.items()}
        found["stability_e_above_hull_mean"] = float(ends[f"relaxed_e_above_hull_{m}"].mean())
        found["stability_formation_energy_mean"] = float(ends[f"relaxed_formation_energy_{m}"].mean())
        ends = ends[ends[f"relaxed_space_group_number_symprec0p1_{m}"].notna()]
        groups = [int(g) for g in ends[f"relaxed_space_group_number_symprec0p1_{m}"]]
        found["diversity_space_group_coverage_symprec0p1"] = len(set(groups)) / 230
        structures = []
        for species in ends.species:
            counts, fractions = one_hot_encode_composition(Composition(Counter(species)))
            s = Structure(np.eye(3), [], [])
            s.properties["distribution_properties"] = {"CompositionCounts": counts, "Composition": fractions}
            structures.append(s)
        found["distribution_js_distance_symprec0p1"] = js_distance(structures, groups, config) if structures else math.nan
        out.update({f"relaxed_{key}_{m}": value for key, value in found.items()})
    return out | {f"relaxed_{key}": sum(out[f"relaxed_{key}_{m}"] for m in MODELS) / len(MODELS) for key in found}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("job_dirs", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--training", choices=training_sets(), help="training set drift compares the run with")
    args = parser.parse_args()

    config = load_benchmark_config(CONFIG)
    records, embeddings = load(args.job_dirs)
    novelty = config["novelty_settings"]
    index = get_reference_index(novelty["reference_dataset"], novelty["reference_config"], novelty["max_reference_size"])
    cross = CrossIndex(index)
    df, counts, curves = score(records, config, index, validity(config), args.jobs, cross)
    submission = args.job_dirs[0] / "submission.json"
    submission = json.loads(submission.read_text()) if submission.exists() else {}
    training = args.training or submission.get("training_set")
    if training in training_sets():
        counts["drift"] = {"training_set": training, **band_tabs(df, training_sets()[training])}
    else:
        print(f"No drift: training set {training!r} has no counts; pass --training to pick one", file=sys.stderr)
    summary = {
        **submission,
        "protocol_version": f"lemat-genbench-v2 {CONFIG}", "n_attempts": len(df), **counts,
        **relaxed_level(df, config),
        **set_level(records, embeddings, df, config),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / "structures.parquet", index=False)
    # Strict JSON: a metric that could not be computed is null, never NaN.
    summary = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in summary.items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    (args.out / "sample_size_curves.json").write_text(json.dumps(curves))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith(("relaxed_", "distribution_frechet_distance_"))}, indent=1))


if __name__ == "__main__":
    main()
