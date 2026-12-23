# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.30", "pandas>=2", "pyarrow>=15", "pymatgen>=2024.6", "spglib>=2.5"]
# ///
"""Build site/data/board.json from the LeMat-GenBench results.

Protocol v1 runs are the root CSVs of the results repo; protocol v2 runs come from the
v2 evaluation snapshot (one summary per run). With read access to those repositories,
run `uv run python leaderboard/build_data.py` from the repository root, so the scoring
modules in src/lemat_genbench import. The board renders the generated local snapshot.

Public v2 runs also get site/data/structures/<id>.json.gz, the outcome of every attempt
for the structure viewer, <id>.geo.json.gz with the atoms when the run has them, and
<id>.geo-<model>.json.gz with each energy model's relaxed cell when it has those. Their
statistics page reads site/data/stats/<id>.json.gz and the shared stats/fields.json. The
per-run files are gzipped (about 4x smaller) and the page inflates them. The viewer's hull plot
reads the reference phases on each energy model's convex hull from site/data/hull/<element>.json.gz.
Local bundles in local/v2_runs/<submission_id>/ (summary.json and structures.parquet) join
the v2 board; one with a submission_id from the snapshot replaces that run. The snapshot
has no atoms, so they come from materialite's geometry package (PACKAGE) when it is there.
"""

import ast
import functools
import gzip
import itertools
import json
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

RESULTS_REPO = "LeMaterial/lemat-genbench-results"
HULL_REPO = "LeMaterial/LeMat-Bulk-MLIP-Hull"  # the reference phases the evaluator builds each energy model's hull from
HULLS = {"orb": "orb_conserv_inf", "mace": "mace_mp", "uma": "uma"}  # hull_type of each energy model, as in the run records
# Formation energies use the evaluator's PBE elemental references.
ELEMENT_ENERGIES = Path(__file__).resolve().parents[1] / "src/lemat_genbench/preprocess/element_chem_pot.json"
V2_REPO = "materialite/materialite"  # Space holding the protocol v2 results under data/
OUT = Path(__file__).with_name("site") / "data" / "board.json"
LOCAL = Path(__file__).with_name("local")
MODELS = LOCAL / "models.json"
TRAINING_SETS = LOCAL / "training_sets.json"
PRIMITIVE_SITES = LOCAL / "primitive_sites.json.gz"
PRIMITIVE_SITES_CACHE = LOCAL / "primitive_sites_cache.json.gz"
TYPES = LOCAL / "structure_types.json.gz"
COMPUTE = LOCAL / "compute.json"
STRUCTURES = OUT.parent / "structures"
STATS = OUT.parent / "stats"
HULL = OUT.parent / "hull"
# pymatgen warns about noble gases with no electronegativity whenever it writes their formulas.
warnings.filterwarnings("ignore", "No Pauling electronegativity", UserWarning)
BUNDLES = LOCAL / "v2_runs"
# Runs scored again with the disorder-aware matcher by rematch.py: <submission_id>/{summary.json,structures.parquet,pairs.parquet}
REMATCHED = LOCAL / "rematched"
# materialite's raw and relaxed atoms per snapshot run: raw/<id>.csv.gz and relaxed/<id>.relaxed_structures.parquet
PACKAGE = LOCAL / "materialite_samples_v1"
# The same package with the flags and duplicate pairs of the runs in REMATCHED, laid out by scored_package
RESCORED = LOCAL / "rescored_package"
# Substitution-free SUN, ×-SUN and structure types of each run, as {<submission_id>: {"raw": {...}, "relaxed": {...}}}
NOVELTY = LOCAL / "novelty_scores.json"
NOVELTY_RANKINGS = {
    "sf_sun": "sun_msun_sf",
    "shuffles": "sf_shuffles",
    "x_sun": "sun_msun_cross",
    "structure_types": "sun_msun_prototypes",
}
# What the preset tabs read from each package set, one JSON per set, filled on the set's first build (tab_terms)
TABS = LOCAL / "tabs"
TRAINING_SPLITS = {"MP-20": LOCAL / "training/mp_20", "Alex-MP-20": LOCAL / "training/alex_mp_20"}  # train.csv, val.csv
JOBS = 4  # worker processes for the cached per-run computations
TABS_VERSION = 3  # bump when a tab rule changes, so every cached tab file is recomputed
PACKAGE_FILES = ("per_attempt/{}.parquet", "duplicates/{}.duplicate_pairs.parquet", "raw/{}.csv.gz", "relaxed/{}.relaxed_structures.parquet")
SKIPPED = {}  # set id -> why its tabs show a dash, printed at the end of the build
STANDARD_N = 2500  # structures per run in protocol v1
PROTOCOLS = {"v1": 2500, "v2": 10000}
TRAINING_GROUPS = ["MP-20", "Alex-MP-20"]  # anything else is "Other"

GROUPS = [
    ("discovery", "Discovery", "Stable or metastable, unique and novel: the yield counts these."),
    ("validity", "Validity", "Structures that pass the physical checks."),
    ("novelty", "Uniqueness and novelty", "Duplicates within the set and structures already in LeMat-Bulk."),
    ("stability", "Stability", "Energy above the LeMat-Bulk hull, mean of the ORB, MACE and UMA energy models."),
    ("energy", "Energy", "How far the structures sit from the hull and from a local minimum."),
    ("distribution", "Distances to LeMat-Bulk", "How close the set is to the reference data."),
    ("diversity", "Diversity", "How varied the set is in chemistry and structure."),
    ("hhi", "Supply risk", "Concentration of the production and reserves of the elements used."),
    ("compute", "Compute", "How long sampling took and how much GPU memory it needed."),
]

# key: (source, label, unit, direction, group, digits, definition)
# A rate's source is a count column, shown as a share of all submitted structures.
RATES = {
    "sun_msun": (None, "(m)SUN", "%", 1, "discovery", 2, "Stable or metastable, unique and novel."),
    "sun": ("sun_count", "SUN", "%", 1, "discovery", 2, "Stable (energy above hull ≤ 0 eV/atom), unique within the set and absent from LeMat-Bulk."),
    "msun": ("msun_count", "mSUN", "%", 1, "discovery", 2, "Metastable (0 < energy above hull ≤ 0.1 eV/atom), unique and novel. SUN structures are not counted again."),
    "valid": ("overall_valid_count", "Valid", "%", 1, "validity", 2, "Passes every validity check: charge neutrality, interatomic distances and physical plausibility."),
    "charge_neutral": ("charge_neutral_count", "Charge neutral", "%", 1, "validity", 2, "Charge-balanced under oxidation-state and bond-valence analysis."),
    "distance_valid": ("distance_valid_count", "Distances", "%", 1, "validity", 2, "No two atoms closer than the minimum distance set by their radii."),
    "plausibility_valid": ("plausibility_valid_count", "Plausible", "%", 1, "validity", 2, "Plausible density, lattice parameters, file format and symmetry."),
    "unique": ("unique_count", "Unique", "%", 1, "novelty", 2, "Distinct from every other structure in the set. The current benchmark uses StructureMatcher among structures with the same reduced formula, and two orderings of one disordered crystal count as the same structure. The previous benchmark used BAWL fingerprints."),
    "novel": ("novel_count", "Novel", "%", 1, "novelty", 2, "Absent from LeMat-Bulk, about 5 million computed entries from Materials Project, Alexandria and OQMD. On the current benchmark, a structure is also known when it is another ordering of a LeMat-Bulk entry, with atoms of similar elements trading sites."),
    "stable": ("stable_count", "Stable", "%", 1, "stability", 2, "Energy above hull ≤ 0 eV/atom."),
    "unique_in_stable": ("unique_in_stable_count", "Stable, unique", "%", 1, "stability", 2, "Stable and unique within the set."),
    "metastable": ("metastable_count", "Metastable", "%", 1, "stability", 2, "0 < energy above hull ≤ 0.1 eV/atom; stable structures are not counted."),
    "unique_in_metastable": ("unique_in_metastable_count", "Metastable, unique", "%", 1, "stability", 2, "Metastable and unique within the set."),
}
VALUES = {
    "ehull": ("stability_mean_above_hull", "E above hull", "eV/atom", -1, "energy", 3, "Mean energy above the LeMat-Bulk convex hull over the set."),
    "ehull_std": ("stability_std_e_above_hull", "E above hull spread", "eV/atom", 0, "energy", 3, "Standard deviation of energy above hull across the set."),
    "ehull_ensemble_std": ("stability_mean_ensemble_std", "Model disagreement", "eV/atom", 0, "energy", 3, "Mean standard deviation of energy above hull across the three energy models."),
    "formation": ("mean_formation_energy", "Formation energy", "eV/atom", 0, "energy", 3, "Mean formation energy. Shown, not scored."),
    "formation_std": ("formation_energy_std", "Formation energy spread", "eV/atom", 0, "energy", 3, "Standard deviation of formation energy across the set."),
    "rmsd": ("mean_relaxation_RMSD", "Relaxation RMSD", "Å", -1, "energy", 3, "Mean displacement of the atoms when the energy models relax a structure; small means it was already near a minimum."),
    "rmsd_std": ("relaxation_RMSE_std", "RMSD spread", "Å", 0, "energy", 3, "Standard deviation of the relaxation displacement across the set."),
    "js": ("JSDistance", "Symmetry and composition distance", "", -1, "distribution", 3, "Jensen–Shannon distance to the reference on categorical properties: space groups, crystal systems and compositions."),
    "mmd": ("MMD", "Volume and density distance", "", -1, "distribution", 4, "Maximum mean discrepancy to a 15,000-structure reference sample on volume and density."),
    "fid": ("FrechetDistance", "Embedding distance", "", -1, "distribution", 2, "Fréchet distance between energy-model embeddings of the set and of the reference."),
    "hhi_production": ("hhi_production_mean", "HHI production", "0–10", -1, "hhi", 2, "Herfindahl–Hirschman index of the countries producing the elements, mean over the set."),
    "hhi_reserve": ("hhi_reserve_mean", "HHI reserves", "0–10", -1, "hhi", 2, "Herfindahl–Hirschman index of the countries holding the reserves, mean over the set."),
    "gpu_hours": (None, "GPU-hours per 10k", "h", -1, "compute", 3, "GPU-hours to sample 10,000 structures, measured on a single NVIDIA L4 (24 GB) at tuned max batch size for benchmark runs (or the GPU named in run details for external submissions)."),
    "batch": (None, "Batch size", "", 0, "compute", 0, "Structures generated per batch during timing (tuned max batch size on NVIDIA L4 for benchmark runs)."),
    "peak_vram": (None, "Peak memory", "GB", -1, "compute", 1, "Peak torch.cuda.max_memory_allocated per GPU while sampling on NVIDIA L4 (nvidia-smi peak GPU memory for JAX/XLA). A run marked ≥ in its details likely peaked higher."),
    "gb_hours": (None, "GB-hours per 10k", "GB·h", -1, "compute", 3, "GPU-hours per 10k times peak memory, the cost of sampling if only the memory needed were paid for."),
    "hhi_combined": ("hhi_combined_mean", "HHI combined", "0–10", -1, "hhi", 2, "Production and reserve HHI combined. Shown, not scored."),
}

# Protocol v2 summary field behind each count and value above.
V2_FIELDS = {
    "sun": "raw_sun_count", "msun": "raw_msun_count", "valid": "n_valid",
    "charge_neutral": "validity_charge_neutral_count", "distance_valid": "validity_min_distance_count",
    "plausibility_valid": "validity_plausibility_count", "unique": "uniqueness_count", "novel": "novelty_count",
    "stable": "stability_stable_count", "unique_in_stable": "sun_unique_in_stable_count",
    "metastable": "sun_metastable_count",  # 0 < E above hull <= 0.1; stability_metastable_count includes the stable ones
    "unique_in_metastable": "sun_unique_in_metastable_count",
    "ehull": "stability_e_above_hull_mean", "ehull_std": "stability_e_above_hull_std",
    "ehull_ensemble_std": "stability_ensemble_std_mean", "formation": "stability_formation_energy_mean",
    "formation_std": "stability_formation_energy_std", "rmsd": "completed_relaxation_rmse_mean",
    "rmsd_std": "completed_relaxation_rmse_std", "js": "distribution_js_distance_symprec0p1",
    "mmd": "distribution_mmd", "fid": "distribution_frechet_distance",
    "hhi_production": "hhi_production_mean", "hhi_reserve": "hhi_reserve_mean",
    "hhi_combined": "hhi_combined_mean",
}
V2_TRAINING = {"mp-20": "MP-20", "alex-mp-20": "Alex-MP-20"}
# Structure viewer columns: 0/1 flags (null when not checked) and floats in eV/atom or Å.
ENERGY_MODELS = ("orb", "mace", "uma")
ATTEMPT_FLAGS = {
    "valid": "valid", "charge_neutral": "charge_neutral", "min_distance_ok": "min_distance_ok",
    "plausible": "physically_plausible", "unique": "unique", "novel": "novel", "sun": "raw_sun", "msun": "raw_msun",
}
ATTEMPT_FLOATS = {
    "ehull": "e_above_hull_mean", "ehull_std": "e_above_hull_std", **{f"ehull_{m}": f"e_above_hull_{m}" for m in ENERGY_MODELS},
    "formation": "formation_energy_mean", **{f"formation_{m}": f"formation_energy_{m}" for m in ENERGY_MODELS},
    **{f"rmsd_{m}": f"relaxation_rmse_{m}" for m in ENERGY_MODELS},
}
# Per-attempt sums that must equal the board counts.
ATTEMPT_COUNTS = {
    "sun": "sun", "msun": "msun", "valid": "valid", "unique": "unique", "novel": "novel", "stable": "stable", "metastable": "metastable",
    "charge_neutral": "charge_neutral", "min_distance_ok": "distance_valid", "plausible": "plausibility_valid",
}
# Protocol v2: each energy model's verdict on its own relaxed cell, as r_<flag>_<model>; their mean over the
# models sums to the relaxed board counts.
RELAXED_FLAGS = ("valid", "unique", "novel", "stable", "metastable", "sun", "msun")
# Statistics page: per-attempt columns of the relaxed structures, per energy model, and the run-record
# fields it shows. Paths, environment variables and hardware stay out.
STATS_FLOATS = {
    **{f"relaxed_ehull_{m}": f"relaxed_e_above_hull_{m}" for m in ENERGY_MODELS},
    **{f"relaxed_formation_{m}": f"relaxed_formation_energy_{m}" for m in ENERGY_MODELS},
}
STATS_INTS = {
    "space_group_001": "space_group_number",  # 0.01 Å tolerance; the viewer's space_group is at 0.1 Å
    **{f"relaxed_space_group_{m}": f"relaxed_space_group_number_symprec0p1_{m}" for m in ENERGY_MODELS},
    **{f"relaxed_space_group_001_{m}": f"relaxed_space_group_number_{m}" for m in ENERGY_MODELS},
    **{f"converged_{m}": f"relaxation_converged_{m}" for m in ENERGY_MODELS},
}
RECORD = [
    "protocol_version", "schema_version", "model_checkpoint", "energy_models", "energy_model_checkpoints", "energy_model_configs",
    "run_name", "config_name", "timestamp", "benchmark_families", "result_file_name", "result_format", "result_sha256", "input_sha256", "input_row_count",
]
# v2 runs evaluated up to this date may show their structures. Later runs follow their manifest's
# structures_visibility and stay anonymous without one.
V2_PUBLIC_UNTIL = "2026-11-22"

# Speed grade for the radar's Fast axis, 1 for an instant model and one half at SPEED_ANCHOR GPU-hours per 10,000
# structures (3.6 s each). Benchmark runs are timed on a single NVIDIA L4 (24 GB) at tuned max batch size.
SPEED_ANCHOR = 10
DERIVED = {
    "grade_speed": ("Speed grade", "0–1", 1, "compute", 2, f"1 / (1 + GPU-hours per 10k / {SPEED_ANCHOR}): 1 at no time, ½ at {SPEED_ANCHOR} GPU-hours."),
    "n": ("Structures", "", 0, "discovery", 0, "Structures in the submission; every rate is a share of these."),
    "comp_arity": ("Element count", "%", 1, "distribution", 1, "Share of (m)SUN lost to numbers of distinct elements per structure (1 to 4, and 5 or more) that the run fills above its training set. Compounds of many elements often sit in chemical systems where LeMat-Bulk has no phase, so they pass novelty and stability easily. A bin is over-filled when the run's share of it, counted over the run's valid structures, is above the training share plus 2 binomial sigmas, which include the sampling error of both sets. A SUN or mSUN structure in a bin filled to twice that band keeps half its credit. Relaxed values pool the three energy models."),
    "comp_elements": ("Elements", "%", 1, "distribution", 1, "Share of the (m)SUN lost, after element count, to elements the run uses more often than its training set, with the same band. Shares count each element once per structure it appears in. A structure's loss is the mean over its elements."),
    "composition": ("Composition drift", "%", 1, "distribution", 2, "(m)SUN left after every step, per 100 attempts. The small grey number is the total drop from (m)SUN."),
    "sym_space_group": ("Space groups", "%", 1, "distribution", 1, "Share of (m)SUN lost to space groups at 0.1 Å that the run fills above its training set, with the same band as Composition drift. Nearly all of it falls on P1 and low-symmetry groups such as Pm and Cm, the groups left when a symmetric structure is distorted along one direction. Real crystals rarely take them. Under Raw it mostly charges atom positions that are not yet relaxed, since the training structures are relaxed. Relaxed values pool the three energy models."),
    "symmetry": ("Symmetry drift", "%", 1, "distribution", 2, "(m)SUN left after every step, per 100 attempts. The small grey number is the total drop from (m)SUN."),
    "x_sun": ("×-SUN", "%", 1, "discovery", 2, "MatterGen2's score (arXiv 2612.17224). (m)SUN structures left when a structure is also known if merging its similar elements (radii within 30%, electronegativities within 1.0) makes it match a LeMat-Bulk entry, or an earlier structure of the run, treated the same way. Only entries whose elements contain the structure's, or are contained in them, are compared. Shown per 100 attempts."),
    "sf_sun": ("SF-SUN", "%", 1, "discovery", 2, "Substitution-free SUN. (m)SUN structures that can't be made from a crystal in LeMat-Bulk by swapping elements within a column of the periodic table, or among the rare earths. Two structures of the run that differ only by such swaps count once. Hydrogen, the noble gases and the actinides are never swapped. Both the submitted structure and its relaxed endpoint are checked. The small grey number is the drop from (m)SUN."),
    "shuffles": ("Shuffled", "%", 0, "discovery", 1, "Share of SF-SUN whose sites and amounts of each column match a LeMat-Bulk entry, or another structure of the run, with the atoms on different sites. They count as new, because swapping whole elements can't make them."),
    "structure_types": ("Unique prototypes", "%", 1, "discovery", 2, "Distinct prototypes among the (m)SUN structures, per 100 attempts. Two structures share a prototype when pymatgen's StructureMatcher fits them with element labels ignored (ltol 0.2, stol 0.3, angle 5°), either as they are or with every element replaced by its column. The count goes through the structures in random order and keeps those that match none kept before, averaged over 20 orders. Compared only within the run, and only for relaxed structures. More attempts give more repeats, so compare runs of the same size."),
    "gpu_hours_per_sun": ("GPU-hours per 1,000 (m)SUN", "h", -1, "compute", 3, "GPU-hours on one NVIDIA L4 to generate 1,000 (m)SUN structures. Relaxation and scoring are not included. Runs timed on another GPU have no value."),
    "drop_2500": ("Drop at 10k", "%", 1, "discovery", 1, "How much (m)SUN falls from a random 2,500 of the run's attempts to all of them, as a share of the 2,500 value. The 2,500 value is the mean over every such sample, so the drop comes only from the run repeating its own discoveries. More attempts would likely drop it further. The hover gives how many discoveries repeat an earlier one. Faded when the drop is under 1%. Relaxed values average the three energy models."),
    "novelty_lost": ("Known once relaxed", "%", 1, "discovery", 2, "Raw only. Raw (m)SUN per 100 attempts that is no longer novel once relaxed, because the energy model moves it onto a LeMat-Bulk structure. A structure counts for the share of the three energy models that do this. The small grey number is the same loss as a share of (m)SUN. Under Relaxed these structures are not in (m)SUN, and those that match nothing in the training set can count as rediscoveries."),
    "novelty_lost_rediscovered": ("Back as rediscoveries once relaxed", "%", 1, "discovery", 2, "Raw only. The part of Known once relaxed that counts as a rediscovery under Relaxed, per 100 attempts, averaged over the three energy models. The rest relaxes onto a training structure, or fails validity, stability or uniqueness once relaxed."),
    "rediscoveries": ("Rediscoveries", "%", 0, "discovery", 2, "Valid, stable or metastable, unique structures that match LeMat-Bulk but nothing in the run's training set (train and validation splits), per 100 attempts. Shown next to (m)SUN, not added to it. Only comparable between runs trained on the same data."),
    "element": ("Element diversity", "", 0, "diversity", 1, "How many elements the valid structures spread over, and how evenly, as a Vendi score, the number of equally common elements that would be just as varied. Each structure counts each of its elements once. Higher is more varied, which is not the same as better chemistry, since real crystals lean on a few elements such as oxygen."),
    "element_count": ("Element count diversity", "", 0, "diversity", 2, "How varied the number of distinct elements per valid structure is, as a Vendi score, the number of equally common element counts that would be just as varied. A run that spreads into compounds of five or more elements scores high here and can lose credit for them in Composition drift."),
    "formula_types": ("Formula diversity", "", 0, "diversity", 0, "How varied the anonymous formulas (ABC2 and so on) of the valid structures are, as a Vendi score, the number of equally common formulas that would be just as varied. It equals the number of distinct formulas when all are equally common and is lower when a few dominate. Higher is more varied. Computed by the board."),
    "space_group": ("Space group diversity", "", 0, "diversity", 1, "How many space groups at 0.1 Å the valid structures spread over, and how evenly, as a Vendi score, the number of equally common space groups that would be just as varied. P1 counts like any other group, so under Raw a run whose atoms are not yet at symmetric positions puts most structures in P1 and scores near 1. Relaxed scores take the mean over the three energy models' relaxed structures, leaving out those a model could not relax."),
    "prototypes": ("Prototype diversity", "", 0, "diversity", 0, "How varied the Wyckoff prototypes (space group and the Wyckoff sites of each element, at 0.1 Å) of the valid structures are, as a Vendi score, the number of equally common prototypes that would be just as varied. It equals the number of distinct prototypes when all are equally common and is lower when a few dominate. P1 structures are left out of each draw of 2,500, because a P1 label only says how many sites each element has, so a run with more of them scores lower. Read it with care, since a slightly distorted structure in a low-symmetry group such as P-1 or Cm often gets a prototype of its own and raises the score. Relaxed scores take the mean over the three energy models' relaxed structures. Computed by the board."),
    "site": ("Site number diversity", "", 0, "diversity", 1, "How varied the number of sites in the primitive cell at 0.1 Å is across the valid structures, as a Vendi score, the number of equally common cell sizes that would be just as varied. Primitive cells make a conventional and a primitive cell of one structure count the same. Computed by the board from the submitted structures."),
    "size": ("Physical size", "", 0, "diversity", 1, "How varied the valid structures are in density, volume per atom and packing fraction, as the mean of three Vendi scores, each the number of equally common bins that would be just as varied. Density is binned at 0.5 g/cm³, volume per atom at 1 Å³ and packing fraction, from covalent radii, at 0.05. All three are the same for any cell of a structure, so a conventional and a primitive cell count the same. Relaxed scores take the mean over the three energy models' relaxed structures. Computed by the board. The previous benchmark's value also binned the lattice lengths and fell as runs grew."),
}
# Shorter names for the table headers, where the tab or the group above already gives the rest. Hovers and charts keep the full ones.
SHORT = {
    "composition": "Composition", "symmetry": "Symmetry", "unique_in_stable": "Unique", "unique_in_metastable": "Unique",
    "gpu_hours": "GPU-h / 10k", "gb_hours": "GB-h / 10k", "gpu_hours_per_sun": "GPU-h / 1k (m)SUN",
    "js": "Symmetry, composition", "mmd": "Volume, density", "fid": "Embedding",
    "element": "Elements", "element_count": "Element count", "formula_types": "Formulas", "space_group": "Space groups",
    "prototypes": "Prototypes", "site": "Site count",
}
# Board-computed columns the same under Raw and Relaxed, since relaxing keeps the elements and sites come from the submitted cells.
SAME_RELAXED = ("element", "element_count", "formula_types", "site")
RAREFY = 2_500  # valid structures behind each Diversity score, so runs of different sizes compare
SIZE_BINS = (0.5, 1, 0.05)  # density in g/cm³ and packing fraction at the evaluator's bins, volume per atom in Å³

# The ranking metric is prepended to every view by the board.
VIEWS = [
    # Tab, label, the one sentence above the table, the points behind "How it's counted", columns.
    # The main tab ranks by (m)SUN, then shows what each preset tab leaves of it and the sampling cost.
    ("overview", "(m)SUN", "Stable or metastable, unique and new structures, per 100 submitted.",
     [
      "Unique and Novel are shares of all submitted structures, each checked on its own. SUN counts only the stable ones.",
      "Rediscoveries and Drop at 10k are not added to (m)SUN or taken off it.",
      "The columns after them show what is left of (m)SUN on the other ranking tabs, with the change of rank.",
     ],
     ["sun_msun", "unique", "novel", "sun", "rediscoveries", "drop_2500", "novelty_lost", "composition", "symmetry", "sf_sun", "gpu_hours"]),
    ("composition", "Composition drift", "(m)SUN without the element counts and elements a model makes more often than its training data.",
     [
      "Element counts are taken off first, then elements. The training data is MP-20 or Alex-MP-20.",
      "Compounds of many elements often sit in chemical systems where LeMat-Bulk has no phase, so they pass novelty and stability easily.",
      "Percentages are shares of (m)SUN, and the grey number is what is left after that step.",
      "Runs trained on other data show —.",
     ],
     ["comp_arity", "comp_elements", "composition"]),
    ("symmetry", "Symmetry drift", "(m)SUN without the space groups a model fills more often than its training data.",
     [
      "These are mostly P1 and other low-symmetry groups of distorted structures. The training data is MP-20 or Alex-MP-20.",
      "Under Raw this mostly charges atom positions that are not relaxed yet, so read Relaxed for symmetry.",
      "Percentages are shares of (m)SUN, and the grey number is what is left after that step.",
      "Runs trained on other data show —.",
     ],
     ["sym_space_group", "symmetry"]),
    ("chemistry", "Novel chemistry", "(m)SUN structures that can't be made by swapping similar elements in a known crystal.",
     [
      "SF-SUN sets the order. A swap stays within a column of the periodic table, or among the rare earths, and the known crystals are those of LeMat-Bulk.",
      "Unique prototypes counts the different arrangements of atoms among the (m)SUN structures, whatever their elements.",
      "×-SUN is the score of [MatterGen2 (arXiv 2612.17224)](https://arxiv.org/abs/2612.17224). It merges similar elements instead of swapping them.",
      "The three are separate scores, not steps of one, and all are shares of the submitted structures.",
     ],
     ["sf_sun", "structure_types", "x_sun"]),
    ("discovery", "Discovery", "How many structures pass each check, as a share of all submitted structures.",
     [
      "Novelty is checked against LeMat-Bulk, and stability against its hull.",
      "The first checks cover the whole submission. The stable and metastable branches then narrow to unique, then to novel structures.",
     ],
     ["valid", "unique", "novel", "stable", "unique_in_stable", "sun", "metastable", "unique_in_metastable", "msun"]),
    ("energy", "Energy", "How far structures are from the hull, and how far their atoms move when relaxed.",
     [
      "Energies come from three models, each with its own hull of LeMat-Bulk, and one column shows how much they disagree.",
      "Spreads and formation energy are in the hover of each value.",
     ],
     ["ehull", "ehull_ensemble_std", "rmsd"]),
    ("distribution", "Distances to LeMat-Bulk", "How far the generated structures are from LeMat-Bulk. Lower is closer.",
     [],
     ["js", "mmd", "fid"]),
    ("diversity", "Diversity", "How varied the valid structures are. Higher is more varied, which is neither better nor worse.",
     [
      "Each value is a Vendi score, the number of equally common values that would be just as varied.",
      "Scores are the mean over 10 draws of 2,500 valid structures, so runs of different sizes compare. A run with fewer uses all of them and reads a little low.",
      "Under Raw, space groups and prototypes mostly reflect atom positions that are not relaxed yet, so read Relaxed for them.",
     ],
     ["element", "element_count", "formula_types", "space_group", "prototypes", "site", "size"]),
    ("hhi", "Supply risk", "How concentrated the production and reserves of the elements are. Lower is safer.",
     [
      "HHI is the Herfindahl-Hirschman index, on a scale of 0 to 10. The combined index is in the hover of each value.",
     ],
     ["hhi_production", "hhi_reserve"]),
    ("compute", "Compute", "GPU-hours it takes to generate 1,000 (m)SUN structures.",
     [
      "We measure sampling again on one NVIDIA L4 (24 GB), at the largest batch size that works best, with warmup and several trials. External submissions show the GPU and batch size they report.",
      "The chart puts (m)SUN against GPU-hours per 10k. The Y axis menu swaps in another column of the (m)SUN tab.",
      "Filled runs are on the front, where no other run is both better on that column and uses fewer GPU-hours. For Rediscoveries, more counts as better.",
      "A ring marks runs beaten only within the 95% interval, which (m)SUN, the drift tabs and SF-SUN have. The front line runs through them too.",
      "Dashed runs report their own GPU time and stay off the front.",
     ],
     ["gpu_hours_per_sun", "gpu_hours", "batch", "peak_vram", "gb_hours"]),
]

RANK = {"composition": "composition", "symmetry": "symmetry", "chemistry": "sf_sun", "compute": "gpu_hours_per_sun"}
RANKING = ("overview", *RANK)  # tabs in the ranking group, the rest are metrics


# Column groups drawn as a header row: (label, tooltip, columns).
VIEW_GROUPS = {
    "overview": [
        ("Beside (m)SUN", "Shown next to (m)SUN, not added to it or taken off it.", ["rediscoveries", "drop_2500", "novelty_lost"]),
        ("(m)SUN left after", "(m)SUN each ranking tab leaves, per 100 attempts. The arrow is the rank change against (m)SUN, counting only runs clearly above or below it.", ["composition", "symmetry", "sf_sun"]),
        ("Compute", "GPU-hours to sample 10,000 structures. The Compute tab has batch size, memory and the cost chart.", ["gpu_hours"]),
    ],
    "composition": [("(m)SUN lost to", "Each step is a share of (m)SUN, taken in order. The grey number is the (m)SUN left after it, per 100 attempts.", ["comp_arity", "comp_elements"])],
    "symmetry": [("(m)SUN lost to", "Each step is a share of (m)SUN, taken in order. The grey number is the (m)SUN left after it, per 100 attempts.", ["sym_space_group"])],
    "discovery": [
        ("Whole submission", "Separate checks, each on every submitted structure.", ["valid", "unique", "novel"]),
        ("Stable", "Energy above hull ≤ 0 eV/atom, then unique within the set, then novel: SUN.", ["stable", "unique_in_stable", "sun"]),
        ("Metastable", "0 < energy above hull ≤ 0.1 eV/atom, then unique within the set, then novel: mSUN.", ["metastable", "unique_in_metastable", "msun"]),
    ],
}


def grade(transform, anchor, x):
    """Grade in [0, 1] on a fixed anchor; a missing value grades 0."""
    if x is None or not math.isfinite(x):
        return 0.0
    if transform == "half_point":  # lower is better: 1 at 0, one half at the anchor
        return 1 / (1 + max(x, 0) / anchor)
    if transform == "ratio":  # higher is better: full marks from the anchor up
        return min(1.0, max(x, 0) / anchor)
    if transform == "linear":  # lower is better: 1 at 0, 0 at the anchor
        return max(0.0, 1 - x / anchor)
    raise ValueError(transform)


def number(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def parse_list(text):
    try:
        value = ast.literal_eval(str(text))
    except (ValueError, SyntaxError):
        return []
    return [str(v).strip() for v in value] if isinstance(value, (list, tuple)) else []


def baseline_kind(notes):
    notes = (notes or "").lower()
    if "baseline" not in notes:
        return None
    if "non-ml" in notes:
        return "nonml"
    return "out" if "out of distribution" in notes else "in"


def slug(text):
    return re.sub(r"[^a-z0-9+]+", "-", str(text).lower()).strip("-")


def tier(run):
    """Provenance tier: who sampled the structures and what is public."""
    if run["baseline"]:
        return None
    if run["sampled_by"] == "benchmark":
        return "reproduced"
    if run["checkpoint"]:
        return "open"
    return "paper" if run["paper"] else "samples"


def measured(n, counts, values):
    """Rates from counts."""
    counts["sun_msun"] = (counts.get("sun") or 0) + (counts.get("msun") or 0)
    values = {"n": n, **{k: None if c is None else 100 * c / n for k, c in counts.items()}, **values}
    return {
        "values": {k: (round(v, 6) if v is not None else None) for k, v in values.items()},
        "counts": counts,
    }


def relaxed_fields(v2):
    """Board key -> the relaxed summary keys of the v2 column with the same raw key: the mean over the energy
    models ("key") and each model's own ("models")."""
    by_raw = {tuple(c["keys"]): c["relaxed"] for c in v2["columns"] if (c.get("relaxed") or {}).get("key")}
    fields = {k: by_raw[(source,)] for k, source in V2_FIELDS.items() if (source,) in by_raw}
    # The board's metastable leaves out the stable ones and the relaxed ratio includes them: they are subtracted.
    fields["metastable"] = by_raw[("stability_metastable_count",)]
    fields["sun_msun"] = by_raw[("raw_sun_count", "raw_msun_count")]
    return fields


def relaxed_measured(sub, n, counts, values, fields):
    """The run measured on its relaxed structures: the mean over the energy models wherever the summary has a
    relaxed version, the submitted structures' value elsewhere, and each model's own value for the tooltips."""
    counts = {**counts, "unique_in_stable": None, "unique_in_metastable": None}
    values = dict(values)
    models = {}
    for key, f in fields.items():
        x = {m: number(sub.get(k)) for m, k in {"mean": f["key"], **f["models"]}.items()}
        if key == "metastable":
            s = fields["stable"]
            s = {m: number(sub.get(k)) for m, k in {"mean": s["key"], **s["models"]}.items()}
            x = {m: None if x[m] is None or s[m] is None else x[m] - s[m] for m in x}
        mean = x.pop("mean")
        rate = key in counts or key == "sun_msun"
        if key in counts:
            counts[key] = None if mean is None else mean * n
        elif key in values:
            values[key] = mean
        models[key] = {m: None if v is None else round(100 * v if rate else v, 6) for m, v in x.items()}
    assert counts["sun"] is not None and counts["msun"] is not None, f"{sub['submission_id']}: no relaxed SUN in the summary"
    return {**measured(n, counts, values), "models": models}


def stamp_date(stamp):
    stamp = str(stamp or "")
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" if re.match(r"\d{8}", stamp) else None


def build_run(row, models):
    n = number(row.get("n_structures"))
    if not n:
        return None
    counts = {key: number(row.get(source)) for key, (source, *_rest) in RATES.items() if source}
    values = {key: number(row.get(source)) for key, (source, *_rest) in VALUES.items()}
    training = parse_list(row.get("training_set"))
    kind = baseline_kind(row.get("notes"))
    group = "Baseline" if kind else (training[0] if training in ([g] for g in TRAINING_GROUPS) else "Other")
    notes = row.get("notes")
    paper = row.get("paper_link")
    model = str(row["model_name"]).strip()
    prerelaxed = str(row.get("relaxed")).strip().lower() == "true"
    meta = models.get(model, {})
    paper = paper if isinstance(paper, str) and paper.startswith("http") else meta.get("paper")
    run = {
        "id": slug(" ".join([model, *training, "prerelaxed" if prerelaxed else ""])),
        "model": model,
        "training": training,
        "group": group,
        "baseline": kind,
        "notes": notes if isinstance(notes, str) else None,
        "paper": paper,
        "code": meta.get("code"),
        "checkpoint": meta.get("checkpoint"),
        "sampled_by": meta.get("sampled_by"),
        "family": None if kind else meta.get("family"),
        "post_training": None if kind else meta.get("post_training", "none"),
        "post_training_note": meta.get("post_training_note"),
        "protocol": "v1",
        "sampling": None,  # v2 manifests fill these
        "compute": None,
        "structures": None,
        "prerelaxed": prerelaxed,
        "run_name": str(row["run_name"]),
        "date": stamp_date(row.get("timestamp")),
        **measured(n, counts, values),
    }
    run["tier"] = tier(run)
    return run


def visibility(sub):
    """v2 runs evaluated up to V2_PUBLIC_UNTIL are public; later ones follow their manifest."""
    date = stamp_date(sub.get("timestamp"))
    return sub.get("structures_visibility") or ("public" if date and date <= V2_PUBLIC_UNTIL else "anonymous")


def export_structures(folder, run, counts, relaxed=None, terms=None):
    """Write the outcome of every attempt, and the atoms when the bundle has them, for the structure viewer;
    with the run's relaxed mode, each energy model's relaxed outcome too."""
    import pandas as pd

    df = pd.read_parquet(folder / "structures.parquet").sort_values("attempt_index", ignore_index=True)
    n = len(df)
    assert df.attempt_index.tolist() == list(range(n)) and n == run["values"]["n"], f"{folder}: attempts must be 0..{run['values']['n'] - 1}"
    if "lattice" not in df and (PACKAGE / "raw" / f"{folder.name}.csv.gz").exists():
        package_geometry(df, folder.name)
    def value(x, f):
        return None if x is None or (not hasattr(x, "__len__") and pd.isna(x)) else f(x)
    statuses = list(dict.fromkeys(df.status))
    # Why an energy model left an attempt out of its relaxed metrics.
    why = [f"relaxed_reason_{m}" for m in ENERGY_MODELS if f"relaxed_reason_{m}" in df]
    reasons = [None, *sorted(set(df.status_reason.dropna()) | set(df.raw_reason.dropna()) | {x for c in why for x in df[c].dropna()})]
    e = df.e_above_hull_mean
    cols = {
        "status": [statuses.index(x) for x in df.status],
        "reason": [reasons.index(value(x, str)) for x in df.status_reason],
        "raw_reason": [reasons.index(value(x, str)) for x in df.raw_reason],
        "formula": [value(x, str) for x in df.reduced_formula],
        "n_sites": [value(x, int) for x in df.n_sites],
        # Symmetry at 0.1 Å tolerance, as in the distribution metrics; raw structures are rarely exact.
        "space_group": [value(x, int) for x in df.get("space_group_number_symprec0p1", df.space_group_number)],
        **{k: [value(x, lambda b: int(bool(b))) for x in df[c]] for k, c in ATTEMPT_FLAGS.items()},
        "stable": [value(x, lambda v: int(v <= 0)) for x in e],
        "metastable": [value(x, lambda v: int(0 < v <= 0.1)) for x in e],
        **{k: [value(x, lambda v: round(float(v), 3) + 0.0) for x in df[c]] for k, c in ATTEMPT_FLOATS.items()},
    }
    # The LeMat-Bulk entry a structure is another ordering of, for the runs scored with the disorder-aware matcher
    cols |= {f"ordering_of_{v}": [value(x, str) for x in df[f"disordered_match_{v}"]] for v in ("raw", *ENERGY_MODELS) if f"disordered_match_{v}" in df}
    for key, count in ATTEMPT_COUNTS.items():
        assert sum(filter(None, cols[key])) == counts[count], f"{run['id']}: {key} sums to {sum(filter(None, cols[key]))}, the board says {counts[count]}"
    if relaxed and all(f"relaxed_{k}_{m}" in df for k in RELAXED_FLAGS for m in ENERGY_MODELS):
        for m in ENERGY_MODELS:
            def flag(k):
                return df[f"relaxed_{k}_{m}"].fillna(False).astype(bool)
            for k in RELAXED_FLAGS:  # the relaxed metastable includes the stable ones and the board's does not
                cols[f"r_{k}_{m}"] = (flag(k) & ~flag("stable") if k == "metastable" else flag(k)).astype(int).tolist()
            for k, c in {"ehull": "relaxed_e_above_hull", "formation": "relaxed_formation_energy"}.items():
                cols[f"r_{k}_{m}"] = [value(x, lambda v: round(float(v), 3) + 0.0) for x in df[f"{c}_{m}"]]
            cols[f"r_reason_{m}"] = [reasons.index(value(x, str)) for x in df[f"relaxed_reason_{m}"]]
        for k in RELAXED_FLAGS:
            if k in relaxed["models"] and relaxed["counts"].get(k) is not None:
                mean = sum(sum(cols[f"r_{k}_{m}"]) for m in ENERGY_MODELS) / len(ENERGY_MODELS)
                assert abs(mean - relaxed["counts"][k]) < 1e-6 * n, f"{run['id']}: relaxed {k} sums to {mean}, the board says {relaxed['counts'][k]}"
    geometry = {"lattice", "species", "frac_coords"} <= set(df.columns)
    if geometry:
        cols["n_sites_primitive"] = primitive_sites(df, run["run_name"])
        types = structure_types(df, run["run_name"])
    relaxed = [m for m in ENERGY_MODELS if geometry and {f"relaxed_lattice_{m}", f"relaxed_frac_coords_{m}"} <= set(df.columns)]
    STRUCTURES.mkdir(parents=True, exist_ok=True)
    write(STRUCTURES / f"{run['id']}.json.gz", {"run": run["id"], "n": n, "geometry": geometry, "relaxed_geometry": relaxed, "statuses": statuses, "reasons": reasons, "columns": cols})
    if geometry:
        # Lattice rows a, b, c in Å; species index into elements; fractional coordinates flat, three per site.
        elements = sorted({x for s in df.species if s is not None for x in s})
        index = {x: i for i, x in enumerate(elements)}
        write(STRUCTURES / f"{run['id']}.geo.json.gz", {
            "elements": elements,
            "lattice": [value(x, lambda v: [round(float(a), 4) for a in v]) for x in df.lattice],
            "species": [value(x, lambda v: [index[a] for a in v]) for x in df.species],
            "frac": [value(x, lambda v: [round(float(a), 4) + 0.0 for a in v]) for x in df.frac_coords],
        })
    # Each energy model's relaxed cell, loaded on demand; atoms and species as in <id>.geo.json.gz.
    for m in relaxed:
        write(STRUCTURES / f"{run['id']}.geo-{m}.json.gz", {
            "lattice": [value(x, lambda v: [round(float(a), 4) for a in v]) for x in df[f"relaxed_lattice_{m}"]],
            "frac": [value(x, lambda v: [round(float(a), 4) + 0.0 for a in v]) for x in df[f"relaxed_frac_coords_{m}"]],
        })
    run["structures"]["url"] = f"#/s/{run['id']}"
    # The same reasons for the statistics page, as an index into relaxed_reasons.
    relaxed_reasons = [None, *sorted({x for c in why for x in df[c].dropna()})]
    refs = hull_references(df.reduced_formula)
    export_stats(folder, run, terms, relaxed_reasons, {
        **{k: [value(x, lambda v: round(float(v), 3) + 0.0) for x in df[c]] for k, c in STATS_FLOATS.items() if c in df},
        **{k: [value(x, int) for x in df[c]] for k, c in STATS_INTS.items() if c in df},
        **{c: [relaxed_reasons.index(value(x, str)) for x in df[c]] for c in why},
        **refs,
        **({f"type_{k}": v for k, v in types.items()} if geometry else {}),
    })


def spglib_cell(lattice, frac, species):
    # Missing rows after joining relaxed cells can contain NaN instead of None.
    if not all(hasattr(part, "__len__") and len(part) for part in (lattice, frac, species)):
        return None
    if len(lattice) != 9 or len(frac) != 3 * len(species):
        return None
    kinds = {element: i for i, element in enumerate(dict.fromkeys(species), start=1)}
    return (
        [lattice[0:3], lattice[3:6], lattice[6:9]],
        [frac[i : i + 3] for i in range(0, len(frac), 3)],
        [kinds[element] for element in species],
    )


def prototype(cell):
    """Wyckoff prototype of one cell (lattice rows flat, fractional coordinates flat, species) at 0.1 Å, "" without a structure
    or a symmetry: the space group, then the Wyckoff letters of each element's orbits. Ali's ``symmetry_labels`` in
    ``sun_variants.py``, so the board and the SUN v2 study label structures the same way."""
    import spglib

    cell = spglib_cell(*cell)
    if cell is None:
        return ""
    numbers = cell[2]
    ds = spglib.get_symmetry_dataset(cell, symprec=0.1)
    if ds is None:
        return ""
    orbits = {}
    for i, rep in enumerate(ds.equivalent_atoms):
        orbits.setdefault(rep, (numbers[i], ds.wyckoffs[i]))
    by_element = {}
    for z, letter in orbits.values():
        by_element.setdefault(z, []).append(letter)
    return f"{ds.number}:" + ".".join(sorted("".join(sorted(v)) for v in by_element.values()))


def structure_types(df, run_name):
    """Anonymous formula (pymatgen's) and Wyckoff prototype of every attempt, the prototype for the raw cell and each energy
    model's relaxed cell, "" where there is none. Kept in TYPES by run_name, so a run is labelled once, on its first build."""
    from concurrent.futures import ProcessPoolExecutor

    from pymatgen.core import Composition

    cache = json.loads(gzip.decompress(TYPES.read_bytes())) if TYPES.exists() else {}
    cells = {"raw": (df.lattice, df.frac_coords), **{m: (df[f"relaxed_lattice_{m}"], df[f"relaxed_frac_coords_{m}"]) for m in ENERGY_MODELS if {f"relaxed_lattice_{m}", f"relaxed_frac_coords_{m}"} <= set(df.columns)}}
    old = cache.get(run_name)
    if not old or len(old["anon"]) != len(df) or not cells.keys() <= old.keys():  # labelled again when the run's attempts or relaxed cells change
        out = {"anon": [Composition(f).anonymized_formula if isinstance(f, str) else "" for f in df.reduced_formula]}
        with ProcessPoolExecutor(max_workers=8) as pool:
            for k, (lattice, frac) in cells.items():
                out[k] = list(pool.map(prototype, zip(lattice, frac, df.species), chunksize=256))
        cache[run_name] = out
        TYPES.parent.mkdir(parents=True, exist_ok=True)
        TYPES.write_bytes(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
    return cache[run_name]


def vendi(labels, keep):
    """Vendi score of the labels kept, the exponential of their Shannon entropy, as the evaluator's
    ``compute_vendi_score_with_uncertainty``; None when nothing is kept."""
    k = Counter(x for x, ok in zip(labels, keep) if ok and x)
    n = sum(k.values())
    return round(math.exp(-sum(c / n * math.log(c / n) for c in k.values())), 4) if n else None


def rarefied(labels, keep, draws=10, drop=None):
    """Vendi score of the structures kept, the mean over ``draws`` fixed draws of RAREFY of them, or all of them when fewer
    are kept, since a Vendi score grows with the number of structures. A structure's label may be a list, for structures
    that count several, such as their elements. Labels for which ``drop`` is true are left out inside each draw, so a run
    that makes more of them scores lower."""
    import random

    idx = [i for i, ok in enumerate(keep) if ok and labels[i] not in (None, "", [])]

    def score(sub):
        return vendi([x for i in sub if not (drop and drop(labels[i])) for x in (labels[i] if isinstance(labels[i], list) else [labels[i]])], itertools.repeat(True))

    if len(idx) <= RAREFY:
        return score(idx)
    s = [score(random.Random(s).sample(idx, RAREFY)) for s in range(draws)]
    return None if None in s else round(sum(s) / draws, 4)


def diversity(df):
    """Rarefied Vendi scores of the valid structures' elements, element counts and space groups at 0.1 Å, raw and relaxed.
    An element counts once per structure it appears in, as in Composition drift. Relaxed space groups are the mean over the
    energy models present, as in Symmetry drift, and elements and element counts do not change on relaxation. Returns the
    raw and relaxed values and each model's relaxed space-group score."""
    ok = [x == 1 for x in df.valid]
    els = [sorted(set(re.findall(r"[A-Z][a-z]?", f))) if isinstance(f, str) else [] for f in df.reduced_formula]
    same = {"element": rarefied(els, ok), "element_count": rarefied([len(x) or None for x in els], ok)}

    def sg(c):
        return rarefied([number(x) for x in df[c]], ok) if c in df else None

    r = {m: x for m in ENERGY_MODELS if (x := sg(f"relaxed_space_group_number_symprec0p1_{m}")) is not None}
    return {
        "raw": {**same, "space_group": sg("space_group_number_symprec0p1")},
        "relaxed": {**same, "space_group": round(sum(r.values()) / len(r), 4) if r else None},
    }, r


def cell_size(lattice, species):
    """Density in g/cm³, volume per atom in Å³ and packing fraction of one cell, None without a structure. The packing
    fraction takes covalent radii, as the evaluator's ``compute_packing_factor``. All three are the same for any cell of a
    structure, conventional or primitive."""
    import numpy as np

    if not (hasattr(lattice, "__len__") and len(lattice) == 9 and hasattr(species, "__len__") and len(species)):
        return None
    v = abs(float(np.linalg.det(np.reshape(np.asarray(lattice, dtype=float), (3, 3)))))
    if not v:
        return None
    mass, atoms = zip(*(atom(x) for x in species))
    packing = None if None in atoms else min(sum(atoms) / v, 1.0)  # capped at 1, as the evaluator
    return sum(mass) * 1.66053907 / v, v / len(species), packing  # amu/Å³ to g/cm³


@functools.cache
def atom(x):
    """Mass in amu and covalent-radius volume in Å³ of one element, None for the volume of Bk to Lr, which have no radius."""
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
    from pymatgen.core import Element

    r = CovalentRadius.radius.get(x)
    return float(Element(x).atomic_mass), None if r is None else 4 / 3 * math.pi * r**3


def cell_diversity(df, run_name):
    """Rarefied Vendi scores of the valid structures' anonymous formulas, Wyckoff prototypes, primitive-cell sizes and
    physical size, raw and relaxed. Prototypes leave out P1 inside each draw, since a P1 label holds only how many sites
    each element has. Physical size is the mean over density, volume per atom and packing fraction, each binned by
    SIZE_BINS. Relaxed prototypes and physical size are the mean over the energy models present, and formulas and sites
    stay as submitted. Returns the raw and relaxed values and each model's relaxed prototype and physical size scores."""
    ok = [x == 1 for x in df.valid]
    types = structure_types(df, run_name)
    same = {"formula_types": rarefied(types["anon"], ok), "site": rarefied(primitive_sites(df, run_name), ok)}

    def proto(k):
        return rarefied(types[k], ok, drop=lambda x: x.startswith("1:"))

    def size(lattice):
        s = [cell_size(x, y) for x, y in zip(lattice, df.species)]
        v = [rarefied([None if x is None or x[i] is None else str(int(x[i] // b)) for x in s], ok) for i, b in enumerate(SIZE_BINS)]
        return None if None in v else round(sum(v) / len(v), 4)

    rel = [m for m in ENERGY_MODELS if m in types]
    models = {"prototypes": {m: proto(m) for m in rel}, "size": {m: size(df[f"relaxed_lattice_{m}"]) for m in rel}}
    models = {k: {m: x for m, x in v.items() if x is not None} for k, v in models.items()}
    mean = {k: round(sum(v.values()) / len(v), 4) if v else None for k, v in models.items()}
    return {"raw": {**same, "prototypes": proto("raw"), "size": size(df.lattice)}, "relaxed": {**same, **mean}}, models


def primitive_sites(df, run_name):
    """Sites in each attempt's primitive cell at 0.1 Å (spglib, the call behind pymatgen's ``find_primitive``), None without a
    structure. Taken from the run's own ``n_sites_primitive`` when the results have it, else from PRIMITIVE_SITES, which keeps
    what earlier builds computed so a new run costs about a minute once."""
    import spglib

    if "n_sites_primitive" in df:
        return [None if number(x) is None else int(x) for x in df.n_sites_primitive]
    source = PRIMITIVE_SITES_CACHE if PRIMITIVE_SITES_CACHE.exists() else PRIMITIVE_SITES
    cache = json.loads(gzip.decompress(source.read_bytes())) if source.exists() else {}
    if len(cache.get(run_name, ())) != len(df):  # counted again when the run's attempts change
        def count(lattice, frac, species):
            cell = spglib_cell(lattice, frac, species)
            if cell is None:
                return None
            p = spglib.standardize_cell(cell, to_primitive=True, symprec=0.1, angle_tolerance=5)
            return None if p is None else len(p[2])

        cache[run_name] = [count(*x) for x in zip(df.lattice, df.frac_coords, df.species)]
        PRIMITIVE_SITES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PRIMITIVE_SITES_CACHE.write_bytes(gzip.compress(json.dumps(cache, separators=(",", ":")).encode(), mtime=0))
    out = cache[run_name]
    assert all(p is None or number(n) is None or number(n) % p == 0 for p, n in zip(out, df.n_sites)), f"{run_name}: a primitive cell does not divide its cell"
    return out


@functools.cache
def hull_systems(m):
    """How many reference phases each chemical system holds in energy model m's hull, from the dataset the evaluator's
    ``_retrieve_df`` loads; downloaded once and kept in the Hugging Face cache."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HULL_REPO, f"data/{HULLS[m]}-00000-of-00001.parquet", repo_type="dataset")
    return Counter(frozenset(x) for x in pd.read_parquet(path, columns=["species_at_sites"]).species_at_sites)


def hull_references(formulas):
    """For each attempt and energy model, the reference phases in its exact chemical system (Li-Fe-P-O for LiFePO4, not
    its subsystems); with none, its hull comes from lower-order phases only. None without a formula."""
    systems = [frozenset(re.findall(r"[A-Z][a-z]?", f)) if isinstance(f, str) else None for f in formulas]
    return {f"hull_refs_{m}": [None if e is None else hull_systems(m).get(e, 0) for e in systems] for m in ENERGY_MODELS}


def waterfall(parts, n, score):
    """Percent of (m)SUN each step takes, what is left after it, and the score with its total drop, pooled over views.

    Each part is one view's discoveries and the credit left after each step, in order."""
    base, scale = sum(d for d, _ in parts), 100 / (n * len(parts))
    shown, now, v = 0.0, base, {}
    for k in parts[0][1]:
        now = sum(p[k] for _, p in parts)
        # Each step is the change in the rounded running loss, so the steps add up to the total
        lost = round(100 * (base - now) / base, 1) if base else None
        v[k] = (-round(lost - shown, 1) or 0.0) if base else None  # or 0.0 turns -0.0 into 0.0
        v[f"{k}_left"] = round(scale * now, 2)
        shown = lost
    v[score] = round(scale * now, 2)
    v[f"{score}_drop"] = (-shown or 0.0) if base else None
    return v


def band_tabs(df, train):
    """Composition and Symmetry of one run, raw and relaxed. (m)SUN credit lost in bins the run fills above its training set's band."""
    ref = {
        "space_group": dict(enumerate(train["space_group"], 1)),
        "arity": dict(
            enumerate([*train["n_elements"][:4], sum(train["n_elements"][4:])], 1)
        ),
        "elements": train["elements"],
    }
    size = {k: sum(v.values()) for k, v in ref.items()}  # training structures, or element occurrences for elements
    ref = {k: {x: c / size[k] for x, c in v.items()} for k, v in ref.items()}
    els = [
        sorted(set(re.findall(r"[A-Z][a-z]?", f))) if isinstance(f, str) else None
        for f in df.reduced_formula
    ]
    tabs = {
        "composition": ("comp", ("arity", "elements")),
        "symmetry": ("sym", ("space_group",)),
    }

    def keep(sg, valid, disc):
        """Credit each discovery keeps per check on one geometry, by attempt, with the shares taken over the valid structures."""
        rows = [
            (a, int(g), e)
            for a, (g, e, ok, good) in enumerate(zip(sg, els, sg.notna(), valid))
            if ok and e and good
        ]
        bins = {
            "space_group": [[g] for _, g, _ in rows],
            "arity": [[min(len(e), 5)] for _, _, e in rows],
            "elements": [e for _, _, e in rows],
        }
        out = {}
        for k, b in bins.items():
            share = Counter(x for xs in b for x in xs)
            n = sum(share.values())
            band = {
                x: (t := ref[k].get(x, 0))
                + 2 * math.sqrt(max(t, 1 / n) * (1 - t) * (1 / n + 1 / size[k]))
                for x in share
            }  # 2 binomial sigmas of the difference between the run and its training set
            out[k] = {
                a: sum(min(1, band[x] * n / share[x]) for x in xs) / len(xs)
                for xs, (a, _, _) in zip(b, rows)
                if disc[a]
            }
        return out

    def steps(sg, valid, sun, msun):
        """Per tab, the discoveries of one geometry and the credit left after each step."""
        disc = (df[sun].fillna(False) | df[msun].fillna(False)).astype(bool).to_numpy()
        K = keep(df[sg], df[valid].fillna(False).astype(bool).to_numpy(), disc)
        out = {}
        for tab, (prefix, checks) in tabs.items():
            credit, left = dict.fromkeys(disc.nonzero()[0], 1.0), {}
            for k in checks:
                credit = {a: c * K[k].get(a, 1) for a, c in credit.items()}
                left[f"{prefix}_{k}"] = sum(credit.values())
            out[tab] = (len(credit), left)
        return out

    sg = (
        "space_group_number_symprec0p1"
        if "space_group_number_symprec0p1" in df
        else "space_group_number"
    )
    views = {"raw": [steps(sg, "valid", "raw_sun", "raw_msun")]}
    views["relaxed"] = [
        steps(
            f"relaxed_space_group_number_symprec0p1_{m}",
            f"relaxed_valid_{m}",
            f"relaxed_sun_{m}",
            f"relaxed_msun_{m}",
        )
        for m in ENERGY_MODELS
        if f"relaxed_space_group_number_symprec0p1_{m}" in df
    ]
    # Relaxed pools the energy models, as the relaxed (m)SUN is their mean
    return {
        mode: {
            k: x
            for tab in tabs
            for k, x in waterfall([p[tab] for p in parts], len(df), tab).items()
        }
        for mode, parts in views.items()
        if parts
    }


def scored_package(sid):
    """The package root of one set, with the flags and duplicate pairs of its rescored run when it has one."""
    run = REMATCHED / sid
    if not run.exists():
        return PACKAGE
    import pandas as pd

    for folder in ("raw", "relaxed", "per_attempt", "duplicates"):
        (RESCORED / folder).mkdir(parents=True, exist_ok=True)
    raw, relaxed, attempts, pairs = (RESCORED / f.format(sid) for f in ("raw/{}.csv.gz", "relaxed/{}.relaxed_structures.parquet", "per_attempt/{}.parquet", "duplicates/{}.duplicate_pairs.parquet"))
    for link, target in ((raw, PACKAGE / raw.relative_to(RESCORED)), (relaxed, PACKAGE / relaxed.relative_to(RESCORED)), (attempts, run / "structures.parquet")):
        if not link.is_symlink():
            link.symlink_to(target)
    source = run / "pairs.parquet"
    if not pairs.exists() or pairs.stat().st_mtime < source.stat().st_mtime:
        pd.read_parquet(source).rename(columns={"view": "geometry"}).to_parquet(pairs)
    return RESCORED


def sample_curves(root, sid, table):
    """Unique, novel, unique and novel, and (m)SUN rates against the number of attempts, per view."""
    from lemat_genbench.hacking import budgets, package

    pairs = package.duplicate_pairs(root, sid)
    grid, sun_msun = budgets.set_curves(root, sid)
    items = {}
    for view in ("raw", *package.MODELS):
        valid, novel = (package.flag(table, k if view == "raw" else f"relaxed_{k}_{view}") for k in ("valid", "novel"))
        mine = pairs[pairs["geometry"] == view]
        items[view] = {
            "unique": budgets.keep_first_items(mine, valid, valid),
            "novel": [(int(a), ()) for a in novel.nonzero()[0]],
            "un": budgets.keep_first_items(mine, valid & novel, valid),
        }
    items["relaxed_mean"] = {k: [x for m in package.MODELS for x in items[m][k]] for k in items["raw"]}
    return {"grid": grid, "geometries": {
        view: {k: budgets._curve(len(table), xs, grid, len(package.MODELS) if view == "relaxed_mean" else 1, budgets.CURVE_SETTINGS["z"]) for k, xs in ks.items()} | {"sun_msun": sun_msun[view]}
        for view, ks in items.items()
    }}


def tab_terms(sid, group):
    """Rediscoveries per view of one package set, with its novelty lost, budgets and sample-size curves."""
    path = TABS / f"{sid}.json"
    root = scored_package(sid)
    files = [root / f.format(sid) for f in PACKAGE_FILES]
    if missing := [f.name for f in files if not f.exists()]:
        SKIPPED[sid] = f"no {', '.join(missing)} in {PACKAGE.name}"
        return None
    splits = TRAINING_SPLITS.get(group)
    training = [splits / "train.csv", splits / "val.csv"] if splits else []
    if missing := [f for f in training if not f.exists()]:
        raise SystemExit(f"{sid} needs the {group} training split {missing[0]}")

    # A cached file is reused only while the rules, the training group and every input file are unchanged
    key = {
        "version": TABS_VERSION,
        "group": group,
        **{
            f"{f.parent.name}/{f.name}": [f.stat().st_size, f.stat().st_mtime_ns]
            for f in files + training
        },
    }
    if path.exists() and (old := json.loads(path.read_text())).get("key") == key:
        return old
    try:
        from lemat_genbench.hacking import (
            budgets,
            novelty_loss,
            package,
            rediscoveries,
        )
    except ImportError as e:
        raise SystemExit(
            f"{sid} has no file in {TABS}. Run the build once in the project environment, uv run python leaderboard/build_data.py ({e})"
        )

    # Rediscoveries need the run's training splits, so baselines and other sets get none
    found = (
        rediscoveries.set_rediscoveries(root, sid, training, JOBS)[0]
        if training
        else {}
    )
    views = {view: {"rediscoveries": found.get(view)} for view in rediscoveries.VIEWS}
    # SUN or mSUN attempts per view, so the build can check the run's parquet agrees with the package
    flags = {"raw": ("raw_sun", "raw_msun")} | {
        m: (f"relaxed_sun_{m}", f"relaxed_msun_{m}") for m in package.MODELS
    }
    table = package.per_attempt(
        root,
        sid,
        columns=[*novelty_loss.COLUMNS, "valid", *(c for cs in flags.values() for c in cs)],
    )
    hits = {
        view: (package.flag(table, a) | package.flag(table, b)).nonzero()[0].tolist()
        for view, (a, b) in flags.items()
    }
    out = {
        "key": key,
        "n": len(table),
        "hits": hits,
        "lost": [round(float(x), 4) for x in novelty_loss.lost_per_attempt(table)],
        "budgets": budgets.set_rows(root, sid),
        "curves": sample_curves(root, sid, table),
        "views": views,
    }

    # Written to a temporary file first, so a stopped build never leaves half a file
    TABS.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, default=float, separators=(",", ":")))
    tmp.replace(path)
    return out


def tab_check(df, terms):
    """Why the run's parquet and its package set disagree, or None when their attempts and SUN or mSUN attempts match."""
    if len(df) != terms["n"]:
        return f"{len(df)} attempts in the parquet, {terms['n']} in the package"
    for view, hits in terms["hits"].items():
        sun, msun = (
            ("raw_sun", "raw_msun")
            if view == "raw"
            else (f"relaxed_sun_{view}", f"relaxed_msun_{view}")
        )
        if sun not in df:
            continue
        mine = (df[sun].fillna(False) | df[msun].fillna(False)).astype(bool)
        if mine.to_numpy().nonzero()[0].tolist() != hits:
            return f"{view} (m)SUN attempts differ from the package"
    return None


def novelty_lost(n, terms):
    """Raw (m)SUN lost to structures that stop being novel once relaxed, per 100 attempts and as a share."""
    disc = terms["hits"]["raw"]
    lost = sum(terms["lost"][a] for a in disc)
    # The part that comes back as Relaxed rediscoveries, per energy model then averaged
    found = [terms.get("views", {}).get(m, {}).get("rediscoveries") for m in ENERGY_MODELS]
    back = None if None in found else sum(len(set(disc) & set(r)) for r in found) / len(found)
    return {
        "novelty_lost": -round(100 * lost / n, 2) or 0.0,
        "novelty_lost_drop": (-round(100 * lost / len(disc), 1) or 0.0) if disc else None,
        "novelty_lost_rediscovered": None if back is None else round(100 * back / n, 2),
    }


def rediscovered(n, terms):
    """Rediscoveries per 100 attempts, raw and as the mean of the energy models, None without training splits."""
    out = {}
    for mode, views in (("raw", ("raw",)), ("relaxed", ENERGY_MODELS)):
        found = [terms["views"][v]["rediscoveries"] for v in views]
        out[mode] = {"rediscoveries": None if None in found else round(100 * sum(map(len, found)) / (n * len(found)), 2)}
    return out


def novelty_scores(sid, modes, rankings=None):
    """SF-SUN, ×-SUN and unique prototypes of one run, with the share of (m)SUN that SF-SUN drops.

    They come from the run's own summary, unless NOVELTY has the run.
    """
    own = {
        mode: {name: round(ranks[key], 2) for name, key in NOVELTY_RANKINGS.items() if ranks.get(key) is not None}
        for mode, ranks in (rankings or {}).items()
    }
    for mode, scores in read_optional_json(NOVELTY).get(sid, own).items():
        values = modes[mode]["values"]
        values.update(scores)
        if values["sun_msun"] and scores.get("sf_sun") is not None:
            values["sf_sun_drop"] = -round(100 * (1 - scores["sf_sun"] / values["sun_msun"]), 1) or 0.0


def rematched(folder):
    """The run's folder scored again by rematch.py, or its own when it has none."""
    new = REMATCHED / folder.name
    if new.exists():
        return new
    print(f"{folder.name}: still scored with the ordinary matcher, run rematch.py")
    return folder


def package_geometry(df, sid):
    """Add a snapshot run's atoms from the geometry package, in the bundle layout (lattice rows and
    fractional coordinates flat). The package is plain data read as JSON and arrays, never as objects;
    the asserts hold it to the run's attempts, site counts and site order."""
    import pandas as pd

    raw = pd.read_csv(PACKAGE / "raw" / f"{sid}.csv.gz")
    assert raw.sample_id.str.rsplit("_", n=1).str[1].astype(int).tolist() == df.attempt_index.tolist(), sid
    d = [json.loads(x) if isinstance(x, str) else None for x in raw.structure]  # empty: no structure parsed
    assert all(len(s["species"]) == 1 and s["species"][0]["occu"] == 1 for x in d if x for s in x["sites"]), f"{sid}: disordered site"
    df["species"] = [x and [s["species"][0]["element"] for s in x["sites"]] for x in d]
    df["lattice"] = [x and [a for row in x["lattice"]["matrix"] for a in row] for x in d]
    df["frac_coords"] = [x and [a for s in x["sites"] for a in s["abc"]] for x in d]
    n_sites = df.n_sites.notna()
    assert (df.species[n_sites].map(len) == df.n_sites[n_sites]).all(), f"{sid}: site counts differ"
    def flat(v):
        return [a for row in v for a in row]
    rel = pd.read_parquet(PACKAGE / "relaxed" / f"{sid}.relaxed_structures.parquet", columns=["attempt_index", "model", "species", "lattice", "frac_coords"])
    for m, g in rel.groupby("model"):
        g = g.set_index("attempt_index")
        assert all(list(s) == df.species[i] for i, s in g.species.items()), f"{sid}: {m} reorders sites"
        df[f"relaxed_lattice_{m}"] = df.attempt_index.map(g.lattice.map(flat))
        df[f"relaxed_frac_coords_{m}"] = df.attempt_index.map(g.frac_coords.map(flat))


def export_stats(folder, run, terms, relaxed_reasons, columns):
    """Write site/data/stats/<id>.json for the statistics page: every summary value, the run record,
    the sample-size curves when the run has them, and the per-attempt columns of the relaxed structures."""
    def read(name):
        return json.loads((folder / name).read_text()) if (folder / name).exists() else None
    def clean(v):
        return None if isinstance(v, float) and not math.isfinite(v) else v
    # `details` holds the evaluator's paths; drop any other text that looks like a local path too.
    # No local paths, no hardware.
    summary = {k: clean(v) for k, v in read("summary.json").items() if k not in ("details", "timing_gpu") and not (isinstance(v, str) and re.search(r"(^|\s)[/~]", v))}
    measured = read_optional_json(COMPUTE).get(run["run_name"], {})
    if (measured_s := number(measured.get("gpu_seconds_per_1000"))) is not None:
        summary["gpu_seconds_per_1000"] = measured_s
        if measured.get("precision"):
            summary["timing_precision"] = measured["precision"]
    record = read("run.json") or {}
    benchmarks = record.get("benchmarks") or {}
    sun = (benchmarks.get("sun") or {}).get("metadata") or {}
    curves = read("sample_size_curves.json")
    (curves or {}).pop("forecast", None)  # fitted on the counts before rematch.py, and not shown
    # The run's curves are drawn again from its package set, so they follow the board's matching and carry (m)SUN
    if curves and terms and terms["curves"]["grid"] != curves["grid"]:
        print(f"{run['id']}: no (m)SUN curve, its grid differs from the sample size curves")
    elif curves and terms:
        for g, c in terms["curves"]["geometries"].items():
            if g in curves["geometries"]:
                curves["geometries"][g].update(c)
    for series in (s for g in (curves or {}).get("geometries", {}).values() for s in g.values()):
        for k, xs in series.items():
            series[k] = [None if x is None else round(x, 5) for x in xs]
    STATS.mkdir(parents=True, exist_ok=True)
    write(STATS / f"{run['id']}.json.gz", {
        "run": run["id"],
        "summary": summary,
        "record": {
            **{k: record[k] for k in RECORD if record.get(k) is not None},
            "energy_model_configs": {m: {k: v for k, v in c.items() if k != "device"} for m, c in (record.get("energy_model_configs") or {}).items()} or None,
            "sun_thresholds": {k: sun[k] for k in ("stability_threshold", "metastability_threshold") if k in sun},
            "failed_families": sorted(k for k, b in benchmarks.items() if b and b.get("error")),
        },
        "curves": curves,
        "relaxed_reasons": relaxed_reasons,
        "columns": columns,
    })


def write(path, obj):
    """Write one run's page data gzipped. mtime=0 keeps the bytes the same when the data is,
    so an unchanged run does not change on the Space."""
    path.write_bytes(gzip.compress(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(), mtime=0))


def subsystems(system):
    """Every chemical system made of some of the elements of system, itself included."""
    s = sorted(system)
    return [frozenset(c) for k in range(1, len(s) + 1) for c in itertools.combinations(s, k)]


def stable_ids(entries):
    """The immutable_id of the entries [(id, composition, energy)] on their convex hull."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    return [e.name for e in PhaseDiagram([PDEntry(Composition(c), energy, name=i) for i, c, energy in entries]).stable_entries]


def hull_offsets(task):
    """Each structure's E above hull from the phases of one chemical system, minus the run's: (energy model,
    [(raw or relaxed, difference)]). The hull at a composition is its lowest-energy mix of phases, a linear
    program as on the page; pymatgen's PhaseDiagram stalls on the systems of ten and more elements some runs have."""
    from pymatgen.core import Composition
    from scipy.optimize import linprog

    m, phases, structures = task
    els = sorted({el for f, _ in phases for el in re.findall(r"[A-Z][a-z]?", f)})
    def fractions(f):
        return [Composition(f).get_atomic_fraction(el) for el in els]
    mix = [list(x) for x in zip(*map(fractions, (f for f, _ in phases)))]
    hull = functools.cache(lambda f: linprog([ef for _, ef in phases], A_eq=mix, b_eq=fractions(f), bounds=(0, None), method="highs").fun)
    return m, [(mode, ef - hull(f) - e) for mode, f, ef, e in structures]


def export_hulls(parquets):
    """Write the LeMat-Bulk phases on each energy model's convex hull that the structure viewer needs, then
    check that they give back every structure's E above hull.

    A phase on the hull of its own chemical system is on the hull of every system containing it, so each is
    written once, as [id, formula, E_f ORB, E_f MACE, E_f UMA] in eV/atom (null where it is not on that
    model's hull), to HULL/<El>.json.gz for the element of it the viewer's structures use least. A system's
    hull is then the phases in its elements' files made only of its elements. E_f is against the evaluator's
    PBE elemental energies, as the structures' formation energies are; any shared reference leaves the hull
    distances unchanged."""
    if not parquets:
        return

    from multiprocessing import Pool

    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from pymatgen.core import Composition

    mu = {el: v["pbe"] for el, v in json.loads(ELEMENT_ENERGIES.read_text()).items()}
    keys = [f"{a}_{m}" for m in ENERGY_MODELS for a in ("formation_energy", "e_above_hull", "relaxed_formation_energy", "relaxed_e_above_hull")]
    df = pd.concat([pd.read_parquet(p, columns=[c for c in ["reduced_formula", *keys] if c in pq.read_schema(p).names]) for p in parquets], ignore_index=True)
    df = df[df.reduced_formula.notna()].reset_index(drop=True)
    df["system"] = [frozenset(re.findall(r"[A-Z][a-z]?", f)) for f in df.reduced_formula]
    use = Counter(el for s in df.system for el in s)
    systems = set(df.system)
    phases = defaultdict(lambda: [None] * (1 + len(ENERGY_MODELS)))  # immutable_id -> [formula, E_f per energy model]
    with Pool(8) as pool:
        for k, m in enumerate(ENERGY_MODELS, 1):
            split = pd.read_parquet(hf_hub_download(HULL_REPO, f"data/{HULLS[m]}-00000-of-00001.parquet", repo_type="dataset"), columns=["immutable_id", "energy", "species_at_sites"])
            entries = {i: (dict(Counter(sp)), float(e)) for i, e, sp in zip(split.immutable_id, split.energy, split.species_at_sites)}
            by_system = defaultdict(list)
            for i, (c, e) in entries.items():
                by_system[frozenset(c)].append((i, c, e))
            need = {s for v in systems for s in subsystems(v) if s in by_system}
            for ids in pool.imap_unordered(stable_ids, ([x for s in subsystems(p) for x in by_system.get(s, ())] for p in need), chunksize=64):
                for i in ids:
                    c, e = entries[i]
                    row = phases[i]
                    formula = Composition(c).reduced_formula
                    assert row[0] in (None, formula), f"{i} is {row[0]} in one hull and {formula} in another"
                    row[0] = formula
                    row[k] = round((e - sum(n * mu[el] for el, n in c.items())) / sum(c.values()), 5) + 0.0
        files = {el: [] for el in use}
        for i, row in sorted(phases.items(), key=lambda x: (x[1][0], x[0])):
            files[min(set(re.findall(r"[A-Z][a-z]?", row[0])), key=lambda el: (use[el], el))].append([i, *row])
        HULL.mkdir(parents=True, exist_ok=True)
        for el, rows in files.items():
            write(HULL / f"{el}.json.gz", rows)
        # The check reads the files back and picks each system's phases the way the page does.
        shipped = {el: [(frozenset(re.findall(r"[A-Z][a-z]?", r[1])), r) for r in json.loads(gzip.decompress((HULL / f"{el}.json.gz").read_bytes()))] for el in files}

        def tasks():
            for v, g in df.groupby("system", sort=False):
                rows = [r for el in v for s, r in shipped[el] if s <= v]
                for k, m in enumerate(ENERGY_MODELS, 2):
                    structures = [
                        (mode, f, ef, e)
                        for mode, a in (("raw", ""), ("relaxed", "relaxed_"))
                        if f"{a}e_above_hull_{m}" in g
                        for f, ef, e in zip(g.reduced_formula, g[f"{a}formation_energy_{m}"], g[f"{a}e_above_hull_{m}"])
                        if pd.notna(ef) and pd.notna(e)
                    ]
                    if structures:
                        yield m, [(r[1], r[k]) for r in rows if r[k] is not None], structures

        offsets = defaultdict(list)
        for m, out in pool.imap_unordered(hull_offsets, tasks(), chunksize=64):
            for mode, x in out:
                offsets[m, mode].append(abs(x))
    for (m, mode), xs in sorted(offsets.items()):
        xs.sort()
        print(f"hull check {m} {mode}: {len(xs)} structures, |E above hull - run's| median {xs[len(xs) // 2]:.1e}, max {xs[-1]:.1e} eV/atom, {sum(x > 1e-4 for x in xs)} above 1e-4")
    assert all(xs[-1] < 1e-4 for xs in offsets.values()), "the hull files do not give back the runs' E above hull"
    size = sum(p.stat().st_size for p in HULL.glob("*.json.gz"))
    largest = max((p.stat().st_size for p in HULL.glob("*.json.gz")), default=0)
    print(f"{len(phases)} hull phases in {len(files)} files -> {HULL} ({size / 1e6:.1f} MB, largest {largest / 1e3:.0f} kB)")


def stats_fields(v2):
    """What every statistics page shares: the meaning of each summary field, the metrics with relaxed
    values and the attempt statuses."""
    relaxed = [
        {"label": c["label"], "kind": c["kind"], "unit": c["unit"], "keys": c["keys"], "denominator": c.get("denominator"),
         "key": c["relaxed"]["key"], "models": c["relaxed"]["models"], "provisional": bool(c["relaxed"].get("provisional"))}
        for c in v2["columns"] if (c.get("relaxed") or {}).get("key")
    ]
    return {"fields": v2["summary_fields"], "relaxed": relaxed, "statuses": v2["statuses"], "energy_models": v2["energy_models"]}


def build_v2_run(sub, models, v1_papers, fields):
    """One protocol v2 run from its submission record merged with its summary, measured on the relaxed
    structures by default and on the submitted ones in its raw mode."""
    n = sub["n_attempts"]
    counts = {key: number(sub.get(V2_FIELDS[key])) for key, (source, *_rest) in RATES.items() if source}
    values = {key: number(sub.get(V2_FIELDS.get(key))) for key in VALUES}
    modes = {"relaxed": relaxed_measured(sub, n, counts, values, fields), "raw": {**measured(n, counts, values), "models": None}}
    model = {"Oqmd": "OQMD"}.get(sub["model_name"], sub["model_name"])
    meta = models.get(model, {})
    source = sub["sample_source"]
    kind = sub.get("baseline") or ("in" if source == "database_draw" else None)
    label = V2_TRAINING.get(sub["training_set"])
    note = (sub.get("training_set_note") or "").strip()
    training = [] if kind else [label] if label else [note.split(" (")[0]]
    checkpoint = sub.get("checkpoint_url") or meta.get("checkpoint")
    sampled_by = {"sampled_pretrained": "benchmark", "sampled_own_training": "benchmark", "sampled_own_model": "benchmark" if checkpoint else "submitter", "submitted": "submitter"}.get(source)
    sampling = re.sub(r"^ours; ", "", sub.get("sampling_note") or "") or None
    measured_compute = read_optional_json(COMPUTE).get(sub["run_name"], {})
    measured_seconds = number(measured_compute.get("gpu_seconds_per_1000"))
    seconds = measured_seconds if measured_seconds is not None else number(sub.get("gpu_seconds_per_1000"))
    gpu_name = measured_compute.get("gpu") if measured_seconds is not None and measured_compute.get("gpu") else sub.get("timing_gpu")
    precision = measured_compute.get("precision") if measured_seconds is not None and measured_compute.get("precision") else sub.get("timing_precision")
    timing = {} if seconds is None else {"gpu": gpu_name, "gpu_hours": round(seconds * n / 1000 / 3600, 4), "precision": precision, "measured": measured_seconds is not None}
    measured_extra = {k: v for k, v in measured_compute.items() if k not in ("gpu", "gpu_seconds_per_1000", "precision")}
    disclosed_compute = {
        key: value
        for key in ("batch_size", "peak_vram_gb")
        if (value := number(sub.get(key))) is not None
    }
    extra = measured_extra | disclosed_compute
    if "peak_vram_gb" in disclosed_compute:
        extra.pop("peak_vram_lower_bound", None)
        if sub.get("peak_vram_lower_bound") is True:
            extra["peak_vram_lower_bound"] = True
    cost = {"gpu_hours": None if seconds is None else round(seconds / 360, 4), "batch": extra.get("batch_size"), "peak_vram": extra.get("peak_vram_gb")}
    cost["gb_hours"] = None if None in (cost["gpu_hours"], cost["peak_vram"]) else round(cost["gpu_hours"] * cost["peak_vram"], 4)
    cost["grade_speed"] = None if cost["gpu_hours"] is None else round(grade("half_point", SPEED_ANCHOR, cost["gpu_hours"]), 6)
    for m in modes.values():  # compute does not change with relaxation, what it finds does
        m["values"].update(cost)
        found = m["values"]["sun_msun"]
        timed = cost["gpu_hours"] is not None and "L4" in (gpu_name or "")
        m["values"]["gpu_hours_per_sun"] = round(10 * cost["gpu_hours"] / found, 4) if timed and found else None
    date = stamp_date(sub.get("timestamp"))
    notes = (sampling[0].upper() + sampling[1:] + ".") if kind else f"Training data: {note}." if note and note.lower() != (label or "").lower() else None
    fid_models = [m.upper() for m in ENERGY_MODELS if number(sub.get(f"distribution_frechet_distance_{m}")) is not None]
    fid_complete = len(fid_models) == len(ENERGY_MODELS)
    if fid_models and not fid_complete:  # The scorer drops a model from the FID when any structure lacks its embedding.
        notes = " ".join(filter(None, [notes, f"FID averages {' and '.join(fid_models)} only, so it is not comparable with other runs."]))
    run = {
        "id": slug(" ".join([model, *training, "v2"])),
        "model": model,
        "training": training,
        "group": "Baseline" if kind else label or "Other",
        "baseline": kind,
        "notes": notes,
        "fid_complete": fid_complete,
        "paper": sub.get("paper_url") or meta.get("paper") or v1_papers.get(model),
        "code": sub.get("code_url") or meta.get("code"),
        "checkpoint": checkpoint,
        "sampled_by": sampled_by,
        "family": None if kind else meta.get("family") or sub.get("family"),
        "post_training": None if kind else meta.get("post_training") or sub.get("post_training") or "none",
        "post_training_note": meta.get("post_training_note") or sub.get("post_training_note"),
        "protocol": "v2",
        "sampling": None if kind else {
            "note": sampling, "raw": bool(sub.get("raw")),
            **{k: sub[k] for k in ("n_drawn", "rejection_filter") if sub.get(k) is not None},
        },
        "compute": {**timing, **extra} or None,
        "structures": {"visibility": visibility(sub)},
        "prerelaxed": False,
        "run_name": sub["run_name"],
        "date": date,
        **modes["relaxed"],
        "modes": modes,
    }
    run["tier"] = tier(run)
    df = None
    if "folder" in sub and (sub["folder"] / "structures.parquet").exists():
        import pandas as pd

        df = pd.read_parquet(sub["folder"] / "structures.parquet").sort_values("attempt_index", ignore_index=True)
    # Composition and Symmetry from the run's training set, private runs included since only the aggregate leaves the build.
    train = read_optional_json(TRAINING_SETS).get(run["group"])
    if train and df is not None:
        for mode, v in band_tabs(df, train).items():
            modes[mode]["values"].update(v)
    # Diversity as Vendi scores over the valid structures, for every run with a parquet, private runs included since only the scores leave the build.
    if df is not None and {"valid", "reduced_formula"} <= set(df.columns):
        d, per_model = diversity(df)
        for mode, v in d.items():
            modes[mode]["values"].update(v)
        modes["relaxed"]["models"]["space_group"] = per_model or None
        if "lattice" not in df and (PACKAGE / "raw" / f"{sub['folder'].name}.csv.gz").exists():
            package_geometry(df, sub["folder"].name)
        if {"lattice", "species", "frac_coords"} <= set(df.columns):
            d, per_model = cell_diversity(df, run["run_name"])
            for mode, v in d.items():
                modes[mode]["values"].update(v)
            modes["relaxed"]["models"].update({k: v or None for k, v in per_model.items()})
    # The package terms count only when the package set is the same run as the parquet, attempt for attempt
    sid = sub["folder"].name if "folder" in sub else None
    terms = tab_terms(sid, run["group"]) if sid else None
    if terms and (why := "no structures.parquet" if df is None else tab_check(df, terms)):
        SKIPPED[sid] = why
        terms = None
    novelty_scores(sid, modes, sub.get("rankings"))
    if terms:
        for mode, v in rediscovered(len(df), terms).items():
            modes[mode]["values"].update(v)
        modes["raw"]["values"].update(novelty_lost(len(df), terms))
    # Drop from 2,500 attempts to all of them, with the repeated discoveries that cause it, faded under 1% of (m)SUN
    for row in terms["budgets"] if terms else []:
        a, b = row["at_2500_pct"], row["at_n_pct"]
        if row["view"] in modes and a > 0:
            modes[row["view"]]["values"].update(
                drop_2500=-round(100 * (a - b) / a, 1) or 0.0,
                drop_2500_repeats=round(row["n_hits"] - b * row["n_attempts"] / 100),
                drop_2500_dim=a - b < 0.01 * a,
            )
    if run["structures"]["visibility"] == "public":
        export_structures(sub["folder"], run, modes["raw"]["counts"], modes["relaxed"], terms)
    return run


# One plain sentence per column, shown first in its tooltip; the definition above stays as the detail.
PLAIN = {
    "sun_msun": "How many of the generated structures are new materials that could plausibly exist. The main ranking.",
    "sun": "New, distinct materials predicted to be stable. No mix of LeMat-Bulk entries with the same elements has lower energy.",
    "msun": "New, distinct materials just short of stable (within 0.1 eV/atom), close enough that many could still be made.",
    "valid": "Structures that pass basic physical sanity checks.",
    "charge_neutral": "The charges of the ions balance, as in real compounds.",
    "distance_valid": "No two atoms are unrealistically close.",
    "plausibility_valid": "Density, cell shape and symmetry look like those of a real crystal.",
    "unique": "Structures that do not repeat another structure of the same submission.",
    "novel": "Structures absent from LeMat-Bulk, about 5 million computed entries from Materials Project, Alexandria and OQMD.",
    "stable": "Structures predicted to be stable, whether new or already known.",
    "unique_in_stable": "Stable structures, each repeat counted once.",
    "metastable": "Structures just short of stable (within 0.1 eV/atom of the hull), whether new or already known. Stable structures are not counted here.",
    "unique_in_metastable": "Metastable structures, each repeat counted once.",
    "ehull": "On average, how far the structures are from being stable.",
    "ehull_std": "How much that distance from stability varies between structures.",
    "ehull_ensemble_std": "How much the three energy models disagree; high values mean the energies are less certain.",
    "formation": "Average energy released when the structures form from their elements. Shown for context.",
    "formation_std": "How much the formation energy varies between structures.",
    "rmsd": "How far the atoms move when a structure settles into its nearest energy minimum; small means it was generated close to equilibrium.",
    "rmsd_std": "How much that movement varies between structures.",
    "js": "How closely the mix of symmetries and compositions matches LeMat-Bulk.",
    "mmd": "How closely the spread of volumes and densities matches LeMat-Bulk.",
    "fid": "How much the structures resemble LeMat-Bulk, as seen by the energy models.",
    "element": "About how many equally common elements the structures use.",
    "element_count": "About how many equally common element counts the structures have.",
    "formula_types": "About how many equally common formula types the structures have.",
    "space_group": "About how many equally common space groups the structures fall in.",
    "prototypes": "About how many equally common crystal prototypes the structures have.",
    "site": "About how many equally common primitive-cell sizes the structures have.",
    "size": "How varied the structures are in density, volume per atom and packing.",
    "hhi_production": "How much the production of the elements used is concentrated in a few countries.",
    "hhi_reserve": "How much the known reserves of the elements used are concentrated in a few countries.",
    "hhi_combined": "Production and reserve concentration together. Shown for context.",
    "grade_speed": "How fast the model samples, from 0 to 1.",
    "comp_arity": "The part of the discoveries lost because the model makes more compounds of a given number of elements than its training data does.",
    "comp_elements": "The part lost because the model uses elements more often than its training data does.",
    "composition": "The discoveries left once crowded element counts and elements are taken out.",
    "sym_space_group": "The part of the discoveries lost because the model crowds into space groups more than its training data does, mostly P1 and other low-symmetry groups.",
    "symmetry": "The discoveries left once crowded space groups are taken out.",
    "sf_sun": "The discoveries that are more than a known crystal with one element swapped for its neighbor in the same column.",
    "x_sun": "The discoveries left when similar elements count as the same element, as MatterGen2 defines it.",
    "shuffles": "The part of SF-SUN that has the atoms of a known crystal on different sites.",
    "structure_types": "How many different arrangements of atoms the discoveries have, whatever their elements.",
    "gpu_hours_per_sun": "How much GPU time the model needs to find 1,000 new materials that could plausibly exist.",
    "drop_2500": "How much the model's discovery rate falls as it samples more, because it repeats itself.",
    "novelty_lost": "The discoveries per 100 attempts that match a LeMat-Bulk entry once relaxed.",
    "novelty_lost_rediscovered": "The structures known once relaxed that turn up as rediscoveries under Relaxed.",
    "rediscoveries": "LeMat-Bulk entries the model found without having them in its training data.",
    "n": "How many structures were submitted.",
    "gpu_hours": "How long sampling 10,000 structures took on a GPU.",
    "batch": "How many structures were generated at once.",
    "peak_vram": "How much GPU memory sampling needed.",
    "gb_hours": "Sampling time and memory combined, so lower is cheaper.",
}


def columns(fields):
    cols = []
    for key, (_, label, unit, direction, group, digits, definition) in RATES.items():
        cols.append(dict(key=key, label=label, unit=unit, dir=direction, group=group, digits=digits, kind="rate", def_=definition))
    for key, (_, label, unit, direction, group, digits, definition) in VALUES.items():
        cols.append(dict(key=key, label=label, unit=unit, dir=direction, group=group, digits=digits, kind="value", def_=definition))
    for key, (label, unit, direction, group, digits, definition) in DERIVED.items():
        kind = "grade" if key.startswith("grade_") else "value"
        cols.append(dict(key=key, label=label, unit=unit, dir=direction, group=group, digits=digits, kind=kind, def_=definition))
    for c in cols:
        # Whether the column changes with the v2 Raw | Relaxed switch, and whether its relaxed value is provisional.
        c["relaxed"] = ("none" if c["key"] in ("unique_in_stable", "unique_in_metastable", "novelty_lost", "novelty_lost_rediscovered")
                        else "mean" if c["key"] in fields or (c["key"] in DERIVED and c["key"] not in ("n", "grade_speed", *SAME_RELAXED)) else "raw")
        c["relaxed_provisional"] = bool(fields.get(c["key"], {}).get("provisional"))
        c["experimental"] = c["key"] in DERIVED and c["key"] != "n"
        c["plain"] = PLAIN[c["key"]]
        c["short"] = SHORT.get(c["key"], c["label"])
    return [{("def" if k == "def_" else k): v for k, v in c.items()} for c in cols]


def read_optional_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def board(rows, v2, snapshot, models=None):
    if models is None:
        models = read_optional_json(MODELS)
        models = {k: v for k, v in models.items() if not k.startswith("_")}
    runs = [run for run in (build_run(row, models) for row in rows) if run]
    v1_papers = {r["model"]: r["paper"] for r in runs if r["paper"]}
    fields = relaxed_fields(v2)
    runs += [build_v2_run(sub, models, v1_papers, fields) for sub in v2["submissions"]]
    unknown = sorted({r["model"] for r in runs if not r["baseline"]} - set(models)) if models else []
    if unknown:
        print(f"not in {MODELS.name}: {', '.join(unknown)}")
    ids = [run["id"] for run in runs]
    assert len(ids) == len(set(ids)), f"run ids must be unique: {sorted(i for i in ids if ids.count(i) > 1)}"
    cols = columns(fields)
    keys = {c["key"] for c in cols}
    assert all(k in keys for *_, view_cols in VIEWS for k in view_cols)
    assert all(k in dict((v, c) for v, *_, c in VIEWS)[vid] for vid, groups in VIEW_GROUPS.items() for *_, gc in groups for k in gc)
    return {
        "snapshot": snapshot,
        "source": RESULTS_REPO,
        "standard_n": STANDARD_N,
        "protocols": PROTOCOLS,
        "protocol_caveats": {"v2": v2["provisional_note"]},
        "training_groups": TRAINING_GROUPS + ["Other"],
        "training_sets": {k: v for k, v in read_optional_json(TRAINING_SETS).items() if k != "_comment"},
        "groups": [dict(id=g, label=label, description=d) for g, label, d in GROUPS],
        "columns": cols,
        "views": [dict(id=v, label=label, description=d, details=pts, columns=c, rank=RANK.get(v, "sun_msun"), ranking=v in RANKING, groups=[dict(label=gl, tip=gt, columns=gc) for gl, gt, gc in VIEW_GROUPS.get(v, [])]) for v, label, d, pts, c in VIEWS],
        "runs": sorted(runs, key=lambda r: -r["values"]["sun_msun"]),
    }


def main():
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    names = [n for n in api.list_repo_files(RESULTS_REPO, repo_type="dataset") if "/" not in n and n.endswith(".csv")]
    rows = []
    for name in names:
        frame = pd.read_csv(hf_hub_download(RESULTS_REPO, name, repo_type="dataset"))
        rows += frame.astype(object).where(frame.notna(), None).to_dict("records")
    root = Path(snapshot_download(V2_REPO, repo_type="space", allow_patterns=["data/index.json", "data/*/summary.json", "data/*/run.json", "data/*/sample_size_curves.json"])) / "data"
    v2 = json.loads((root / "index.json").read_text())
    gpus = {g["id"]: g["label"] for g in v2["gpus"]["gpus"]}
    for sub in v2["submissions"]:
        # The summary has every field; the run record adds the evaluation time. Code commits in `details` stay out.
        sub.update(json.loads((root / sub["path"] / "summary.json").read_text()))
        sub["timestamp"] = json.loads((root / sub["path"] / "run.json").read_text()).get("timestamp")
        sub["folder"] = root / sub["path"]
    local = [json.loads(p.read_text()) | {"folder": p.parent} for p in sorted(BUNDLES.glob("*/summary.json"))]
    replaced = {sub["submission_id"] for sub in local}
    v2["submissions"] = [sub for sub in v2["submissions"] if sub["submission_id"] not in replaced] + local
    hidden = read_optional_json(LOCAL / "hidden.json")  # {submission_id: reason}: runs to leave off the board
    v2["submissions"] = [sub for sub in v2["submissions"] if sub["submission_id"] not in hidden]
    for sub in v2["submissions"]:
        sub["timing_gpu"] = gpus.get(sub.get("timing_gpu"), sub.get("timing_gpu"))
    # Every run's structures, for its Composition and Symmetry. Only public runs' structures are exported.
    snapshot_download(V2_REPO, repo_type="space", allow_patterns=[f"data/{sub['path']}/structures.parquet" for sub in v2["submissions"] if "path" in sub])
    for sub in v2["submissions"]:
        if (folder := rematched(sub["folder"])) != sub["folder"]:
            sub.update(json.loads((folder / "summary.json").read_text()) | {"timing_gpu": sub["timing_gpu"], "folder": folder})
    start = time.time()
    data = board(rows, v2, date.today().isoformat())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    STATS.mkdir(parents=True, exist_ok=True)
    (STATS / "fields.json").write_text(json.dumps(stats_fields(v2), ensure_ascii=False, separators=(",", ":")))
    export_hulls([sub["folder"] / "structures.parquet" for sub in v2["submissions"] if visibility(sub) == "public"])
    # Files older than this build belong to runs that are gone. A failed build stops before here and keeps the old site.
    for old in [*STRUCTURES.glob("*.json*"), *STATS.glob("*.json*"), *HULL.glob("*.json*")]:
        if old.stat().st_mtime < start:
            old.unlink()
    print(f"{len(data['runs'])} runs from {len(names)} files -> {OUT} ({OUT.stat().st_size / 1024:.0f} kB)")
    files = sorted(STRUCTURES.glob("*.json.gz"))
    print(f"{len(files)} structure files ({len(local)} local bundles) -> {STRUCTURES} ({sum(f.stat().st_size for f in files) / 1e6:.1f} MB)")
    for sid, why in sorted(SKIPPED.items()):
        print(f"{sid}: package tabs skipped, {why}")


if __name__ == "__main__":
    main()
