#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["huggingface_hub>=0.30"]
# ///
"""Score LeMat-GenBench HF submissions on Slurm and show progress on a local page.

    uv run --script scripts/hf_scoring.py serve            # dashboard + daily check
    uv run --script scripts/hf_scoring.py check            # check the HF folder now
    uv run --script scripts/hf_scoring.py score FOLDER...  # launch these submissions

State and results stay under results/hf_scoring (gitignored). The only upload is the
leaderboard pull request opened by its button, and merging that is left to a person.
Submissions and their metadata are untrusted: archives are read in memory and never
extracted by member name, job paths are hashes, and all text is escaped on the page.
"""

import base64
import contextlib
import csv
import fcntl
import gzip
import hashlib
import html
import io
import json
import math
import os
import re
import secrets
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote

REPO = "LeMaterial/lemat-gen-bench-submissions"
RESULTS_REPO = "LeMaterial/lemat-genbench-results"  # Only ever changed by pull request: merged CSVs go public.
OTHER_TRAINING = "Others (must specify)"
CONFIG = "comprehensive_multi_mlip_hull"
V2_CONFIG = "leaderboard_v2"
BUNDLE = "bundle"  # protocol v2 board files, from scripts/score_v2.py
BUNDLE_FILES = ("structures.parquet", "summary.json", "sample_size_curves.json")
FAMILIES = {
    "validity",
    "distribution",
    "diversity",
    "novelty",
    "uniqueness",
    "hhi",
    "sun",
    "stability",
}
MLIPS = ("orb", "mace", "uma")
EXPECTED_CIFS = 2500
MAX_CIFS, MAX_BYTES, MAX_ATTEMPT = 20_000, 500 * 2**20, 2**21
# Protocol v2 (lemat-genbench-board/submission-form.md): a manifest and one structures file.
V2_ATTEMPTS = 10_000
V2_FILES = ("structures.csv", "structures.csv.gz", "structures.zip")
SIDE_FILES = ("metadata.json", "manifest.yaml")  # Every other file in a folder holds structures.
# The manifest's fields, as (type or allowed values, required). The board's checker applies the same rules.
MANIFEST = {
    # script: LeMat-GenBench reruns a few batches to check the structures.
    "route": (("script", "structures"), True),
    "recipe_url": ("link", False),
    "model_name": ("text", True),
    "family": (("llm", "autoregressive", "diffusion", "flow", "other"), True),
    "family_note": ("text", False),
    "training_set": (("mp-20", "alex-mp-20", "other"), True),
    "training_set_note": ("text", False),
    "post_training": (("none", "rl", "other"), True),
    "post_training_note": ("text", False),
    "paper_url": ("link", False),
    "code_url": ("link", False),
    "checkpoint_url": ("link", False),
    "rejection_sampling": ("bool", True),
    "n_drawn": ("count", False),
    "rejection_filter": ("text", False),
    "mlip_in_loop": ("bool", False),
    "structures_visibility": (("anonymous", "public"), True),  # public: shown in the board's structure viewer
    "contact": ("email", True),
    "attest_raw": ("bool", True),
    "attest_complete": ("bool", True),
}
MANIFEST_LINK = re.compile(r"https?://[^\s/]+\.\S+")
MAX_MODEL_NAME = 25  # characters; keeps the name on one line of the board table
PRERELAXED_FORCE = 0.35  # eV/Å; median largest force on the submitted structures, below it for every MLIP
# Metadata fields shown on the HF folder page. Anything else stays out: it holds emails.
META_LABELS = {
    "problem_type": "Problem type",
    "relaxation_settings": "Relaxation settings",
    "training_dataset_other": "Other training set",
    "paper_link": "Paper",
    "hf_model_link": "Model page",
}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# The leaderboard Space loads every root CSV against exactly these columns: one bad file breaks it.
LEADERBOARD_COLUMNS = (
    "run_name timestamp n_structures overall_valid_count charge_neutral_count distance_valid_count "
    "plausibility_valid_count unique_count novel_count mean_formation_energy formation_energy_std "
    "stability_mean_above_hull stability_std_e_above_hull stability_mean_ensemble_std mean_relaxation_RMSD "
    "relaxation_RMSE_std stable_count unique_in_stable_count sun_count metastable_count "
    "unique_in_metastable_count msun_count JSDistance MMD FrechetDistance element_diversity "
    "space_group_diversity site_diversity physical_size_diversity hhi_production_mean hhi_reserve_mean "
    "hhi_combined_mean model_name relaxed training_set paper_link notes"
).split()
# It also renders names and paper links as HTML, and both come from the submitter.
PLAIN_TEXT = re.compile(r"[\w .+()-]{1,80}")
PLAIN_LINK = re.compile(r"https?://[\w.-]+(?:/[\w.~%/?=&#+:-]*)?")
PUBLISHING = threading.Lock()
FORM_TOKEN = secrets.token_urlsafe(32)  # Other websites cannot read it, so they cannot post here.
LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
PUBLISH_ROUTE = re.compile(r"/publish/(r[0-9a-f]{10})")

AUTO_LAUNCH = True  # Score new latest uploads at each check; False to approve each one.
CHECK_EVERY = timedelta(days=1)
POLL_SECONDS = 60
UNKNOWN_GRACE = timedelta(minutes=30)
PORT = 8791

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST = os.environ.get("HF_SCORING_HOST", "")
PARTITION = os.environ.get("HF_SCORING_PARTITION", "")
REMOTE_HOME = os.environ.get("HF_SCORING_WORK_DIR", "").rstrip("/")
REMOTE_CODE = f"{REMOTE_HOME}/{REPO_ROOT.name}"
JOBS_NAME = "hf-scoring-jobs"
SSYNC = ["ssync"]
if ssync_project := os.environ.get("HF_SCORING_SSYNC_PROJECT"):
    SSYNC = ["uv", "run", "--no-sync", "--project", ssync_project, "ssync"]

ROOT = REPO_ROOT / "results/hf_scoring"
STATE_FILE = ROOT / "state.json"
JOBS = ROOT / JOBS_NAME

# Same hardware and settings as the September entalpic recomputation. Datasets stay
# pinned to the cache, but model weights must resolve online: offline, fairchem only
# sees its cached "main" snapshot, which can lack uma-s-1.pt, and UMA drops out.
JOB_SCRIPT = """#!/bin/bash
#SBATCH --job-name=hf-score-{job}
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output={remote}/slurm-%j.out
#SBATCH --error={remote}/slurm-%j.err
set -euo pipefail
cd {code}
source .venv/bin/activate
export HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 MLIP_PREPROCESSOR_N_JOBS=2
python -u scripts/hf_scoring.py job {remote} {config} {checkpoint}
"""

ACTIVE = ("launching", "pending", "running")
SLURM_ACTIVE = {"PD": "pending", "CF": "pending", "R": "running", "CG": "running"}
LOG_NOISE = re.compile(r"latest cached|ResourceWarning|ImportWarning|UserWarning")
# Status is always an icon plus a label, never color alone. Order is display order.
STATUS = {
    "running": ("Running", "play", "#7dd3fc"),
    "pending": ("Queued", "clock", "#fde68a"),
    "launching": ("Launching", "clock", "#fde68a"),
    "failed": ("Failed", "x", "#f87171"),
    "review": ("Review", "alert", "#fed7aa"),
    "new": ("New", "spark", "#f0abfc"),
    "known": ("Not scored", "dash", "#cbd5e1"),
    "scored": ("Scored", "check", "#6ee7b7"),
    "leaderboard": ("Leaderboard", "podium", "#c4b5fd"),
    "superseded": ("Superseded", "history", "#a8a3bd"),
}
# Pipeline steps after the queue, with the log line that shows each one has begun.
PIPELINE = [
    ("CIFs", "file", "Loading CIF files from"),
    ("Validity", "shield", "Starting MANDATORY validity"),
    ("Distribution", "bars", "Running distribution preprocessor"),
    ("MLIP relaxation", "atom", "Running Multi-MLIP preprocessor"),
    ("Benchmarks", "gauge", r"Running \w+ benchmark\b"),
    ("Done", "check", "HF_SCORING_DONE"),
]
OUTPUT_FILES = ("scores.json", "result.json")
RECORDS = "structures.jsonl.gz"
PASSING = ("waiting", "valid", "relaxed")  # Stages a structure holds only while its run is going.
METASTABLE = 0.1  # eV/atom above the hull, as in the benchmark config
JOB_ROUTE = re.compile(r"/job/(job-[0-9a-f]{12}(?:-[0-9a-f]{8})?)/(out|err|script|scores\.json|result\.json)")
CIF_ROUTE = re.compile(r"/cif/(r[0-9a-f]{10})/(\d{1,6})")
NUMBER = r"[-+.\d]+(?:[eE][-+]?\d+)?"  # Uncertainties such as 3.0(1) are left off.
ATOMS_ROUTE = re.compile(r"/atoms/(r[0-9a-f]{10})/(\d{1,6})")
STRUCTURES_ROUTE = re.compile(r"/structures/(r[0-9a-f]{10})")
RECORD_ROUTE = re.compile(r"/records/(r[0-9a-f]{10})(?:/(\d{1,6}))?")
MAX_LOG_LINES = 5000
SAMPLES = 12  # Structures listed per upload on the HF folder page.
MAX_SYMMETRY_IMAGES = 5000  # Submitted CIFs are untrusted, and expanding one is quadratic.
RENDERER = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.5.5/3Dmol-min.js"
# Every metric with its label, unit and meaning, taken from the benchmark code. Families,
# tints and directions (1: higher is better, -1: lower) follow the public leaderboard.
METRIC_FAMILIES = [
    ("Validity", "33,150,243", 1, [
        ("overall_valid_count", "Valid", "", "Passes charge neutrality, interatomic distance and physical plausibility."),
        ("charge_neutral_count", "Charge neutral", "", "Charges balance under oxidation-state analysis."),
        ("distance_valid_count", "Distances valid", "", "No atoms closer than the minimum interatomic distance."),
        ("plausibility_valid_count", "Physically plausible", "", "Plausible density, lattice, format and symmetry."),
    ]),
    ("Uniqueness & novelty", "156,39,176", 1, [
        ("unique_count", "Unique", "", "Distinct structures within the upload."),
        ("novel_count", "Novel", "", "Not found in the LeMat-Bulk reference set."),
    ]),
    ("Energy", "255,152,0", -1, [
        ("stability_mean_above_hull", "E above hull", "eV/atom", "Mean energy above the convex hull, ORB, MACE and UMA averaged."),
        ("stability_std_e_above_hull", "E above hull std", "eV/atom", "Spread of E above hull across structures."),
        ("stability_mean_ensemble_std", "MLIP disagreement", "eV/atom", "Mean per-structure spread of E above hull between the MLIPs."),
        ("mean_formation_energy", "Formation energy", "eV/atom", "Mean formation energy, ORB, MACE and UMA averaged."),
        ("formation_energy_std", "Formation energy std", "eV/atom", "Spread of formation energy across structures."),
        ("mean_relaxation_RMSD", "Relaxation RMSD", "Å", "RMS atomic displacement between the submitted and relaxed structure."),
        ("relaxation_RMSE_std", "Relaxation RMSD std", "Å", "Spread of the relaxation RMSD across structures."),
    ]),
    ("Stability", "76,175,80", 1, [
        ("stable_count", "Stable", "", "E above hull ≤ 0 eV/atom."),
        ("unique_in_stable_count", "Unique in stable", "", "Stable structures that are distinct from each other."),
        ("sun_count", "SUN", "", "Stable, unique and novel."),
    ]),
    ("Metastability", "139,195,74", 1, [
        ("metastable_count", "Metastable", "", "0 < E above hull ≤ 0.1 eV/atom. Stable structures are not counted here."),
        ("unique_in_metastable_count", "Unique in metastable", "", "Metastable structures that are distinct from each other."),
        ("msun_count", "MSUN", "", "Metastable, unique and novel."),
    ]),
    ("Distribution", "233,30,99", -1, [
        ("JSDistance", "JS distance", "", "Jensen-Shannon distance to LeMat-Bulk on categorical properties."),
        ("MMD", "MMD", "", "Maximum mean discrepancy to LeMat-Bulk on volume and density."),
        ("FrechetDistance", "FID", "", "Fréchet distance to LeMat-Bulk on MLIP embeddings."),
    ]),
    ("Diversity", "0,188,212", 1, [
        ("element_diversity", "Element diversity", "", "Variety of chemical elements."),
        ("space_group_diversity", "Space group diversity", "", "Variety of crystal symmetries."),
        ("site_diversity", "Atomic site diversity", "", "Variety in the number of atomic sites."),
        ("physical_size_diversity", "Crystal size diversity", "", "Variety in density and lattice parameters."),
    ]),
    ("Supply risk", "255,193,7", -1, [
        ("hhi_production_mean", "HHI production", "/ 10", "Concentration of element production, 0 to 10."),
        ("hhi_reserve_mean", "HHI reserve", "/ 10", "Concentration of element reserves, 0 to 10."),
        ("hhi_combined_mean", "HHI combined", "/ 10", "Production and reserve concentration combined, 0 to 10."),
    ]),
    ("Run", "120,120,120", 0, [("n_structures", "Structures evaluated", "", "CIFs the benchmark read.")]),
]
TABLE_METRICS = {
    "overall_valid_count",
    "unique_count",
    "novel_count",
    "stability_mean_above_hull",
    "mean_formation_energy",
    "mean_relaxation_RMSD",
    "stable_count",
    "sun_count",
    "metastable_count",
    "msun_count",
}
LEADERBOARD = [
    (name, rgb, direction, [metric for metric in metrics if metric[0] in TABLE_METRICS])
    for name, rgb, direction, metrics in METRIC_FAMILIES
    if any(metric[0] in TABLE_METRICS for metric in metrics)
]
COLUMNS = [(*metric, direction) for _, _, direction, metrics in LEADERBOARD for metric in metrics]
BETTER = {1: "↑ better", -1: "↓ better", 0: ""}
# A honeycomb crystal lattice, echoing the structures being scored.
LATTICE = """<svg class="absolute inset-0 h-full w-full opacity-30 [mask-image:linear-gradient(to_left,black,transparent_75%)]" aria-hidden="true"><defs>
<pattern id="lattice" width="56" height="97" patternUnits="userSpaceOnUse"><path d="M28 0 56 16v33L28 65 0 49V16zM28 65v32" fill="none" stroke="#c8b6ff" stroke-width=".8"/>
<g fill="#e4b3dc"><circle cx="28" r="2"/><circle cx="56" cy="16" r="2"/><circle cx="56" cy="49" r="2"/><circle cx="28" cy="65" r="2"/><circle cy="49" r="2"/><circle cy="16" r="2"/><circle cx="28" cy="97" r="2"/></g></pattern></defs>
<rect width="100%" height="100%" fill="url(#lattice)"/></svg>"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"submissions": {}, "last_check": None, "last_poll": None, "error": None}


@contextlib.contextmanager
def state():
    """Read-modify-write the state. Readers need no lock: the replace is atomic."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = load()
        yield current
        temporary = STATE_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps(current, indent=1))
        temporary.replace(STATE_FILE)


def run(*command):
    done = subprocess.run(
        command, capture_output=True, text=True, errors="replace", timeout=1800
    )
    if done.returncode:
        raise RuntimeError(f"{command[-1]}: {(done.stderr or done.stdout)[-600:]}")
    return done.stdout


def manifest_problems(m):
    """What makes a v2 manifest unacceptable; empty if nothing does."""
    if not isinstance(m, dict):
        return ["manifest.yaml must map field names to values"]
    problems = [f"unknown field {str(key)[:40]!r}" for key in m if key not in MANIFEST]

    def fits(kind, value):
        if not isinstance(kind, str):
            return value in kind
        return {
            "text": isinstance(value, str) and bool(value.strip()),
            "link": isinstance(value, str) and bool(MANIFEST_LINK.fullmatch(value.strip())),
            "email": isinstance(value, str) and bool(EMAIL.fullmatch(value.strip())),
            "bool": isinstance(value, bool),
            "count": type(value) is int and value > 0,
        }[kind]

    for key, (kind, required) in MANIFEST.items():
        if m.get(key) is None:
            problems += [f"{key} is required"] if required else []
        elif not fits(kind, m[key]):
            problems.append(f"{key} has an invalid value")
    if isinstance(m.get("model_name"), str) and len(m["model_name"].strip()) > MAX_MODEL_NAME:
        problems.append(f"model_name is longer than {MAX_MODEL_NAME} characters")
    rejection = m.get("rejection_sampling") is True
    script = m.get("route") == "script"
    needed = {
        "recipe_url": script,
        "family_note": m.get("family") == "other",
        "training_set_note": m.get("training_set") == "other",
        "post_training_note": m.get("post_training") in ("rl", "other"),
        "n_drawn": rejection,
        "rejection_filter": rejection,
    }
    problems += [f"{key} is required here" for key, need in needed.items() if need and m.get(key) is None]
    problems += [
        f"{key} is allowed only with rejection_sampling: true"
        for key in ("n_drawn", "rejection_filter")
        if not rejection and m.get(key) is not None
    ]
    if not script and m.get("recipe_url") is not None:
        problems.append("recipe_url is allowed only with route: script")
    problems += [f"{key} must be true" for key in ("attest_raw", "attest_complete") if m.get(key) is False]
    return problems


def read_attempts(path):
    """A submission's attempts, in file order: CIF zip members, or the structure cells of a CSV.

    An empty cell or blank line is an attempt that produced nothing; it is kept and fails to load.
    """
    if not str(path).endswith((".csv", ".csv.gz")):
        return read_cifs(path)
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("file exceeds the size limits")
    csv.field_size_limit(MAX_ATTEMPT)
    try:
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        header = next(rows, [])
        if "structure" not in header:
            raise ValueError("no structure column")
        column = header.index("structure")
        attempts = [(row[column] if len(row) > column else "").encode() for row in rows]
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc
    if len(attempts) > MAX_CIFS:
        raise ValueError("file exceeds the size limits")
    return attempts


def read_cifs(path):
    """Return the contents of a submission's CIF members, in name order."""
    with zipfile.ZipFile(path) as archive:
        members = [
            info
            for info in archive.infolist()
            if info.filename.lower().endswith(".cif")
            and not any(
                part.startswith(".") or part == "__MACOSX"
                for part in PurePosixPath(info.filename).parts
            )
        ]
        sizes = [m.file_size for m in members]
        if len(members) > MAX_CIFS or sum(sizes) > MAX_BYTES or max(sizes, default=0) > MAX_ATTEMPT:
            raise ValueError("archive exceeds the size limits")
        return [archive.read(m) for m in sorted(members, key=lambda m: m.filename)]


def download(folder, name, revision=None):
    from huggingface_hub import hf_hub_download

    filename = f"submissions/{folder}/{name}"
    return hf_hub_download(REPO, filename, repo_type="dataset", revision=revision)


def attempts_digest(attempts):
    digests = sorted(hashlib.sha256(attempt).hexdigest() for attempt in attempts)
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def visible_metadata(raw):
    return {
        key: EMAIL.sub("[email removed]", str(raw[key]))[:600]
        for key in META_LABELS
        if raw.get(key)
    }


def inspect(folder, name, status, v2=False, *, revision=None):
    meta = json.loads(Path(download(folder, "metadata.json", revision)).read_text())
    # Only these fields are kept: the metadata also holds submitters' emails.
    entry = {
        "user": str(meta.get("username", "")),
        "timestamp": str(meta.get("timestamp", "")),
        "file": name,
        "status": status,
        "revision": revision,
        "meta": visible_metadata(meta),
    }
    if v2:
        import yaml

        try:
            manifest = yaml.safe_load(Path(download(folder, "manifest.yaml", revision)).read_text())
            problems = manifest_problems(manifest)
        except (yaml.YAMLError, OSError, ValueError) as exc:
            manifest, problems = {}, [f"manifest.yaml is not readable: {exc}"]
        manifest = manifest if isinstance(manifest, dict) else {}
        if name not in V2_FILES:
            problems.append(f"the structures file must be one of {', '.join(V2_FILES)}")
        other = manifest.get("training_set") == "other"
        entry.update(
            protocol="v2",
            model=str(manifest.get("model_name", "")),
            relaxed=False,  # Raw only: the benchmark relaxes.
            training=[str(manifest.get("training_set_note" if other else "training_set", ""))],
            expected=V2_ATTEMPTS,
            # contact is an email and recipe_url may point to a private image, so neither is stored.
            # Values YAML reads as dates become text.
            manifest=json.loads(json.dumps({k: v for k, v in manifest.items() if k in MANIFEST and k not in ("contact", "recipe_url")}, default=str)),
        )
        if problems:
            entry["error"] = "manifest: " + "; ".join(problems)
            return entry
    else:
        training = meta.get("training_datasets") or []
        entry.update(
            protocol="v1",
            model=str(meta.get("model_name", "")),
            relaxed=bool(meta.get("relaxed")),
            training=[str(t) for t in (training if isinstance(training, list) else [training])],
            expected=EXPECTED_CIFS,
        )
    try:
        cifs = read_attempts(download(folder, name, revision))
    except (zipfile.BadZipFile, ValueError, OSError) as exc:
        entry["error"] = f"not scorable as {'a structures file' if v2 else 'a CIF zip'}: {exc}"
        return entry
    entry["n_cifs"] = len(cifs)
    if v2 and len(cifs) > V2_ATTEMPTS:
        entry["error"] = (
            f"{len(cifs):,} attempts, more than the {V2_ATTEMPTS:,} protocol v2 allows"
        )
        return entry
    drawn = entry["manifest"].get("n_drawn") if v2 else None
    if isinstance(drawn, int) and drawn < len(cifs):
        entry["error"] = (
            f"manifest: n_drawn is below the {len(cifs):,} attempts in the file"
        )
        return entry
    entry["content_sha"] = attempts_digest(cifs)
    return entry


def read_cif(data):
    """A CIF's text, atom columns, atom rows, their elements and its cell. Raises if unreadable."""
    if len(data) > MAX_ATTEMPT:  # Real CIFs are a few kB; submitted files are untrusted.
        raise ValueError("oversized CIF")
    text = data.decode("utf-8", "replace")
    table = re.search(
        r"^\s*loop_\s+((?:_atom_site_(?!aniso)\S*\s+)+)(.*?)(?=^\s*(?:loop_|data_|_)|\Z)",
        text,
        re.M | re.S,
    )
    heads, values = table[1].split(), table[2].split()
    # Whole-table tokens, since pymatgen wraps rows with many columns across lines.
    rows = [values[i : i + len(heads)] for i in range(0, len(values) - len(heads) + 1, len(heads))]
    symbol = "_atom_site_type_symbol"
    site = heads.index(symbol if symbol in heads else "_atom_site_label")
    elements = [re.match(r"[A-Z][a-z]?", row[site])[0] for row in rows]
    cell = [
        float(re.search(rf"^\s*_cell_{name}\s+({NUMBER})", text, re.M)[1])
        for name in ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    ]
    return text, heads, rows, elements, cell


def attempt_cif(data):
    """A CSV attempt (pymatgen Structure.as_dict() JSON) as a P1 CIF, so every view reads it like a CIF.

    Anything else, including JSON that is not a structure, is returned unchanged.
    """
    if not data.lstrip().startswith(b"{"):
        return data
    try:
        structure = json.loads(data)
        matrix = [[float(x) for x in vector] for vector in structure["lattice"]["matrix"]]
        lengths = [math.sqrt(sum(x * x for x in vector)) for vector in matrix]

        def angle(i, j):
            cos = sum(x * y for x, y in zip(matrix[i], matrix[j])) / (lengths[i] * lengths[j])
            return math.degrees(math.acos(max(-1.0, min(1.0, cos))))

        rows = []
        for n, site in enumerate(structure["sites"]):
            x, y, z = (float(f) for f in site["abc"])
            for species in site["species"]:
                element = str(species["element"])
                if not re.fullmatch(r"[A-Z][a-z]?", element):
                    return data
                rows.append(f" {element} {element}{n} {x:.6f} {y:.6f} {z:.6f} {float(species.get('occu', 1)):g}")
        cell = [*lengths, angle(1, 2), angle(0, 2), angle(0, 1)]
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError, AttributeError):
        return data
    names = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    lines = ["data_attempt", "_symmetry_space_group_name_H-M 'P 1'"]
    lines += [f"_cell_{name} {value:.6f}" for name, value in zip(names, cell)]
    lines += ["loop_", " _symmetry_equiv_pos_as_xyz", " 'x, y, z'", "loop_"]
    lines += [f" _atom_site_{name}" for name in ("type_symbol", "label", "fract_x", "fract_y", "fract_z", "occupancy")]
    return "\n".join(lines + rows + [""]).encode()


def cif_facts(data):
    """Composition, atom count and cell volume of one CIF; None if it cannot be read."""
    try:
        _, heads, rows, elements, (a, b, c, *angles) = read_cif(data)
        multiplicity = "_atom_site_symmetry_multiplicity"
        repeat = heads.index(multiplicity) if multiplicity in heads else None
        counts = Counter()
        for row, element in zip(rows, elements):
            counts[element] += 1 if repeat is None else round(float(row[repeat]))
    except (TypeError, ValueError, IndexError):
        return None
    atoms = sum(counts.values())
    if not atoms:
        return None
    x, y, z = (math.cos(math.radians(angle)) for angle in angles)
    divisor = math.gcd(*counts.values())
    return {
        "elements": sorted(counts),
        "atoms": atoms,
        "formula": "".join(f"{e}{n // divisor if n != divisor else ''}" for e, n in sorted(counts.items())),
        "volume": a * b * c * math.sqrt(max(1 - x * x - y * y - z * z + 2 * x * y * z, 0)),
    }


def symmetry_ops(text):
    """A CIF's symmetry operations, each three rows of (x, y, z, shift); identity if none."""
    table = re.search(
        r"^\s*loop_\s+((?:_(?:symmetry_equiv_pos|space_group_symop)\S*\s+)+)(.*?)(?=^\s*(?:loop_|data_|_)|\Z)",
        text,
        re.M | re.S,
    )
    # Dropping the spaces inside quotes leaves one token per operation.
    body = re.sub(r"['\"]([^'\"]*)['\"]", lambda m: m[1].replace(" ", ""), table[2]) if table else ""
    ops = []
    for token in body.split():
        if token.count(",") == 2:
            op = []
            for part in token.lower().split(","):
                line = [0.0] * 4
                for sign, number, axis in re.findall(r"([-+]?)(\d*\.?\d*(?:/\d+)?)\*?([xyz]?)", part):
                    if number or axis:
                        size = float(Fraction(number or 1)) * (-1 if sign == "-" else 1)
                        line["xyz".index(axis) if axis else 3] += size
                op.append(line)
            ops.append(op)
    return ops or [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]


def crystal_view(cell, placed):
    """Atoms as Cartesian positions, in the orientation the 3D view draws its cell in."""
    a, b, c, alpha, beta, gamma = cell
    cos_a, cos_b, cos_g = (math.cos(math.radians(angle)) for angle in (alpha, beta, gamma))
    sin_g = math.sin(math.radians(gamma))
    cx, cy = c * cos_b, c * (cos_a - cos_b * cos_g) / sin_g
    matrix = [(a, 0.0, 0.0), (b * cos_g, b * sin_g, 0.0), (cx, cy, math.sqrt(max(c * c - cx * cx - cy * cy, 0)))]
    return {
        "volume": matrix[0][0] * matrix[1][1] * matrix[2][2],
        "cell": {"a": a, "b": b, "c": c, "alpha": alpha, "beta": beta, "gamma": gamma},
        "atoms": [
            [element, *(round(sum(f * row[k] for f, row in zip(image, matrix)), 4) for k in range(3))]
            for element, image in placed
        ],
    }


def cif_structure(data):
    """Every atom of one CIF, symmetry applied, as Cartesian positions for the 3D view."""
    text, heads, rows, elements, (a, b, c, alpha, beta, gamma) = read_cif(data)
    columns = [heads.index(f"_atom_site_fract_{axis}") for axis in "xyz"]
    ops = symmetry_ops(text)
    if len(rows) * len(ops) > MAX_SYMMETRY_IMAGES:
        raise ValueError("this structure is too large to render")
    placed = defaultdict(list)
    for row, element in zip(rows, elements):
        point = [float(re.match(NUMBER, row[column])[0]) for column in columns]
        for op in ops:
            image = [(sum(c * p for c, p in zip(line, point)) + line[3]) % 1 for line in op]
            # Atoms on special positions map onto themselves. With no symmetry, a clash is real.
            if len(ops) > 1 and any(
                all(abs(p - q - round(p - q)) < 1e-3 for p, q in zip(image, other))
                for other in placed[element]
            ):
                continue
            placed[element].append(image)
    atoms = [(element, image) for element, images in placed.items() for image in images]
    return crystal_view((a, b, c, alpha, beta, gamma), atoms)


def survey(cifs):
    """Plain facts about an upload's structures, for spotting anything off by eye."""
    read = [(index, fact) for index, fact in enumerate(map(cif_facts, cifs)) if fact]
    filled = [cif for cif in cifs if cif.strip()]  # Empty attempts are failures, not repeats.
    repeats = len(filled) - len(set(filled))
    if not read:
        return {"readable": 0, "exact_repeats": repeats}

    def spread(values):
        return [min(values), statistics.median(values), max(values)]

    elements = Counter(element for _, fact in read for element in fact["elements"])
    step = max(len(read) // SAMPLES, 1)
    return {
        "readable": len(read),
        "exact_repeats": repeats,
        "compositions": len({fact["formula"] for _, fact in read}),
        "atoms": spread([fact["atoms"] for _, fact in read]),
        "volume": spread([fact["volume"] / fact["atoms"] for _, fact in read]),
        "elements": len(elements),
        "top_elements": elements.most_common(3),
        "samples": [
            [index, fact["formula"], fact["atoms"], fact["volume"] / fact["atoms"]]
            for index, fact in read[::step][:SAMPLES]
        ],
    }


def describe(folder, files, revision=None):
    """What the HF folder page shows. Only listed metadata is kept: the rest holds emails."""
    entry = {"files": files, "meta": {}, "revision": revision}
    if any(f["name"] == "metadata.json" for f in files):
        try:
            raw = json.loads(Path(download(folder, "metadata.json", revision)).read_text())
            entry["meta"] = visible_metadata(raw)
        except (OSError, ValueError, AttributeError):
            entry["meta_error"] = True
    data = [f for f in files if f["name"] not in SIDE_FILES]
    if len(data) == 1 and data[0]["size"] <= MAX_BYTES:
        with contextlib.suppress(zipfile.BadZipFile, ValueError, OSError):
            attempts = read_attempts(download(folder, data[0]["name"], revision))
            entry["structures"] = survey([attempt_cif(attempt) for attempt in attempts])
    return entry


def stored_cif(row, index):
    """One submitted attempt as a CIF; None if there is no such upload or attempt."""
    catalog = load().get("catalog", {})
    folder = next((f for f in catalog if row_id(f) == row), None)
    if folder is None or "structures" not in catalog[folder]:
        return None
    name = next(f["name"] for f in catalog[folder]["files"] if f["name"] not in SIDE_FILES)
    attempts = read_attempts(download(folder, name, catalog[folder].get("revision")))
    index = int(index)
    return attempt_cif(attempts[index]) if index < len(attempts) else None


def cif_text(row, index):
    data = stored_cif(row, index)
    return None if data is None else data.decode("utf-8", "replace")[:2**20]


def atoms_json(row, index):
    data = stored_cif(row, index)
    if data is None:
        return None
    try:
        return json.dumps(cif_structure(data), allow_nan=False)
    except (TypeError, IndexError, ZeroDivisionError) as exc:
        raise ValueError("this CIF cannot be read") from exc


def records_path(s):
    """Where a run's per-structure records are; None if it has none."""
    path = JOBS / s["job"] / RECORDS if s.get("job") else None
    return path if path and path.exists() else None


def largest_force(forces):
    """The largest force on an atom, from an MLIP's force vectors; None without any."""
    return max((math.hypot(*force) for force in forces or () if None not in force), default=None)


def relaxation_facts(path):
    """How far a run's submitted structures sit from a minimum, and whether relaxing keeps their space group.

    Per MLIP: the median largest force on the submitted structure and the median relaxation
    RMSD, and the share of relaxed structures with the submitted space group (structures
    whose space group cannot be found are left out).
    """
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    def space_group(s):
        try:
            structure = Structure(s["lattice"], s["species"], s["frac_coords"])
            return SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_number()
        except Exception:  # noqa: BLE001 - spglib fails on some structures
            return None

    forces, rmsd, kept = ({m: [] for m in MLIPS} for _ in range(3))
    with gzip.open(path, "rt") as f:
        for line in f:
            record = json.loads(line)
            p = record.get("properties") or {}
            relaxed = {m: p.get(f"relaxed_structure_{m}") for m in MLIPS}
            if not any(relaxed.values()):
                continue
            before = space_group(record["input"])
            for m in MLIPS:
                if (force := largest_force(p.get(f"forces_{m}"))) is not None:
                    forces[m].append(force)
                if finite(p.get(f"relaxation_rmse_{m}")):
                    rmsd[m].append(p[f"relaxation_rmse_{m}"])
                if relaxed[m] and before and (after := space_group(relaxed[m])):
                    kept[m].append(after == before)

    def median(values):
        return statistics.median(values) if values else None

    facts = {}
    for m in MLIPS:
        facts[f"max_force_median_{m}"] = median(forces[m])
        facts[f"rmsd_median_{m}"] = median(rmsd[m])
        facts[f"sg_retention_{m}"] = statistics.mean(kept[m]) if kept[m] else None
    retention = [facts[f"sg_retention_{m}"] for m in MLIPS if kept[m]]
    facts["sg_retention"] = statistics.mean(retention) if retention else None
    facts["looks_prerelaxed"] = all(
        facts[f"max_force_median_{m}"] is not None and facts[f"max_force_median_{m}"] < PRERELAXED_FORCE
        for m in MLIPS
    )
    return facts


@lru_cache(maxsize=2)
def read_records(path, stamp):
    """A run's records, with each force array reduced to the largest force on an atom."""
    records = []
    with gzip.open(path, "rt") as f:
        for line in f:
            record = json.loads(line)
            properties = record.get("properties", {})
            for key in [key for key in properties if key.startswith("forces_")]:
                forces = properties.pop(key)
                if key.removeprefix("forces_") in MLIPS and forces:
                    properties[f"max_force_{key.removeprefix('forces_')}"] = largest_force(forces)
            records.append(record)
    return records


METRIC_NAMES = {key: label for _, _, _, family in METRIC_FAMILIES for key, label, _, _ in family}


def plain_problem(problem):
    """A problem the job reported, in the page's own words."""
    metric, found, _ = problem.partition(" is ")
    return f"{METRIC_NAMES[metric]} has no value" if found and metric in METRIC_NAMES else problem


def missing_scores(record):
    """The metrics this structure got no value for."""
    names = (key.rsplit(".", 1)[-1] for key, value in record.get("metrics", {}).items() if value is None)
    return [METRIC_NAMES.get(name, name.replace("_", " ")) for name in names]


@lru_cache(maxsize=64)  # Read for the panel on every refresh, so it must not reload the records.
def count_missing_scores(path, stamp):
    return sum(bool(missing_scores(record)) for record in read_records(path, stamp))


def structure_row(index, record):
    """One structure's line in the per-structure table."""
    metrics, properties = record.get("metrics", {}), record.get("properties", {})
    hull = properties.get("e_above_hull_mean")  # Known as soon as the MLIPs are done.
    return {
        "i": index,
        "source": record["source"],
        "stage": record["stage"],
        "formula": record.get("formula"),
        "atoms": record.get("n_atoms"),
        "unique": metrics.get("uniqueness.uniqueness.uniqueness"),
        "novel": metrics.get("novelty.novelty.novelty"),
        "sun": metrics.get("sun.sun.sun"),
        "tier": None if hull is None else "stable" if hull <= 0 else "metastable" if hull <= METASTABLE else "above",
        "hull": hull,
        "hull_std": properties.get("e_above_hull_std"),
        "form": properties.get("formation_energy_mean"),
        "rmsd": properties.get("relaxation_rmse_mean"),
        "hhi_p": metrics.get("hhi.hhi_production.hhi_production"),
        "hhi_r": metrics.get("hhi.hhi_reserve.hhi_reserve"),
        "failed": [
            mlip for mlip in MLIPS
            if f"mlip_error_{mlip}" in properties or properties.get(f"relaxation_failed_{mlip}")
        ],
        "missing": missing_scores(record),
    }


def record_view(structure):
    """A stored structure in the form the 3D view reads."""
    vectors = structure["lattice"]
    a, b, c = (math.hypot(*vector) for vector in vectors)

    def angle(u, v, length):
        return math.degrees(math.acos(max(-1, min(1, sum(x * y for x, y in zip(u, v)) / length))))

    cell = (a, b, c, angle(vectors[1], vectors[2], b * c), angle(vectors[0], vectors[2], a * c), angle(vectors[0], vectors[1], a * b))
    return crystal_view(cell, [
        (re.match(r"[A-Z][a-z]?", species)[0], [x % 1 for x in point])
        for species, point in zip(structure["species"], structure["frac_coords"])
    ])


def records_json(row, index):
    """The table of a run's structures, or everything kept about one of them."""
    s = next((s for f, s in load()["submissions"].items() if row_id(f) == row), None)
    path = records_path(s) if s else None
    if path is None:
        return None
    records = read_records(path, path.stat().st_mtime)
    if index is None:
        progress, live = s.get("progress") or {}, s["status"] in ACTIVE
        return json.dumps({
            "rows": [structure_row(i, record) for i, record in enumerate(records)],
            "live": live and {
                "step": PIPELINE[progress.get("stage", 0)][0],
                "detail": progress.get("detail") or "",
                "updated": time.time() - path.stat().st_mtime,
            },
            "unfinished": not live and any(record["stage"] in PASSING for record in records),
        }, allow_nan=False)
    if int(index) >= len(records):
        return None
    record, views = records[int(index)], {}
    properties = record.get("properties", {})
    drawn = [("Input", record.get("input")), *((f"Relaxed {m.upper()}", properties.get(f"relaxed_structure_{m}")) for m in MLIPS)]
    for label, structure in drawn:
        # One corrupt relaxed cell must not hide everything else known about the structure.
        if structure:
            with contextlib.suppress(TypeError, ValueError, ZeroDivisionError):
                views[label] = record_view(structure)
    return json.dumps({**record, "views": views}, allow_nan=False)


def check_hf():
    from huggingface_hub import HfApi

    api = HfApi()
    revision = api.repo_info(REPO, repo_type="dataset").sha
    tree = api.list_repo_tree(
        REPO, "submissions", repo_type="dataset", recursive=True, revision=revision
    )
    listing = defaultdict(list)
    for item in tree:
        parts = PurePosixPath(item.path).parts
        if len(parts) >= 3 and getattr(item, "size", None) is not None:
            listing[parts[1]].append({
                "name": "/".join(parts[2:]),
                "size": item.size,
                "oid": getattr(item, "blob_id", None),
            })
    known = load()["submissions"]
    status = "new" if known else "known"  # The first import is the backlog.
    for folder, files in sorted(listing.items()):
        names = [f["name"] for f in files if "/" not in f["name"]]
        data = [name for name in names if name not in SIDE_FILES]
        v2 = "manifest.yaml" in names
        # A folder without metadata, or a CSV without its manifest, may still be uploading; retry at the next check.
        previous = known.get(folder)
        if previous and (
            previous.get("content_sha") or previous["status"] in (*ACTIVE, "scored", "review")
            or previous.get("publication")
        ):
            continue
        if len(data) != 1 or len(names) != 2 + v2 or (not v2 and data[0] in V2_FILES[:2]):
            continue
        entry = inspect(
            folder, data[0], previous["status"] if previous else status, v2=v2, revision=revision
        )
        with state() as current:
            if current["submissions"].get(folder) == previous:
                current["submissions"][folder] = entry
    catalog = load().get("catalog", {})
    for folder, files in sorted(listing.items()):
        files.sort(key=lambda f: f["name"])
        if catalog.get(folder, {}).get("files") != files:
            entry = describe(folder, files, revision)
            with state() as current:
                current.setdefault("catalog", {})[folder] = entry
    board = fetch_leaderboard()
    with state() as current:
        current["last_check"] = now()
        current["leaderboard"] = board
        current["catalog"] = {f: e for f, e in current.get("catalog", {}).items() if f in listing}
    if AUTO_LAUNCH:
        for folder in pending_auto_launches(load()["submissions"]):
            launch(folder)


def fetch_leaderboard():
    """The scored rows the leaderboard shows: it loads only the top-level CSVs."""
    from huggingface_hub import HfApi, hf_hub_download

    identity = {"run_name", "timestamp", "model_name", "relaxed", "training_set"}
    board = []
    for name in HfApi().list_repo_files(RESULTS_REPO, repo_type="dataset"):
        if "/" in name or not name.endswith(".csv"):
            continue
        with open(hf_hub_download(RESULTS_REPO, name, repo_type="dataset"), newline="") as f:
            for row in csv.DictReader(f):
                metrics = {}
                for key, value in row.items():
                    with contextlib.suppress(TypeError, ValueError):
                        if key not in identity and math.isfinite(float(value)):
                            metrics[key] = float(value)
                board.append(
                    {
                        "model": row["model_name"],
                        "training": re.findall(r"""['"]([^'"]+)['"]""", row["training_set"]),
                        "relaxed": row["relaxed"].strip().lower() == "true",
                        "timestamp": row["timestamp"],
                        "file": name,
                        "run": row.get("run_name"),
                        "metrics": metrics,
                    }
                )
    return board


def leaderboard_rows(submissions, board, latest):
    """Pair each latest upload with the leaderboard row that scored it, if any.

    Name, relaxation and training set must agree, and the row must be newer than the
    upload: a re-upload must not inherit the numbers of the version before it.
    """

    def stamp(text):
        return re.sub(r"\D", "", text)[:14]

    found = {}
    for folder in latest:
        s = submissions[folder]
        named = set(s["training"]) - {OTHER_TRAINING}
        candidates = []
        for row in board:
            scored = set(row["training"])
            # "Others" appears on the leaderboard under its real name, such as QM9.
            training = named <= scored if OTHER_TRAINING in s["training"] else named == scored
            if (
                training
                and row["relaxed"] == s["relaxed"]
                and row["model"].strip().lower() == s["model"].strip().lower()
                and stamp(row["timestamp"]) >= stamp(s["timestamp"])
            ):
                candidates.append(row)
        if candidates:
            found[folder] = max(candidates, key=lambda row: stamp(row["timestamp"]))
    return found


def publish_plan(s, board_row, is_latest, meta, *, warnings=()):
    """What publishing this run would send, as (file name, row, why it cannot go)."""

    def no(reason):
        return None, None, reason

    if s.get("publication", {}).get("status") in ("open", "merged"):
        return no("A pull request for this run already exists.")
    if s.get("withheld"):
        return no(f"Withheld from the leaderboard: {s['withheld']}")
    if s.get("protocol") == "v2":
        return no("v2 results are not published to the v1 leaderboard.")
    if s["status"] != "scored":
        return no("Only a run that finished without problems can go on the leaderboard.")
    if warnings:
        return no("Resolve submission warnings first: " + "; ".join(warnings))
    if not is_latest:
        return no("A newer upload of this model has replaced this one.")
    if board_row:
        return no(f"This model is already on the leaderboard in {board_row['file']}, so publishing this run would add a second row.")
    training = [meta.get("training_dataset_other") if t == OTHER_TRAINING else t for t in s["training"]]
    if not all(name and PLAIN_TEXT.fullmatch(name) for name in (s["model"], *training)):
        return no("The model or training set name has characters the leaderboard cannot show safely.")
    link = meta.get("paper_link", "")
    identity = {
        "model_name": s["model"],
        "relaxed": s["relaxed"],
        "training_set": str(training),
        "paper_link": link if PLAIN_LINK.fullmatch(link) else "",
        "notes": "",
    }
    row = {**s["scores"], **identity}
    missing = [column for column in LEADERBOARD_COLUMNS if row.get(column) is None]
    if missing:
        return no(f"Its scores are missing {', '.join(missing)}.")
    slug = re.sub(r"[^a-z0-9]+", "_", s["model"].lower()).strip("_") or "model"
    return f"{slug}_{CONFIG}_{row['timestamp']}.csv", {column: row[column] for column in LEADERBOARD_COLUMNS}, None


def publish(folder):
    """Open a pull request adding a scored run to the leaderboard. Merging it is what publishes it."""
    from huggingface_hub import CommitOperationAdd, HfApi

    with PUBLISHING:  # Two clicks must not open two pull requests.
        current = load()
        submissions = current["submissions"]
        s = submissions[folder]
        latest, flags = flags_for(submissions)
        board = leaderboard_rows(submissions, current.get("leaderboard", []), latest)
        meta = s.get("meta", current.get("catalog", {}).get(folder, {}).get("meta", {}))
        name, row, reason = publish_plan(
            s, board.get(folder), folder in latest, meta, warnings=flags[folder]
        )
        if reason:
            raise ValueError(reason)
        body = io.StringIO()
        writer = csv.DictWriter(body, LEADERBOARD_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
        info = HfApi().create_commit(
            RESULTS_REPO,
            [CommitOperationAdd(name, body.getvalue().encode())],
            commit_message=f"feat(leaderboard): add {s['model']}",
            commit_description=f"Benchmark scores for {s['model']} (training set {row['training_set']}, relaxed {row['relaxed']}), from run {row['run_name']}.",
            repo_type="dataset",
            create_pr=True,
        )
        with state() as current:
            target = current["submissions"][folder]
            target.pop("publish_error", None)
            target["publication"] = {
                "pr": info.pr_num,
                "url": info.pr_url,
                "file": name,
                "status": "open",
                "opened_at": now(),
                "run": row["run_name"],
                "commit": s.get("commit"),
            }


def watch_publications():
    """Follow open leaderboard pull requests, and reload the leaderboard once one is merged."""
    from huggingface_hub import HfApi

    waiting = {f: s["publication"]["pr"] for f, s in load()["submissions"].items() if s.get("publication", {}).get("status") == "open"}
    merged = False
    for folder, pr in waiting.items():
        status = HfApi().get_discussion_details(RESULTS_REPO, pr, repo_type="dataset").status
        if status in ("merged", "closed"):
            merged = merged or status == "merged"
            with state() as current:
                current["submissions"][folder]["publication"].update(status=status, decided_at=now())
                current["submissions"][folder].pop("publish_error", None)
    if merged:
        board = fetch_leaderboard()
        with state() as current:
            current["leaderboard"] = board


def flags_for(submissions):
    """Pick the latest upload of each model variant and collect warnings."""
    groups = defaultdict(list)
    for folder, s in submissions.items():
        # Same user and model is not always an update: relaxed/unrelaxed and
        # different training sets are separate entries, so keep each one.
        key = (
            s.get("protocol", "v1"),  # A v2 upload does not replace the v1 one.
            s["user"].strip().lower(),
            s["model"].strip().lower(),
            s["relaxed"],
            tuple(sorted(s["training"])),
        )
        groups[key].append(folder)
    latest = {
        max(group, key=lambda f: submissions[f]["timestamp"])
        for group in groups.values()
    }
    copies = Counter(
        s.get("content_sha")
        for folder, s in submissions.items()
        if (folder in latest and not s.get("withheld"))
        or s.get("publication", {}).get("status") in ("open", "merged")
    )
    flags = {}
    for folder, s in submissions.items():
        found = []
        if s.get("error"):
            found.append(s["error"])
        count = copies[s.get("content_sha")]
        if s.get("content_sha") and count > 1:
            found.append(f"same structures in {count} uploads")
        unit = "attempts" if s.get("protocol") == "v2" else "CIFs"
        expected = s.get("expected", EXPECTED_CIFS)
        if s.get("n_cifs") not in (None, expected):
            found.append(f"{s['n_cifs']} {unit}, expected {expected}")
        if s.get("n_loaded") not in (None, s.get("n_cifs")):
            found.append(f"only {s['n_loaded']} of {s['n_cifs']} {unit} loaded")
        found += map(plain_problem, s.get("problems", []))
        flags[folder] = found
    return latest, flags


def pending_auto_launches(submissions):
    """New latest uploads whose exact structures have not been sent for scoring."""
    latest, _ = flags_for(submissions)
    launched = {
        s.get("content_sha")
        for s in submissions.values()
        if s["status"] in (*ACTIVE, "scored", "review")
    }
    chosen = []
    for folder in sorted(latest):
        s = submissions[folder]
        if s["status"] == "new" and s.get("content_sha") not in launched | {None}:
            launched.add(s["content_sha"])
            chosen.append(folder)
    return chosen


def remote_job_path(job):
    # Older jobs synced the whole jobs directory, so their outputs are one level deeper.
    if re.fullmatch(r"job-[0-9a-f]{12}-[0-9a-f]{8}", job):
        return f"{REMOTE_HOME}/{job}"
    return f"{REMOTE_HOME}/{JOBS_NAME}/{job}"


def write_attempts(job_dir, name, attempts, v2):
    """The files run_job scores, one per attempt of the structures file called name."""
    (job_dir / "cifs").mkdir(parents=True)
    # CSV attempts are Structure.as_dict() JSON; an empty attempt stays an empty file.
    suffix = ".json" if name.endswith((".csv", ".csv.gz")) else ".cif"
    # Protocol v2 scores out of 10,000: missing attempts are written empty, so they count as failed.
    missing = V2_ATTEMPTS - len(attempts) if v2 else 0
    for index, attempt in enumerate(attempts + [b""] * missing):
        (job_dir / "cifs" / f"{index:05d}{suffix}").write_bytes(attempt)


def write_board_fields(job_dir, submission_id, manifest, timestamp):
    """What the board shows about a v2 submission, which score_v2.py adds to its summary."""
    # contact is an email and recipe_url may point to a private image: neither leaves the manifest.
    fields = {k: v for k, v in manifest.items() if k in MANIFEST and k not in ("contact", "recipe_url")}
    fields |= {
        "submission_id": submission_id, "run_name": submission_id, "timestamp": timestamp,
        "sample_source": "submitted", "raw": True,
    }
    (job_dir / "submission.json").write_text(json.dumps(fields, indent=1, default=str))


def launch(folder):
    with state() as current:
        s = current["submissions"][folder]
        if s["status"] in (*ACTIVE, "scored"):
            raise SystemExit(f"{folder} is already {s['status']}")
        if not s.get("content_sha"):
            raise ValueError("No inspected structure fingerprint. Run check after the upload is complete.")
        s.update(status="launching", launched_at=now())
        for stale in (
            "failure", "log", "progress", "reason", "problems", "runtime", "slurm",
            "job", "job_id", "commit", "scores", "scored_at", "n_loaded", "experimental",
            "publish_error", "unavailable_since",
        ):
            s.pop(stale, None)
    try:
        attempts = read_attempts(download(folder, s["file"], s.get("revision")))
        if attempts_digest(attempts) != s["content_sha"]:
            raise ValueError("Submission contents differ from the inspected upload.")
        commit = os.environ.get("HF_SCORING_COMMIT") or run("git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty")
        # Keep retries apart, including when a prior Slurm job's last status was stale.
        job = f"job-{hashlib.sha256(folder.encode()).hexdigest()[:12]}-{secrets.token_hex(4)}"
        job_dir = JOBS / job
        v2 = s.get("protocol") == "v2"
        write_attempts(job_dir, s["file"], attempts, v2)
        if v2:
            write_board_fields(job_dir, folder, s["manifest"], re.sub(r"\D", "", s["timestamp"])[:14])
        script = job_dir / f"{job}.sh"
        remote = remote_job_path(job)
        script.write_text(
            JOB_SCRIPT.format(
                job=job, remote=remote, code=REMOTE_CODE, partition=PARTITION,
                config=V2_CONFIG if v2 else CONFIG,
                # Shared by every job for the same structures, so a retry continues where the last one stopped.
                checkpoint=f"{REMOTE_HOME}/hf-scoring-checkpoints/{s['content_sha']}",
            )
        )
        run(*SSYNC, "sync", str(REPO_ROOT), "--host", HOST, "--exclude", ".git")
        out = run(
            *SSYNC,
            "launch",
            str(script),
            str(job_dir),
            "--host",
            HOST,
            "--no-gitignore",
            "--no-defaults",
        )
        job_id = re.search(r"launched successfully with ID: (\d+)", out).group(1)
    except Exception as exc:
        with state() as current:
            current["submissions"][folder].update(status="failed", failure=str(exc))
        raise
    with state() as current:
        current["submissions"][folder].update(
            status="pending", job=job, job_id=job_id, commit=commit.strip()
        )
    return job_id


def fetch_log(s, *streams):
    """Cluster log files with each progress bar reduced to its last draw."""
    # Read the files directly: ssync output does not find these jobs' logs.
    base = f"{remote_job_path(s['job'])}/slurm-{s['job_id']}"
    files = " ".join(f"{base}.{stream}" for stream in streams)
    return run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", HOST, f"cat {files} | sed 's/.*\\r//'")


def read_progress(log):
    """Locate a job in the pipeline from the markers in its full log."""
    stage = max(
        (i for i, (_, _, marker) in enumerate(PIPELINE) if re.search(marker, log)),
        default=-1,
    )
    # Progress bars, and the lines batched relaxations log instead, such as "[orb] relaxation: 100/10000".
    bars = re.findall(r"((?:\[\w+\] )?[A-Za-z][\w ()]*?):\s+(?:\d+%\|[^|\n]*\|\s*)?(\d+/\d+)", log)
    mlips = {}
    for mlip in MLIPS:
        # Rich can wrap the model name onto the line after the warning.
        if re.search(rf"Failed to get calculator for(?:[^\n]*\n)?\s*{mlip}\b", log):
            mlips[mlip] = "failed"
        elif f"{mlip} model loaded in worker" in log or f"[{mlip}] " in log:
            mlips[mlip] = "ok"
    return {"stage": stage, "detail": " ".join(bars[-1]) if bars else "", "mlips": mlips}


def job_file(job, name):
    """A job's log or output as text; None if there is no such job or file."""
    s = next((s for s in load()["submissions"].values() if s.get("job") == job), None)
    if s is None:
        return None
    if name in ("out", "err"):
        lines = fetch_log(s, name).splitlines()[-MAX_LOG_LINES:]
        return "\n".join(lines) or "Nothing yet: the job has not written to this stream."
    path = JOBS / job / (f"{job}.sh" if name == "script" else name)
    return path.read_text(errors="replace") if path.exists() else None


def poll():
    submissions = load()["submissions"]
    active = {f: s for f, s in submissions.items() if s.get("job_id") and s["status"] in ACTIVE}
    with state() as current:
        observed_at = now()
        current["last_poll"] = observed_at
    if not active:
        return
    ids = ",".join(s["job_id"] for s in active.values())
    out = run(*SSYNC, "status", "--host", HOST, "--job-id", ids, "--format", "json")
    jobs = {j["job_id"]: j for j in json.loads(out[out.index("[") :])}
    for folder, s in active.items():
        info = jobs.get(s["job_id"], {"state": "UNKNOWN"})
        update = {
            "slurm": info["state"],
            "runtime": info.get("runtime") or "",
            "reason": info.get("reason") or "",
        }
        if info["state"] == "UNKNOWN":
            since = s.get("unavailable_since") or observed_at
            update["unavailable_since"] = since
            if datetime.fromisoformat(observed_at) - datetime.fromisoformat(since) >= UNKNOWN_GRACE:
                update.update(
                    status="failed",
                    failure="Slurm status remained unavailable. Check the original job before retrying.",
                )
        else:
            update["unavailable_since"] = None
            with contextlib.suppress(RuntimeError):  # The cluster may be briefly unreachable.
                # Read stdout last while it's active, and stderr last after a failure.
                log = fetch_log(s, *(("err", "out") if info["state"] in (*SLURM_ACTIVE, "CD") else ("out", "err")))
                lines = [line[-220:] for line in log.splitlines() if line.strip() and not LOG_NOISE.search(line)]
                update["log"] = "\n".join(lines[-40:])
                update["progress"] = read_progress(log)
            if info["state"] == "R":
                with contextlib.suppress(RuntimeError):  # Absent until the job has loaded its CIFs.
                    run("rsync", "-a", f"{HOST}:{remote_job_path(s['job'])}/{RECORDS}", str(JOBS / s["job"] / RECORDS))
            if info["state"] in SLURM_ACTIVE:
                update["status"] = SLURM_ACTIVE[info["state"]]
            else:
                update.update(finished(s, info["state"]))
        with state() as current:
            target = current["submissions"][folder]
            if target.get("job_id") == s["job_id"] and target.get("job") == s["job"]:
                target.update(update)


NO_BUNDLE = "the board files were not written"


def finished(s, slurm_state):
    if slurm_state != "CD":
        return {"status": "failed", "failure": f"Slurm state {slurm_state}"}
    local = JOBS / s["job"]
    remote = f"{HOST}:{remote_job_path(s['job'])}"
    try:
        for name in ("scores.json", "result.json"):
            run("rsync", "-a", f"{remote}/{name}", str(local / name))
        scores = json.loads((local / "scores.json").read_text())
    except (RuntimeError, OSError, ValueError) as exc:
        return {"status": "failed", "failure": f"no usable scores: {exc}"}
    with contextlib.suppress(RuntimeError):  # Older jobs predate per-structure records.
        run("rsync", "-a", f"{remote}/{RECORDS}", str(local / RECORDS))
    if s.get("protocol") == "v2":
        try:
            run("rsync", "-a", f"{remote}/{BUNDLE}/", str(local / BUNDLE))
            missing = [name for name in BUNDLE_FILES if not (local / BUNDLE / name).is_file()]
        except RuntimeError:
            missing = list(BUNDLE_FILES)
        if missing and NO_BUNDLE not in scores["problems"]:
            scores["problems"].append(f"the board files are missing {', '.join(missing)}")
    status = "review" if scores["problems"] else "scored"
    return {"status": status, "scored_at": now(), **scores}


def find_problems(result, metrics):
    """A run can finish even though a benchmark or a whole model dropped out."""
    from extract_benchmark_metrics import parse_benchmark_string

    def missing(value):
        return value is None or (isinstance(value, float) and not math.isfinite(value))

    families = result["results"]
    problems = [f"{f} benchmark is missing" for f in sorted(FAMILIES - set(families))]
    problems += [
        f"{family} benchmark failed: {value['error']}"
        for family, value in families.items()
        if isinstance(value, dict) and "error" in value
    ]
    problems += [f"{key} is {value}" for key, value in metrics.items() if missing(value)]
    stability = families.get("stability")
    scores = parse_benchmark_string(stability) if isinstance(stability, str) else {}
    problems += [
        f"{mlip} produced no results"
        for mlip in MLIPS
        if missing(scores.get(f"formation_energy_mean_formation_energy_{mlip}"))
    ]
    return problems


def run_job(job_dir, config=CONFIG, checkpoint=None, training=None):
    """Where the GPU is: run the benchmark on prepared attempts and summarize the result.

    Protocol v2 jobs (config is V2_CONFIG) continue from the structures an earlier job left in
    checkpoint, and also write the board's files from the per-attempt records, with drift against
    the training set named training (by default the manifest's).
    """
    from extract_benchmark_metrics import (
        extract_metrics_from_results,
        parse_benchmark_string,
    )

    job_dir = Path(job_dir)
    name = f"{job_dir.name}-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    attempts = sorted(
        p for p in (job_dir / "cifs").iterdir()
        if p.is_file() and p.suffix in (".cif", ".json")
    )
    n_cifs = len(attempts)
    input_list = job_dir / "attempts.txt"
    input_list.write_text("".join(f"{p.resolve()}\n" for p in attempts))
    command = [sys.executable, "-u", "scripts/run_benchmarks.py"]
    command += ["--cifs", str(input_list), "--config", config, "--name", name]
    command += ["--live-records", str(job_dir / RECORDS)]
    if config == V2_CONFIG:
        checkpoint = Path(checkpoint or job_dir / "checkpoint")
        command += ["--checkpoint", str(checkpoint)]
    (job_dir / RECORDS).unlink(missing_ok=True)  # A rerun must not show the previous run's.
    subprocess.run(command, check=True)
    [output] = Path("results_final").glob(f"{name}_{config}_*.json")
    result = json.loads(output.read_text())
    metrics = extract_metrics_from_results(result)
    # Problems send the row to review rather than discarding hours of computation.
    problems = find_problems(result, metrics)
    shutil.copy(output, job_dir / "result.json")
    for name in ("structures.jsonl.gz", "embeddings.npz"):
        kept = output.with_suffix(f".{name}")
        if kept.exists():
            shutil.move(kept, job_dir / name)
        else:
            problems.append(f"{name} was not written")
    distribution = result["results"].get("distribution")
    distribution = parse_benchmark_string(distribution) if isinstance(distribution, str) else {}
    # Not agreed benchmark numbers: a value missing here is never a problem.
    experimental = {k: v for k, v in distribution.items() if k.startswith("JSDistance_") and finite(v)}
    try:
        experimental.update(relaxation_facts(job_dir / RECORDS))
    except Exception as exc:  # noqa: BLE001 - hours of scoring must not fail on an extra
        print(f"relaxation facts failed: {exc}", flush=True)
    if config == V2_CONFIG and not problems:
        bundle = [sys.executable, "-u", "scripts/score_v2.py", str(job_dir / BUNDLE), str(job_dir)]
        bundle += ["--training", training] if training else []
        if subprocess.run(bundle).returncode:
            problems.append(NO_BUNDLE)
        else:
            shutil.rmtree(checkpoint, ignore_errors=True)  # Everything in it is in the job's own files now.
    run_info = result["run_info"]
    summary = {
        "scores": metrics,
        "n_loaded": run_info.get("n_loaded", run_info["n_structures"]),
        "n_cifs": n_cifs,
        "problems": problems,
        "experimental": experimental,
    }
    (job_dir / "scores.json").write_text(json.dumps(summary, indent=1))
    print(f"HF_SCORING_DONE problems={len(problems)}", flush=True)


PROFILE = [
    ("overall_valid_count", "Valid"),
    ("unique_count", "Unique"),
    ("novel_count", "Novel"),
    ("metastable_count", "Metastable"),
    ("stable_count", "Stable"),
]
PRIMARY = (
    "inline-flex items-center gap-1.5 rounded-lg bg-[#6a3bea] px-3 py-1.5 text-sm font-semibold text-white "
    "hover:bg-[#7c4ff0] focus-visible:outline focus-visible:outline-2 focus-visible:outline-violet-300"
)
BUTTON = (
    "inline-flex items-center gap-1.5 rounded-md bg-white/10 px-2.5 py-1 text-xs font-medium "
    "text-ink hover:bg-white/20 focus-visible:outline focus-visible:outline-2 focus-visible:outline-violet-300"
)
FONTS = (
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
    "&amp;family=JetBrains+Mono:wght@400;500&amp;family=Space+Grotesk:wght@500;600;700&amp;display=swap"
)
ICONS = {
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/>',
    "x": '<circle cx="12" cy="12" r="9"/><path d="m15 9-6 6M9 9l6 6"/>',
    "alert": '<path d="M12 3.5 2.5 20h19z"/><path d="M12 10v4.5M12 17.5h.01"/>',
    "spark": '<path d="m12 3 2.1 6.9L21 12l-6.9 2.1L12 21l-2.1-6.9L3 12l6.9-2.1z"/>',
    "dash": '<circle cx="12" cy="12" r="9"/><path d="M8 12h8"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.8 2.8L16 9.5"/>',
    "podium": '<path d="M9 21V10h6v11M3 21v-7h6M15 21v-4h6v4M2 21h20"/><path d="m12 2 1 2 2.2.3-1.6 1.5.4 2.2-2-1-2 1 .4-2.2-1.6-1.5L11 4z"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5M12 7v5l3 2"/>',
    "flag": '<path d="M5 22V4c3-2 6 2 9 0 2-1 4-1 5 0v10c-1-1-3-1-5 0-3 2-6-2-9 0"/>',
    "file": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 13h6M9 17h6"/>',
    "shield": '<path d="M12 3 5 6v6c0 4.5 3 7.5 7 9 4-1.5 7-4.5 7-9V6z"/><path d="m9 12 2 2 4-4"/>',
    "bars": '<path d="M5 20v-8M12 20V4M19 20v-5M2 20h20"/>',
    "atom": '<circle cx="12" cy="12" r="1.4"/><ellipse cx="12" cy="12" rx="10" ry="4"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/><ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
    "gauge": '<path d="M4 18.5a9.5 9.5 0 1 1 16 0"/><path d="m12 15 4.5-5.5"/><circle cx="12" cy="15" r="1.4"/>',
    "terminal": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="m7 9 3.5 3L7 15M13 15h4"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8"/>',
    "chevron": '<path d="m9 6 6 6-6 6"/>',
    "bolt": '<path d="M13 2 4.5 14H12l-1 8 8.5-12H12z"/>',
    "cloud": '<path d="M7 18a4.5 4.5 0 0 1-.6-9A6 6 0 0 1 18 10.5 3.8 3.8 0 0 1 17.5 18z"/>',
    "server": '<rect x="3" y="4" width="18" height="7" rx="2"/><rect x="3" y="13" width="18" height="7" rx="2"/><path d="M7 7.5h.01M7 16.5h.01"/>',
    "link": '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "lattice": '<path d="M12 2.5 20 7v10l-8 4.5L4 17V7z"/><path d="M12 12V2.5M12 12l8 5M12 12l-8 5"/>',
    "star": '<path d="m12 3 2.7 5.8 6.3.8-4.6 4.3 1.2 6.2L12 17l-5.6 3.1 1.2-6.2L3 9.6l6.3-.8z"/>',
}
SPRITE = "".join(
    f'<symbol id="i-{name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
    f'stroke-linecap="round" stroke-linejoin="round">{body}</symbol>'
    for name, body in ICONS.items()
)
TAILWIND = """tailwind.config = { theme: { extend: {
  fontFamily: {
    sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
    display: ['"Space Grotesk"', 'Inter', 'ui-sans-serif', 'sans-serif'],
    mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
  },
  colors: { page: '#0b0818', card: '#161127', raise: '#211a3a', ink: '#f6f3ff', soft: '#d9d3ef', faint: '#b3acd1' },
} } }
"""
SCRIPT = """
const opened = new Set()
let filter = '', sortKey = '', sortDirection = 1
const all = selector => document.querySelectorAll(selector)
function apply() {
  all('[data-tags]').forEach(row => { row.hidden = filter && !row.dataset.tags.split(' ').includes(filter) })
  all('[data-detail]').forEach(row => {
    row.hidden = !opened.has(row.dataset.detail) || document.getElementById(row.dataset.detail).hidden
  })
  all('[data-chevron]').forEach(mark => mark.classList.toggle('rotate-90', opened.has(mark.dataset.chevron)))
  all('[data-filter]').forEach(tile => tile.classList.toggle('ring-2', tile.dataset.filter === filter))
  arrange()
}
function arrange() {
  const body = document.querySelector('#table tbody')
  const read = row => parseFloat(row.querySelector(`[data-key="${sortKey}"]`)?.dataset.value)
  const rows = [...all('[data-order]')].sort((a, b) => {
    const [x, y] = sortKey ? [read(a), read(b)] : [NaN, NaN]
    return (isNaN(x) - isNaN(y)) || sortDirection * (y - x) || a.dataset.order - b.dataset.order
  })
  rows.forEach(row => body.append(row, document.querySelector(`[data-detail="${row.id}"]`)))
  all('[data-sort]').forEach(head => {
    const active = head.dataset.sort === sortKey
    head.classList.toggle('underline', active)
    head.closest('th').setAttribute('aria-sort', active ? (sortDirection > 0 ? 'descending' : 'ascending') : 'none')
  })
}
async function view(url, name) {
  const dialog = document.getElementById('viewer')
  const text = dialog.querySelector('pre')
  dialog.querySelector('h3').textContent = name
  dialog.querySelectorAll('a').forEach(link => { link.href = url })
  dialog.querySelector('a[download]').download = name
  text.textContent = 'Loading…'
  dialog.showModal()
  const response = await fetch(url)
  text.textContent = response.status === 404 ? 'This file does not exist yet.' : await response.text()
  text.scrollTop = url.startsWith('/job/') ? text.scrollHeight : 0
}
const crystal = {list: [], at: 0, turn: 0, supercell: false, labels: false, view: 'Input'}
const make = (tag, className, text) => Object.assign(document.createElement(tag), {className, textContent: text})
let renderer
function renderReady() {
  renderer ??= new Promise((done, fail) => {
    const tag = document.createElement('script')
    tag.src = '__RENDERER__'
    tag.onload = done
    tag.onerror = () => { renderer = null; fail(new Error('The 3D renderer could not be loaded.')) }
    document.head.append(tag)
  })
  return renderer
}
async function loadCrystal() {
  const dialog = document.getElementById('crystal'), pick = crystal.list[crystal.at], turn = ++crystal.turn
  const note = dialog.querySelector('[data-note]')
  dialog.querySelector('h3').textContent = pick.dataset.label
  dialog.querySelector('[data-place]').textContent = `${(crystal.at + 1).toLocaleString('en')} of ${crystal.list.length.toLocaleString('en')}`
  dialog.querySelector('a').href = pick.dataset.cif
  note.textContent = 'Loading…'
  note.hidden = false
  try {
    const [response] = await Promise.all([fetch(pick.dataset.render), renderReady()])
    if (!response.ok) throw new Error(await response.text())
    const data = await response.json()
    if (turn !== crystal.turn) return
    if (data.views) {
      showRecord(data)
      crystal.views = data.views
      if (!data.views[crystal.view]) crystal.view = 'Input'
      markViews()
      if (!data.views[crystal.view]) throw new Error('This file could not be read, so there is no structure to draw.')
    }
    crystal.data = data.views ? data.views[crystal.view] : data
    drawCrystal()
    note.hidden = true
  } catch (error) {
    if (turn !== crystal.turn) return
    crystal.data = null
    crystal.scene?.clear()
    crystal.scene?.render()
    dialog.querySelectorAll('[data-legend],[data-cell]').forEach(part => part.replaceChildren())
    dialog.querySelector('[data-enlarged]').hidden = true
    note.textContent = error.message
  }
}
function drawCrystal() {
  if (!crystal.data) return
  const dialog = document.getElementById('crystal'), host = dialog.querySelector('[data-scene]')
  const {atoms, cell, volume} = crystal.data, axis = {fontColor: '#f6f3ff', backgroundOpacity: 0, fontSize: 16}
  if (!host.firstChild) {
    crystal.scene = $3Dmol.createViewer(host, {backgroundColor: '#0e0a1c'})
    crystal.scene.rotate(-70, 'x')
    crystal.scene.rotate(20, 'y')
  }
  const scene = crystal.scene
  scene.clear()
  const model = scene.addModel()
  model.addAtoms(atoms.map(([elem, x, y, z]) => ({elem, x, y, z, bonds: [], bondOrder: []})))
  model.setCrystData(cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)
  if (crystal.supercell) scene.replicateUnitCell(2, 2, 2, model)
  const longest = Math.max(cell.a, cell.b, cell.c), enlarged = longest > 100
  model.setStyle({}, {sphere: {colorscheme: 'Jmol', ...(enlarged ? {radius: longest / 60} : {scale: 0.33})}})
  dialog.querySelector('[data-enlarged]').hidden = !enlarged
  scene.addUnitCell(model, {box: {color: '#b3acd1'}, alabel: 'a', blabel: 'b', clabel: 'c', alabelstyle: {...axis}, blabelstyle: {...axis}, clabelstyle: {...axis}})
  if (crystal.labels) scene.addPropertyLabels('elem', {}, {fontColor: '#ffffff', backgroundColor: '#000000', backgroundOpacity: 0.55, fontSize: 12, alignment: 'center'})
  scene.zoomTo()
  scene.render()
  const counts = {}
  atoms.forEach(([element]) => { counts[element] = (counts[element] || 0) + 1 })
  dialog.querySelector('[data-legend]').replaceChildren(...Object.entries(counts).sort().map(([element, count]) => {
    const item = make('li', 'flex items-center gap-2 py-0.5 text-sm text-ink', '')
    const dot = make('span', 'h-3 w-3 rounded-full', '')
    dot.style.background = '#' + ($3Dmol.elementColors.Jmol[element] ?? 0x8a8a8a).toString(16).padStart(6, '0')
    item.append(dot, make('span', 'font-medium', element), make('span', 'ml-auto tabular-nums text-soft', count))
    return item
  }))
  dialog.querySelector('[data-cell]').replaceChildren(...[
    ['Atoms in cell', atoms.length.toLocaleString('en')],
    ['Volume', `${(volume / atoms.length).toLocaleString('en', {maximumFractionDigits: 1})} Å³/atom`],
    ['a', `${cell.a.toFixed(3)} Å`], ['b', `${cell.b.toFixed(3)} Å`], ['c', `${cell.c.toFixed(3)} Å`],
    ['α', `${cell.alpha.toFixed(1)}°`], ['β', `${cell.beta.toFixed(1)}°`], ['γ', `${cell.gamma.toFixed(1)}°`],
  ].map(([name, value]) => {
    const item = make('div', 'flex justify-between gap-3 border-t border-white/10 py-1 text-xs', '')
    item.append(make('dt', 'text-faint', name), make('dd', 'tabular-nums text-ink', value))
    return item
  }))
}
function stepCrystal(by) {
  crystal.at = (crystal.at + by + crystal.list.length) % crystal.list.length
  loadCrystal()
}
document.addEventListener('keydown', event => {
  if (!document.getElementById('crystal')?.open || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return
  stepCrystal(event.key === 'ArrowRight' ? 1 : -1)
})
document.addEventListener('click', event => {
  const item = event.target.closest('[data-copy],[data-view],[data-render],[data-step],[data-option],[data-filter],[data-sort],[data-toggle]')
  if (!item) return
  const data = item.dataset
  if (data.copy) {
    navigator.clipboard.writeText(data.copy)
    item.style.color = '#6ee7b7'
    setTimeout(() => { item.style.color = '' }, 1200)
  } else if (data.view) {
    view(data.view, data.name)
  } else if (data.render) {
    crystal.list = crystal.rows?.() ?? [...item.closest('tbody').querySelectorAll('[data-render]')]
    crystal.at = crystal.list.findIndex(entry => entry.dataset.render === data.render)
    all('[data-option]').forEach(button => button.setAttribute('aria-pressed', crystal[button.dataset.option]))
    document.getElementById('crystal').showModal()
    loadCrystal()
  } else if (data.step) {
    stepCrystal(Number(data.step))
  } else if (data.option) {
    crystal[data.option] = !crystal[data.option]
    item.setAttribute('aria-pressed', crystal[data.option])
    drawCrystal()
  } else if (data.filter) {
    filter = filter === data.filter ? '' : data.filter
    apply()
  } else if (data.sort) {
    sortKey = sortKey === data.sort ? '' : data.sort
    sortDirection = Number(data.direction)
    apply()
  } else if (!getSelection().toString()) {
    opened.has(data.toggle) ? opened.delete(data.toggle) : opened.add(data.toggle)
    apply()
  }
})
const busy = () => window.frozen || document.querySelector('dialog[open]') || getSelection().toString()
setInterval(async () => {
  if (busy()) return
  const next = new DOMParser().parseFromString(await (await fetch(location.pathname)).text(), 'text/html')
  if (busy()) return
  const left = document.getElementById('table').scrollLeft
  document.body.innerHTML = next.body.innerHTML
  document.getElementById('table').scrollLeft = left
  apply()
}, 30000)
addEventListener('DOMContentLoaded', () => {
  if (location.hash) opened.add(location.hash.slice(1))
  apply()
})
addEventListener('load', () => document.getElementById(location.hash.slice(1))?.scrollIntoView({block: 'center'}))
"""
STRUCTURE_SCRIPT = """
window.frozen = true
const rid = location.pathname.split('/').pop(), SIZE = 100, MLIP_NAMES = __MLIPS__
const table = {rows: [], chips: new Set(location.hash === '#missing' ? ['Missing score'] : []), text: '', key: 'i', direction: 1, page: 0}
const number = (value, digits = 3) => value == null ? '–' : value.toLocaleString('en', {minimumFractionDigits: digits, maximumFractionDigits: digits}).replace('-', '−')
function badge(name, color, text) {
  const space = 'http://www.w3.org/2000/svg', box = document.createElementNS(space, 'svg'), use = document.createElementNS(space, 'use')
  box.setAttribute('class', `h-3.5 w-3.5 shrink-0 ${color}`)
  box.setAttribute('aria-hidden', 'true')
  use.setAttribute('href', `#i-${name}`)
  box.append(use)
  const mark = make('span', 'inline-flex items-center gap-1 whitespace-nowrap text-xs text-ink', '')
  mark.append(box, text)
  return mark
}
const GOOD = 'text-[#6ee7b7]', BAD = 'text-[#f87171]', WARN = 'text-[#fdba74]', NONE = 'text-faint', MOVING = 'text-[#c4b5fd]'
const STAGES = {
  scored: ['check', GOOD, 'Scored'], invalid: ['x', BAD, 'Invalid'], dropped: ['alert', WARN, 'Dropped'],
  validity_failed: ['alert', WARN, 'Check failed'], unreadable: ['x', BAD, 'Unreadable'],
  waiting: ['clock', NONE, 'Waiting'], valid: ['shield', MOVING, 'Valid'], relaxed: ['atom', MOVING, 'Relaxed'],
}
const missing = () => make('span', 'text-xs text-faint', '–')
const flag = (value, yes, no) => value == null ? missing() : value ? badge('check', GOOD, yes) : badge('dash', NONE, no)
const tier = row => row.tier == null ? missing() : {stable: badge('star', GOOD, 'Stable'), metastable: badge('check', GOOD, 'Metastable'), above: badge('dash', NONE, 'Above hull')}[row.tier]
const sun = value => value == null ? missing() : value === 1 ? badge('star', GOOD, 'SUN') : value === 0.5 ? badge('check', GOOD, 'MetaSUN') : badge('dash', NONE, 'Neither')
const ONLY_WHEN_PRESENT = ['Waiting', 'Valid', 'Relaxed', 'Missing score']
const CHIPS = [
  ['Waiting', row => row.stage === 'waiting'], ['Valid', row => row.stage === 'valid'], ['Relaxed', row => row.stage === 'relaxed'],
  ['Scored', row => row.stage === 'scored'], ['Invalid', row => row.stage === 'invalid'],
  ['Dropped', row => row.stage === 'dropped'], ['Unreadable', row => row.stage === 'unreadable' || row.stage === 'validity_failed'],
  ['Unique', row => row.unique === 1], ['Duplicate', row => row.unique === 0],
  ['Novel', row => row.novel === 1], ['Known', row => row.novel === 0],
  ['Stable', row => row.tier === 'stable'], ['Metastable', row => row.tier === 'metastable'],
  ['SUN', row => row.sun === 1], ['MetaSUN', row => row.sun === 0.5],
  ['MLIP failure', row => row.failed.length > 0], ['Missing score', row => row.missing.length > 0],
]
const NUMBERS = [
  ['atoms', 'Atoms', 'per cell', 0], ['hull', 'E above hull', 'eV/atom', 3], ['hull_std', 'MLIP spread', 'eV/atom', 3],
  ['form', 'Formation energy', 'eV/atom', 3], ['rmsd', 'Relaxation RMSD', 'Å', 3],
  ['hhi_p', 'HHI production', '0 to 10', 2], ['hhi_r', 'HHI reserve', '0 to 10', 2],
]
const VERDICTS = [
  ['Stage', row => badge(...STAGES[row.stage])], ['Unique', row => flag(row.unique, 'Unique', 'Duplicate')],
  ['Novel', row => flag(row.novel, 'Novel', 'Known')], ['Stability', tier], ['SUN', row => sun(row.sun)],
]
function header() {
  const head = make('th', 'px-3 py-2 text-left text-xs font-semibold text-soft whitespace-nowrap', '')
  head.scope = 'col'
  return head
}
function sortable([key, label, unit], index) {
  const head = header(), button = make('button', 'font-semibold decoration-violet-300 underline-offset-4 hover:text-ink', label)
  head.classList.replace('text-left', 'text-right')
  head.dataset.head = key
  button.dataset.col = key
  head.append(button, make('div', 'font-normal text-faint', unit))
  return head
}
const linkOf = row => ({render: `/records/${rid}/${row.i}`, cif: `/cif/${rid}/${row.i}`, label: `${row.formula ?? row.source} · structure ${(row.i + 1).toLocaleString('en')}`})
crystal.rows = () => shownRows().map(row => ({dataset: linkOf(row)}))
function structureRow(row) {
  const line = make('tr', 'cursor-pointer border-t border-white/10 hover:bg-white/[.04]', '')
  Object.assign(line.dataset, linkOf(row))
  const cell = (child, className = '') => { const td = make('td', `px-3 py-2 ${className}`, ''); td.append(child); return td }
  const open = make('button', 'font-mono text-xs text-ink underline-offset-4 hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-violet-300', row.formula ?? row.source)
  line.append(cell(make('span', 'text-xs tabular-nums text-faint', (row.i + 1).toLocaleString('en')), 'text-right'), cell(open))
  VERDICTS.forEach(([, show]) => line.append(cell(show(row))))
  NUMBERS.forEach(([key, , , digits]) => line.append(cell(make('span', `text-xs tabular-nums ${row[key] == null ? 'text-faint' : 'text-ink'}`, number(row[key], digits)), 'text-right')))
  return line
}
function shownRows() {
  const text = table.text.toLowerCase(), chosen = CHIPS.filter(([label]) => table.chips.has(label)), key = table.key
  return table.rows
    .filter(row => (row.formula ?? row.source).toLowerCase().includes(text) && chosen.every(([, test]) => test(row)))
    .sort((a, b) => (a[key] == null) - (b[key] == null) || table.direction * (a[key] - b[key]) || a.i - b.i)
}
function render() {
  const rows = shownRows(), pages = Math.max(1, Math.ceil(rows.length / SIZE))
  table.page = Math.min(table.page, pages - 1)
  const first = table.page * SIZE, slice = rows.slice(first, first + SIZE), body = document.querySelector('#structures tbody')
  body.replaceChildren(...slice.map(structureRow))
  if (!slice.length) {
    const empty = make('td', 'py-8 text-center text-sm text-soft', 'No structure matches these filters.')
    empty.colSpan = 2 + VERDICTS.length + NUMBERS.length
    body.replaceChildren(make('tr', '', ''))
    body.firstChild.append(empty)
  }
  document.querySelector('[data-range]').textContent = rows.length ? `${(first + 1).toLocaleString('en')} to ${(first + slice.length).toLocaleString('en')} of ${rows.length.toLocaleString('en')}` : '0 of 0'
  document.querySelectorAll('[data-page]').forEach(button => { button.disabled = table.page + Number(button.dataset.page) < 0 || table.page + Number(button.dataset.page) >= pages })
  document.querySelectorAll('[data-chip]').forEach(chip => chip.setAttribute('aria-pressed', table.chips.has(chip.dataset.chip)))
  document.querySelectorAll('[data-head]').forEach(head => head.setAttribute('aria-sort', head.dataset.head === table.key ? (table.direction > 0 ? 'ascending' : 'descending') : 'none'))
  document.querySelectorAll('[data-col]').forEach(button => button.classList.toggle('underline', button.dataset.col === table.key))
}
function markViews() {
  document.querySelectorAll('#crystal [data-show]').forEach(button => button.setAttribute('aria-pressed', button.dataset.show === crystal.view))
}
const QUANTITIES = [
  ['energy', 'Energy', 'eV', 3], ['formation_energy', 'Formation energy', 'eV/atom', 3], ['e_above_hull', 'E above hull', 'eV/atom', 3],
  ['relaxation_energy', 'Relaxed energy', 'eV', 3], ['relaxed_formation_energy', 'Relaxed formation', 'eV/atom', 3],
  ['relaxed_e_above_hull', 'Relaxed E hull', 'eV/atom', 3], ['relaxation_rmse', 'RMSD', 'Å', 3],
  ['relaxation_steps', 'Steps', '', 0], ['max_force', 'Largest force', 'eV/Å', 3],
]
function energyTable(values) {
  const grid = make('table', 'w-full text-xs', ''), head = make('tr', 'text-faint', '')
  head.append(make('th', 'py-1 pr-2 text-left font-medium', 'Quantity'), ...[...MLIP_NAMES.map(mlip => mlip.toUpperCase()), 'Mean', 'Spread'].map(name => make('th', 'py-1 pl-2 text-right font-medium', name)))
  grid.append(head)
  QUANTITIES.forEach(([key, label, unit, digits]) => {
    const cells = [...MLIP_NAMES.map(mlip => values[`${key}_${mlip}`]), values[`${key}_mean`], values[`${key}_std`]]
    if (cells.every(value => value == null)) return
    const line = make('tr', 'border-t border-white/10', ''), name = make('td', 'py-1 pr-2 text-soft', label)
    if (unit) name.append(' ', make('span', 'whitespace-nowrap text-faint', unit))
    line.append(name, ...cells.map((value, index) => make('td', 'py-1 pl-2 text-right align-top tabular-nums text-ink', number(value, index > MLIP_NAMES.length - 1 && key === 'relaxation_steps' ? 1 : digits))))
    grid.append(line)
  })
  return grid
}
function showRecord(data) {
  const values = data.properties ?? {}, metrics = data.metrics ?? {}, box = document.querySelector('#crystal [data-scores]')
  const pick = crystal.list[crystal.at], row = table.rows[Number(pick.dataset.render.split('/').pop())]
  const views = document.querySelector('#crystal [data-views]')
  views.replaceChildren(...Object.keys(data.views).map(name => {
    const button = make('button', '__BUTTON__ aria-pressed:bg-violet-500/40', name)
    button.dataset.show = name
    return button
  }))
  const heading = text => make('h4', 'mb-1 mt-4 font-display text-sm font-semibold text-ink first:mt-0', text)
  const fact = (name, mark, note = '') => {
    const item = make('div', 'flex items-center justify-between gap-3 border-t border-white/10 py-1 text-xs', ''), value = make('dd', 'flex items-center gap-2', '')
    if (note) value.append(make('span', 'tabular-nums text-faint', note))
    value.append(mark)
    item.append(make('dt', 'text-faint', name), value)
    return item
  }
  const facts = make('dl', '', '')
  facts.append(
    ...VERDICTS.map(([name, show]) => fact(name, show(row))),
    fact('Valid', flag(values.overall_valid, 'Pass', 'Fail')),
    fact('Charge neutral', flag(values.charge_valid, 'Pass', 'Fail'), values.charge_deviation == null ? '' : `deviation ${number(values.charge_deviation)}`),
    fact('Atom distances', flag(values.distance_valid, 'Pass', 'Fail'), values.distance_score == null ? '' : `score ${number(values.distance_score)}`),
    fact('Plausible', flag(values.plausibility_valid, 'Pass', 'Fail'), values.plausibility_score == null ? '' : `score ${number(values.plausibility_score)}`),
  )
  const parts = [heading('Checks'), facts]
  if (data.error) parts.push(make('p', 'mt-2 break-words text-xs leading-5 text-amber-200', data.error))
  if (data.dropped_by) parts.push(make('p', 'mt-2 break-words text-xs leading-5 text-amber-200', `Dropped by the ${data.dropped_by} step.`))
  row.missing.forEach(name => parts.push(make('p', 'mt-2 break-words text-xs leading-5 text-amber-200', `${name} failed on this structure, so it has no value here.`)))
  const energies = energyTable(values)
  if (energies.rows.length > 1) parts.push(heading('Energies and relaxation'), energies)
  MLIP_NAMES.forEach(mlip => {
    const problem = values[`mlip_error_${mlip}`] ?? values[`relaxation_error_${mlip}`]
    if (problem) parts.push(make('p', 'mt-2 break-words text-xs leading-5 text-amber-200', `${mlip.toUpperCase()}: ${problem}`))
  })
  const raw = make('a', '__BUTTON__ mt-3', 'All stored values')
  Object.assign(raw, {href: pick.dataset.render, target: '_blank', rel: 'noreferrer'})
  parts.push(raw)
  box.replaceChildren(...parts)
}
document.addEventListener('click', event => {
  const item = event.target.closest('[data-chip],[data-col],[data-page],[data-show]')
  if (!item) return
  const data = item.dataset
  if (data.chip) {
    table.chips.has(data.chip) ? table.chips.delete(data.chip) : table.chips.add(data.chip)
    table.page = 0
    showChips()
  } else if (data.col) {
    table.direction = table.key === data.col ? -table.direction : 1
    table.key = data.col
  } else if (data.page) {
    table.page += Number(data.page)
  } else {
    crystal.view = data.show
    crystal.data = crystal.views[data.show]
    markViews()
    drawCrystal()
    return
  }
  render()
})
document.getElementById('crystal').addEventListener('close', () => {
  table.page = Math.floor(crystal.at / SIZE)
  render()
  document.querySelector(`tr[data-render="${crystal.list[crystal.at].dataset.render}"] button`)?.focus({preventScroll: true})
})
document.getElementById('search').addEventListener('input', event => {
  table.text = event.target.value
  table.page = 0
  render()
})
document.querySelector('#structures thead tr').append(
  Object.assign(header(), {textContent: '#'}), Object.assign(header(), {textContent: 'Formula'}),
  ...VERDICTS.map(([name]) => Object.assign(header(), {textContent: name})), ...NUMBERS.map(sortable),
)
function showChips() {
  const focused = document.activeElement?.dataset?.chip
  document.querySelector('[data-chips]').replaceChildren(...CHIPS.filter(([label, test]) => !ONLY_WHEN_PRESENT.includes(label) || table.chips.has(label) || table.rows.some(test)).map(([label, test]) => {
    const count = table.rows.filter(test).length
    const chip = make('button', `inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-1 text-xs font-medium hover:bg-white/20 aria-pressed:bg-violet-500/50 disabled:opacity-60 focus-visible:outline focus-visible:outline-2 focus-visible:outline-violet-300 ${count ? 'text-ink' : 'text-faint'}`, label)
    chip.dataset.chip = label
    chip.disabled = !count && !table.chips.has(label)
    chip.append(make('span', 'tabular-nums text-soft', count.toLocaleString('en')))
    return chip
  }))
  if (focused) document.querySelector(`[data-chip="${focused}"]`)?.focus()
}
function showLive({live, unfinished}) {
  const box = document.querySelector('[data-live]')
  box.hidden = !live && !unfinished
  if (!live) return box.replaceChildren(badge('alert', WARN, 'This run stopped before finishing. Each structure shows the last stage it reached.'))
  const count = stage => table.rows.filter(row => row.stage === stage).length
  const relaxed = count('relaxed'), passed = relaxed + count('valid'), minutes = Math.max(0, Math.round(live.updated / 60))
  const head = make('div', 'flex flex-wrap items-center gap-x-3 gap-y-1', '')
  head.append(badge('play', MOVING, live.step), make('span', 'text-xs text-soft', live.detail), make('span', 'text-xs text-faint sm:ml-auto', `Records updated ${minutes ? `${minutes} min` : 'under a minute'} ago`))
  const parts = [head]
  if (passed) {
    const meter = make('div', 'mt-2 h-1.5 overflow-hidden rounded-full bg-white/10', ''), fill = make('div', 'h-full rounded-full bg-[#c4b5fd]', '')
    fill.style.width = `${100 * relaxed / passed}%`
    meter.append(fill)
    parts.push(meter, make('p', 'mt-1 text-xs tabular-nums text-soft', `${relaxed.toLocaleString('en')} of ${passed.toLocaleString('en')} valid structures through the MLIPs`))
  }
  box.replaceChildren(...parts)
}
async function follow() {
  try {
    const response = await fetch(`/records/${rid}`)
    if (!response.ok) throw new Error(await response.text())
    const data = await response.json(), reading = document.querySelector('dialog[open]') || getSelection().toString()
    if (!reading) {
      const focused = document.activeElement?.closest?.('tr[data-render]')?.dataset.render
      table.rows = data.rows
      showChips()
      render()
      showLive(data)
      if (focused) document.querySelector(`tr[data-render="${focused}"] button`)?.focus({preventScroll: true})
    }
    document.querySelector('[data-loading]').hidden = true
    if (data.live || reading) setTimeout(follow, 30000)
  } catch (error) {
    if (table.rows.length) setTimeout(follow, 30000)
    else document.querySelector('[data-loading]').textContent = error.message
  }
}
follow()
"""


def fmt(value):
    if value is None:
        return "–"
    if isinstance(value, (int, float)):
        # Four decimals, as on the public leaderboard, so the two can be read side by side.
        text = f"{int(value):,}" if float(value).is_integer() else f"{value:,.4f}"
        return text.replace("-", "\u2212")
    return html.escape(str(value))


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def percent(count, total):
    """A count as a share of the submitted CIFs, keeping small shares visible."""
    return f"{count / total:.1%}" if not count or count / total >= 0.01 else f"{count / total:.2%}"


def best_values(rows):
    """Each table column's best value across these rows, by that metric's direction."""
    best = {}
    for key, *_, direction in COLUMNS:
        found = [row[key] for row in rows if finite(row.get(key))]
        if found:
            best[key] = max(found) if direction > 0 else min(found)
    return best


def closeness(value, best):
    """How near a value is to its column's best, from 0 to 1; opposite signs are 0."""
    if value == best:
        return 1.0
    return min(abs(value), abs(best)) / max(abs(value), abs(best)) if value * best > 0 else 0.0


def row_id(folder):
    # Stable across refreshes, so open rows stay open, and free of submitter text.
    return "r" + hashlib.sha256(folder.encode()).hexdigest()[:10]


def size_text(size):
    return f"{size / 1e6:,.1f} MB" if size >= 1e6 else f"{size / 1e3:,.1f} kB"


def ago(stamp):
    if not stamp:
        return "never"
    seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds()
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes}m"
    return f"{minutes // 60}h {minutes % 60}m" if minutes < 2880 else f"{minutes // 1440}d"


def icon(name, size="h-4 w-4"):
    return f'<svg class="{size} shrink-0" aria-hidden="true"><use href="#i-{name}"/></svg>'


def pill(status):
    label, glyph, color = STATUS[status]
    return (
        f'<span class="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full bg-[{color}]/15 px-2.5 py-1 '
        f'text-xs font-semibold text-[{color}] ring-1 ring-inset ring-[{color}]/40">{icon(glyph, "h-3.5 w-3.5")}{label}</span>'
    )


def job_note(s, status):
    parts = [f"job {s['job_id']}"]
    if status == "pending":
        parts += [s.get("reason") or "waiting", f"queued {ago(s.get('launched_at'))}"]
    elif s.get("runtime"):
        parts.append(s["runtime"])
    return html.escape(" · ".join(parts))


def mlip_chips(s):
    """Whether each model loaded: a model dropping out does not fail the job."""
    seen = s.get("progress", {}).get("mlips", {})
    chips = ""
    for mlip in MLIPS:
        state = "failed" if f"{mlip} produced no results" in s.get("problems", []) else seen.get(mlip)
        glyph, color = {"ok": ("check", "#6ee7b7"), "failed": ("x", "#f87171")}.get(state, ("dash", "#b3acd1"))
        chips += f'<span class="inline-flex items-center gap-1 font-mono text-xs text-[{color}]">{icon(glyph, "h-3.5 w-3.5")}{mlip}</span>'
    return chips


def stepper(s, status):
    """The job's pipeline as connected steps, with the current one highlighted."""
    steps = [("Queued", "clock", ""), *PIPELINE]
    reached = s.get("progress", {}).get("stage", -1) + 1
    if status in ("pending", "launching"):
        reached = 0
    elif status == "running":
        reached = max(reached, 1)
    elif status in ("scored", "review", "leaderboard"):
        reached = len(steps) - 1
    color = STATUS[status][2]
    items = ""
    for index, (label, glyph, _) in enumerate(steps):
        if index < reached:
            dot, text = "bg-violet-600 text-white", "text-soft"
        elif index == reached:
            pulse = "motion-safe:animate-pulse" if status == "running" else ""
            dot, text = f"bg-[{color}] text-[#160f2b] {pulse}", "font-semibold text-ink"
        else:
            dot, text = "bg-card text-faint ring-1 ring-inset ring-white/25", "text-faint"
        line = ""
        if index < len(steps) - 1:
            tone = "bg-violet-600" if index < reached else "bg-white/20"
            line = f'<div class="absolute left-1/2 top-[15px] h-0.5 w-full {tone}"></div>'
        items += (
            f'<li class="relative min-w-[64px] flex-1 text-center">{line}'
            f'<span class="relative mx-auto grid h-8 w-8 place-items-center rounded-full {dot}">{icon(glyph)}</span>'
            f'<div class="mt-1.5 text-xs leading-tight {text}">{label}</div></li>'
        )
    return f'<ol class="flex">{items}</ol>'


def job_buttons(s):
    job, job_id = s["job"], s["job_id"]
    views = [
        ("stdout", "terminal", "out", f"slurm-{job_id}.out"),
        ("stderr", "terminal", "err", f"slurm-{job_id}.err"),
        ("Script", "file", "script", f"{job}.sh"),
    ]
    if s["status"] in ("scored", "review"):
        views += [(name, "file", name, f"{job}-{name}") for name in OUTPUT_FILES]
    return "".join(
        f'<button data-view="/job/{job}/{name}" data-name="{filename}" class="{BUTTON}">{icon(glyph, "h-3.5 w-3.5")}{label}</button>'
        for label, glyph, name, filename in views
    )


def copy_row(label, text):
    esc = html.escape
    return (
        f'<div class="flex flex-wrap items-start gap-x-3 border-t border-white/10 py-1.5 sm:flex-nowrap"><span class="w-full shrink-0 pt-0.5 text-xs text-faint sm:w-28">{esc(label)}</span>'
        f'<code class="min-w-0 flex-1 break-all font-mono text-xs leading-5 text-ink">{esc(text)}</code>'
        f'<button data-copy="{esc(text)}" aria-label="Copy {esc(label)}" title="Copy" class="rounded p-1 text-soft hover:bg-white/10 hover:text-ink">{icon("copy", "h-3.5 w-3.5")}</button></div>'
    )


def profile(metrics, total):
    """Small bars: how much of the submission reaches each quality level."""
    if not any(metrics.get(key) for key, _ in PROFILE):
        return ""
    height, bars = 28, ""
    for index, (key, label) in enumerate(PROFILE):
        value = metrics.get(key) or 0
        share = min(value / total, 1)
        filled = max(1.5, share * height)
        x = index * 10
        bars += (
            f"<g><title>{label}: {fmt(value)} ({share:.1%} of submitted CIFs)</title>"
            f'<rect x="{x}" width="8" height="{height}" rx="2" class="fill-white/10"/>'
            f'<rect x="{x}" y="{height - filled:.1f}" width="8" height="{filled:.1f}" rx="2" class="fill-violet-400"/></g>'
        )
    return f'<svg width="48" height="{height}" role="img" aria-label="Quality profile">{bars}</svg>'


def job_card(s, status):
    esc = html.escape
    detail = esc(s.get("progress", {}).get("detail", ""))
    return f"""<article class="rounded-xl border border-white/10 bg-raise p-4">
<div class="flex flex-wrap items-center gap-x-3 gap-y-2"><h3 class="font-display text-base font-semibold text-ink">{esc(s["model"])}</h3>{pill(status)}<span class="font-mono text-xs text-soft">{job_note(s, status)}</span>
<div class="ml-auto flex flex-wrap gap-1.5">{job_buttons(s)}</div></div>
<div class="mt-4 overflow-x-auto">{stepper(s, status)}</div>
<div class="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1">{mlip_chips(s)}<span class="ml-auto font-mono text-xs text-soft">{detail}</span></div></article>"""


def metric_list(metrics, total, published):
    """Every metric by family, with its unit, its meaning and any published value that differs."""
    esc = html.escape

    def line(key, label, value, note="", meaning=""):
        about = f'<span class="block text-faint">{esc(meaning)}</span>' if meaning else ""
        differs = f'<span class="block text-[#fde68a]">leaderboard {fmt(published[key])}</span>' if key in published and fmt(published[key]) != fmt(value) else ""
        return (
            f'<div class="flex justify-between gap-4 border-t border-white/10 py-1"><dt class="min-w-0 break-words text-xs text-soft">{esc(label)}{about}</dt>'
            f'<dd class="whitespace-nowrap text-right text-xs tabular-nums text-ink">{fmt(value)}<span class="ml-1 text-faint">{esc(note)}</span>{differs}</dd></div>'
        )

    blocks, seen = "", {"run_name", "timestamp", "valid_count", "validity_rate"}  # Bookkeeping, or repeated below.
    box = '<div class="mb-3 break-inside-avoid rounded-lg bg-black/25 p-3">'
    for name, _, direction, family in METRIC_FAMILIES:
        lines = ""
        for key, label, unit, meaning in family:
            seen.add(key)
            if key in metrics:
                value = metrics[key]
                share = percent(value, total) if key.endswith("_count") and finite(value) else ""
                lines += line(key, label, value, unit or share, meaning)
        if lines:
            blocks += f'{box}<h5 class="mb-1 text-xs font-semibold text-ink">{esc(name)} <span class="font-normal text-faint">{BETTER[direction]}</span></h5><dl>{lines}</dl></div>'
    other = "".join(line(key, key, value) for key, value in sorted(metrics.items()) if key not in seen)
    return blocks + (f'{box}<h5 class="mb-1 text-xs font-semibold text-ink">Other</h5><dl>{other}</dl></div>' if other else "")


def no_records_note(s):
    """Why a run has no per-structure table, for now or for good."""
    if s["status"] not in ACTIVE:
        return "This run has no per-structure records. Only runs started since they were added keep them, so scoring it again adds them."
    if s.get("progress", {}).get("stage", 0) < 2:
        return "Rows appear here once the job has loaded its CIFs."
    return "This job is not reporting structures one by one, most likely because it started before that was added. Its full table appears when it finishes."


def leaderboard_block(folder, s, board_row, name, row, reason):
    """How far a run has got towards the leaderboard, and the way back from a row to its run."""
    esc = html.escape
    publication = s.get("publication", {})
    pr, pr_status = publication.get("pr"), publication.get("status")
    run = f"{s.get('job')}-{s.get('job_id')}"
    source = board_row.get("run") if board_row else None
    published = bool(source) and source in (run, publication.get("run"))
    if not (published or publication or s["status"] in ("scored", "review")):
        return ""

    def step(label, stage):
        glyph, tone = {"done": ("check", "text-ink"), "now": ("clock", "text-ink"), "later": ("dash", "text-faint")}[stage]
        return f'<span class="inline-flex items-center gap-1.5 text-xs {tone}">{icon(glyph, "h-3.5 w-3.5")}{esc(label)}</span>'

    def link(href, label):
        return f'<a href="{esc(href)}" target="_blank" rel="noreferrer" class="{BUTTON}">{icon("link", "h-3.5 w-3.5")}{esc(label)}</a>'

    links, details, form, error = [], "", "", ""
    if pr:
        links.append(link(publication["url"], f"Pull request #{pr}"))
    if published:
        origin = "this run" if source == run else "an earlier run of this upload"
        text = f"Its leaderboard row came from {origin}."
        rows = [("Run", source), ("Job directory", f"{HOST}:{remote_job_path(source.rsplit('-', 1)[0])}")]
        if publication.get("commit"):
            rows.append(("Code", publication["commit"]))
        rows.append(("CSV", f"{RESULTS_REPO}/{board_row['file']}"))
        details = "".join(copy_row(*item) for item in rows)
        links.append(link(f"https://huggingface.co/datasets/{RESULTS_REPO}/blob/main/{quote(board_row['file'])}", "CSV on Hugging Face"))
    elif pr_status == "open":
        text = f"Pull request #{pr} is open. Merging it publishes this row, and this page notices within a minute."
        details = copy_row("CSV", publication["file"]) + copy_row("Run", publication["run"])
    elif pr_status == "merged":
        text = f"Pull request #{pr} was merged, but its row has not appeared in the results dataset yet."
    else:
        closed = f"Pull request #{pr} was closed without merging. " if pr_status == "closed" else ""
        text = closed + (reason or f"Not on the leaderboard yet. The button opens a pull request on {RESULTS_REPO}, and nothing changes publicly until someone merges it.")
        if s.get("publish_error"):
            error = f'<p class="mt-3 flex items-start gap-1.5 rounded-lg bg-[#f87171]/15 p-2 text-xs leading-5 text-ink ring-1 ring-inset ring-[#f87171]/50">{icon("alert", "mt-0.5 h-3.5 w-3.5 shrink-0")}<span>The pull request was not opened: {esc(s["publish_error"])}</span></p>'
        if not reason:
            facts = (("File", name), ("Model", row["model_name"]), ("Training set", row["training_set"]), ("Relaxed", str(row["relaxed"])), ("Paper link", row["paper_link"] or "none"), ("Run", row["run_name"]))
            details = '<dl class="grid gap-x-6 gap-y-2 sm:grid-cols-2">' + "".join(f'<div class="min-w-0"><dt class="text-xs text-faint">{label}</dt><dd class="break-all font-mono text-xs text-ink">{esc(value)}</dd></div>' for label, value in facts) + "</dl>"
            form = (
                f'<form method="post" action="/publish/{row_id(folder)}" class="mt-3"><input type="hidden" name="token" value="{FORM_TOKEN}">'
                f'<button class="{PRIMARY}">{icon("podium", "h-4 w-4")}Open leaderboard pull request</button></form>'
            )
    review = "done" if published or pr_status == "merged" else "now" if pr_status == "open" else "later"
    steps = "".join(
        (step(*item) if not i else icon("chevron", "h-3 w-3 text-faint") + step(*item))
        for i, item in enumerate((("Scored", "done" if s.get("scored_at") else "later"), (f"Pull request #{pr}" if pr else "Pull request", review), ("On the leaderboard", "done" if published else "later")))
    )
    actions = f'<div class="mt-3 flex flex-wrap gap-1.5">{"".join(links)}</div>' if links else ""
    return (
        '<section class="min-w-0 rounded-xl border border-white/10 bg-raise p-4">'
        f'<header class="mb-3"><h4 class="flex items-center gap-2 font-display text-sm font-semibold text-ink">{icon("podium", "h-4 w-4 text-[#c4b5fd]")}Leaderboard</h4></header>'
        f'<div class="flex flex-wrap items-center gap-x-2 gap-y-1">{steps}</div><p class="my-3 text-xs leading-5 text-soft">{esc(text)}</p>{details}{form}{error}{actions}</section>'
    )


def detail_panel(folder, s, status, metrics, board_row, leaderboard):
    esc = html.escape

    def block(title, glyph, body, badge=""):
        return (
            '<section class="min-w-0 rounded-xl border border-white/10 bg-raise p-4">'
            f'<header class="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1"><h4 class="flex items-center gap-2 font-display text-sm font-semibold text-ink">{icon(glyph, "h-4 w-4 text-[#c4b5fd]")}{title}</h4>{badge}</header>{body}</section>'
        )

    def paths(heading, rows):
        return f'<h5 class="mb-1 mt-4 text-xs font-semibold text-ink first:mt-0">{heading}</h5>{"".join(copy_row(*row) for row in rows)}' if rows else ""

    run_block = viewers = ""
    output, commands = [], []
    if s.get("job_id"):
        job, job_id = s["job"], s["job_id"]
        remote = remote_job_path(job)
        name = f"{job}-{job_id}"
        output = [
            ("Job directory", f"{HOST}:{remote}"),
            ("Results JSON", f"{HOST}:{REMOTE_CODE}/results_final/{name}_{V2_CONFIG if s.get('protocol') == 'v2' else CONFIG}_*.json"),
            ("Embeddings", f"{HOST}:{REMOTE_CODE}/results_final/embeddings_{name}/"),
            ("Local copy", str(JOBS / job)),
        ]
        commands = [
            ("Follow stdout", f"ssh {HOST} tail -f {remote}/slurm-{job_id}.out"),
            ("Follow stderr", f"ssh {HOST} tail -f {remote}/slurm-{job_id}.err"),
            ("Fetch job dir", f"rsync -a {HOST}:{remote}/ {JOBS / job}/"),
        ]
        if records_path(s):
            output[3:3] = [("Per structure", str(records_path(s))), ("All embeddings", f"{HOST}:{remote}/embeddings.npz")]
            by_structure = f'<a href="/structures/{row_id(folder)}" class="{PRIMARY}">{icon("atom", "h-4 w-4")}{"Follow each structure" if s["status"] in ACTIVE else "Review structure by structure"}</a>'
        else:
            by_structure = f'<p class="flex items-start gap-1.5 text-xs leading-5 text-soft">{icon("atom", "mt-1 h-3.5 w-3.5 shrink-0 text-faint")}<span>{esc(no_records_note(s))}</span></p>'
        launched = s.get("launched_at")
        facts = [
            ("Job", job_id),
            ("Slurm state", s.get("slurm")),
            ("Waiting on", s.get("reason")),
            ("Runtime", s.get("runtime")),
            ("Code", s.get("commit")),
            ("Launched", launched and f"{launched[:16].replace('T', ' ')} UTC"),
        ]
        fact_html = "".join(
            f'<div><dt class="text-xs text-faint">{label}</dt><dd class="font-mono text-xs text-ink">{esc(value)}</dd></div>'
            for label, value in facts
            if value and value != "None"
        )
        run_block = block(
            "This run",
            "server",
            f'<div class="overflow-x-auto">{stepper(s, status)}</div>'
            f'<div class="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1"><span class="text-xs text-faint">MLIPs</span>{mlip_chips(s)}</div>'
            f'<dl class="mt-3 flex flex-wrap gap-x-6 gap-y-2">{fact_html}</dl>'
            "" if s["status"] == "review" and records_path(s) else f'<div class="mt-3 border-t border-white/10 pt-3">{by_structure}</div>',
        )
        viewers = f'<h5 class="mb-1.5 text-xs font-semibold text-ink">Open here</h5><div class="flex flex-wrap gap-1.5">{job_buttons(s)}</div>'
    if s["status"] not in (*ACTIVE, "scored"):
        commands.append(("Score it", f"uv run --script scripts/hf_scoring.py score {shlex.quote(folder)}"))
    upload = [("HF folder", folder)]
    if board_row:
        upload.append(("Leaderboard CSV", f"{RESULTS_REPO}/{board_row['file']}"))
    link = f"https://huggingface.co/datasets/{REPO}/tree/main/submissions/{quote(folder)}"
    files_block = block(
        "Files and commands",
        "file",
        f'{viewers}{paths("Results", output)}{paths("Commands", commands)}{paths("Upload", upload)}'
        f'<div class="mt-3 flex flex-wrap gap-1.5"><a href="{esc(link)}" target="_blank" rel="noreferrer" class="{BUTTON}">{icon("link", "h-3.5 w-3.5")}Open on Hugging Face</a><a href="/submissions#{row_id(folder)}" class="{BUTTON}">{icon("file", "h-3.5 w-3.5")}See the uploaded files</a></div>',
    )
    log = ""
    if s.get("log") and s["status"] not in ("scored", "review"):
        log = block("Latest output", "terminal", f'<div class="flex max-h-72 flex-col-reverse overflow-auto rounded-lg bg-black/50 p-3"><pre class="font-mono text-xs leading-5 text-soft">{esc(s["log"])}</pre></div>')
    score_block = ""
    if metrics:
        total = s.get("n_cifs") or metrics.get("n_structures") or 1
        waiting = "Not from the job running now: its scores arrive when it finishes." if s["status"] in ACTIVE else ""
        if s.get("scored_at"):
            glyph, origin = "check", f"Scored here on {s['scored_at'][:10]}"
            about = waiting or ("The leaderboard's value is shown under any that differs." if board_row else "")
        else:
            stamp = board_row["timestamp"] if board_row else ""
            glyph, origin = "podium", f"From the leaderboard, {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
            about = waiting
        badge = (
            f'<span class="inline-flex items-center gap-1.5 rounded-full bg-white/10 px-2.5 py-0.5 text-xs font-medium text-ink">{icon(glyph, "h-3.5 w-3.5")}{origin}</span>'
            f'<span class="text-xs text-soft">{about}</span>'
        )
        published = board_row["metrics"] if board_row and s.get("scored_at") else {}
        score_block = block("Scores", "gauge", f'<div class="gap-3 sm:columns-2 xl:columns-3">{metric_list(metrics, total, published)}</div>', badge)
    review = ""
    if s["status"] == "review":
        path = records_path(s)
        affected = count_missing_scores(path, path.stat().st_mtime) if path else 0
        found = "".join(
            f'<li class="flex items-start gap-1.5 text-sm text-ink">{icon("alert", "mt-1 h-3.5 w-3.5 shrink-0 text-[#fdba74]")}<span class="min-w-0 break-words">{esc(plain_problem(problem))}</span></li>'
            for problem in s.get("problems", [])
        )
        steps = [
            *([f"{affected:,} structure{'' if affected == 1 else 's'} {'has' if affected == 1 else 'have'} a missing score. Start there and look for what they share."] if affected else []),
            *(["Go through the rest. Filter by anything that worries you, then Previous and Next walk every structure the filter leaves."] if path else []),
            *(["Compare the scores below with the leaderboard. A score that differs shows the leaderboard's value under it."] if board_row else []),
            "To clear this, fix the cause and score it again with the Score it command.",
        ]
        numbered = "".join(f'<li class="flex gap-2"><span class="tabular-nums text-faint">{i}</span><span>{esc(step)}</span></li>' for i, step in enumerate(steps, 1))
        links = (
            (f'<a href="/structures/{row_id(folder)}#missing" class="{PRIMARY}">{icon("alert", "h-4 w-4")}See the {affected:,} affected</a>' if affected else "")
            + f'<a href="/structures/{row_id(folder)}" class="{PRIMARY if not affected else BUTTON + " !text-sm !px-3 !py-1.5"}">{icon("atom", "h-4 w-4")}Review structure by structure</a>'
        ) if path else ""
        review = block(
            "Needs your review",
            "alert",
            f'<p class="text-xs leading-5 text-soft">The job finished but left a gap, so this run can\'t go on the leaderboard as it stands.</p>'
            f'<ul class="mt-2 space-y-1">{found}</ul>'
            f'<ol class="mt-3 space-y-1 border-t border-white/10 pt-3 text-xs leading-5 text-soft">{numbered}</ol>'
            + (f'<div class="mt-3 flex flex-wrap gap-2">{links}</div>' if links else ""),
        )
    top = f'<div class="grid items-start gap-4 xl:grid-cols-2"><div class="min-w-0 space-y-4">{review}{run_block}{leaderboard}{log}</div>{files_block}</div>' if run_block else files_block
    return f'<div class="sticky left-0 max-w-[calc(100vw-4rem)] space-y-4 p-4">{top}{score_block}</div>'


def lattice_map(order, statuses, row_ids, submissions):
    """Every submission as one hexagon, colored and marked by its status."""
    radius, per_row = 18, 7
    step_x, step_y = math.sqrt(3) * radius, 1.5 * radius
    half, top = step_x / 2 - 1, radius - 1
    points = (
        f"0,{-top} {half:.1f},{-top / 2:.1f} {half:.1f},{top / 2:.1f} "
        f"0,{top} {-half:.1f},{top / 2:.1f} {-half:.1f},{-top / 2:.1f}"
    )
    cells = ""
    for index, folder in enumerate(order):
        row, column = divmod(index, per_row)
        x = (column + 0.5 + 0.5 * (row % 2)) * step_x + 1
        y = row * step_y + radius + 1
        label, glyph, color = STATUS[statuses[folder]]
        pulse = "motion-safe:animate-pulse" if statuses[folder] == "running" else ""
        cells += (
            f'<a href="#{row_ids[folder]}" class="text-[{color}] {pulse}"><title>{html.escape(submissions[folder]["model"])}: {label}</title>'
            f'<polygon points="{points}" transform="translate({x:.1f} {y:.1f})" fill="currentColor" fill-opacity=".16" stroke="currentColor" stroke-width="1.3"/>'
            f'<use href="#i-{glyph}" x="{x - 7:.1f}" y="{y - 7:.1f}" width="14" height="14"/></a>'
        )
    rows = math.ceil(len(order) / per_row)
    width, height = (per_row + 0.5) * step_x + 2, (rows - 1) * step_y + 2 * radius + 2
    return f'<svg viewBox="0 0 {width:.0f} {height:.0f}" class="w-full" role="img" aria-label="Status of every submission">{cells}</svg>'


def statuses_for(submissions, latest, board):
    """What to call each upload: the job's state, or how it stands if never run here."""

    def shown(folder):
        s = submissions[folder]
        status = s["status"]
        if status == "scored" and folder in board and board[folder].get("run") == f"{s['job']}-{s['job_id']}":
            return "leaderboard"
        if status not in ("known", "new"):
            return status
        if folder not in latest:
            return "superseded"
        return "leaderboard" if folder in board else status

    return {folder: shown(folder) for folder in submissions}


def shell(current, tab, body):
    """The frame both pages share: head, header, health chips and the file viewer."""
    esc = html.escape
    logo = base64.b64encode((REPO_ROOT / "assets/lematerial-logo.png").read_bytes()).decode()
    banner = ""
    if current.get("error"):
        banner = f'<div class="mb-4 flex items-start gap-2 rounded-lg bg-[#f87171]/15 p-3 text-sm text-ink ring-1 ring-inset ring-[#f87171]/50">{icon("alert")}{esc(current["error"])}</div>'
    polled = current.get("last_poll")
    seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(polled)).total_seconds() if polled else math.inf
    health = "bg-[#6ee7b7]" if seconds < 900 else "bg-[#f87171]"  # The daily Hugging Face check can take minutes.
    chips = "".join(
        f'<span class="inline-flex items-center gap-1.5 rounded-full bg-black/30 px-2.5 py-1 text-xs text-ink ring-1 ring-inset ring-white/15">{content}</span>'
        for content in (
            f'<span class="h-2 w-2 rounded-full {health}"></span>Cluster polled {ago(polled)} ago',
            f'{icon("cloud", "h-3.5 w-3.5")}HF checked {ago(current.get("last_check"))} ago',
            f'{icon("server", "h-3.5 w-3.5")}{esc(HOST)} · {esc(PARTITION)}',
            f'{icon("spark", "h-3.5 w-3.5")}Auto-launch {"on" if AUTO_LAUNCH else "off"}',
        )
    )
    tabs = "".join(
        f'<a href="{href}"{" aria-current=page" if name == tab else ""} class="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium {"bg-white/15 text-ink" if name == tab else "text-soft hover:bg-white/10 hover:text-ink"}">{icon(glyph)}{name}</a>'
        for name, href, glyph in (("Scores", "/", "gauge"), ("HF folder", "/submissions", "cloud"))
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LeMat-GenBench · {tab}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M16 2l13 7.5v13L16 30 3 22.5v-13z' fill='%236a3bea'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="{FONTS}">
<script src="https://cdn.tailwindcss.com/3.4.17"></script>
<script>{TAILWIND}{SCRIPT.replace("__RENDERER__", RENDERER)}</script>
</head><body class="bg-page p-4 font-sans text-[14px] leading-normal text-ink antialiased lg:p-6"><svg width="0" height="0" class="absolute" aria-hidden="true">{SPRITE}</svg>
<div class="mx-auto max-w-[1800px]">
<header class="relative mb-4 overflow-hidden rounded-xl border border-white/10 bg-gradient-to-r from-[#6a3bea]/40 via-card to-[#c45baa]/30 p-5">{LATTICE}
<div class="relative flex flex-wrap items-center gap-x-5 gap-y-3"><img src="data:image/png;base64,{logo}" alt="LeMaterial" class="h-9">
<div class="border-l border-white/25 pl-5"><h1 class="font-display text-2xl font-semibold tracking-tight">LeMat-<span class="bg-gradient-to-r from-[#b9a2ff] to-[#f09ad8] bg-clip-text text-transparent">GenBench</span> <span class="font-medium text-soft">submission scoring</span></h1></div>
<div class="ml-auto flex flex-wrap gap-2">{chips}</div></div><nav class="relative mt-3 flex gap-1" aria-label="Pages">{tabs}</nav></header>
{banner}{body}
<dialog id="viewer" class="w-[min(1200px,94vw)] rounded-xl border border-white/20 bg-[#0e0a1c] p-0 text-ink backdrop:bg-black/70"><div class="flex flex-wrap items-center gap-2 border-b border-white/10 px-4 py-3"><h3 class="mr-auto break-all font-mono text-sm font-medium"></h3>
<a download class="{BUTTON}">Download</a><a target="_blank" rel="noreferrer" class="{BUTTON}">Open raw</a><form method="dialog"><button class="{BUTTON}">Close</button></form></div><pre class="h-[72vh] overflow-auto p-4 font-mono text-xs leading-5 text-soft"></pre></dialog>
</div></body></html>"""


def page():
    current = load()
    submissions = current["submissions"]
    latest, flags = flags_for(submissions)
    board = leaderboard_rows(submissions, current.get("leaderboard", []), latest)
    esc = html.escape
    statuses = statuses_for(submissions, latest, board)
    order = sorted(submissions, key=lambda f: submissions[f]["timestamp"], reverse=True)
    order.sort(key=lambda f: list(STATUS).index(statuses[f]))
    row_ids = {f: row_id(f) for f in submissions}
    values = {
        f: {**board.get(f, {}).get("metrics", {}), **submissions[f].get("scores", {})}
        for f in submissions
    }
    # A partial upload's mean is not comparable, so only full-size uploads set the reference.
    best = best_values([values[f] for f in submissions if submissions[f].get("n_cifs") == EXPECTED_CIFS])

    counts = Counter("pending" if status == "launching" else status for status in statuses.values())
    counts["flagged"] = sum(bool(flags[folder]) for folder in submissions)
    tiles = ""
    for key, label, glyph, color in [
        *((key, *STATUS[key]) for key in STATUS if key != "launching"),
        ("flagged", "Flagged", "flag", "#fdba74"),
    ]:
        number = "text-ink" if counts[key] else "text-faint"
        tiles += (
            f'<button data-filter="{key}" class="rounded-xl border border-white/10 bg-card px-3 py-2.5 text-left ring-violet-300 hover:border-white/30">'
            f'<div class="flex items-center justify-between text-[{color}]">{icon(glyph, "h-5 w-5")}<span class="text-2xl font-semibold {number}">{counts[key]}</span></div>'
            f'<div class="mt-1 text-xs font-medium text-soft">{label}</div></button>'
        )

    active = [f for f in order if statuses[f] in ACTIVE and submissions[f].get("job_id")]
    cards = "".join(job_card(submissions[f], statuses[f]) for f in active)
    cards = cards or '<p class="py-6 text-center text-soft">No jobs are queued or running.</p>'

    families = "".join(
        f'<th colspan="{len(columns)}" class="whitespace-nowrap border-l border-white/10 px-2 py-2 text-center text-xs font-semibold text-ink" style="background:rgba({rgb},.28)">{esc(name)} <span class="font-normal text-soft">{BETTER[direction]}</span></th>'
        for name, rgb, direction, columns in LEADERBOARD
    )
    first_in_family = {columns[0][0] for *_, columns in LEADERBOARD}
    edge = {key: "border-l border-white/10" if key in first_in_family else "" for key, *_ in COLUMNS}
    headers = "".join(
        f'<th scope="col" class="whitespace-nowrap px-3 py-2 text-right align-bottom text-xs text-soft {edge[key]}"><button data-sort="{key}" data-direction="{direction}" class="font-semibold decoration-violet-300 underline-offset-4 hover:text-ink">{esc(label)}</button>'
        f'<div class="font-normal text-faint">{unit or "% of CIFs"}</div></th>'
        for key, label, unit, _, direction in COLUMNS
    )
    reference = "".join(
        f'<td class="bg-raise px-3 py-2 text-right tabular-nums {edge[key]}"><div class="font-semibold">{fmt(best[key])}</div><div class="text-xs text-faint">{unit or percent(best[key], EXPECTED_CIFS)}</div></td>'
        if key in best
        else f'<td class="bg-raise px-3 py-2 text-right text-faint {edge[key]}">–</td>'
        for key, _, unit, *_ in COLUMNS
    )
    rows = []
    for position, folder in enumerate(order):
        s = submissions[folder]
        status = statuses[folder]
        rid = row_ids[folder]
        ours = s.get("scores", {})
        board_row = board.get(folder)
        theirs = board_row["metrics"] if board_row else {}
        metrics = values[folder]
        total = s.get("n_cifs") or metrics.get("n_structures") or 1
        cells = ""
        for key, _, unit, *_ in COLUMNS:
            value = metrics.get(key)
            note = bar = compare = star = ""
            if finite(value):
                note = f'<div class="text-xs text-faint">{unit or percent(value, total)}</div>'
                if key in best:
                    bar = (
                        '<div class="mt-1 h-[3px] rounded-full bg-white/10">'
                        f'<div class="ml-auto h-full rounded-full bg-violet-400" style="width:{closeness(value, best[key]):.0%}"></div></div>'
                    )
                if value == best.get(key):
                    star = icon("star", "h-3.5 w-3.5 text-[#c4b5fd]")
            # A rescored value that disagrees shows the leaderboard's number beneath it.
            if key in ours and key in theirs and fmt(ours[key]) != fmt(theirs[key]):
                compare = f'<div class="whitespace-nowrap text-xs text-[#fde68a]">LB {fmt(theirs[key])}</div>'
            cells += (
                f'<td data-key="{key}" data-value="{value if finite(value) else ""}" class="min-w-[84px] px-3 py-2.5 text-right tabular-nums {edge[key]}">'
                f'<div class="flex items-center justify-end gap-1 {"font-semibold" if star else ""}">{star}{fmt(value)}</div>{compare}{note}{bar}</td>'
            )
        notes = []
        if s.get("job_id"):
            notes.append(job_note(s, status))
        if s.get("publication", {}).get("status") == "open":
            notes.append(f"leaderboard PR #{s['publication']['pr']} open")
        if s.get("scored_at"):
            notes.append(f"scored here {esc(s['scored_at'][:10])}")
        elif board_row:
            stamp = board_row["timestamp"]
            notes.append(f"leaderboard values, {esc(stamp[:4])}-{esc(stamp[4:6])}-{esc(stamp[6:8])}")
        note_html = "".join(f'<div class="mt-1 whitespace-nowrap text-xs text-faint">{note}</div>' for note in notes)
        warnings = "".join(
            f'<div class="mt-1 flex items-start gap-1 text-xs text-[#fdba74]">{icon("flag", "mt-px h-3.5 w-3.5")}<span>{esc(flag)}</span></div>'
            for flag in flags[folder]
        )
        if s.get("failure"):
            warnings += f'<div class="mt-1 flex items-start gap-1 text-xs text-[#f87171]">{icon("x", "mt-px h-3.5 w-3.5")}<span>{esc(s["failure"])}</span></div>'
        relaxed = (
            f'<span class="inline-flex items-center gap-0.5 text-[#fde68a]">{icon("bolt", "h-3 w-3")}<span class="text-faint">relaxed</span></span>'
            if s["relaxed"]
            else "unrelaxed"
        )
        name_tone = "text-soft" if status == "superseded" else "text-ink"
        training = esc(", ".join(s["training"])) or "no training set"
        cifs = f'{fmt(s.get("n_cifs"))} CIFs' if s.get("n_cifs") else esc(s.get("file", ""))
        tags = ("pending" if status == "launching" else status) + (" flagged" if flags[folder] else "")
        meta = s.get("meta", current.get("catalog", {}).get(folder, {}).get("meta", {}))
        plan = publish_plan(s, board_row, folder in latest, meta, warnings=flags[folder])
        publication = leaderboard_block(folder, s, board_row, *plan)
        rows.append(
            f'<tr id="{rid}" data-order="{position}" data-tags="{tags}" data-toggle="{rid}" class="group cursor-pointer scroll-mt-4 border-t border-white/10 align-top hover:bg-white/[.04]">'
            f'<td class="sticky left-0 z-10 min-w-[270px] max-w-[340px] bg-card px-3 py-2.5 group-hover:bg-raise"><div class="flex items-start gap-1.5">'
            f'<span data-chevron="{rid}" class="mt-1 text-faint transition-transform">{icon("chevron", "h-3.5 w-3.5")}</span><div class="min-w-0">'
            f'<div class="break-words font-semibold {name_tone}">{esc(s["model"])}</div>'
            f'<div class="mt-0.5 text-xs leading-5 text-faint">{esc(s["user"])} · {training} · {relaxed}<br>{esc(s["timestamp"][:10])} · {cifs}</div>{warnings}</div></div></td>'
            f'<td class="px-3 py-2.5">{pill(status)}{note_html}</td>'
            f'<td class="px-3 py-2.5">{profile(metrics, total)}</td>{cells}</tr>'
            f'<tr data-detail="{rid}" hidden class="bg-black/25"><td colspan="{3 + len(COLUMNS)}">{detail_panel(folder, s, status, metrics, board_row, publication)}</td></tr>'
        )

    glossary = "".join(
        f'<div class="border-t border-white/10 py-2"><dt class="text-xs font-semibold text-ink">{esc(label)} <span class="font-normal text-faint">{unit}</span></dt><dd class="mt-0.5 text-xs leading-5 text-soft">{esc(meaning)}</dd></div>'
        for _, label, unit, meaning, _ in COLUMNS
    )
    body = f"""<div class="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-5 xl:grid-cols-10">{tiles}</div>
<div class="mb-4 grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(300px,380px)]">
<section class="min-w-0 rounded-xl border border-white/10 bg-card p-4"><h2 class="mb-3 flex items-center gap-2 font-display text-lg font-semibold">{icon("server", "h-5 w-5 text-[#c4b5fd]")}Cluster jobs</h2><div class="grid grid-cols-1 gap-3">{cards}</div></section>
<section class="self-start rounded-xl border border-white/10 bg-card p-4"><h2 class="mb-3 flex items-center gap-2 font-display text-lg font-semibold">{icon("lattice", "h-5 w-5 text-[#c4b5fd]")}Submission lattice</h2>{lattice_map(order, statuses, row_ids, submissions)}<p class="mt-2 text-xs text-faint">One cell per upload, in table order. Click to jump to it.</p></section></div>
<section id="table" class="overflow-x-auto rounded-xl border border-white/10 bg-card"><table class="min-w-full border-separate border-spacing-0"><thead><tr><th class="sticky left-0 z-20 bg-card px-3 py-2 text-left"><span class="font-display text-lg font-semibold">Submissions</span></th><th colspan="2"></th>{families}</tr>
<tr class="border-t border-white/10"><th class="sticky left-0 z-20 bg-card px-3 py-2 text-left text-xs font-semibold text-soft">Submission</th><th class="px-3 py-2 text-left text-xs font-semibold text-soft">Status</th><th class="px-3 py-2 text-left text-xs font-semibold text-soft" title="Valid, Unique, Novel, Metastable, Stable, as shares of submitted CIFs">Profile</th>{headers}</tr>
<tr><td class="sticky left-0 z-20 bg-raise px-3 py-2 text-xs"><span class="inline-flex items-center gap-1.5 font-semibold text-ink">{icon("star", "h-3.5 w-3.5 text-[#c4b5fd]")}Best</span></td><td colspan="2" class="bg-raise px-3 py-2 text-xs text-faint">among uploads of {EXPECTED_CIFS:,} CIFs</td>{reference}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></section>
<p class="mt-3 text-xs leading-5 text-faint">Click a column name to rank by it, a row for its logs, output paths and every metric, a tile to filter. Under each count is its share of the submitted CIFs. The thin bar shows how close a value is to the column's best: a full bar is the best value. Profile bars are Valid, Unique, Novel, Metastable and Stable as shares of submitted CIFs. Leaderboard values appear only when the name, training set and relaxation match and the row is newer than the upload.</p>
<section class="mt-4 rounded-xl border border-white/10 bg-card p-4"><h2 class="mb-2 font-display text-lg font-semibold">What the columns mean</h2><dl class="grid gap-x-8 sm:grid-cols-2 xl:grid-cols-5">{glossary}</dl></section>"""
    return shell(current, "Scores", body)


def folder_detail(folder, s, entry):
    """An HF folder's metadata, files and a sample of its structures."""
    esc = html.escape
    rid = row_id(folder)

    def linked(text):
        # Submitters write these, so only plain web addresses become links.
        if not re.fullmatch(r"https?://\S+", text):
            return esc(text)
        return f'<a href="{esc(text)}" target="_blank" rel="noreferrer noopener" class="break-all text-[#c4b5fd] underline underline-offset-2">{esc(text)}</a>'

    facts = "".join(
        f'<div class="border-t border-white/10 py-1.5"><dt class="text-xs text-faint">{label}</dt><dd class="mt-0.5 break-words text-xs leading-5 text-ink">{linked(entry["meta"][key]) if key.endswith("_link") else esc(entry["meta"][key])}</dd></div>'
        for key, label in META_LABELS.items()
        if key in entry["meta"]
    )
    if entry.get("meta_error"):
        facts += '<p class="py-1.5 text-xs text-[#fdba74]">metadata.json could not be read.</p>'
    files = "".join(
        f'<li class="flex justify-between gap-3 border-t border-white/10 py-1.5"><span class="break-all font-mono text-xs text-ink">{esc(f["name"])}</span><span class="whitespace-nowrap text-xs tabular-nums text-soft">{size_text(f["size"])}</span></li>'
        for f in entry["files"]
    )
    samples = "".join(
        f'<tr class="border-t border-white/10"><td class="py-1 pr-3 text-xs tabular-nums text-faint">{index + 1:,}</td><td class="break-all py-1 pr-3 font-mono text-xs text-ink">{esc(formula)}</td>'
        f'<td class="py-1 pr-3 text-right text-xs tabular-nums text-soft">{atoms}</td><td class="py-1 pr-3 text-right text-xs tabular-nums text-soft">{volume:.1f}</td>'
        f'<td class="whitespace-nowrap py-1 text-right"><button data-render="/atoms/{rid}/{index}" data-cif="/cif/{rid}/{index}" data-label="{esc(formula)} · structure {index + 1:,}" class="{BUTTON}">{icon("atom", "h-3.5 w-3.5")}Render</button> '
        f'<button data-view="/cif/{rid}/{index}" data-name="{rid}-{index:05d}.cif" class="{BUTTON}">{icon("file", "h-3.5 w-3.5")}CIF</button></td></tr>'
        for index, formula, atoms, volume in entry.get("structures", {}).get("samples", [])
    )
    sample_block = '<p class="text-xs text-faint">No structures could be read from this upload.</p>'
    if samples:
        sample_block = (
            '<table class="w-full"><thead><tr class="text-left text-xs text-faint"><th class="pb-1 pr-3 font-medium">#</th><th class="pb-1 pr-3 font-medium">Formula</th>'
            '<th class="pb-1 pr-3 text-right font-medium">Atoms</th><th class="pb-1 pr-3 text-right font-medium">Å³/atom</th><th></th></tr></thead>'
            f"<tbody>{samples}</tbody></table>"
        )
    link = f"https://huggingface.co/datasets/{REPO}/tree/main/submissions/{quote(folder)}"
    rows = copy_row("Folder", folder)
    if s and s.get("content_sha"):
        rows += copy_row("Content hash", s["content_sha"])
    return f"""<div class="sticky left-0 max-w-[calc(100vw-4rem)] p-4"><div class="grid gap-6 xl:grid-cols-2"><section><h4 class="mb-1 font-display text-sm font-semibold text-ink">Submitted details</h4>
<dl>{facts or '<p class="py-1.5 text-xs text-faint">No extra details were given.</p>'}</dl><h4 class="mb-1 mt-4 font-display text-sm font-semibold text-ink">Files</h4><ul>{files}</ul>{rows}
<a href="{esc(link)}" target="_blank" rel="noreferrer" class="{BUTTON} mt-3">{icon("link", "h-3.5 w-3.5")}Open on Hugging Face</a></section>
<section><h4 class="mb-2 font-display text-sm font-semibold text-ink">Sample structures</h4>{sample_block}</section></div></div>"""


def folder_page():
    """Everything in the HF submissions folder, to look through before trusting a score."""
    current = load()
    submissions, catalog = current["submissions"], current.get("catalog", {})
    latest, flags = flags_for(submissions)
    board = leaderboard_rows(submissions, current.get("leaderboard", []), latest)
    statuses = statuses_for(submissions, latest, board)
    esc = html.escape

    def cell(top, note=""):
        under = f'<div class="text-xs text-faint">{note}</div>' if note else ""
        return f'<td class="whitespace-nowrap px-3 py-2.5 text-right tabular-nums">{top}{under}</td>'

    def uploaded(folder):
        return submissions.get(folder, {}).get("timestamp") or folder.rsplit("_", 1)[-1]

    rows = []
    n_flagged = n_unscorable = n_cifs = size = 0
    for folder in sorted(catalog, key=uploaded, reverse=True):
        entry, s, rid = catalog[folder], submissions.get(folder), row_id(folder)
        found = entry.get("structures", {})
        data = [f for f in entry["files"] if f["name"] != "metadata.json"]
        warnings = list(flags.get(folder, []))
        if s is None:
            has_meta = len(data) < len(entry["files"])
            warnings.append(f"{len(data)} data files, expected 1" if has_meta else "no metadata.json yet")
        unscorable = s is None or bool(s.get("error"))
        n_flagged += bool(warnings)
        n_unscorable += unscorable
        n_cifs += (s or {}).get("n_cifs") or 0
        size += sum(f["size"] for f in entry["files"])
        warning_html = "".join(
            f'<div class="mt-1 flex items-start gap-1 text-xs text-[#fdba74]">{icon("flag", "mt-px h-3.5 w-3.5")}<span>{esc(text)}</span></div>'
            for text in warnings
        )
        title = esc(s["model"]) if s else esc(folder)
        byline = f'{esc(s["user"])} · {esc(s["timestamp"][:10])}' if s else "Not added to scoring"
        setup = "–"
        if s:
            setup = f'{esc(", ".join(s["training"])) or "no training set"}<div class="text-xs text-faint">{"relaxed" if s["relaxed"] else "unrelaxed"}</div>'
        file_cell = "–"
        if data:
            file_cell = f'<div class="max-w-[160px] truncate font-mono text-xs text-ink">{esc(data[0]["name"]) if len(data) == 1 else f"{len(data)} files"}</div><div class="text-xs text-faint">{size_text(sum(f["size"] for f in data))}</div>'
        readable = found.get("readable", 0)
        unread = (s or {}).get("n_cifs", readable) - readable
        cifs = cell(fmt((s or {}).get("n_cifs")), f"{unread:,} unreadable" if unread > 0 else "")
        if readable:
            low, mid, high = found["atoms"]
            lowest, middle, highest = found["volume"]
            common = " · ".join(f"{esc(element)} {count / readable:.0%}" for element, count in found["top_elements"])
            facts = (
                cell(f'{found["exact_repeats"]:,}', percent(found["exact_repeats"], readable))
                + cell(f"{mid:g}", f"{low}–{high}")
                + cell(f"{middle:,.1f}", f"{lowest:,.1f}–{highest:,.1f}")
                + cell(f'{found["compositions"]:,}', percent(found["compositions"], readable))
                + cell(found["elements"], common)
            )
        else:
            facts = cell("–") * 5
        scoring = f'<a href="/#{rid}" aria-label="Show in Scores">{pill(statuses[folder])}</a>' if s else (
            f'<span class="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full bg-[#f87171]/15 px-2.5 py-1 text-xs font-semibold text-[#f87171] ring-1 ring-inset ring-[#f87171]/40">{icon("x", "h-3.5 w-3.5")}Not scorable</span>'
        )
        tags = " ".join(tag for tag, on in (("flagged", warnings), ("unscorable", unscorable)) if on)
        rows.append(
            f'<tr id="{rid}" data-tags="{tags}" data-toggle="{rid}" class="group cursor-pointer scroll-mt-4 border-t border-white/10 align-top hover:bg-white/[.04]">'
            f'<td class="sticky left-0 z-10 min-w-[200px] max-w-[300px] bg-card px-3 py-2.5 group-hover:bg-raise"><div class="flex items-start gap-1.5"><span data-chevron="{rid}" class="mt-1 text-faint transition-transform">{icon("chevron", "h-3.5 w-3.5")}</span>'
            f'<div class="min-w-0"><div class="break-words font-semibold text-ink">{title}</div><div class="mt-0.5 text-xs leading-5 text-faint">{byline}</div>{warning_html}</div></div></td>'
            f'<td class="px-3 py-2.5 text-sm text-ink">{setup}</td><td class="px-3 py-2.5">{file_cell}</td>{cifs}{facts}<td class="px-3 py-2.5">{scoring}</td></tr>'
            f'<tr data-detail="{rid}" hidden class="bg-black/25"><td colspan="10">{folder_detail(folder, s, entry)}</td></tr>'
        )
    tiles = "".join(
        f'<{"button" if tag else "div"} {f"data-filter={tag}" if tag else ""} class="rounded-xl border border-white/10 bg-card px-3 py-2.5 text-left {"ring-violet-300 hover:border-white/30" if tag else ""}">'
        f'<div class="flex items-center justify-between text-[{color}]">{icon(glyph, "h-5 w-5")}<span class="text-2xl font-semibold text-ink">{number}</span></div>'
        f'<div class="mt-1 text-xs font-medium text-soft">{label}</div></{"button" if tag else "div"}>'
        for label, number, glyph, color, tag in [
            ("Uploads", len(catalog), "cloud", "#c4b5fd", ""),
            ("Uploaders", len({s["user"] for s in submissions.values()}), "atom", "#c4b5fd", ""),
            ("CIFs", f"{n_cifs:,}", "file", "#c4b5fd", ""),
            ("Total size", size_text(size), "server", "#c4b5fd", ""),
            ("Flagged", n_flagged, "flag", "#fdba74", "flagged"),
            ("Not scorable", n_unscorable, "x", "#f87171", "unscorable"),
        ]
    )
    head = "px-3 py-2 text-right text-xs font-semibold text-soft whitespace-nowrap"
    columns = "".join(
        f'<th scope="col" class="{head}">{label}<div class="font-normal text-faint">{note}</div></th>'
        for label, note in [
            ("CIFs", f"{EXPECTED_CIFS:,} expected"),
            ("Exact repeats", "identical files"),
            ("Atoms per cell", ""),
            ("Volume", "Å³/atom"),
            ("Compositions", "distinct formulas"),
            ("Elements", "distinct, top 3"),
        ]
    )
    table = "".join(rows) or '<tr><td colspan="10" class="py-8 text-center text-soft">The first read of the HF folder is still running. This page fills in when it finishes.</td></tr>'
    link = f"https://huggingface.co/datasets/{REPO}/tree/main/submissions"
    body = f"""<div class="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">{tiles}</div>
<section id="table" class="overflow-x-auto rounded-xl border border-white/10 bg-card"><table class="min-w-full border-separate border-spacing-0"><thead><tr class="border-t border-white/10"><th class="sticky left-0 z-20 bg-card px-3 py-2 text-left text-xs font-semibold text-soft">Upload</th><th class="px-3 py-2 text-left text-xs font-semibold text-soft">Setup</th><th class="px-3 py-2 text-left text-xs font-semibold text-soft">Data file</th>{columns}<th class="px-3 py-2 text-left text-xs font-semibold text-soft">Scoring</th></tr></thead>
<tbody>{table}</tbody></table></section>
<p class="mt-3 text-xs leading-5 text-faint">Everything in <a href="{esc(link)}" target="_blank" rel="noreferrer" class="text-soft underline underline-offset-2">{esc(REPO)}</a> at the last check, newest first. Click a row for its files, details and sample structures. These numbers are read straight from the CIF text, before any scoring. Atoms and volume show the median over the minimum to maximum. The percentage under a count is its share of the upload's readable structures, and the one beside an element is the share of structures containing it. metadata.json is never shown because it holds the submitter's email; only the fields listed in a row's details are read from it.</p>
{crystal_dialog()}"""
    return shell(current, "HF folder", body)


def crystal_dialog(scores=""):
    """The 3D structure viewer; `scores` is an optional column of details beside it."""
    columns = "lg:grid-cols-[minmax(0,1fr)_200px_minmax(400px,470px)]" if scores else "md:grid-cols-[minmax(0,1fr)_230px]"
    width = "w-[min(1560px,96vw)]" if scores else "w-[min(1280px,94vw)]"
    return f"""<dialog id="crystal" aria-label="Crystal structure" class="{width} rounded-xl border border-white/20 bg-[#0e0a1c] p-0 text-ink backdrop:bg-black/70"><div class="flex flex-wrap items-center gap-2 border-b border-white/10 px-4 py-3"><h3 class="mr-auto font-mono text-sm font-medium"></h3>
<button data-step="-1" class="{BUTTON}">Previous</button><span data-place class="text-xs tabular-nums text-soft"></span><button data-step="1" class="{BUTTON}">Next</button><a target="_blank" rel="noreferrer" class="{BUTTON}">{icon("file", "h-3.5 w-3.5")}CIF</a><form method="dialog"><button class="{BUTTON}">Close</button></form></div>
<div class="grid {columns}"><div class="relative h-[62vh] md:h-[72vh]"><div data-scene class="absolute inset-0"></div><p data-note class="absolute inset-x-0 top-1/2 text-center text-sm text-soft"></p></div>
<aside class="border-t border-white/10 p-4 md:border-l md:border-t-0"><h4 class="mb-1 font-display text-sm font-semibold text-ink">Elements</h4><ul data-legend></ul><h4 class="mb-1 mt-4 font-display text-sm font-semibold text-ink">Cell</h4><dl data-cell></dl><p data-enlarged hidden class="mt-3 text-xs leading-5 text-amber-200">{icon("flag", "mr-1 inline h-3.5 w-3.5")}Atoms are drawn enlarged to stay visible: this cell is over 100 Å long.</p>
<div class="mt-4 grid gap-2"><button data-option="supercell" aria-pressed="false" class="{BUTTON} justify-center aria-pressed:bg-violet-500/40">Repeat 2×2×2</button><button data-option="labels" aria-pressed="false" class="{BUTTON} justify-center aria-pressed:bg-violet-500/40">Element labels</button></div>
<p class="mt-4 text-xs leading-5 text-faint">Drag to rotate, scroll to zoom. Left and right arrow keys change structure. Atoms are wrapped into the cell.</p></aside>{scores}</div></dialog>"""


def structures_page(row):
    """Every structure of one run, with what the benchmark found for each."""
    current = load()
    folder = next((f for f in current["submissions"] if row_id(f) == row), None)
    if folder is None:
        return None
    s, esc = current["submissions"][folder], html.escape
    title = (
        f'<section class="mb-4 rounded-xl border border-white/10 bg-card p-4"><a href="/#{row}" class="{BUTTON}">{icon("chevron", "h-3.5 w-3.5 rotate-180")}Back to scores</a>'
        f'<h2 class="mt-3 font-display text-lg font-semibold">{esc(s["model"])}</h2><p class="mt-0.5 text-xs leading-5 text-faint">{esc(s["user"])} · {esc(s["timestamp"][:10])} · {fmt(s.get("n_cifs"))} CIFs</p>'
    )
    if not records_path(s):
        return shell(current, "Structures", f'{title}<p class="mt-3 text-sm text-soft">{esc(no_records_note(s))}</p></section>')
    meanings = "".join(
        f'<div class="border-t border-white/10 py-2"><dt class="text-xs font-semibold text-ink">{name}</dt><dd class="mt-0.5 text-xs leading-5 text-soft">{meaning}</dd></div>'
        for name, meaning in (
            ("Stage", "Scored passed the validity checks and every preprocessing step. Invalid failed a validity check. Dropped was valid, but a preprocessing step could not handle it. Unreadable could not be parsed. Check failed means the validity step itself crashed on it. While a run is going, a structure moves through Waiting, Valid and Relaxed, and its columns fill in as each benchmark ends."),
            ("Unique", "Among structures that match each other, only the last counts as unique here, which is how the Unique score counts them. SUN keeps the first of a group instead."),
            ("Novel", "No match in LeMat-Bulk, the reference set."),
            ("Stability", f"From the E above hull column: Stable is 0 or below, Metastable is above 0 and up to {METASTABLE} eV/atom."),
            ("SUN", "Stable, unique and novel. MetaSUN is the same for metastable structures."),
            ("E above hull", "Of the structure as submitted, averaged over the MLIPs. MLIP spread is their standard deviation. Relaxed values are in a structure's details."),
            ("Relaxation RMSD", "How far the atoms moved during relaxation, averaged over the MLIPs. It ignores periodic wrapping."),
            ("HHI", "Supply concentration of the elements. Lower means less supply risk."),
        )
    )
    scores = '<section class="border-t border-white/10 p-4 lg:max-h-[72vh] lg:overflow-y-auto lg:border-l lg:border-t-0"><div data-views class="mb-3 flex flex-wrap gap-1.5"></div><div data-scores></div></section>'
    body = f"""{title}<div data-live hidden class="mt-3 rounded-lg bg-black/25 p-3 ring-1 ring-inset ring-white/10"></div><div class="mt-3 flex flex-wrap items-center gap-2"><label class="sr-only" for="search">Search by formula</label><input id="search" type="search" placeholder="Search formula" class="w-44 rounded-md border border-white/20 bg-black/30 px-2.5 py-1 font-mono text-xs text-ink placeholder:text-faint focus:outline focus:outline-2 focus:outline-violet-300"><div data-chips class="flex flex-wrap gap-1.5"></div></div><p class="mt-3 text-xs leading-5 text-soft">Click any structure for its 3D view, its relaxed versions and every value per MLIP, then use Previous and Next or the arrow keys to walk through every structure the filters and sort leave. Filters combine: pick Novel and Stable to see structures that are both.</p></section>
<section id="structures" class="overflow-x-auto rounded-xl border border-white/10 bg-card"><table class="min-w-full border-separate border-spacing-0"><thead><tr></tr></thead><tbody></tbody></table><p data-loading class="py-8 text-center text-sm text-soft">Loading structures…</p></section>
<nav class="mt-3 flex items-center justify-end gap-2" aria-label="Pages of structures"><span data-range class="text-xs tabular-nums text-soft"></span><button data-page="-1" class="{BUTTON} disabled:opacity-50">Previous</button><button data-page="1" class="{BUTTON} disabled:opacity-50">Next</button></nav>
<section class="mt-4 rounded-xl border border-white/10 bg-card p-4"><h2 class="mb-2 font-display text-lg font-semibold">What the columns mean</h2><dl class="grid gap-x-8 sm:grid-cols-2 xl:grid-cols-4">{meanings}</dl></section>
{crystal_dialog(scores)}<script>{STRUCTURE_SCRIPT.replace("__MLIPS__", json.dumps(MLIPS)).replace("__BUTTON__", BUTTON)}</script>"""
    return shell(current, "Structures", body)


class Page(BaseHTTPRequestHandler):
    def authenticated(self):
        password = os.environ.get("HF_SCORING_PASSWORD")
        if not password:
            return True
        expected = b"Basic " + base64.b64encode(f"genbench:{password}".encode())
        if secrets.compare_digest(self.headers.get("Authorization", "").encode(), expected):
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="GenBench scoring", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def reply(self, text, kind="text/plain", status=200):
        body = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.authenticated():
            return
        # Checking Host keeps a malicious website from reading this page via DNS rebinding.
        # Only the name counts: a tunnel can map this server to any local port.
        host = self.headers.get("Host", "")
        if host.rsplit(":", 1)[0] in LOCAL_NAMES:
            if self.path == "/":
                return self.reply(page(), "text/html")
            if self.path == "/submissions":
                return self.reply(folder_page(), "text/html")
            route = STRUCTURES_ROUTE.fullmatch(self.path)
            text = structures_page(route[1]) if route else None
            if text:
                return self.reply(text, "text/html")
            for pattern, read in ((JOB_ROUTE, job_file), (CIF_ROUTE, cif_text), (ATOMS_ROUTE, atoms_json), (RECORD_ROUTE, records_json)):
                route = pattern.fullmatch(self.path)
                if route:
                    try:
                        text = read(*route.groups())
                    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile) as exc:
                        return self.reply(f"Could not read this: {exc}", status=502)
                    if text is not None:
                        return self.reply(text)
        print(f"rejected path={self.path!r} host={host!r}", flush=True)
        self.send_error(404)

    def do_POST(self):
        if not self.authenticated():
            return
        length = min(int(self.headers.get("Content-Length") or 0), 4096)
        token = parse_qs(self.rfile.read(length).decode(errors="replace")).get("token", [""])[0]
        route = PUBLISH_ROUTE.fullmatch(self.path)
        if (
            not route
            or self.headers.get("Host", "").rsplit(":", 1)[0] not in LOCAL_NAMES
            or not secrets.compare_digest(token.encode(), FORM_TOKEN.encode())
        ):
            print(f"rejected post path={self.path!r}", flush=True)
            return self.send_error(403)
        folder = next((f for f in load()["submissions"] if row_id(f) == route[1]), None)
        if folder is None:
            return self.send_error(404)
        try:
            publish(folder)
        except Exception as exc:
            with state() as current:
                current["submissions"][folder]["publish_error"] = str(exc)[:400]
        self.send_response(303)
        self.send_header("Location", f"/#{route[1]}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


def background():
    while True:
        try:
            current = load()
            last = current["last_check"]
            due = not last or datetime.now(timezone.utc) - datetime.fromisoformat(last) >= CHECK_EVERY
            if due or "leaderboard" not in current or "catalog" not in current:
                check_hf()
            poll()
            watch_publications()
            with state() as current:
                current["error"] = None
        except Exception as exc:
            with state() as current:
                current["error"] = f"{now()}: {exc}"
        time.sleep(POLL_SECONDS)


def main():
    command, *args = sys.argv[1:] or ["serve"]
    if command in {"check", "score", "serve"} and not (
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", HOST)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", PARTITION)
        and re.fullmatch(r"/[a-zA-Z0-9_./-]+", REMOTE_HOME)
    ):
        raise SystemExit(
            "Set HF_SCORING_HOST, HF_SCORING_PARTITION, and HF_SCORING_WORK_DIR "
            "to the SSH alias, Slurm partition, and absolute ssync work directory."
        )
    if command == "job":
        run_job(*args)
    elif command == "check":
        check_hf()
    elif command == "score":
        for folder in args:
            print(folder, "->", launch(folder))
    elif command == "serve":
        bind = os.environ.get("HF_SCORING_BIND", "127.0.0.1")
        if bind not in {"127.0.0.1", "localhost"} and not os.environ.get("HF_SCORING_PASSWORD"):
            raise SystemExit("Set HF_SCORING_PASSWORD before binding outside loopback.")
        threading.Thread(target=background, daemon=True).start()
        print(f"http://127.0.0.1:{PORT}", flush=True)
        ThreadingHTTPServer((bind, PORT), Page).serve_forever()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
