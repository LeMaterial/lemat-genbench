import base64
import csv
import gzip
import http.client
import importlib.util
import io
import json
import math
import sys
import threading
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "hf_scoring", Path(__file__).parents[1] / "scripts/hf_scoring.py"
)
hf_scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_scoring)


def entry(timestamp, content="a", user="u", model="m", relaxed=True, training=("MP-20",)):
    return {
        "user": user,
        "model": model,
        "relaxed": relaxed,
        "training": list(training),
        "timestamp": timestamp,
        "content_sha": content,
        "n_cifs": 2500,
        "status": "known",
    }


def test_only_real_updates_are_superseded():
    subs = {
        "old": entry("2026-01-01", "a"),
        "new": entry("2026-02-01", "b"),
        "other_training": entry("2026-01-15", "c", training=("Alex-MP-20",)),
        "unrelaxed": entry("2026-01-20", "d", relaxed=False),
    }
    latest, _ = hf_scoring.flags_for(subs)
    assert latest == {"new", "other_training", "unrelaxed"}


def test_repeated_structures_and_wrong_counts_are_flagged():
    subs = {
        "a": entry("2026-01-01", "same"),
        "b": entry("2026-01-02", "same", user="someone-else"),
        "c": entry("2026-01-03", "other", model="n") | {"n_cifs": 3},
    }
    _, flags = hf_scoring.flags_for(subs)
    assert flags["a"] == flags["b"] == ["same structures in 2 uploads"]
    assert flags["c"] == ["3 CIFs, expected 2500"]


def test_auto_launch_skips_structures_already_sent():
    subs = {
        "scored": entry("2026-01-01", "same", user="x") | {"status": "scored"},
        "repeat": entry("2026-02-01", "same", user="y") | {"status": "new"},
        "fresh": entry("2026-02-02", "fresh", user="z") | {"status": "new"},
    }
    assert hf_scoring.pending_auto_launches(subs) == ["fresh"]


def test_a_model_that_dropped_out_is_a_problem():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    scores = {
        f"formation_energy_mean_formation_energy_{m}": -0.2 for m in ("orb", "mace")
    }
    result = {
        "results": dict.fromkeys(hf_scoring.FAMILIES, "x")
        | {"stability": f"BenchmarkResult(final_scores={scores!r}, x=1)"}
    }
    assert hf_scoring.find_problems(result, {}) == ["uma produced no results"]


def test_archive_members_are_filtered_and_never_written(tmp_path):
    archive = tmp_path / "submission.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("b/good.CIF", "good")
        z.writestr("../outside.cif", "outside")
        z.writestr("__MACOSX/resource.cif", "skip")
        z.writestr(".hidden/x.cif", "skip")
        z.writestr("._apple.cif", "skip")
        z.writestr("notes.txt", "skip")
    assert hf_scoring.read_cifs(archive) == [b"good"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["submission.zip"]


def test_page_escapes_submitter_text(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    with_markup = entry("2026-01-01", model="<script>alert(1)</script>")
    (tmp_path / "state.json").write_text(
        hf_scoring.json.dumps({"submissions": {"f": with_markup}})
    )
    assert "<script>alert(1)" not in hf_scoring.page()


def board_row(timestamp, model="m", relaxed=True, training=("MP-20",), stable=7.0):
    return {
        "model": model,
        "training": list(training),
        "relaxed": relaxed,
        "timestamp": timestamp,
        "file": "x.csv",
        "metrics": {"stable_count": stable},
    }


def test_leaderboard_values_belong_only_to_the_upload_they_scored():
    subs = {
        "old": entry("2026-01-01T00-00-00", "a"),
        "reuploaded": entry("2026-03-01T00-00-00", "b"),
    }
    latest, _ = hf_scoring.flags_for(subs)
    rows = [board_row("20260201_000000")]
    assert hf_scoring.leaderboard_rows(subs, rows, latest) == {}


def test_leaderboard_picks_newest_row_and_needs_same_setup():
    subs = {"s": entry("2026-01-01T00-00-00")}
    rows = [
        board_row("20260201_000000", stable=1.0),
        board_row("20260301_000000", model=" M ", stable=2.0),
        board_row("20260401_000000", relaxed=False, stable=3.0),
        board_row("20260501_000000", training=("QM9",), stable=4.0),
    ]
    assert hf_scoring.leaderboard_rows(subs, rows, {"s"})["s"]["metrics"] == {"stable_count": 2.0}


def test_other_training_set_matches_its_real_name():
    subs = {"s": entry("2026-01-01T00-00-00", training=("MP-20", hf_scoring.OTHER_TRAINING))}
    rows = [board_row("20260201_000000", training=("MP-20", "QM9"))]
    assert "s" in hf_scoring.leaderboard_rows(subs, rows, {"s"})


def test_progress_reads_the_stage_and_a_wrapped_model_failure():
    log = (
        "Loading CIF files from: x\n"
        "Running Multi-MLIP preprocessor on 5\n"
        "✅ orb model loaded in worker\n"
        "WARNING  Failed to get calculator for    multi_mlip_preprocess.py:347\n"
        "         uma: An error happened while\n"
        "Running sun benchmark:  71%|███| 5/7 [00:01<00:00]\n"
    )
    progress = hf_scoring.read_progress(log)
    assert hf_scoring.PIPELINE[progress["stage"]][0] == "Benchmarks"
    assert progress["mlips"] == {"orb": "ok", "uma": "failed"}
    assert progress["detail"] == "Running sun benchmark 5/7"
    assert hf_scoring.read_progress("")["stage"] == -1


def test_job_files_are_limited_to_known_jobs_and_names(tmp_path, monkeypatch):
    job = "job-0123456789ab"
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(hf_scoring, "JOBS", tmp_path)
    (tmp_path / job).mkdir()
    (tmp_path / job / "scores.json").write_text("{}")
    (tmp_path / "state.json").write_text(
        hf_scoring.json.dumps({"submissions": {"f": entry("2026-01-01") | {"job": job}}})
    )
    assert hf_scoring.job_file(job, "scores.json") == "{}"
    assert hf_scoring.job_file("job-ffffffffffff", "scores.json") is None
    assert hf_scoring.JOB_ROUTE.fullmatch(f"/job/{job}/scores.json")
    for path in (f"/job/{job}/../../state.json", f"/job/{job}/metadata.json", "/job/x/out"):
        assert not hf_scoring.JOB_ROUTE.fullmatch(path)


def test_best_follows_each_metrics_direction():
    rows = [
        {"stable_count": 5, "stability_mean_above_hull": 0.3},
        {"stable_count": 9, "stability_mean_above_hull": 0.1},
        {"stable_count": None, "stability_mean_above_hull": float("nan")},
    ]
    best = hf_scoring.best_values(rows)
    assert best["stable_count"] == 9
    assert best["stability_mean_above_hull"] == 0.1
    assert "sun_count" not in best


def test_closeness_is_zero_across_signs():
    assert hf_scoring.closeness(-0.5, -1.0) == 0.5
    assert hf_scoring.closeness(0.5, -1.0) == 0.0
    assert hf_scoring.closeness(0.0, 0.0) == 1.0
    assert hf_scoring.closeness(0.0, 2.0) == 0.0


def test_values_read_like_the_leaderboard():
    assert hf_scoring.fmt(2357.0) == "2,357"
    assert hf_scoring.fmt(-0.84683) == "−0.8468"
    assert hf_scoring.fmt(None) == "–"
    assert hf_scoring.percent(1, 2500) == "0.04%"
    assert hf_scoring.percent(1250, 2500) == "50.0%"


CIF = """data_x
_cell_length_a 2.0
_cell_length_b 3.0(1)
_cell_length_c 4.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
 _symmetry_equiv_pos_as_xyz
 'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
  Na Na0 2 0 0 0
  Cl Cl1 2 .5 .5 .5
"""


def test_cif_facts_count_atoms_through_multiplicity():
    facts = hf_scoring.cif_facts(CIF.encode())
    assert (facts["formula"], facts["atoms"]) == ("ClNa", 4)
    assert abs(facts["volume"] - 24) < 1e-9


def test_cif_facts_read_wrapped_rows_and_decimal_multiplicity():
    wrapped = CIF.replace(" 2 0 0 0\n", " 2.0\n 0 0 0\n").replace(" 2 .5 .5 .5\n", " 2.0\n .5 .5 .5\n")
    facts = hf_scoring.cif_facts(wrapped.encode())
    assert (facts["formula"], facts["atoms"]) == ("ClNa", 4)


def test_unreadable_cifs_are_skipped():
    for junk in (b"", b"not a cif", b"data_x\nloop_\n _atom_site_label\n"):
        assert hf_scoring.cif_facts(junk) is None
    assert hf_scoring.survey([b"junk", b"junk"]) == {"readable": 0, "exact_repeats": 1}


def test_folder_details_never_carry_emails(tmp_path, monkeypatch):
    meta = tmp_path / "metadata.json"
    meta.write_text(
        hf_scoring.json.dumps(
            {
                "email": "secret@example.com",
                "paper_link": "write to secret@example.com",
                "problem_type": "unconditional",
            }
        )
    )
    monkeypatch.setattr(hf_scoring, "download", lambda folder, name, revision=None: meta)
    described = hf_scoring.describe("f", [{"name": "metadata.json", "size": 1}])
    assert described["meta"] == {
        "problem_type": "unconditional",
        "paper_link": "write to [email removed]",
    }
    assert "secret" not in hf_scoring.json.dumps(described)


def test_cif_route_accepts_only_row_hashes():
    assert hf_scoring.CIF_ROUTE.fullmatch("/cif/r0123456789/7")
    for path in ("/cif/r0123456789/../../state.json", "/cif/folder/1", "/cif/r0123456789/-1"):
        assert not hf_scoring.CIF_ROUTE.fullmatch(path)


def test_cif_text_serves_only_listed_uploads(tmp_path, monkeypatch):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.cif", "body")
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(hf_scoring, "download", lambda folder, name, revision=None: archive)
    (tmp_path / "state.json").write_text(
        hf_scoring.json.dumps(
            {
                "submissions": {"f": entry("2026-01-01") | {"file": "a.zip"}},
                "catalog": {"f": {"files": [{"name": "a.zip", "size": 1}], "meta": {}, "structures": {}}},
            }
        )
    )
    rid = hf_scoring.row_id("f")
    assert hf_scoring.cif_text(rid, "0") == "body"
    assert hf_scoring.cif_text(rid, "1") is None
    assert hf_scoring.cif_text("r0000000000", "0") is None


def test_folder_page_escapes_text_and_links_only_web_addresses(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    catalog = {
        "f": {
            "files": [{"name": "<b>.zip", "size": 10}],
            "meta": {"paper_link": "javascript:alert(1)", "hf_model_link": "https://example.com/m"},
        }
    }
    (tmp_path / "state.json").write_text(
        hf_scoring.json.dumps(
            {"submissions": {"f": entry("2026-01-01", model="<img src=x>")}, "catalog": catalog}
        )
    )
    shown = hf_scoring.folder_page()
    assert "<img src=x>" not in shown and "<b>.zip" not in shown
    assert 'href="javascript' not in shown
    assert 'href="https://example.com/m"' in shown


def test_symmetry_operations_parse_fractions_without_eval():
    ops = hf_scoring.symmetry_ops("loop_\n _symmetry_equiv_pos_as_xyz\n '1/2-x, y+1/2, -z'\n")
    assert ops == [[[-1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, -1.0, 0.0]]]
    assert len(hf_scoring.symmetry_ops("no table")) == 1


SYMMETRIC = CIF.replace("'x, y, z'", "'x, y, z'\n '-x, -y, -z'").replace(
    " 2 .5 .5 .5", " 2 .25 .25 .25"
)


def test_structure_applies_symmetry_once_per_distinct_site():
    built = hf_scoring.cif_structure(SYMMETRIC.encode())
    # Na sits on the inversion centre, so only Cl gains an image.
    assert sorted(atom[0] for atom in built["atoms"]) == ["Cl", "Cl", "Na"]
    chlorine = sorted(atom[1:] for atom in built["atoms"] if atom[0] == "Cl")
    assert chlorine == [[0.5, 0.75, 1.0], [1.5, 2.25, 3.0]]


def test_structure_keeps_coincident_atoms_when_there_is_no_symmetry():
    clash = CIF.replace("Cl Cl1 2 .5 .5 .5", "Na Na1 2 0 0 0")
    assert len(hf_scoring.cif_structure(clash.encode())["atoms"]) == 2


def test_structure_reads_exponents_in_coordinates():
    tiny = CIF.replace("Cl Cl1 2 .5 .5 .5", "Cl Cl1 2 5e-1 2.5E-01 .5(1)")
    chlorine = next(atom for atom in hf_scoring.cif_structure(tiny.encode())["atoms"] if atom[0] == "Cl")
    assert chlorine[1:] == [1.0, 0.75, 2.0]


def test_oversized_expansion_is_refused(monkeypatch):
    monkeypatch.setattr(hf_scoring, "MAX_SYMMETRY_IMAGES", 1)
    try:
        hf_scoring.cif_structure(CIF.encode())
    except ValueError as error:
        assert "too large" in str(error)
    else:
        raise AssertionError("expected a refusal")


def test_atoms_route_accepts_only_row_hashes():
    assert hf_scoring.ATOMS_ROUTE.fullmatch("/atoms/r0123456789/7")
    for path in ("/atoms/r0123456789/../../state.json", "/atoms/x/1"):
        assert not hf_scoring.ATOMS_ROUTE.fullmatch(path)


def test_a_rotated_relaxed_cell_keeps_its_atom_distances():
    turn = math.radians(33)
    lattice = [
        [4 * math.cos(turn), 4 * math.sin(turn), 0.0],
        [-5 * math.sin(turn), 5 * math.cos(turn), 0.0],
        [0.0, 1.0, 6.0],
    ]
    frac = [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]]
    view = hf_scoring.record_view({"lattice": lattice, "species": ["Fe2+", "Cl"], "frac_coords": frac})
    (first, *a), (second, *b) = view["atoms"]
    expected = [sum(0.5 * row[k] for row in lattice) for k in range(3)]
    assert (first, second) == ("Fe", "Cl")
    assert math.dist(a, b) == pytest.approx(math.hypot(*expected), abs=1e-3)
    assert view["cell"]["a"] == pytest.approx(4)
    assert view["volume"] == pytest.approx(120, abs=1e-6)


@pytest.mark.parametrize(
    "hull, tier",
    [(-0.01, "stable"), (0.0, "stable"), (0.1, "metastable"), (0.2, "above"), (None, None)],
)
def test_structure_tiers_follow_the_hull_cutoffs(hull, tier):
    record = {"source": "00001.cif", "stage": "relaxed", "properties": {"e_above_hull_mean": hull}, "metrics": {}}
    assert hf_scoring.structure_row(1, record)["tier"] == tier


def test_structure_row_names_failed_mlips_and_survives_an_unreadable_file():
    properties = {"mlip_error_orb": "out of memory", "relaxation_failed_mace": True, "relaxation_failed_uma": False}
    record = {"source": "a.cif", "stage": "scored", "properties": properties, "metrics": {}}
    assert hf_scoring.structure_row(0, record)["failed"] == ["orb", "mace"]
    row = hf_scoring.structure_row(5, {"source": "b.cif", "stage": "unreadable", "error": "bad"})
    assert (row["i"], row["stage"], row["formula"], row["tier"], row["failed"]) == (5, "unreadable", None, None, [])


def test_records_say_whether_their_run_is_still_going(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(hf_scoring, "JOBS", tmp_path)
    (tmp_path / "job").mkdir()
    with gzip.open(tmp_path / "job" / hf_scoring.RECORDS, "wt") as f:
        f.write(json.dumps({"source": "a.cif", "stage": "relaxed", "properties": {"e_above_hull_mean": 0.05}}) + "\n")

    def view(**submission):
        hf_scoring.STATE_FILE.write_text(json.dumps({"submissions": {"f": {"job": "job", **submission}}}))
        return json.loads(hf_scoring.records_json(hf_scoring.row_id("f"), None))

    running = view(status="running", progress={"stage": 3, "detail": "batches 4/10"})
    assert (running["live"]["step"], running["live"]["detail"]) == ("MLIP relaxation", "batches 4/10")
    assert running["rows"][0]["tier"] == "metastable" and not running["unfinished"]
    stopped = view(status="failed")
    assert not stopped["live"] and stopped["unfinished"]


def test_records_reduce_forces_to_the_largest_one(tmp_path):
    path = tmp_path / "records.jsonl.gz"
    properties = {
        "forces_orb": [[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]],
        "forces_mace": [[None, None, None]],
        "forces_mean": [[1.0, 1.0, 1.0]],
    }
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({"source": "a.cif", "stage": "scored", "properties": properties}) + "\n")
        f.write(json.dumps({"source": "b.cif", "stage": "unreadable", "error": "bad"}) + "\n")
    scored, unreadable = hf_scoring.read_records(path, 0)
    assert scored["properties"] == {"max_force_orb": 5.0, "max_force_mace": None}
    assert unreadable["stage"] == "unreadable"


def test_structure_routes_accept_only_row_hashes():
    assert hf_scoring.STRUCTURES_ROUTE.fullmatch("/structures/rabcdef0123")
    assert hf_scoring.RECORD_ROUTE.fullmatch("/records/rabcdef0123")[2] is None
    assert hf_scoring.RECORD_ROUTE.fullmatch("/records/rabcdef0123/42")[2] == "42"
    assert not hf_scoring.RECORD_ROUTE.fullmatch("/records/../../etc/passwd")
    assert not hf_scoring.STRUCTURES_ROUTE.fullmatch("/structures/rabc")


def scored(**extra):
    scores = dict.fromkeys(hf_scoring.LEADERBOARD_COLUMNS, 1) | {"run_name": "job-abc-7", "timestamp": "20261109_184955"}
    return {**entry("2026-09-27T11:17:41"), "status": "scored", "job": "job-abc", "job_id": "7", "scored_at": "2026-11-09T18:50:00+00:00", "scores": scores, **extra}


@pytest.fixture
def scoring_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_scoring, "ROOT", tmp_path)
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(hf_scoring, "JOBS", tmp_path / "hf-scoring-jobs")
    return tmp_path


@pytest.mark.parametrize(
    ("fields", "duplicate", "warning"),
    [
        ({"n_cifs": 120}, False, "120 CIFs, expected 2500"),
        ({"n_loaded": 30}, False, "only 30 of 2500 CIFs loaded"),
        ({}, True, "same structures in 2 uploads"),
    ],
)
def test_publish_refuses_flagged_submissions(scoring_workspace, monkeypatch, fields, duplicate, warning):
    def unexpected_hub():
        pytest.fail("A flagged submission must not reach the Hub")

    monkeypatch.setattr("huggingface_hub.HfApi", unexpected_hub)
    with hf_scoring.state() as current:
        current["submissions"]["f"] = scored(**fields)
        if duplicate:
            current["submissions"]["other"] = scored(model="other")
    with pytest.raises(ValueError, match=warning):
        hf_scoring.publish("f")


@pytest.mark.parametrize("already_published", [False, True])
def test_identical_reupload_can_replace_an_unpublished_submission(already_published):
    submissions = {
        "old": scored(timestamp="2026-09-01"),
        "new": scored(timestamp="2026-09-02"),
        "withheld": scored(model="other", withheld="operator review"),
    }
    if already_published:
        submissions["old"]["publication"] = {"status": "merged"}

    latest, flags = hf_scoring.flags_for(submissions)

    assert latest == {"new", "withheld"}
    expected = ["same structures in 2 uploads"] if already_published else []
    assert flags["new"] == expected
    reason = hf_scoring.publish_plan(submissions["new"], None, True, {}, warnings=flags["new"])[2]
    assert bool(reason) is already_published


def test_inspection_and_launch_use_the_same_revision(scoring_workspace, monkeypatch):
    pinned = "a" * 40
    metadata = scoring_workspace / "metadata.json"
    metadata.write_text(json.dumps({"username": "u", "model_name": "M", "timestamp": "t"}))
    archive = scoring_workspace / "input.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("a.cif", "fake structure")
    downloads = []

    def download(folder, name, revision=None):
        downloads.append((folder, name, revision))
        return scoring_workspace / name

    class Hub:
        def repo_info(self, repo, *, repo_type):
            return SimpleNamespace(sha=pinned)

        def list_repo_tree(self, repo, folder, *, repo_type, recursive, revision):
            assert revision == pinned
            return [
                SimpleNamespace(path=f"submissions/f/{name}", size=100, blob_id=name)
                for name in ("metadata.json", "input.zip")
            ]

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    monkeypatch.setattr(hf_scoring, "download", download)
    monkeypatch.setattr(hf_scoring, "fetch_leaderboard", lambda: [])
    monkeypatch.setattr(hf_scoring, "AUTO_LAUNCH", False)
    monkeypatch.setenv("HF_SCORING_COMMIT", "fixture-code")
    launched = []

    def run(*command):
        if "launch" in command:
            launched.append(command)
            return f"Job launched successfully with ID: {len(launched)}"
        assert "sync" in command

    monkeypatch.setattr(hf_scoring, "run", run)
    with hf_scoring.state() as current:
        current["submissions"]["f"] = entry("t", content=None) | {"status": "failed"}
    with pytest.raises(ValueError, match="No inspected structure fingerprint"):
        hf_scoring.launch("f")
    hf_scoring.check_hf()
    assert hf_scoring.load()["submissions"]["f"]["revision"] == pinned
    assert hf_scoring.launch("f") == "1"
    old = hf_scoring.load()["submissions"]["f"]
    with hf_scoring.state() as current:
        current["submissions"]["f"].update(
            status="review", scores={"old": True}, n_loaded=1, scored_at="old",
        )
    assert hf_scoring.launch("f") == "2"
    retry = hf_scoring.load()["submissions"]["f"]
    assert old["job"] != retry["job"] and retry["job_id"] == "2"
    assert hf_scoring.JOB_ROUTE.fullmatch(f"/job/{retry['job']}/scores.json")
    assert Path(launched[1][launched[1].index("launch") + 2]) == hf_scoring.JOBS / retry["job"]
    assert hf_scoring.remote_job_path(retry["job"]) == f"{hf_scoring.REMOTE_HOME}/{retry['job']}"
    assert hf_scoring.remote_job_path("job-0123456789ab").endswith("/hf-scoring-jobs/job-0123456789ab")
    assert not {"scores", "n_loaded", "scored_at"} & retry.keys()
    assert all(revision == pinned for _, _, revision in downloads)

    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("a.cif", "changed structure")
    with hf_scoring.state() as current:
        current["submissions"]["f"]["status"] = "review"
    with pytest.raises(ValueError, match="differ from the inspected upload"):
        hf_scoring.launch("f")
    assert len(launched) == 2
    failed = hf_scoring.load()["submissions"]["f"]
    assert failed["status"] == "failed" and "job_id" not in failed


def test_unknown_slurm_status_is_retried(scoring_workspace, monkeypatch):
    with hf_scoring.state() as current:
        current["submissions"]["f"] = scored(status="running")
    slurm = {"job_id": "7", "state": "UNKNOWN"}
    monkeypatch.setattr(hf_scoring, "now", lambda: "2026-12-07T10:00:00+00:00")
    monkeypatch.setattr(hf_scoring, "run", lambda *args: json.dumps([slurm]))
    monkeypatch.setattr(hf_scoring, "fetch_log", lambda *args: "")

    hf_scoring.poll()
    state = hf_scoring.load()["submissions"]["f"]
    assert state["status"] == "running" and state["slurm"] == "UNKNOWN"
    assert state["unavailable_since"] == "2026-12-07T10:00:00+00:00"

    slurm["state"] = "PD"
    hf_scoring.poll()
    state = hf_scoring.load()["submissions"]["f"]
    assert state["status"] == "pending" and state["unavailable_since"] is None

    # A missing accounting record is treated like UNKNOWN.
    monkeypatch.setattr(hf_scoring, "run", lambda *args: "[]")
    hf_scoring.poll()
    monkeypatch.setattr(hf_scoring, "now", lambda: "2026-12-07T10:29:00+00:00")
    hf_scoring.poll()
    assert hf_scoring.load()["submissions"]["f"]["status"] == "pending"
    monkeypatch.setattr(hf_scoring, "now", lambda: "2026-12-07T10:30:00+00:00")
    hf_scoring.poll()
    state = hf_scoring.load()["submissions"]["f"]
    assert state["status"] == "failed" and "Check the original job" in state["failure"]


def test_dashboard_passes_explicit_json_paths_to_the_runner(scoring_workspace, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(hf_scoring.__file__).parent))
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    cifs = scoring_workspace / "cifs"
    cifs.mkdir()
    attempt = cifs / "00000.json"
    attempt.write_text("{}")

    def verify_command(command, *, check):
        path = Path(command[command.index("--cifs") + 1])
        assert path.read_text().splitlines() == [str(attempt)]
        raise SystemExit("fixture intercepted benchmark")

    monkeypatch.setattr(hf_scoring.subprocess, "run", verify_command)
    with pytest.raises(SystemExit, match="fixture intercepted benchmark"):
        hf_scoring.run_job(scoring_workspace)


def test_publish_plan_keeps_the_leaderboard_columns_and_refuses_unsafe_text():
    plan = hf_scoring.publish_plan
    other = {"training_dataset_other": "QM9", "paper_link": "https://arxiv.org/abs/1"}
    name, row, reason = plan(scored(training=[hf_scoring.OTHER_TRAINING]), None, True, other)
    assert reason is None and list(row) == hf_scoring.LEADERBOARD_COLUMNS
    assert name == "m_comprehensive_multi_mlip_hull_20261109_184955.csv"
    assert row["training_set"] == "['QM9']" and row["paper_link"] == other["paper_link"]
    assert plan(scored(), None, True, {"paper_link": 'x" onmouseover="alert(1)'})[1]["paper_link"] == ""
    assert "cannot show" in plan(scored(model="<img src=x>"), None, True, {})[2]
    assert "already on" in plan(scored(), {"file": "m.csv"}, True, {})[2]
    assert "newer" in plan(scored(), None, False, {})[2]
    assert "without problems" in plan(scored(status="review"), None, True, {})[2]
    assert "Withheld" in plan({**scored(), "withheld": "screened enumeration"}, None, True, {})[2]


def test_publish_opens_one_pull_request_and_notices_the_merge(monkeypatch, tmp_path):
    class Hub:
        status, commits = "open", []

        def create_commit(self, repo, operations, **options):
            Hub.commits.append((repo, operations, options))
            return SimpleNamespace(pr_num=3, pr_url="https://huggingface.co/x/discussions/3")

        def get_discussion_details(self, repo, number, repo_type):
            return SimpleNamespace(status=Hub.status)

    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    with hf_scoring.state() as current:
        current["submissions"]["f"] = scored()
    hf_scoring.publish("f")
    with pytest.raises(ValueError, match="already exists"):
        hf_scoring.publish("f")
    repo, operations, options = Hub.commits[0]
    assert len(Hub.commits) == 1 and repo == hf_scoring.RESULTS_REPO and options["create_pr"] is True
    assert "/" not in operations[0].path_in_repo
    row = next(csv.DictReader(io.StringIO(operations[0].path_or_fileobj.decode())))
    assert list(row) == hf_scoring.LEADERBOARD_COLUMNS and row["run_name"] == "job-abc-7"

    hf_scoring.watch_publications()
    assert hf_scoring.load()["submissions"]["f"]["publication"]["status"] == "open"
    published = {"model": "m", "training": ["MP-20"], "relaxed": True, "timestamp": "20261109_184955", "file": operations[0].path_in_repo, "run": "job-abc-7", "metrics": {}}
    Hub.status = "merged"
    monkeypatch.setattr(hf_scoring, "fetch_leaderboard", lambda: [published])
    hf_scoring.watch_publications()
    current = hf_scoring.load()
    assert current["submissions"]["f"]["publication"]["status"] == "merged" and current["leaderboard"] == [published]
    board = hf_scoring.leaderboard_rows(current["submissions"], current["leaderboard"], {"f"})
    assert hf_scoring.statuses_for(current["submissions"], {"f"}, board) == {"f": "leaderboard"}
    panel = hf_scoring.leaderboard_block("f", current["submissions"]["f"], board["f"], None, None, "x")
    assert "came from this run" in panel and "job-abc-7" in panel


@pytest.mark.parametrize("password", [None, "fixture-password"])
def test_publishing_needs_the_page_token_and_a_local_host(monkeypatch, tmp_path, password):
    called = []
    monkeypatch.setattr(hf_scoring, "publish", called.append)
    monkeypatch.setattr(hf_scoring, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.delenv("HF_SCORING_PASSWORD", raising=False)
    if password:
        monkeypatch.setenv("HF_SCORING_PASSWORD", password)
    with hf_scoring.state() as current:
        current["submissions"]["f"] = scored()
    server = ThreadingHTTPServer(("127.0.0.1", 0), hf_scoring.Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(token, host="127.0.0.1", authorized=True):
        headers = {"Host": host}
        if password and authorized:
            headers["Authorization"] = "Basic " + base64.b64encode(f"genbench:{password}".encode()).decode()
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        try:
            connection.request("POST", f"/publish/{hf_scoring.row_id('f')}", f"token={token}", headers)
            return connection.getresponse().status
        finally:
            connection.close()

    try:
        if password:
            assert post(hf_scoring.FORM_TOKEN, authorized=False) == 401
        assert post("wrong") == 403
        assert post(hf_scoring.FORM_TOKEN, "evil.example") == 403
        assert not called
        assert post(hf_scoring.FORM_TOKEN) == 303
        assert called == ["f"]
    finally:
        server.shutdown()
        server.server_close()


def test_serve_requires_authentication_for_non_loopback_bind(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["hf_scoring.py", "serve"])
    monkeypatch.setattr(hf_scoring, "HOST", "test")
    monkeypatch.setattr(hf_scoring, "PARTITION", "test")
    monkeypatch.setattr(hf_scoring, "REMOTE_HOME", "/fixture")
    monkeypatch.setenv("HF_SCORING_BIND", "0.0.0.0")
    monkeypatch.delenv("HF_SCORING_PASSWORD", raising=False)
    with pytest.raises(SystemExit, match="Set HF_SCORING_PASSWORD"):
        hf_scoring.main()


def test_missing_records_are_explained():
    note = hf_scoring.no_records_note
    assert "CIFs" in note({"status": "running", "progress": {"stage": 0}})
    assert "started before" in note({"status": "running", "progress": {"stage": 4}})
    assert "scoring it again" in note({"status": "scored"})


def test_cluster_code_uses_the_checkout_name():
    # ssync copies to <work_dir>/<local folder name>.
    assert Path(hf_scoring.REMOTE_CODE).name == hf_scoring.REPO_ROOT.name


def test_a_review_run_says_what_is_wrong_and_where(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_scoring, "JOBS", tmp_path)
    (tmp_path / "job-a").mkdir()
    key = "diversity.physical_size_diversity.physical_size_diversity"
    ok, broken = ({"source": n, "stage": "scored", "metrics": {key: v}} for n, v in (("a.cif", {"x": 1}), ("b.cif", None)))
    with gzip.open(tmp_path / "job-a" / hf_scoring.RECORDS, "wt") as f:
        f.write(json.dumps(ok) + "\n" + json.dumps(broken) + "\n")
    assert hf_scoring.structure_row(0, ok)["missing"] == []
    assert hf_scoring.structure_row(1, broken)["missing"] == ["Crystal size diversity"]

    s = {"model": "m", "status": "review", "job": "job-a", "job_id": "1", "problems": ["physical_size_diversity is None"]}
    panel = hf_scoring.detail_panel("f", s, "review", {}, None, "")
    assert "Crystal size diversity has no value" in panel and "physical_size_diversity is None" not in panel
    assert f'/structures/{hf_scoring.row_id("f")}#missing' in panel and "See the 1 affected" in panel
    assert hf_scoring.plain_problem("novelty benchmark is missing") == "novelty benchmark is missing"
    assert "Needs your review" not in hf_scoring.detail_panel("f", s | {"status": "scored", "problems": []}, "scored", {}, None, "")


def manifest(**changes):
    m = {
        "route": "structures",
        "model_name": "M",
        "family": "diffusion",
        "training_set": "mp-20",
        "post_training": "none",
        "rejection_sampling": False,
        "structures_visibility": "anonymous",
        "contact": "a@b.org",
        "attest_raw": True,
        "attest_complete": True,
    }
    return {k: v for k, v in (m | changes).items() if v is not None}


def test_manifest_rules_match_the_submission_form():
    problems = hf_scoring.manifest_problems
    assert problems(manifest()) == []
    assert (
        problems(
            manifest(
                paper_url="https://arxiv.org/abs/1",
                checkpoint_url="https://hf.co/x",
                mlip_in_loop=True,
            )
        )
        == []
    )
    assert problems(manifest(route=None)) == ["route is required"]
    assert problems(manifest(route="script")) == ["recipe_url is required here"]
    assert problems(manifest(route="script", recipe_url="https://github.com/a/b")) == []
    assert problems(manifest(recipe_url="https://github.com/a/b")) == [
        "recipe_url is allowed only with route: script"
    ]
    assert problems(manifest(family="other")) == ["family_note is required here"]
    assert problems(manifest(gpu_hours=3.5)) == ["unknown field 'gpu_hours'"]
    assert problems(manifest(relaxed=True)) == ["unknown field 'relaxed'"]
    assert problems(manifest(model_name=None)) == ["model_name is required"]
    assert problems(manifest(model_name="  ")) == ["model_name has an invalid value"]
    assert problems(manifest(model_name="M" * 25)) == []
    assert problems(manifest(model_name="FieldForge-Pretrain+SFT+RL")) == ["model_name is longer than 25 characters"]
    assert problems(manifest(family="gan")) == ["family has an invalid value"]
    assert problems(manifest(paper_url="javascript:alert(1)")) == ["paper_url has an invalid value"]
    assert problems(manifest(contact="nobody")) == ["contact has an invalid value"]
    assert problems(manifest(n_attempts=10_000)) == ["unknown field 'n_attempts'"]
    assert problems(manifest(training_set="other")) == ["training_set_note is required here"]
    assert problems(manifest(post_training="rl")) == ["post_training_note is required here"]
    assert problems(manifest(rejection_sampling=True)) == ["n_drawn is required here", "rejection_filter is required here"]
    assert problems(manifest(rejection_sampling=True, n_drawn=9_000, rejection_filter="SMACT")) == []
    assert problems(manifest(n_drawn=12_000)) == ["n_drawn is allowed only with rejection_sampling: true"]
    assert problems(manifest(attest_raw=False)) == ["attest_raw must be true"]
    assert problems(manifest(reevaluation_request=True)) == [
        "unknown field 'reevaluation_request'"
    ]
    assert problems(["model_name"]) == ["manifest.yaml must map field names to values"]


def structures_csv(cells):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["id", "structure"])
    writer.writerows([i, cell] for i, cell in enumerate(cells))
    return text.getvalue()


def test_csv_attempts_keep_empty_cells_and_blank_lines(tmp_path):
    text = structures_csv(['{"a": 1}', "", '{"b": 2}']) + "\n"  # A blank line is an attempt too.
    (tmp_path / "structures.csv").write_text(text)
    with gzip.open(tmp_path / "structures.csv.gz", "wt") as f:
        f.write(text)
    expected = [b'{"a": 1}', b"", b'{"b": 2}', b""]
    assert hf_scoring.read_attempts(tmp_path / "structures.csv") == expected
    assert hf_scoring.read_attempts(tmp_path / "structures.csv.gz") == expected
    (tmp_path / "structures.csv").write_text("id,cif\n0,x\n")
    with pytest.raises(ValueError, match="no structure column"):
        hf_scoring.read_attempts(tmp_path / "structures.csv")


def test_an_oversized_attempt_is_refused(tmp_path, monkeypatch):
    archive = tmp_path / "structures.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("a.cif", "four")
    monkeypatch.setattr(hf_scoring, "MAX_ATTEMPT", 3)
    with pytest.raises(ValueError, match="size limits"):
        hf_scoring.read_attempts(archive)


V2_MANIFEST = """\
route: script
recipe_url: https://github.com/lab/recipe
model_name: M
family: diffusion
training_set: other
training_set_note: OMat24
post_training: none
rejection_sampling: false
structures_visibility: anonymous
contact: secret@example.com
attest_raw: true
attest_complete: true
"""


def test_v2_upload_keeps_the_manifest_but_never_the_contact(tmp_path, monkeypatch):
    (tmp_path / "metadata.json").write_text(json.dumps({"username": "u", "timestamp": "t", "email": "secret@example.com"}))
    (tmp_path / "manifest.yaml").write_text(V2_MANIFEST)
    (tmp_path / "structures.csv").write_text(structures_csv(['{"a": 1}', "", '{"b": 2}']))
    monkeypatch.setattr(hf_scoring, "download", lambda folder, name, revision=None: tmp_path / name)
    got = hf_scoring.inspect("f", "structures.csv", "new", v2=True)
    assert (got["protocol"], got["expected"], got["n_cifs"], got["relaxed"]) == ("v2", 10_000, 3, False)
    assert got["model"] == "M" and got["training"] == ["OMat24"] and "content_sha" in got
    assert (
        got["manifest"]["family"] == "diffusion"
        and "secret" not in json.dumps(got)
        and "recipe" not in json.dumps(got)
    )
    assert "structures file must be" in hf_scoring.inspect("f", "data.csv", "new", v2=True)["error"]
    (tmp_path / "manifest.yaml").write_text(V2_MANIFEST.replace("attest_raw: true", "attest_raw: false"))
    refused = hf_scoring.inspect("f", "structures.csv", "new", v2=True)
    assert refused["error"] == "manifest: attest_raw must be true" and "content_sha" not in refused
    rejection = "rejection_sampling: true\nn_drawn: 2\nrejection_filter: SMACT"
    (tmp_path / "manifest.yaml").write_text(V2_MANIFEST.replace("rejection_sampling: false", rejection))
    refused = hf_scoring.inspect("f", "structures.csv", "new", v2=True)
    assert (
        refused["error"] == "manifest: n_drawn is below the 3 attempts in the file"
        and "content_sha" not in refused
    )
    (tmp_path / "manifest.yaml").write_text(V2_MANIFEST)
    monkeypatch.setattr(hf_scoring, "V2_ATTEMPTS", 2)
    refused = hf_scoring.inspect("f", "structures.csv", "new", v2=True)
    assert (
        refused["error"] == "3 attempts, more than the 2 protocol v2 allows"
        and "content_sha" not in refused
    )


def test_v2_runs_are_counted_against_10000_and_kept_apart_from_v1():
    v2 = entry("2026-03-01", "b", relaxed=False) | {"protocol": "v2", "expected": 10_000, "n_cifs": 10_000}
    subs = {
        "v1": entry("2026-01-01", "a", relaxed=False),
        "v2": v2,
        "short": v2
        | {
            "content_sha": "c",
            "timestamp": "2026-02-01",
            "n_cifs": 9_999,
            "n_loaded": 400,
        },
    }
    latest, flags = hf_scoring.flags_for(subs)
    assert latest == {"v1", "v2"}
    assert flags["v1"] == flags["v2"] == []
    assert flags["short"] == [
        "9999 attempts, expected 10000",
        "only 400 of 9999 attempts loaded",
    ]


def test_a_short_v2_file_is_scored_with_its_missing_attempts_failed(
    scoring_workspace, monkeypatch
):
    (scoring_workspace / "structures.csv").write_text(
        structures_csv(['{"a": 1}', '{"b": 2}'])
    )
    attempts = hf_scoring.read_attempts(scoring_workspace / "structures.csv")
    monkeypatch.setattr(
        hf_scoring,
        "download",
        lambda folder, name, revision=None: scoring_workspace / name,
    )
    launched = "Job launched successfully with ID: 1"
    monkeypatch.setattr(
        hf_scoring, "run", lambda *command: launched if "launch" in command else ""
    )
    monkeypatch.setattr(hf_scoring, "V2_ATTEMPTS", 5)
    monkeypatch.setenv("HF_SCORING_COMMIT", "fixture-code")
    content = hf_scoring.attempts_digest(attempts)
    with hf_scoring.state() as current:
        current["submissions"]["f"] = entry("t", content=content) | {
            "protocol": "v2",
            "file": "structures.csv",
            "status": "failed",
        }
    hf_scoring.launch("f")
    job = hf_scoring.load()["submissions"]["f"]["job"]
    written = sorted((hf_scoring.JOBS / job / "cifs").iterdir())
    assert [p.stat().st_size > 0 for p in written] == [True, True, False, False, False]
    assert f"job {hf_scoring.remote_job_path(job)} {hf_scoring.V2_CONFIG}" in (hf_scoring.JOBS / job / f"{job}.sh").read_text()
    assert "not published" in hf_scoring.publish_plan(scored(protocol="v2"), None, True, {})[2]


def po(c=3.35):
    """Simple cubic polonium (Pm-3m, 221); a longer c makes it tetragonal (P4/mmm, 123)."""
    return {"lattice": [[3.35, 0, 0], [0, 3.35, 0], [0, 0, c]], "species": ["Po"], "frac_coords": [[0, 0, 0]]}


def test_relaxation_facts_measure_forces_and_space_group_retention(tmp_path):
    pytest.importorskip("pymatgen")

    def record(forces, mace_c=3.35, uma=True):
        p = {f"forces_{m}": [[force, 0.0, 0.0]] for m, force in zip(hf_scoring.MLIPS, forces)}
        p |= {f"relaxation_rmse_{m}": 0.1 for m in hf_scoring.MLIPS}
        p |= {"relaxed_structure_orb": po(), "relaxed_structure_mace": po(mace_c), "relaxed_structure_uma": po() if uma else None}
        return {"stage": "scored", "input": po(), "properties": p}

    path = tmp_path / "structures.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for r in (record([0.1, 0.5, 0.2], mace_c=3.6), record([0.2, 0.1, 0.1], uma=False), {"stage": "unreadable"}):
            f.write(json.dumps(r) + "\n")
    facts = hf_scoring.relaxation_facts(path)
    orb, mace, uma = (facts[f"sg_retention_{m}"] for m in hf_scoring.MLIPS)
    assert (orb, mace, uma) == (1.0, 0.5, 1.0)
    assert facts["sg_retention"] == pytest.approx(2.5 / 3)
    assert [facts[f"max_force_median_{m}"] for m in hf_scoring.MLIPS] == pytest.approx([0.15, 0.3, 0.15])
    assert facts["rmsd_median_orb"] == 0.1 and facts["looks_prerelaxed"] is True
    with gzip.open(path, "wt") as f:
        f.write(json.dumps(record([5.0, 5.0, 5.0])) + "\n")
    assert hf_scoring.relaxation_facts(path)["looks_prerelaxed"] is False


def test_csv_attempts_read_like_cifs_in_every_view(tmp_path, monkeypatch):
    core = pytest.importorskip("pymatgen.core")
    lattice = core.Lattice.from_parameters(4.0, 5.0, 6.0, 90, 100, 90)
    nacl = core.Structure(lattice, ["Na", "Cl", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0, 0.5]])
    attempt = json.dumps(nacl.as_dict()).encode()
    cif = hf_scoring.attempt_cif(attempt)
    assert hf_scoring.cif_facts(cif) == {"elements": ["Cl", "Na"], "atoms": 3, "formula": "Cl2Na", "volume": pytest.approx(nacl.volume)}
    view = hf_scoring.cif_structure(cif)
    assert len(view["atoms"]) == 3 and view["cell"]["beta"] == pytest.approx(100)
    assert core.Structure.from_str(cif.decode(), fmt="cif").matches(nacl)
    for other in (b"", b"data_x", b'{"lattice": 1}', json.dumps({**nacl.as_dict(), "sites": [{"abc": [0, 0, 0], "species": [{"element": "Na x"}]}]}).encode()):
        assert hf_scoring.attempt_cif(other) == other

    (tmp_path / "structures.csv").write_text(structures_csv([attempt.decode(), "", "", attempt.decode()]))
    monkeypatch.setattr(hf_scoring, "download", lambda folder, name, revision=None: tmp_path / name)
    files = [{"name": "metadata.json", "size": 1}, {"name": "manifest.yaml", "size": 1}, {"name": "structures.csv", "size": 9}]
    (tmp_path / "metadata.json").write_text("{}")
    described = hf_scoring.describe("f", files)
    assert described["structures"]["readable"] == 2 and described["structures"]["exact_repeats"] == 1
    monkeypatch.setattr(hf_scoring, "load", lambda: {"catalog": {"f": described}})
    row = hf_scoring.row_id("f")
    assert hf_scoring.cif_text(row, 3).startswith("data_attempt")
    assert len(json.loads(hf_scoring.atoms_json(row, 0))["atoms"]) == 3
    assert hf_scoring.stored_cif(row, 1) == b"" and hf_scoring.stored_cif(row, 4) is None


def test_a_v2_job_without_its_bundle_goes_to_review(monkeypatch, tmp_path):
    monkeypatch.setattr(hf_scoring, "JOBS", tmp_path)
    (tmp_path / "j").mkdir()

    def rsync(*command):
        name = Path(command[-1]).name
        if name == hf_scoring.BUNDLE:
            raise RuntimeError("connection reset")
        Path(command[-1]).write_text(json.dumps({"problems": []}) if name == "scores.json" else "{}")
        return ""

    monkeypatch.setattr(hf_scoring, "run", rsync)
    assert hf_scoring.finished({"job": "j"}, "CD")["status"] == "scored"
    update = hf_scoring.finished({"job": "j", "protocol": "v2"}, "CD")
    assert update["status"] == "review" and "bundle is missing structures.parquet" in update["problems"][0]
