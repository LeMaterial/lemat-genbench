import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import score_submission  # noqa: E402

MANIFEST = {
    "route": "structures", "model_name": "M", "family": "flow", "training_set": "mp-20", "post_training": "none",
    "rejection_sampling": False, "structures_visibility": "public", "contact": "someone@example.org",
    "attest_raw": True, "attest_complete": True,
}


def write(folder, structures, manifest=MANIFEST):
    folder.mkdir(exist_ok=True)
    (folder / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    with open(folder / "structures.csv", "w", newline="") as f:
        csv.writer(f).writerows([["structure"], *([s] for s in structures)])


def test_the_same_command_continues_a_run_and_other_structures_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr("hf_scoring.V2_ATTEMPTS", 4)
    submission, out = tmp_path / "model_a", tmp_path / "out"
    write(submission, ['{"a": 1}', '{"b": 2}'])
    score_submission.prepare(submission, out)
    assert [p.stat().st_size > 0 for p in sorted((out / "cifs").iterdir())] == [True, True, False, False]
    fields = json.loads((out / "submission.json").read_text())
    assert fields["submission_id"] == "model_a" and "contact" not in fields

    (out / "checkpoint").mkdir()  # what a stopped run leaves
    score_submission.prepare(submission, out)
    assert json.loads((out / "submission.json").read_text()) == fields
    write(submission, ['{"a": 1}', '{"c": 3}'])
    with pytest.raises(SystemExit, match="other structures"):
        score_submission.prepare(submission, out)


def test_a_bad_manifest_or_a_used_folder_is_refused(tmp_path):
    submission, out = tmp_path / "model_a", tmp_path / "out"
    write(submission, ["{}"], {**MANIFEST, "family": "gan"})
    with pytest.raises(SystemExit, match="family has an invalid value"):
        score_submission.prepare(submission, out)
    write(submission, ["{}"])
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit, match="not empty"):
        score_submission.prepare(submission, out)
