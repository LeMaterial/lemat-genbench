import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import score_submission  # noqa: E402
import score_v2  # noqa: E402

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


def test_relaxed_level_uses_the_names_the_board_reads(monkeypatch):
    monkeypatch.setattr(score_v2, "js_distance", lambda structures, groups, config: len(structures) / 10)
    flags = dict.fromkeys(("valid", "unique", "novel", "stable", "metastable", "sun", "msun", "metasun"), [True, False])
    df = pd.DataFrame({"species": [["Na", "Cl"], None]} | {f"relaxed_{key}_{m}": value for m in score_v2.MODELS for key, value in {
        **flags, "e_above_hull": [0.1, 5.0], "formation_energy": [-1.0, 5.0], "space_group_number_symprec0p1": [225, None],
    }.items()})
    found = score_v2.relaxed_level(df, {})
    for suffix in ("", "_orb", "_mace", "_uma"):  # Ratios over both attempts, the rest over the valid one
        assert found[f"relaxed_validity_ratio{suffix}"] == found[f"relaxed_metasun_rate{suffix}"] == 0.5
        assert found[f"relaxed_stability_e_above_hull_mean{suffix}"] == pytest.approx(0.1)
        assert found[f"relaxed_diversity_space_group_coverage_symprec0p1{suffix}"] == pytest.approx(1 / 230)
        assert found[f"relaxed_distribution_js_distance_symprec0p1{suffix}"] == pytest.approx(0.1)
