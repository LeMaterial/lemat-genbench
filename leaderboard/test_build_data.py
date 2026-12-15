import json

import build_data
import pandas as pd
import pytest
from build_data import build_v2_run, drift, prototype


def test_board_builds_without_operator_inputs(monkeypatch, tmp_path):
    for name in ("MODELS", "COMPUTE", "TRAINING_SETS"):
        monkeypatch.setattr(build_data, name, tmp_path / f"{name.lower()}.json")
    v2_fields = {
        ("stability_stable_count",): "relaxed_stable",
        ("stability_metastable_count",): "relaxed_metastable",
        ("raw_sun_count",): "relaxed_sun",
        ("raw_msun_count",): "relaxed_msun",
        ("raw_sun_count", "raw_msun_count"): "relaxed_sun_msun",
    }
    v2 = {
        "columns": [
            {"keys": list(keys), "relaxed": {"key": field, "models": {}}}
            for keys, field in v2_fields.items()
        ],
        "provisional_note": "",
        "submissions": [{
            "n_attempts": 10_000,
            "model_name": "Fixture",
            "sample_source": "sampled_pretrained",
            "training_set": "mp-20",
            "structures_visibility": "anonymous",
            "run_name": "fixture",
            "raw_sun_count": 1,
            "raw_msun_count": 1,
            "relaxed_stable": 0.0001,
            "relaxed_metastable": 0.0002,
            "relaxed_sun": 0.0001,
            "relaxed_msun": 0.0001,
        }],
    }

    snapshot = build_data.board([], v2, "fixture")

    assert snapshot["training_sets"] == {}
    [run] = snapshot["runs"]
    assert run["compute"] is None
    assert run["structures"] == {"visibility": "anonymous"}
    assert run["modes"]["relaxed"]["counts"]["sun"] == pytest.approx(1)


@pytest.mark.parametrize("seconds, speed", [(0, 1), (3600, 0.5), (None, None)])  # 3600 s per 1000 is 10 GPU-hours per 10k
def test_speed_grade_halves_at_the_anchor(monkeypatch, tmp_path, seconds, speed):
    monkeypatch.setattr(build_data, "COMPUTE", tmp_path / "compute.json")
    run = build_v2_run({
        "n_attempts": 10_000, "model_name": "Fixture", "sample_source": "sampled_pretrained", "training_set": "mp-20",
        "structures_visibility": "anonymous", "run_name": "fixture", "raw_sun_count": 1000, "raw_msun_count": 1000,
        "gpu_seconds_per_1000": seconds,
    }, {}, {}, {})
    values = run["modes"]["raw"]["values"]
    assert values["grade_speed"] == speed


@pytest.mark.parametrize("curated_checkpoint", [None, "https://example.com/fixture/older-weights"])
def test_v2_prefers_submitted_checkpoint_url(monkeypatch, tmp_path, curated_checkpoint):
    monkeypatch.setattr(build_data, "COMPUTE", tmp_path / "compute.json")
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_own_model",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "fixture",
        "checkpoint_url": "https://example.com/fixture/weights",
        "raw_sun_count": 1,
        "raw_msun_count": 1,
    }
    models = {"Fixture": {"checkpoint": curated_checkpoint}}

    run = build_v2_run(sub, models, {}, {})

    assert run["checkpoint"] == sub["checkpoint_url"]
    assert run["tier"] == "reproduced"


@pytest.mark.parametrize("uma", [None, float("nan"), 0.0])
def test_v2_records_frechet_coverage(uma, monkeypatch, tmp_path):
    monkeypatch.setattr(build_data, "COMPUTE", tmp_path / "compute.json")
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_own_model",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "fixture",
        "raw_sun_count": 1,
        "raw_msun_count": 1,
        "distribution_frechet_distance_orb": 1.0,
        "distribution_frechet_distance_mace": 1.0,
        "distribution_frechet_distance_uma": uma,
    }

    run = build_v2_run(sub, {}, {}, {})

    assert run["fid_complete"] is (uma == 0.0)
    assert ("FID averages ORB and MACE only" in (run["notes"] or "")) is (uma != 0.0)


@pytest.mark.parametrize(
    "cell",
    [
        (None, None, None),
        (float("nan"), float("nan"), ["Li"]),
        ([3, 0, 0, 0, 3, 0, 0, 0, 3], float("nan"), ["Li"]),
    ],
)
def test_missing_geometry_has_no_prototype(cell):
    assert prototype(cell) == ""


def test_drift_takes_credit_from_discoveries_in_overfilled_bins():
    train = {
        "space_group": [0] * 224 + [1000] + [0] * 5,
        "n_elements": [0, 1000],
        "elements": {"Na": 1000, "Cl": 1000},
    }

    def run(relaxed_group, formula, found=True):
        flags = {
            f"{k}_{m}": [found] * 50
            for k in ("relaxed_sun", "relaxed_msun")
            for m in build_data.ENERGY_MODELS
        }
        groups = {
            f"relaxed_space_group_number_symprec0p1_{m}": [relaxed_group] * 50
            for m in build_data.ENERGY_MODELS
        }
        df = pd.DataFrame(
            {
                "reduced_formula": [formula] * 50,
                "space_group_number_symprec0p1": [225] * 50,
                "raw_sun": [found] * 50,
                "raw_msun": [False] * 50,
                **flags,
                **groups,
            }
        )
        return drift(df, train)

    keys = ("drift_space_group", "drift_arity", "drift_elements")
    assert run(225, "NaCl") == {
        mode: {**dict.fromkeys(keys, 0.0), **{f"{k}_left": 100.0 for k in keys}}
        for mode in ("raw", "relaxed")
    }
    moved = run(1, "NaFeO2")
    # An empty training bin has a band of 2 sqrt(1/50 * 1/50) = 0.04 at 50 structures, so a discovery there keeps 4%
    assert moved["relaxed"] == {
        "drift_space_group": -96.0,
        "drift_space_group_left": 4.0,
        "drift_arity": -96.0,
        "drift_arity_left": 4.0,
        "drift_elements": -58.7,
        "drift_elements_left": 41.33,
    }
    assert moved["raw"]["drift_space_group"] == 0.0
    assert run(1, "NaFeO2", found=False)["relaxed"]["drift_space_group"] is None


def test_novel_chemistry_takes_out_swaps_then_repeats_then_relaxation():
    df = pd.DataFrame(
        {
            "raw_sun": [True, True, False, False, False, False],
            "raw_msun": [False, False, True, True, True, False],
        }
    )
    # Attempt 0 is a swap, 1 and 2 share a prototype, and 3 loses its novelty on two of three relaxations
    terms = {
        "lost": [0, 0, 0, 2 / 3, 0, 0],
        "views": {
            "raw": {
                "swaps": [0],
                "types": {"1": 1, "2": 1, "3": 3, "4": 4},
                "rediscoveries": [5],
            }
        },
    }

    out = build_data.novel_chemistry(df, terms)

    assert out == {
        "raw": {
            "chem_swaps": -20.0,
            "chem_swaps_left": 66.67,
            "chem_repeats": -20.0,
            "chem_repeats_left": 50.0,
            "chem_relaxation": -13.3,
            "chem_relaxation_left": 38.89,
            "novel_chemistry": 38.89,
            "novel_chemistry_drop": -53.3,
            "rediscoveries": 16.67,
        }
    }


def test_valid_cell_has_a_prototype():
    assert prototype(([3, 0, 0, 0, 3, 0, 0, 0, 3], [0, 0, 0], ["Li"])) == "221:a"


@pytest.mark.parametrize(
    ("disclosed", "peak", "lower_bound"),
    [
        ({}, 12, True),
        ({"peak_vram_gb": 17}, 17, False),
        ({"peak_vram_gb": 17, "peak_vram_lower_bound": True}, 17, True),
    ],
)
def test_peak_memory_bound_follows_its_measurement(
    tmp_path, monkeypatch, disclosed, peak, lower_bound
):
    source = tmp_path / "compute.json"
    source.write_text(json.dumps({"fixture": {"peak_vram_gb": 12, "peak_vram_lower_bound": True}}))
    monkeypatch.setattr(build_data, "COMPUTE", source)
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_pretrained",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "fixture",
        "raw_sun_count": 1,
        "raw_msun_count": 1,
        **disclosed,
    }

    compute = build_v2_run(sub, {}, {}, {})["compute"]

    assert compute["peak_vram_gb"] == peak
    assert compute.get("peak_vram_lower_bound", False) is lower_bound


def test_compute_json_overrides_timing_with_unified_gpu(tmp_path, monkeypatch):
    source = tmp_path / "compute.json"
    source.write_text(json.dumps({
        "fixture": {
            "gpu": "NVIDIA L4",
            "gpu_seconds_per_1000": 360.0,
            "precision": "mixed",
            "batch_size": 480,
            "peak_vram_gb": 1.14,
        }
    }))
    monkeypatch.setattr(build_data, "COMPUTE", source)
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_pretrained",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "fixture",
        "raw_sun_count": 1000,
        "raw_msun_count": 1000,
        "gpu_seconds_per_1000": 9999.0,
        "timing_gpu": "NVIDIA RTX 6000 Ada",
        "timing_precision": "fp32",
    }

    run = build_v2_run(sub, {}, {}, {})

    assert run["compute"] == {
        "gpu": "NVIDIA L4",
        "gpu_hours": 1.0,
        "precision": "mixed",
        "batch_size": 480,
        "peak_vram_gb": 1.14,
    }
    values = run["modes"]["raw"]["values"]
    assert values["gpu_hours"] == 1.0
    assert values["batch"] == 480
    assert values["peak_vram"] == 1.14
    assert values["gb_hours"] == 1.14
    assert values["grade_speed"] == pytest.approx(10 / 11, rel=1e-5)
