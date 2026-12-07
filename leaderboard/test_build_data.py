import json

import build_data
import pytest
from build_data import build_v2_run, prototype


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
