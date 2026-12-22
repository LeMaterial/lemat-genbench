import json

import build_data
import pandas as pd
import pytest
from build_data import band_tabs, build_v2_run, prototype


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
    # Each tab ranks by its own headline, and the slider score is gone
    ranks = {v["id"]: v["rank"] for v in snapshot["views"]}
    assert (ranks["overview"], ranks["chemistry"], ranks["composition"]) == ("sun_msun", "sf_sun", "composition")
    assert "score" not in snapshot and "score" not in run["values"] and "se" not in run
    # A Raw-only column is left out under Relaxed, even when the board computes it
    assert {c["key"]: c["relaxed"] for c in snapshot["columns"]}["novelty_lost"] == "none"
    # Every tab opens with one short sentence
    assert all(0 < len(v["description"]) <= 100 for v in snapshot["views"])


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
    # A time the submitter reported, not re-measured, is flagged so the Compute chart keeps it off the front
    assert (run["compute"] or {}).get("measured") is (False if seconds is not None else None)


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


def test_drop_from_2500_counts_repeats_and_fades_under_one_percent(monkeypatch, tmp_path):
    monkeypatch.setattr(build_data, "COMPUTE", tmp_path / "compute.json")
    monkeypatch.setattr(build_data, "SKIPPED", {})
    monkeypatch.setattr(build_data, "TRAINING_SETS", tmp_path / "training_sets.json")
    budgets = [
        {"view": "raw", "at_2500_pct": 20.0, "at_n_pct": 16.0, "n_hits": 2000, "n_attempts": 10_000},
        {"view": "relaxed", "at_2500_pct": 10.0, "at_n_pct": 9.95, "n_hits": 1000.4, "n_attempts": 10_000},
    ]
    hits = list(range(0, 10_000, 5))
    terms = {"n": 10_000, "hits": {"raw": hits}, "lost": [0] * 10_000, "budgets": budgets,
             "views": {v: {"rediscoveries": None} for v in ("raw", "orb", "mace", "uma")}}
    monkeypatch.setattr(build_data, "tab_terms", lambda sid, group: terms)
    pd.DataFrame({"attempt_index": range(10_000)[::-1], "raw_sun": [a % 5 == 0 for a in range(10_000)][::-1],
                  "raw_msun": False}).to_parquet(tmp_path / "structures.parquet")
    sub = {
        "n_attempts": 10_000,
        "model_name": "Fixture",
        "sample_source": "sampled_pretrained",
        "training_set": "mp-20",
        "structures_visibility": "anonymous",
        "run_name": "fixture",
        "raw_sun_count": 1,
        "raw_msun_count": 1,
        "folder": tmp_path,
    }

    modes = build_v2_run(sub, {}, {}, {})["modes"]

    # 400 repeated discoveries take 20% off, 5 repeats take 0.5%, which is faded
    raw, relaxed = modes["raw"]["values"], modes["relaxed"]["values"]
    assert (raw["drop_2500"], raw["drop_2500_repeats"], raw["drop_2500_dim"]) == (-20.0, 400, False)
    assert (relaxed["drop_2500"], relaxed["drop_2500_repeats"], relaxed["drop_2500_dim"]) == (-0.5, 5, True)
    assert raw["novelty_lost"] == 0.0 and build_data.SKIPPED == {}

    # A parquet that is not the package's run gets no package values, and the build says why
    terms["n"] = 9_999
    assert "drop_2500" not in build_v2_run(sub, {}, {}, {})["modes"]["raw"]["values"]
    assert build_data.SKIPPED == {tmp_path.name: "10000 attempts in the parquet, 9999 in the package"}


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


def test_band_tabs_take_credit_from_discoveries_in_overfilled_bins():
    train = {
        "space_group": [0] * 224 + [1000] + [0] * 5,
        "n_elements": [0, 1000],
        "elements": {"Na": 1000, "Cl": 1000},
    }

    def run(relaxed_group, formula, found=True, models=build_data.ENERGY_MODELS, invalid=0):
        def pad(x, y):
            return [x] * 50 + [y] * invalid

        df = pd.DataFrame(
            {
                "reduced_formula": pad(formula, formula),
                "space_group_number_symprec0p1": pad(225, 1),
                "valid": pad(True, False),
                "raw_sun": pad(found, False),
                "raw_msun": pad(False, False),
                **{
                    f"{k}_{m}": pad(v, False)
                    for m in build_data.ENERGY_MODELS
                    for k, v in (
                        ("relaxed_valid", True),
                        ("relaxed_sun", found and m in models),
                        ("relaxed_msun", False),
                    )
                },
                **{
                    f"relaxed_space_group_number_symprec0p1_{m}": pad(relaxed_group, 1)
                    for m in build_data.ENERGY_MODELS
                },
            }
        )
        return band_tabs(df, train)

    keys = ("comp_arity", "comp_elements", "sym_space_group")
    assert run(225, "NaCl")["relaxed"] == {
        **dict.fromkeys(keys, 0.0),
        **{f"{k}_left": 100.0 for k in keys},
        **dict.fromkeys(("composition", "symmetry"), 100.0),
        **dict.fromkeys(("composition_drop", "symmetry_drop"), 0.0),
    }
    moved = run(1, "NaFeO2")
    # An empty bin's band is 2 sqrt(1/50 (1/50 + 1/1000)) = 0.041, so a discovery there keeps 4.1%
    assert moved["relaxed"] == {
        "comp_arity": -95.9,
        "comp_arity_left": 4.1,
        "comp_elements": -2.6,
        "comp_elements_left": 1.48,
        "composition": 1.48,
        "composition_drop": -98.5,
        "sym_space_group": -95.9,
        "sym_space_group_left": 4.1,
        "symmetry": 4.1,
        "symmetry_drop": -95.9,
    }
    assert moved["raw"]["sym_space_group"] == 0.0
    assert run(1, "NaFeO2", found=False)["relaxed"]["sym_space_group"] is None
    # Invalid structures leave the shares alone, only the rate per 100 attempts halves
    padded = run(1, "NaFeO2", invalid=50)["relaxed"]
    assert (padded["sym_space_group"], padded["symmetry"]) == (-95.9, 2.05)
    # Relaxed pools the models, so discoveries under one model of three give a third of the rate
    pooled = run(1, "NaFeO2", models=["orb"])["relaxed"]
    assert (pooled["sym_space_group"], pooled["symmetry"]) == (-95.9, 1.37)


def test_waterfall_steps_add_up_to_the_shown_drop():
    out = build_data.waterfall([(3, {"a": 2, "b": 1})], 100, "s")

    assert (out["a"], out["b"], out["s_drop"]) == (-33.3, -33.4, -66.7)
    assert build_data.waterfall([(3, {"a": 3})], 100, "s")["s_drop"] == 0.0


def test_rediscovered_averages_the_energy_models():
    terms = {"views": {"raw": {"rediscoveries": [5]}, "orb": {"rediscoveries": [1, 2]}, "mace": {"rediscoveries": [1]}, "uma": {"rediscoveries": []}}}

    assert build_data.rediscovered(10, terms) == {"raw": {"rediscoveries": 10.0}, "relaxed": {"rediscoveries": 10.0}}
    terms["views"]["uma"]["rediscoveries"] = None
    assert build_data.rediscovered(10, terms)["relaxed"] == {"rediscoveries": None}


def test_novelty_scores_join_the_run_with_the_share_they_drop(monkeypatch, tmp_path):
    monkeypatch.setattr(build_data, "NOVELTY", tmp_path / "novelty_scores.json")
    build_data.NOVELTY.write_text(json.dumps({"a": {"raw": {"sf_sun": 0.0}, "relaxed": {"sf_sun": 15.0, "x_sun": 5.0}}}))
    modes = {"raw": {"values": {"sun_msun": 0.0}}, "relaxed": {"values": {"sun_msun": 20.0}}}

    build_data.novelty_scores("b", modes)
    assert modes["relaxed"]["values"] == {"sun_msun": 20.0}
    build_data.novelty_scores("a", modes)
    assert modes["raw"]["values"] == {"sun_msun": 0.0, "sf_sun": 0.0}
    assert modes["relaxed"]["values"] == {"sun_msun": 20.0, "sf_sun": 15.0, "x_sun": 5.0, "sf_sun_drop": -25.0}


def test_a_scored_submission_brings_its_own_novelty_scores_and_disclosures(monkeypatch, tmp_path):
    monkeypatch.setattr(build_data, "NOVELTY", tmp_path / "missing.json")
    ranks = {"sun_msun_sf": 0.0149, "sf_shuffles": 25.0, "sun_msun_cross": 0.01, "sun_msun_prototypes": 0.0123}
    run = build_v2_run({
        "n_attempts": 10_000, "submission_id": "s", "run_name": "s", "model_name": "New", "training_set": "mp-20",
        "sample_source": "submitted", "raw": True, "timestamp": "20261222_120000", "folder": tmp_path,
        "family": "flow", "post_training": "rl", "post_training_note": "GRPO",
        "n_drawn": 12_000, "rejection_filter": "valid charges",
        "relaxed_sun": 0.0001, "relaxed_msun": 0.0001, "rankings": {"relaxed": ranks},
    }, {}, {}, {k: {"key": f"relaxed_{k}", "models": {}} for k in ("sun", "msun")})
    values = run["modes"]["relaxed"]["values"]
    assert (values["sf_sun"], values["shuffles"], values["x_sun"], values["structure_types"]) == (0.01, 25.0, 0.01, 0.01)
    assert (run["family"], run["post_training"], run["sampled_by"], run["tier"]) == ("flow", "rl", "submitter", "samples")
    assert run["sampling"] == {"note": None, "raw": True, "n_drawn": 12_000, "rejection_filter": "valid charges"}


def test_novelty_lost_counts_raw_discoveries_once():
    # Attempt 3 loses its novelty on two of three relaxations, attempt 5 is not a discovery
    terms = {"hits": {"raw": [0, 1, 2, 3, 4]}, "lost": [0, 0, 0, 2 / 3, 0, 1]}

    assert build_data.novelty_lost(6, terms) == {"novelty_lost": -11.11, "novelty_lost_drop": -13.3, "novelty_lost_rediscovered": None}
    assert build_data.novelty_lost(6, {"hits": {"raw": []}, "lost": [0] * 6})["novelty_lost"] == 0.0
    # Attempt 3 comes back as a rediscovery for two models, attempt 5 for one but was never a discovery
    terms["views"] = {"orb": {"rediscoveries": [3]}, "mace": {"rediscoveries": [3]}, "uma": {"rediscoveries": [5]}}
    assert build_data.novelty_lost(6, terms)["novelty_lost_rediscovered"] == 11.11


def test_tab_check_finds_a_package_that_is_another_run():
    df = pd.DataFrame({"raw_sun": [True, False, None], "raw_msun": [False, None, True]})
    terms = {"n": 3, "hits": {"raw": [0, 2], "orb": [1]}}

    assert build_data.tab_check(df, terms) is None
    assert build_data.tab_check(df.iloc[:2], terms) == "2 attempts in the parquet, 3 in the package"
    assert build_data.tab_check(df, {**terms, "hits": {"raw": [0]}}) == "raw (m)SUN attempts differ from the package"


def package_set(root, sid):
    for f in build_data.PACKAGE_FILES:
        (root / f.format(sid)).parent.mkdir(parents=True, exist_ok=True)
        (root / f.format(sid)).write_text("x")


def test_tab_terms_reuses_a_cache_only_while_its_inputs_are_unchanged(monkeypatch, tmp_path):
    import sys

    for name, path in {"PACKAGE": "package", "REMATCHED": "rematched", "TABS": "tabs", "SKIPPED": None, "TRAINING_SPLITS": None}.items():
        monkeypatch.setattr(build_data, name, tmp_path / path if path else {})
    assert build_data.tab_terms("a", "Baseline") is None
    assert build_data.SKIPPED == {"a": "no a.parquet, a.duplicate_pairs.parquet, a.csv.gz, a.relaxed_structures.parquet in package"}

    package_set(tmp_path / "package", "a")
    files = [tmp_path / "package" / f.format("a") for f in build_data.PACKAGE_FILES]
    key = {
        "version": build_data.TABS_VERSION,
        "group": "Baseline",
        **{f"{f.parent.name}/{f.name}": [f.stat().st_size, f.stat().st_mtime_ns] for f in files},
    }
    (tmp_path / "tabs").mkdir()
    (tmp_path / "tabs" / "a.json").write_text(json.dumps({"key": key, "n": 1}))
    assert build_data.tab_terms("a", "Baseline") == {"key": key, "n": 1}

    # A changed input, another group or a file from before the key all mean a recompute, here stopped at the import
    monkeypatch.setitem(sys.modules, "lemat_genbench.hacking", None)
    for group, body in (("MP-20", key), ("Baseline", {**key, "version": 1}), ("Baseline", None)):
        (tmp_path / "tabs" / "a.json").write_text(json.dumps({"n": 1} if body is None else {"key": body, "n": 1}))
        with pytest.raises(SystemExit, match="no file in"):
            build_data.tab_terms("a", group)

    monkeypatch.setattr(build_data, "TRAINING_SPLITS", {"MP-20": tmp_path / "mp_20"})
    with pytest.raises(SystemExit, match="train.csv"):
        build_data.tab_terms("a", "MP-20")


def test_sun_msun_joins_the_curves_on_the_same_grid(monkeypatch, tmp_path, capsys):
    for name in ("STATS", "COMPUTE"):
        monkeypatch.setattr(build_data, name, tmp_path / name.lower())
    (tmp_path / "summary.json").write_text("{}")
    curves = {"grid": [100, 200], "geometries": {"raw": {"novel": {"mean": [0.5, 0.4]}}}}
    (tmp_path / "sample_size_curves.json").write_text(json.dumps(curves))
    terms = {"curves": {"grid": [100, 200], "geometries": {"raw": {"sun_msun": {"mean": [0.2, 0.1]}}, "orb": {"sun_msun": {"mean": [0.3, 0.2]}}}}}

    def stats(terms):
        build_data.export_stats(tmp_path, {"id": "r", "run_name": "r"}, terms, [None], {})
        return json.loads(build_data.gzip.decompress((tmp_path / "stats" / "r.json.gz").read_bytes()))["curves"]["geometries"]

    assert stats(terms)["raw"] == {"novel": {"mean": [0.5, 0.4]}, "sun_msun": {"mean": [0.2, 0.1]}}
    assert stats({"curves": {**terms["curves"], "grid": [100, 300]}})["raw"] == curves["geometries"]["raw"]
    assert "its grid differs" in capsys.readouterr().out


def test_valid_cell_has_a_prototype():
    assert prototype(([3, 0, 0, 0, 3, 0, 0, 0, 3], [0, 0, 0], ["Li"])) == "221:a"


def test_diversity_is_vendi_over_valid_structures():
    df = pd.DataFrame({
        "valid": [True, True, False],
        "reduced_formula": ["NaCl", "KCl", "LiF"],
        "space_group_number_symprec0p1": [225, 225, 1],
        "relaxed_space_group_number_symprec0p1_orb": [225, 221, 1],
        "relaxed_space_group_number_symprec0p1_mace": [225, 225, 1],
        "relaxed_space_group_number_symprec0p1_uma": [225, 225, 1],
    })
    v, per_model = build_data.diversity(df)
    # Na, Cl, K, Cl: shares 1/4, 1/2, 1/4, and LiF is not valid
    assert v["raw"]["element"] == v["relaxed"]["element"] == pytest.approx(2.8284, abs=1e-4)
    assert v["raw"]["element_count"] == 1.0
    assert v["raw"]["space_group"] == 1.0
    assert v["relaxed"]["space_group"] == pytest.approx((2 + 1 + 1) / 3, abs=1e-4)
    assert per_model == {"orb": 2.0, "mace": 1.0, "uma": 1.0}


def test_rarefied_vendi_is_fixed_and_leaves_small_sets_whole():
    big = ["a", "b"] * 3_000
    assert build_data.rarefied(big, [True] * len(big)) == build_data.rarefied(big, [True] * len(big))
    assert build_data.rarefied(big, [True] * len(big)) == pytest.approx(2.0, abs=0.01)
    assert build_data.rarefied(["a", "b", "b", "c"], [True, True, True, False]) == build_data.vendi(["a", "b", "b"], [True] * 3)


def test_diversity_skips_missing_values_and_models():
    df = pd.DataFrame({
        "valid": [True, True, None],
        "reduced_formula": ["NaCl", None, ""],
        "space_group_number_symprec0p1": [225, float("nan"), 1],
        "relaxed_space_group_number_symprec0p1_orb": [225, 221, 1],
    })
    v, per_model = build_data.diversity(df)
    # The structure without a formula or space group adds nothing, and the relaxed mean uses the one model present
    assert v["raw"]["element"] == 2.0
    assert v["raw"]["space_group"] == 1.0
    assert v["relaxed"]["space_group"] == 2.0
    assert per_model == {"orb": 2.0}


def test_rarefied_draws_2500_and_drops_inside_each_draw():
    distinct = [str(i) for i in range(6_000)]
    assert build_data.rarefied(distinct, [True] * len(distinct)) == 2500.0
    # Half the structures are P1, so each draw keeps about half of its 2,500
    half = ["1:a"] * 3_000 + distinct[:3_000]
    assert build_data.rarefied(half, [True] * len(half), drop=lambda x: x.startswith("1:")) == pytest.approx(1250, rel=0.05)


def test_cell_size_is_the_same_for_any_cell():
    a = 5.64
    conventional = build_data.cell_size([a, 0, 0, 0, a, 0, 0, 0, a], ["Na"] * 4 + ["Cl"] * 4)
    primitive = build_data.cell_size([0, a / 2, a / 2, a / 2, 0, a / 2, a / 2, a / 2, 0], ["Na", "Cl"])
    assert primitive == pytest.approx(conventional)
    assert conventional[0] == pytest.approx(2.165, abs=0.01)  # rock salt, g/cm3
    assert build_data.cell_size(None, ["Na"]) is None
    assert build_data.cell_size([a, 0, 0, 0, a, 0, 0, 0, a], ["Cf"])[2] is None  # no covalent radius


def test_cell_diversity_from_the_cells(monkeypatch, tmp_path):
    for name in ("TYPES", "PRIMITIVE_SITES", "PRIMITIVE_SITES_CACHE"):
        monkeypatch.setattr(build_data, name, tmp_path / f"{name.lower()}.json.gz")
    cube = [[3, 0, 0, 0, 3, 0, 0, 0, 3], [4, 0, 0, 0, 4, 0, 0, 0, 4], [3, 0, 0, 0, 3, 0, 0, 0, 3]]
    df = pd.DataFrame({
        "valid": [True, True, False], "reduced_formula": ["Li"] * 3, "n_sites": [1] * 3, "species": [["Li"]] * 3,
        "lattice": cube, "frac_coords": [[0, 0, 0]] * 3,
        "relaxed_lattice_orb": [cube[0]] * 3, "relaxed_frac_coords_orb": [[0, 0, 0]] * 3,
    })
    v, per_model = build_data.cell_diversity(df, "r")
    # The two valid cubes differ only in volume, so volume per atom and packing split, density stays in one bin
    assert v["raw"] == {"formula_types": 1.0, "site": 1.0, "prototypes": 1.0, "size": round(5 / 3, 4)}
    assert v["relaxed"] == {"formula_types": 1.0, "site": 1.0, "prototypes": 1.0, "size": 1.0}
    assert per_model == {"prototypes": {"orb": 1.0}, "size": {"orb": 1.0}}


def test_diversity_columns_have_no_better_direction():
    cols = {c["key"]: c for c in build_data.columns({}) if c["group"] == "diversity"}
    assert {k for k, c in cols.items() if c["relaxed"] == "mean"} == {"space_group", "prototypes", "size"}
    assert {c["dir"] for c in cols.values()} == {0}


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
        "measured": True,
        "batch_size": 480,
        "peak_vram_gb": 1.14,
    }
    values = run["modes"]["raw"]["values"]
    assert values["gpu_hours"] == 1.0
    # 2,000 of 10,000 attempts are SUN or mSUN
    assert values["gpu_hours_per_sun"] == 0.5
    assert values["batch"] == 480
    assert values["peak_vram"] == 1.14
    assert values["gb_hours"] == 1.14
    assert values["grade_speed"] == pytest.approx(10 / 11, rel=1e-5)
