"""Composition and Symmetry drift, as the board shows it."""

import pandas as pd

from lemat_genbench.v2.drift import band_tabs, training_sets, waterfall

MODELS = ("orb", "mace", "uma")


def test_band_tabs_take_credit_from_discoveries_in_overfilled_bins():
    train = {
        "space_group": [0] * 224 + [1000] + [0] * 5,
        "n_elements": [0, 1000],
        "elements": {"Na": 1000, "Cl": 1000},
    }

    def run(relaxed_group, formula, found=True, models=MODELS, invalid=0):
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
                    for m in MODELS
                    for k, v in (
                        ("relaxed_valid", True),
                        ("relaxed_sun", found and m in models),
                        ("relaxed_msun", False),
                    )
                },
                **{
                    f"relaxed_space_group_number_symprec0p1_{m}": pad(relaxed_group, 1)
                    for m in MODELS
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
    out = waterfall([(3, {"a": 2, "b": 1})], 100, "s")

    assert (out["a"], out["b"], out["s_drop"]) == (-33.3, -33.4, -66.7)
    assert waterfall([(3, {"a": 3})], 100, "s")["s_drop"] == 0.0


def test_training_sets_ship_the_counts_drift_reads():
    sets = training_sets()
    assert {"mp-20", "alex-mp-20", "lemat-bulk"} <= set(sets)
    for counts in sets.values():
        assert len(counts["space_group"]) == 230 and sum(counts["n_elements"]) == counts["n"]
        assert sum(counts["space_group"]) <= counts["n"] and counts["elements"]["O"] < counts["n"]
