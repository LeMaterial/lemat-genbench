import numpy as np
import pytest
from test_matching import FAMILIES, cscl, make_reference_dataset, rocksalt

from lemat_genbench.fingerprinting.reference_index import ReferenceIndex
from lemat_genbench.v2.score import score

CONFIG = {"preprocessor_config": {"relaxation_config": {"steps": 150}}}


def cell(s):
    return {"lattice": s.lattice.matrix.tolist(), "species": [x.symbol for x in s.species], "frac_coords": s.frac_coords.tolist()}


def scored(s, e, novel, steps=10, orb_steps=None):
    props = {"overall_valid": True, "e_above_hull_mean": e}
    for m in ("orb", "mace", "uma"):
        n = orb_steps if m == "orb" and orb_steps is not None else steps
        props |= {f"relaxed_structure_{m}": cell(s), f"relaxed_e_above_hull_{m}": e, f"relaxation_steps_{m}": n,
                  f"relaxation_rmse_{m}": 0.01, f"e_above_hull_{m}": e}
    return {"source": "", "stage": "scored", "input": cell(s), "properties": props,
            "metrics": {"novelty.novelty.novelty": 1.0 if novel else 0.0}}


def run(families=None, training=None):
    records = [
        scored(rocksalt(), -0.05, True),  # SUN; an easy swap of the reference NaBr
        scored(rocksalt(lattice=5.65), -0.04, True),  # the same material as the first
        scored(rocksalt("K"), -0.05, True),  # in the reference, though the scorer called it novel
        scored(cscl("Cs"), 0.05, True, orb_steps=150),  # mSUN, except in ORB, which ran out of steps
        {"source": "", "stage": "invalid", "input": cell(rocksalt()), "properties": {"overall_valid": False, "charge_valid": False}},
        {"source": "", "stage": "unreadable"},
    ]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    index = ReferenceIndex(make_reference_dataset([("kcl", rocksalt("K")), ("nabr", rocksalt("Na", "Br", 5.97))]))
    return score(records, CONFIG, index, lambda structures: [True] * len(structures), families, training=training)


def test_raw_and_relaxed_views():
    df, counts, curves = run()
    assert df.status.tolist() == ["scored"] * 4 + ["invalid", "parse_failed"]
    assert df.novel.tolist() == [True, True, False, True, False, False]
    assert df.raw_sun.tolist() == [True, False, False, False, False, False]
    assert df.raw_msun.tolist() == [False, False, False, True, False, False]
    assert counts["uniqueness_count"] == 3 and counts["novelty_count"] == 3
    assert df.relaxed_reason_orb.tolist()[3:] == ["step cap", "not relaxed", "not relaxed"]
    assert df.relaxed_msun_mace.tolist() == [False, False, False, True, False, False]
    assert counts["relaxed_step_cap_count_orb"] == 1 and counts["relaxed_step_cap_count_mace"] == 0
    # ORB credits one hit, MACE and UMA two, out of six attempts; ORB's endpoint is no longer novel either.
    assert counts["rankings"]["relaxed"]["sun_msun"] == pytest.approx(100 * 5 / 3 / 6)
    # Raw SUN + mSUN counts the submitted cells; the raw rule tabs credit only what each model keeps novel.
    assert counts["rankings"]["raw"]["sun_msun"] == pytest.approx(100 * 2 / 6)
    assert curves["grid"][-1] == 6 and curves["geometries"]["raw"]["unique"]["mean"][-1] == pytest.approx(3 / 6)


def test_easy_swaps_and_prototypes():
    df, counts, _ = run(FAMILIES)
    assert df.easy_swap.tolist() == [True, False, False, False, False, False]
    relaxed = counts["rankings"]["relaxed"]
    assert relaxed["sun_msun_new_chemistry"] == pytest.approx(100 * 2 / 3 / 6)
    assert relaxed["sun_msun_distinct_prototypes"] == pytest.approx(100 * 2 / 3 / 6)
    assert np.isnan(df.relaxed_easy_swap_orb.astype(float)).sum() == 0


def test_drift_and_symmetry_bands():
    everything = {"n": 1, "elements": {"Na": 1, "Cl": 1, "Cs": 1}, "n_elements": [0, 1],
                  "space_group": [1 if g in (221, 225) else 0 for g in range(1, 231)]}
    nothing = {"n": 1, "elements": {}, "n_elements": [], "space_group": [0] * 230}
    rankings = run(training=everything)[1]["rankings"]
    for mode in ("raw", "relaxed"):
        assert rankings[mode]["sun_msun_drift"] == pytest.approx(100 * 5 / 3 / 6)
        assert rankings[mode]["sun_msun_symmetry"] == pytest.approx(100 * 5 / 3 / 6)
    # An unseen feature with share p keeps 0.01 / p of a structure. ORB has one hit, MACE and UMA two, which share
    # Cl and two elements but not their space group.
    rankings = run(training=nothing)[1]["rankings"]
    assert rankings["relaxed"]["sun_msun_drift"] == pytest.approx(100 * (0.01 + 0.02 + 0.02) / 3 / 6)
    assert rankings["relaxed"]["sun_msun_symmetry"] == pytest.approx(100 * (0.01 + 0.04 + 0.04) / 3 / 6)


def test_failed_checks_charged_species_and_empty_runs():
    index = ReferenceIndex(make_reference_dataset([("nacl", rocksalt())]))
    charged = scored(rocksalt(), -0.05, True)
    charged["input"]["species"] = [{"Na": "Na+", "Cl": "Cl-"}[x] for x in charged["input"]["species"]]
    records = [{"source": "00000.cif", "stage": "validity_failed"}, {**charged, "source": "00001.cif"}]
    df, counts, _ = score(records, CONFIG, index, lambda structures: [True] * len(structures))
    assert df.status.tolist() == ["invalid", "scored"]
    assert df.novel.tolist() == [False, False]  # the charged cell still matches the neutral reference
    with pytest.raises(ValueError, match="no attempts"):
        score([], CONFIG, index, lambda structures: [])
