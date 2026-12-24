import pytest
from test_matching import cscl, make_reference_dataset, rocksalt

from lemat_genbench.fingerprinting.reference_index import ReferenceIndex
from lemat_genbench.v2.drift import band_tabs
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


def run():
    records = [
        scored(rocksalt(), -0.05, True),  # SUN; NaBr in the reference has another anion
        scored(rocksalt(lattice=5.65), -0.04, True),  # the same material as the first
        scored(rocksalt("K"), -0.05, True),  # in the reference, though the scorer called it novel
        scored(cscl("Cs"), 0.05, True, orb_steps=150),  # mSUN, except in ORB, which ran out of steps
        {"source": "", "stage": "invalid", "input": cell(rocksalt()), "properties": {"overall_valid": False, "charge_valid": False}},
        {"source": "", "stage": "unreadable"},
    ]
    for i, r in enumerate(records):
        r["source"] = f"{i:05d}.cif"
    index = ReferenceIndex(make_reference_dataset([("kcl", rocksalt("K")), ("nabr", rocksalt("Na", "Br", 5.97))]))
    return score(records, CONFIG, index, lambda structures: [True] * len(structures))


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


def test_prototypes_describe_every_hit():
    df, counts, _ = run()
    # Rocksalt and CsCl-type hits are two prototypes: ORB credits one hit, MACE and UMA both. Without a cross index
    # neither SF-SUN nor ×-SUN is scored.
    relaxed = counts["rankings"]["relaxed"]
    assert relaxed["sun_msun_prototypes"] == pytest.approx(100 * 5 / 3 / 6)
    assert "sun_msun_sf" not in relaxed and "sun_msun_cross" not in relaxed and "substitution" not in df


def test_drift_reads_the_scored_table():
    # A training set of rocksalt and CsCl-type chlorides holds every hit, so drift takes nothing. One without them
    # takes credit off, less than in a full run since a band is wide over a few structures.
    df, counts, _ = run()
    groups = [g for g in df.space_group_number_symprec0p1 if g == g]
    seen = {"n": 100, "elements": {"Na": 50, "Cs": 50, "Cl": 100}, "n_elements": [0, 100],
            "space_group": [100 * groups.count(g) / len(groups) for g in range(1, 231)]}
    unseen = {"n": 100, "elements": {"Fe": 100}, "n_elements": [100], "space_group": [100] + [0] * 229}
    for mode, v in band_tabs(df, seen).items():
        sun_msun = counts["rankings"][mode]["sun_msun"] if mode == "relaxed" else 100 * 2 / 6
        assert v["composition"] == v["symmetry"] == round(sun_msun, 2)
    for v in band_tabs(df, unseen).values():
        assert v["composition_drop"] < -10 and v["symmetry_drop"] < -10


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
