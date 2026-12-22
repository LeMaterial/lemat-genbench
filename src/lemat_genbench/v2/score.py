"""Protocol v2 scores of one run from its per-attempt benchmark records.

``score`` takes the records that ``scripts/run_benchmarks.py --live-records`` writes (one per attempt, in
attempt order) and returns the board's per-attempt table, the counts and rankings of ``summary.json`` and the
sample-size curves. Every structure comparison uses ``same_material`` (the ordinary matcher, then MatterGen's
disorder rule):

- Raw view: the submitted structures. Novel when the scorer's novelty check passed and no LeMat-Bulk entry of
  the same formula matches once interchangeable elements share their sites.
- Relaxed views: each energy model's endpoint, kept only when every model relaxed the attempt (``views.reason``).
  Novel when the submitted structure and the endpoint both are.
- Rankings, in % of attempts: SUN + mSUN, then the same after one stricter rule. Raw hits count only when they
  stay novel after relaxation. Unique prototypes describe a run and never drop a hit.
- With a ``CrossIndex`` (``cross``), two rules on novelty and uniqueness:
  - SF-SUN, substitution-free SUN (``substitution``): a hit made from a known crystal by swapping elements within a
    column of the periodic table, or among the rare earths, is not new, nor is one made that way from a hit kept
    before it.
  - ×-SUN (MatterGen2, Appendix C.2): chemical subsystems and supersystems are compared too, with interchangeable
    elements merged.
"""

import math

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from lemat_genbench.v2.cross import cross_matches, cross_unique
from lemat_genbench.v2.matching import known_matches, matching_pairs
from lemat_genbench.v2.prototypes import unique_prototypes
from lemat_genbench.v2.rankings import credited, drift_rate, rule_rate, symmetry_rate
from lemat_genbench.v2.repetition import earlier_matches, uniqueness_curve
from lemat_genbench.v2.substitution import substitution_matches, substitution_unique
from lemat_genbench.v2.views import (
    MAX_VOLUME_PER_ATOM,
    MIN_E_HULL,
    earlier_match,
    raw_view,
    reason,
    relaxed_view,
    unique_among,
)

MODELS = ("orb", "mace", "uma")
STATUS = {"unreadable": "parse_failed", "validity_failed": "invalid", "invalid": "invalid", "dropped": "preprocess_failed", "scored": "scored"}
CHECKS = {"charge_valid": "charge_neutral", "distance_valid": "min_distance_ok", "plausibility_valid": "physically_plausible"}
CURVE_POINTS = 60


def structure(cell):
    """The cell as a neutral Structure: oxidation states would keep the matcher from comparing it with references."""
    if not cell:
        return None
    s = Structure(cell["lattice"], cell["species"], cell["frac_coords"])
    s.remove_oxidation_states()
    return s


def space_group(s, symprec):
    try:
        return SpacegroupAnalyzer(s, symprec=symprec).get_space_group_number()
    except Exception:  # noqa: BLE001 - spglib fails on some structures
        return None


def only(structures, mask):
    return [s if ok else None for s, ok in zip(structures, mask)]


def reference(indices):
    """Attempt indices as a nullable integer column, missing where there is none (-1)."""
    return pd.array([i if i >= 0 else None for i in indices], dtype="Int64")


def novel_among(structures, mask, index, jobs):
    """Novel unless a LeMat-Bulk entry is the ``same_material``, and that entry's ``immutable_id`` (else None);
    only the structures in ``mask`` are checked."""
    known = known_matches(only(structures, mask), index, jobs)
    return np.array([ok and k is None for ok, k in zip(mask, known)]), known


def curves(pairs, members, novel, n):
    """Expected unique, novel, and unique and novel shares of k attempts drawn at random, for k on a log grid.

    These are exact expectations, so each band (``lo``, ``hi``) is the mean itself.
    """
    grid = sorted({int(round(x)) for x in np.geomspace(min(100, n), n, CURVE_POINTS)})
    before = earlier_matches(n, [(i, j) for i, j in pairs if members[i] and members[j]])
    means = {
        "unique": uniqueness_curve(before, grid, members).tolist(),
        "novel": [float((members & novel).sum()) / n] * len(grid),
        "un": uniqueness_curve(before, grid, members & novel).tolist(),
    }
    return grid, {k: {"mean": v, "lo": v, "hi": v} for k, v in means.items()}


def credit_order(submitted, energies, members):
    """Members taken as MatterGen2 does for uniqueness: the fewest elements first, then the lowest energy above hull,
    then the attempt order."""
    arity = [len(s.composition.element_composition) if s is not None else 0 for s in submitted]
    return sorted(np.flatnonzero(members), key=lambda i: (arity[i], energies[i], i))


def cross_rate(cross, hits, submitted, ends, e, energy, anyhit, cols, rankings, n, jobs):
    """×-SUN as in MatterGen2: each model's credited hits whose submitted cell and endpoint match no LeMat-Bulk entry
    across systems, and that match no hit kept before them (``credit_order``). Adds the columns and the
    ``sun_msun_cross`` ranking.

    Flags per model (``relaxed_cross_known_{m}``) hold the submitted cell's verdict or the endpoint's, as the
    rankings use them; the entry matched is ``relaxed_cross_known_as_{m}`` for the endpoint, else ``cross_known_as``.
    ``xsun_unresolved`` counts the comparisons of each attempt that raised and were taken as no match."""
    found, unresolved = cross_matches(only(submitted, anyhit), cross, jobs)
    known = {"raw": np.array([k is not None for k in found])}
    cols.update(cross_known=known["raw"], cross_known_as=found)
    for m in MODELS:
        either = hits["raw"][m] | hits["relaxed"][m]
        on_end, failed = cross_matches(only(ends[m], either), cross, jobs)
        unresolved = unresolved + failed
        known[m] = known["raw"] | np.array([k is not None for k in on_end])
        cols.update({f"relaxed_cross_known_{m}": known[m], f"relaxed_cross_known_as_{m}": on_end})
    for mode in ("raw", "relaxed"):
        kept = {}
        for m, h in hits[mode].items():
            cells, energies = (submitted, e) if mode == "raw" else (ends[m], energy[m])
            members = h & ~known[m]
            kept[m], kept_by, failed = cross_unique(only(cells, members), credit_order(submitted, energies, members), jobs)
            unresolved = unresolved + failed
            cols.update({f"{mode}_xsun_{m}": kept[m], f"{mode}_xsun_duplicate_of_{m}": reference(kept_by)})
        rankings[mode]["sun_msun_cross"] = rule_rate(hits[mode], kept, n)
    cols["xsun_unresolved"] = unresolved


def substitution_free_rate(cross, hits, submitted, ends, e, energy, anyhit, cols, rankings, n, jobs):
    """SF-SUN: each model's credited hits whose submitted cell, or else endpoint, is a substitution of no LeMat-Bulk
    entry (``substitution``), and that are a substitution of no hit kept before them (``credit_order``). Adds the
    columns, the ``sun_msun_sf`` ranking and ``sf_shuffles``, the % of the kept hits that match a LeMat-Bulk entry or
    an earlier kept hit once columns trade sites or similar columns are merged.

    ``substitution_of`` names the entry for the submitted cell (``relaxed_substitution_of_{m}`` for an endpoint,
    checked only when the cell has none); per model the flag ``relaxed_substitution_{m}`` holds either verdict and
    ``{mode}_sf_shuffle_{m}`` marks the kept hits counted in ``sf_shuffles``. ``sf_unresolved`` counts the comparisons
    of each attempt that failed or timed out and were taken as no match."""
    def split(found):
        return [f.get("swap") for f in found], np.array(["swap" in f for f in found]), np.array([bool(f) for f in found])

    found, unresolved = substitution_matches(only(submitted, anyhit), cross, jobs)
    of, on_cell, cell_alike = split(found)
    cols.update(substitution=on_cell, substitution_of=of)
    known, alike = {}, {}
    for m in MODELS:
        found, failed = substitution_matches(only(ends[m], (hits["raw"][m] | hits["relaxed"][m]) & ~on_cell), cross, jobs)
        unresolved = unresolved + failed
        of, on_end, end_alike = split(found)
        known[m], alike[m] = on_cell | on_end, cell_alike | end_alike
        cols.update({f"relaxed_substitution_{m}": known[m], f"relaxed_substitution_of_{m}": of})
    for mode in ("raw", "relaxed"):
        kept, shares = {}, []
        for m, h in hits[mode].items():
            cells, energies = (submitted, e) if mode == "raw" else (ends[m], energy[m])
            members = h & ~known[m]
            order = credit_order(submitted, energies, members)
            kept[m], kept_by, levels, failed = substitution_unique(only(cells, members), order, jobs)
            unresolved = unresolved + failed
            shuffle = kept[m] & (alike[m] | np.array([bool(x) for x in levels]))
            if kept[m].any():
                shares.append(100 * float(shuffle.sum() / kept[m].sum()))
            cols.update({f"{mode}_sf_sun_{m}": kept[m], f"{mode}_sf_duplicate_of_{m}": reference(kept_by),
                         f"{mode}_sf_shuffle_{m}": shuffle})
        rankings[mode]["sun_msun_sf"] = rule_rate(hits[mode], kept, n)
        rankings[mode]["sf_shuffles"] = float(np.mean(shares)) if shares else None
    cols["sf_unresolved"] = unresolved


def score(records, config, index, validity, jobs=1, training=None, cross=None):
    """Per-attempt table, summary counts and rankings, and sample-size curves of one run.

    ``index`` is the LeMat-Bulk ``ReferenceIndex``; ``validity(structures)`` gives the endpoints' validity flags.
    ``training`` (counts over the model's training set: ``n``, ``elements``, ``n_elements`` and ``space_group`` at
    0.1 Å) enables drift and symmetry. ``cross`` (a ``cross.CrossIndex`` over the same references) enables SF-SUN and ×-SUN.
    """
    n = len(records)
    if not n:
        raise ValueError("no attempts to score")
    status = [STATUS[r["stage"]] for r in records]
    props = [r.get("properties") or {} for r in records]
    scored = np.array([s == "scored" for s in status])
    submitted = [structure(r.get("input")) for r in records]
    num = lambda key: np.array([np.nan if p.get(key) is None or not ok else p[key] for p, ok in zip(props, scored)], float)  # noqa: E731
    e = num("e_above_hull_mean")

    # Raw view: the submitted structures.
    sparse = np.array([s is not None and s.volume / len(s) > MAX_VOLUME_PER_ATOM for s in submitted])
    raw_reason = np.where(sparse, "too sparse", np.where(e < MIN_E_HULL, "energy implausibly low", None))
    scorer_novel = np.array([ok and r["metrics"].get("novelty.novelty.novelty") == 1.0 for ok, r in zip(scored, records)])
    # Every scored cell is matched, so the ones the scorer found known also name their entry.
    novel, known_as = novel_among(submitted, scored, index, jobs)
    novel &= scorer_novel
    pairs = {"raw": matching_pairs(only(submitted, scored), jobs=jobs)}
    raw = raw_view(e, novel, raw_reason == None, pairs["raw"])  # noqa: E711 - elementwise
    stable, metastable = e <= 0, (e > 0) & (e <= 0.1)
    alone = {w: unique_among(inside, pairs["raw"]) for w, inside in (("stable", stable), ("metastable", metastable))}
    cols = {
        "attempt_index": np.arange(n), "source": [r["source"] for r in records], "status": status,
        "status_reason": [
            "could not be read" if s == "parse_failed"
            else f"failed {', '.join(name for key, name in CHECKS.items() if p.get(key) is False) or 'the validity check'}" if s == "invalid"
            else f"dropped by the {r.get('dropped_by') or 'scoring'} preprocessor" if s == "preprocess_failed" else None
            for s, p, r in zip(status, props, records)
        ],
        "raw_reason": np.where(scored, raw_reason, None),
        "reduced_formula": [s and s.composition.reduced_formula for s in submitted], "n_sites": [s and len(s) for s in submitted],
        "space_group_number": [s and space_group(s, 0.01) for s in submitted],
        "space_group_number_symprec0p1": [s and space_group(s, 0.1) for s in submitted],
        "valid": [bool(p.get("overall_valid")) for p in props], **{name: [p.get(key) for p in props] for key, name in CHECKS.items()},
        **{f"e_above_hull_{k}": num(f"e_above_hull_{k}") for k in ("mean", "std", *MODELS)},
        **{f"formation_energy_{k}": num(f"formation_energy_{k}") for k in ("mean", *MODELS)},
        **{f"relaxation_rmse_{m}": num(f"relaxation_rmse_{m}") for m in MODELS},
        "lattice": [s and s.lattice.matrix.flatten().tolist() for s in submitted],
        "species": [s and [x.symbol for x in s.species] for s in submitted],
        "frac_coords": [s and s.frac_coords.flatten().tolist() for s in submitted],
        "unique": unique_among(scored, pairs["raw"], keep="last"), "novel": novel, "known_as": known_as,
        "scorer_novelty": [r["metrics"].get("novelty.novelty.novelty") if ok else None for ok, r in zip(scored, records)],
        # The earlier attempt raw SUN/mSUN uniqueness drops it for (keep="first"); the legacy ``unique`` keeps the last.
        "raw_duplicate_of": reference(earlier_match(np.isfinite(e), pairs["raw"])),
        "sun": alone["stable"] & novel, "msun": alone["metastable"] & novel,
        "raw_sun": raw["sun"], "raw_msun": raw["msun"], "raw_metasun": raw["sun"] | raw["msun"],
    }
    counts = {
        "n_attempts": n, "n_parsed": sum(s != "parse_failed" for s in status), "n_valid": int(sum(cols["valid"])),
        **{f"n_{s}": status.count(s) for s in STATUS.values()},
        **{f"validity_{k}_count": sum(bool(p.get(key)) for p in props)
           for k, key in (("charge_neutral", "charge_valid"), ("min_distance", "distance_valid"), ("plausibility", "plausibility_valid"))},
        "uniqueness_count": int(cols["unique"].sum()), "novelty_count": int(novel.sum()),
        "stability_stable_count": int(stable.sum()), "sun_metastable_count": int(metastable.sum()),
        "sun_unique_in_stable_count": int(alone["stable"].sum()), "sun_unique_in_metastable_count": int(alone["metastable"].sum()),
        **{f"{k}_count": int(cols[k].sum()) for k in ("sun", "msun", "raw_sun", "raw_msun")},
    }

    # Relaxed views: each energy model's endpoint.
    steps_cap = config["preprocessor_config"]["relaxation_config"]["steps"]
    ends = {m: [structure(p.get(f"relaxed_structure_{m}")) if ok else None for p, ok in zip(props, scored)] for m in MODELS}
    energy = {m: num(f"relaxed_e_above_hull_{m}") for m in MODELS}
    complete = np.logical_and.reduce([np.array([s is not None for s in ends[m]]) & np.isfinite(energy[m]) for m in MODELS])
    views = {}
    for m in MODELS:
        steps = num(f"relaxation_steps_{m}")
        converged = [p.get(f"relaxation_converged_{m}", s < steps_cap) for p, s in zip(props, steps)]
        rmsd = num(f"relaxation_rmse_{m}")

        def why(i, endpoint_valid=True):
            end, sub = ends[m][i], submitted[i]
            return reason(
                submitted_valid=cols["valid"][i], dropped=status[i] == "preprocess_failed", complete=bool(complete[i]),
                rmsd=rmsd[i], volume_ratio=end.volume / sub.volume if end and sub else None, converged=converged[i],
                endpoint_valid=endpoint_valid, volume_per_atom=end.volume / len(end) if end else None, energy=energy[m][i],
            )

        reasons = [why(i) for i in range(n)]
        check = [i for i, r in enumerate(reasons) if r in (None, "too sparse", "energy implausibly low")]
        for i, ok in zip(check, validity([ends[m][i] for i in check])):
            reasons[i] = why(i, bool(ok))
        valid = np.array([r in (None, "too sparse", "energy implausibly low") for r in reasons])
        pairs[m] = matching_pairs(only(ends[m], valid), jobs=jobs)
        end_novel, end_known = novel_among(ends[m], valid & novel, index, jobs)
        views[m] = relaxed_view(energy[m], reasons, novel, end_novel, pairs[m])
        views[m]["metasun"] = views[m]["sun"] | views[m]["msun"]
        cols.update({
            f"relaxation_steps_{m}": steps, f"relaxation_converged_{m}": np.where(np.isfinite(steps), converged, None),
            f"relaxed_e_above_hull_{m}": energy[m], f"relaxed_formation_energy_{m}": num(f"relaxed_formation_energy_{m}"),
            f"relaxed_reason_{m}": reasons, **{f"relaxed_{k}_{m}": v for k, v in views[m].items()},
            f"relaxed_known_as_{m}": end_known, f"relaxed_duplicate_of_{m}": reference(earlier_match(valid, pairs[m])),
            f"relaxed_lattice_{m}": [s and s.lattice.matrix.flatten().tolist() for s in ends[m]],
            f"relaxed_frac_coords_{m}": [s and s.frac_coords.flatten().tolist() for s in ends[m]],
            f"relaxed_space_group_number_{m}": [space_group(s, 0.01) if ok else None for s, ok in zip(ends[m], valid)],
            f"relaxed_space_group_number_symprec0p1_{m}": [space_group(s, 0.1) if ok else None for s, ok in zip(ends[m], valid)],
        })
        for k, key in (("valid", "validity"), ("stable", "stability_stable"), ("metastable", "stability_metastable"),
                       ("unique", "uniqueness"), ("novel", "novelty"), ("sun", "sun"), ("msun", "msun"), ("metasun", "metasun")):
            counts[f"relaxed_{key}_count_{m}"] = int(views[m][k].sum())
        for r in ("not relaxed", "incomplete", "relaxation failed", "step cap", "invalid endpoint", "too sparse", "energy implausibly low"):
            counts[f"relaxed_{r.replace(' ', '_').replace('energy_implausibly_low', 'energy_implausible')}_count_{m}"] = reasons.count(r)
    for k in ("valid", "stable", "metastable", "unique", "novel", "sun", "msun", "metasun"):
        cols[f"relaxed_{k}_fraction"] = np.mean([views[m][k] for m in MODELS], axis=0)
    counts["relaxed_n_complete"] = int(complete.sum())

    # Rankings: SUN + mSUN, then after one stricter rule. Raw SUN + mSUN counts the submitted cells alone; the raw
    # rule tabs also drop structures whose novelty a model's relaxation loses.
    hits = {mode: credited(raw, views, mode) for mode in ("raw", "relaxed")}
    rankings = {"raw": {"sun_msun": 100 * float((raw["sun"] | raw["msun"]).sum()) / n},
                "relaxed": {"sun_msun": rule_rate(hits["relaxed"], np.ones(n, bool), n)}}
    if training:
        elements = [s and {e.symbol for e in s.composition} for s in submitted]
        groups_at = {"raw": cols["space_group_number_symprec0p1"],
                     "relaxed": {m: cols[f"relaxed_space_group_number_symprec0p1_{m}"] for m in MODELS}}
        for mode, h in hits.items():
            rankings[mode]["sun_msun_drift"] = drift_rate(h, elements, training, n)
            rankings[mode]["sun_msun_symmetry"] = symmetry_rate(h, groups_at[mode], training, n)
    anyhit = np.logical_or.reduce([h for mode in hits.values() for h in mode.values()])
    if cross is not None:
        cross_rate(cross, hits, submitted, ends, e, energy, anyhit, cols, rankings, n, jobs)
        substitution_free_rate(cross, hits, submitted, ends, e, energy, anyhit, cols, rankings, n, jobs)
    # Unique prototypes: descriptive, as sharing a prototype can still be new chemistry.
    runs = [(mode, only(submitted if mode == "raw" else ends[m], h)) for mode, per_model in hits.items() for m, h in per_model.items()]
    found = unique_prototypes([[s for s in cells if s is not None] for _, cells in runs], jobs)
    for mode in hits:
        rankings[mode]["sun_msun_prototypes"] = 100 * float(np.mean([f for f, (at, _) in zip(found, runs) if at == mode])) / n
    counts["rankings"] = rankings

    # Sample-size curves: how uniqueness drops as a run gets bigger.
    grid, raw_curves = curves(pairs["raw"], scored, novel, n)
    geometries = {"raw": raw_curves}
    for m in MODELS:
        geometries[m] = curves(pairs[m], views[m]["valid"], views[m]["novel"], n)[1]
    mean = {k: np.mean([geometries[m][k]["mean"] for m in MODELS], axis=0).tolist() for k in ("unique", "novel", "un")}
    geometries["relaxed_mean"] = {k: {"mean": v, "lo": v, "hi": v} for k, v in mean.items()}
    sample_size = {"version": 2, "n_attempts": n, "grid": grid, "settings": {"method": "exact expectation over random subsets"},
                   "geometries": geometries}
    return pd.DataFrame(cols), counts, sample_size


def relaxed_means(counts, n):
    """Mean over energy models of each relaxed count, as a fraction of attempts."""
    out = {}
    for key in [k.removesuffix("_orb") for k in counts if k.endswith("_orb")]:
        out[key.replace("_count", "_rate") if key.endswith("_count") else key] = (
            sum(counts[f"{key}_{m}"] for m in MODELS) / len(MODELS) / n if n else math.nan
        )
    return out
