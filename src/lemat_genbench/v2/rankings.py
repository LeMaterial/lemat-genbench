"""Protocol v2 rankings: SUN + mSUN after one additional rule, in % of attempts."""

import math
from collections import Counter
from collections.abc import Mapping

import numpy as np

BAND_SCALE = 1.5
BAND_FLOOR = 0.01


def _for_model(values, model):
    return values[model] if isinstance(values, Mapping) else values


def _space_group_key(sg):
    if sg is None or (isinstance(sg, (float, np.floating)) and math.isnan(sg)):
        return 0
    return int(sg)


def credited(raw, relaxed, mode):
    """Per-model boolean mask of attempts that count for a ranking.

    In ``"relaxed"`` mode each model credits its own SUN or mSUN attempts.
    In ``"raw"`` mode each model credits raw SUN or mSUN attempts that are also
    novel in that model's relaxed cell (novelty lost on relaxation is not
    credited).
    """
    if mode == "relaxed":
        return {
            m: np.asarray(v["sun"], dtype=bool) | np.asarray(v["msun"], dtype=bool)
            for m, v in relaxed.items()
        }
    if mode == "raw":
        raw_hit = np.asarray(raw["sun"], dtype=bool) | np.asarray(
            raw["msun"], dtype=bool
        )
        return {
            m: raw_hit & np.asarray(v["novel"], dtype=bool) for m, v in relaxed.items()
        }
    raise ValueError(f"mode must be 'relaxed' or 'raw', got {mode!r}")


def within_band(features, known, n):
    """Effective count of credited structures that stay within the reference band.

    ``features`` holds the features present on each credited structure and
    ``known`` holds how many of the ``n`` reference structures have each
    feature. A feature with share ``p`` among credited structures and ``q`` in
    the reference gets weight ``min(1, (1.5 * q + 0.01) / p)``. Each structure
    takes the lowest weight of its features; returns the sum (0.0 when empty).
    """
    sets = [set(fs) for fs in features]
    m = len(sets)
    if m == 0:
        return 0.0
    counts = Counter(f for fs in sets for f in fs)
    weights = {
        f: min(
            1.0,
            (BAND_SCALE * (known.get(f, 0) / n if n > 0 else 0.0) + BAND_FLOOR)
            / (c / m),
        )
        for f, c in counts.items()
    }
    return float(sum(min((weights[f] for f in fs), default=1.0) for fs in sets))


def _band_rate(credited, model_features, known, n_ref, n_attempts):
    if n_attempts < 0:
        raise ValueError("n_attempts must be non-negative")
    if not credited or n_attempts == 0:
        return 0.0
    scale = 100.0 / n_attempts
    scores = [
        within_band(model_features(model, mask), known, n_ref) * scale
        for model, mask in credited.items()
    ]
    return float(sum(scores) / len(scores))


def drift_rate(credited, elements, reference, n_attempts):
    """Mean over models of SUN + mSUN after the composition-drift band (% of attempts).

    Each credited structure carries its distinct elements and its number of
    distinct elements, tagged separately so element names and counts cannot
    collide. ``elements`` is one iterable of element symbols per attempt (or a
    dict mapping model -> per-attempt iterables).
    """
    known = {("el", el): c for el, c in reference["elements"].items()}
    known.update({("n", k): c for k, c in enumerate(reference["n_elements"], 1)})

    def features_for(model, mask):
        els = _for_model(elements, model)
        out = []
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            uniq = set(els[i])
            out.append([("el", el) for el in uniq] + [("n", len(uniq))])
        return out

    return _band_rate(credited, features_for, known, reference["n"], n_attempts)


def symmetry_rate(credited, space_groups, reference, n_attempts):
    """Mean over models of SUN + mSUN after the space-group band (% of attempts).

    Each credited structure carries its space group at 0.1 Å (0 when
    undetermined, which is absent from the reference counts for 1..230).
    ``space_groups`` is per-attempt (or a dict mapping model -> per-attempt).
    """
    known = {sg: c for sg, c in enumerate(reference["space_group"], 1)}

    def features_for(model, mask):
        sgs = _for_model(space_groups, model)
        return [
            (_space_group_key(sgs[i]),)
            for i in np.flatnonzero(np.asarray(mask, dtype=bool))
        ]

    return _band_rate(credited, features_for, known, reference["n"], n_attempts)


def rule_rate(credited, allowed, n_attempts):
    """Mean over models of SUN + mSUN passing a yes/no rule (% of attempts).

    ``allowed`` is a boolean array per attempt, or a dict mapping model ->
    boolean array.
    """
    if n_attempts < 0:
        raise ValueError("n_attempts must be non-negative")
    if not credited or n_attempts == 0:
        return 0.0
    scale = 100.0 / n_attempts
    scores = [
        float(
            (
                np.asarray(mask, dtype=bool)
                & np.asarray(_for_model(allowed, model), dtype=bool)
            ).sum()
        )
        * scale
        for model, mask in credited.items()
    ]
    return float(sum(scores) / len(scores))
