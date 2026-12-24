"""Protocol v2 rankings: SUN + mSUN after one additional rule, in % of attempts."""

from collections.abc import Mapping

import numpy as np


def _for_model(values, model):
    return values[model] if isinstance(values, Mapping) else values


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
