"""Protocol v2 raw and relaxed views over per-attempt benchmark records."""

import math

import numpy as np

STABLE_THRESHOLD = 0.0  # eV/atom: stable when e <= 0
METASTABLE_THRESHOLD = 0.1  # eV/atom: metastable when e <= 0.1
MIN_E_HULL = -0.2  # eV/atom: below this is implausibly low
MAX_RMSD = 100.0  # A: above this the relaxation failed
MAX_VOLUME_RATIO = 5.0  # relaxed/submitted outside [1/5, 5] fails relaxation
MAX_VOLUME_PER_ATOM = 100.0  # A^3: above this the cell is too sparse

PLAUSIBILITY_REASONS = frozenset({"too sparse", "energy implausibly low"})


def unique_among(members, pairs, keep="first"):
    """Boolean array of members that match no earlier member (or later for keep="last").

    ``pairs`` holds index pairs ``(i, j)`` with ``i < j`` of matching
    structures. Matching is not transitive: a member that matches any earlier
    member (for ``keep="first"``) is marked duplicate even if that earlier
    member is itself a duplicate. Non-members are always False and never
    eliminate members.
    """
    if keep not in ("first", "last"):
        raise ValueError(f"keep must be 'first' or 'last', got {keep!r}")
    mask = np.asarray(members, dtype=bool)
    unique = mask.copy()
    for i, j in pairs:
        if i == j:
            continue
        if i > j:
            i, j = j, i
        if mask[i] and mask[j]:
            unique[j if keep == "first" else i] = False
    return unique


def earlier_match(members, pairs):
    """For each member, the earliest member before it that it matches (the reason ``unique_among`` with
    keep="first" drops it), else -1."""
    mask = np.asarray(members, dtype=bool)
    first = np.full(len(mask), -1)
    for i, j in pairs:
        i, j = min(i, j), max(i, j)
        if i != j and mask[i] and mask[j] and (first[j] < 0 or i < first[j]):
            first[j] = i
    return first


def reason(
    submitted_valid=True,
    dropped=False,
    complete=True,
    rmsd=0.0,
    volume_ratio=1.0,
    converged=True,
    endpoint_valid=True,
    volume_per_atom=0.0,
    energy=0.0,
):
    """First reason an attempt does not count in one model's relaxed view, else None.

    The first five reasons ("not relaxed", "incomplete", "relaxation failed",
    "step cap", "invalid endpoint") make the attempt not valid in that view.
    The last two ("too sparse", "energy implausibly low") are plausibility
    limits: the structure stays valid, unique, and novel, but is never stable,
    metastable, SUN, or mSUN.
    """
    if not submitted_valid or dropped:
        return "not relaxed"
    if not complete or energy is None or not math.isfinite(energy):
        return "incomplete"
    if (
        rmsd is None
        or not math.isfinite(rmsd)
        or rmsd > MAX_RMSD
        or volume_ratio is None
        or not math.isfinite(volume_ratio)
        or volume_ratio > MAX_VOLUME_RATIO
        or volume_ratio < 1.0 / MAX_VOLUME_RATIO
    ):
        return "relaxation failed"
    if not converged:
        return "step cap"
    if not endpoint_valid:
        return "invalid endpoint"
    if (
        volume_per_atom is None
        or not math.isfinite(volume_per_atom)
        or volume_per_atom > MAX_VOLUME_PER_ATOM
    ):
        return "too sparse"
    if energy < MIN_E_HULL:
        return "energy implausibly low"
    return None


def raw_view(energy, novel, plausible, pairs):
    """SUN and mSUN boolean masks for structures as submitted.

    Duplicates are removed once among all attempts with a finite mean energy
    above hull before looking at energy, novelty, or plausibility. An attempt
    then counts as SUN when unique, novel, plausible, and ``e <= 0``, or as
    mSUN when unique, novel, plausible, and ``0 < e <= 0.1``.
    """
    e = np.asarray(energy, dtype=float)
    nov = np.asarray(novel, dtype=bool)
    plaus = np.asarray(plausible, dtype=bool)
    if not (len(e) == len(nov) == len(plaus)):
        raise ValueError("energy, novel, and plausible must have the same length")
    unique = unique_among(np.isfinite(e), pairs, keep="first")
    eligible = unique & nov & plaus
    sun = eligible & (e <= STABLE_THRESHOLD)
    msun = eligible & (e > STABLE_THRESHOLD) & (e <= METASTABLE_THRESHOLD)
    return {"sun": sun, "msun": msun}


def relaxed_view(energy, reasons, submitted_novel, endpoint_novel, pairs):
    """Per-attempt boolean masks for one model's relaxed structures.

    Attempts whose reason is None or a plausibility limit stay valid, unique
    (among valid), and novel (novel as submitted and as relaxed); plausibility
    limits keep them out of stable, metastable, SUN, and mSUN. Earlier reasons
    make an attempt not valid. ``stable`` is ``e <= 0``; ``metastable`` is
    ``e <= 0.1`` (stable included); ``sun`` and ``msun`` are disjoint.
    """
    e = np.asarray(energy, dtype=float)
    reason_list = list(reasons)
    sub_nov = np.asarray(submitted_novel, dtype=bool)
    end_nov = np.asarray(endpoint_novel, dtype=bool)
    if not (len(e) == len(reason_list) == len(sub_nov) == len(end_nov)):
        raise ValueError(
            "energy, reasons, submitted_novel, and endpoint_novel must have the same length"
        )
    valid = np.array(
        [r is None or r in PLAUSIBILITY_REASONS for r in reason_list], dtype=bool
    )
    plausible = np.array([r is None for r in reason_list], dtype=bool)
    finite = np.isfinite(e)
    stable = plausible & finite & (e <= STABLE_THRESHOLD)
    metastable = plausible & finite & (e <= METASTABLE_THRESHOLD)
    unique = unique_among(valid, pairs, keep="first")
    novel = valid & sub_nov & end_nov
    sun = stable & unique & novel
    msun = metastable & ~stable & unique & novel
    return {
        "valid": valid,
        "stable": stable,
        "metastable": metastable,
        "unique": unique,
        "novel": novel,
        "sun": sun,
        "msun": msun,
    }


def rates(views, n_attempts):
    """Percentage of attempts for each flag per model and the mean over models.

    Every count is divided by ``n_attempts`` (failures included) and scaled to
    percent. Returns ``{"per_model": {model: {flag: pct}}, "mean": {flag: pct}}``.
    """
    if n_attempts < 0:
        raise ValueError("n_attempts must be non-negative")
    if not views:
        return {"per_model": {}, "mean": {}}
    scale = 100.0 / n_attempts if n_attempts > 0 else 0.0
    per_model = {
        model: {
            flag: float(np.asarray(mask, dtype=bool).sum()) * scale
            for flag, mask in view.items()
        }
        for model, view in views.items()
    }
    flags = list(next(iter(per_model.values())))
    mean = {
        flag: float(sum(per_model[m][flag] for m in per_model) / len(per_model))
        for flag in flags
    }
    return {"per_model": per_model, "mean": mean}
