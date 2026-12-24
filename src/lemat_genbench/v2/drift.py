"""Composition and Symmetry drift: the (m)SUN a run keeps once it loses the extra credit in bins it fills above its
training set's band.

The board and ``scripts/score_v2.py --training`` both call ``band_tabs``. The training sets' counts ship in
``training_sets.json``, built by ``leaderboard/build_training_sets.py``.

    python -m lemat_genbench.v2.drift BUNDLE/structures.parquet lemat-bulk
"""

import functools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

COUNTS = Path(__file__).with_name("training_sets.json")
RELAXED_GROUP = "relaxed_space_group_number_symprec0p1_"


@functools.cache
def training_sets():
    """Counts per training set: ``n``, structures per element, and per number of elements and space group at 0.1 Å."""
    return {k: v for k, v in json.loads(COUNTS.read_text()).items() if k != "_comment"}


def waterfall(parts, n, score):
    """Percent of (m)SUN each step takes, what is left after it, and the score with its total drop, pooled over views.

    Each part is one view's discoveries and the credit left after each step, in order."""
    base, scale = sum(d for d, _ in parts), 100 / (n * len(parts))
    shown, now, v = 0.0, base, {}
    for k in parts[0][1]:
        now = sum(p[k] for _, p in parts)
        # Each step is the change in the rounded running loss, so the steps add up to the total
        lost = round(100 * (base - now) / base, 1) if base else None
        v[k] = (-round(lost - shown, 1) or 0.0) if base else None  # or 0.0 turns -0.0 into 0.0
        v[f"{k}_left"] = round(scale * now, 2)
        shown = lost
    v[score] = round(scale * now, 2)
    v[f"{score}_drop"] = (-shown or 0.0) if base else None
    return v


def band_tabs(df, train):
    """Composition and Symmetry of one run, raw and relaxed. (m)SUN credit lost in bins the run fills above its training set's band."""
    ref = {
        "space_group": dict(enumerate(train["space_group"], 1)),
        "arity": dict(
            enumerate([*train["n_elements"][:4], sum(train["n_elements"][4:])], 1)
        ),
        "elements": train["elements"],
    }
    size = {k: sum(v.values()) for k, v in ref.items()}  # training structures, or element occurrences for elements
    ref = {k: {x: c / size[k] for x, c in v.items()} for k, v in ref.items()}
    els = [
        sorted(set(re.findall(r"[A-Z][a-z]?", f))) if isinstance(f, str) else None
        for f in df.reduced_formula
    ]
    tabs = {
        "composition": ("comp", ("arity", "elements")),
        "symmetry": ("sym", ("space_group",)),
    }

    def keep(sg, valid, disc):
        """Credit each discovery keeps per check on one geometry, by attempt, with the shares taken over the valid structures."""
        rows = [
            (a, int(g), e)
            for a, (g, e, ok, good) in enumerate(zip(sg, els, sg.notna(), valid))
            if ok and e and good
        ]
        bins = {
            "space_group": [[g] for _, g, _ in rows],
            "arity": [[min(len(e), 5)] for _, _, e in rows],
            "elements": [e for _, _, e in rows],
        }
        out = {}
        for k, b in bins.items():
            share = Counter(x for xs in b for x in xs)
            n = sum(share.values())
            band = {
                x: (t := ref[k].get(x, 0))
                + 2 * math.sqrt(max(t, 1 / n) * (1 - t) * (1 / n + 1 / size[k]))
                for x in share
            }  # 2 binomial sigmas of the difference between the run and its training set
            out[k] = {
                a: sum(min(1, band[x] * n / share[x]) for x in xs) / len(xs)
                for xs, (a, _, _) in zip(b, rows)
                if disc[a]
            }
        return out

    def steps(sg, valid, sun, msun):
        """Per tab, the discoveries of one geometry and the credit left after each step."""
        disc = (df[sun].fillna(False) | df[msun].fillna(False)).astype(bool).to_numpy()
        K = keep(df[sg], df[valid].fillna(False).astype(bool).to_numpy(), disc)
        out = {}
        for tab, (prefix, checks) in tabs.items():
            credit, left = dict.fromkeys(disc.nonzero()[0], 1.0), {}
            for k in checks:
                credit = {a: c * K[k].get(a, 1) for a, c in credit.items()}
                left[f"{prefix}_{k}"] = sum(credit.values())
            out[tab] = (len(credit), left)
        return out

    sg = (
        "space_group_number_symprec0p1"
        if "space_group_number_symprec0p1" in df
        else "space_group_number"
    )
    views = {"raw": [steps(sg, "valid", "raw_sun", "raw_msun")]}
    models = [c.removeprefix(RELAXED_GROUP) for c in df if c.startswith(RELAXED_GROUP)]
    views["relaxed"] = [
        steps(
            f"relaxed_space_group_number_symprec0p1_{m}",
            f"relaxed_valid_{m}",
            f"relaxed_sun_{m}",
            f"relaxed_msun_{m}",
        )
        for m in models
    ]
    # Relaxed pools the energy models, as the relaxed (m)SUN is their mean
    return {
        mode: {
            k: x
            for tab in tabs
            for k, x in waterfall([p[tab] for p in parts], len(df), tab).items()
        }
        for mode, parts in views.items()
        if parts
    }


if __name__ == "__main__":
    import pandas as pd

    path, name = sys.argv[1:]
    print(json.dumps(band_tabs(pd.read_parquet(path), training_sets()[name]), indent=1))
