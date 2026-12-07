"""SUN v2 on the board's protocol-v2 runs, every score on the relaxed structures.

Per structure: relaxed mean E_hull over ORB/MACE/UMA (all three relaxations valid), unique and novel
on the relaxed structure (2 of 3 MLIPs agree), any number of elements. disorder.parquet (disorder.py, on the
geometry package) and uniq_dis.parquet (uniq_dis.py) adds MatterGen's disorder-aware novelty and the decorated-parent flag.
Writes the scores, bootstrap intervals, rank intervals and replica Kendall tau as JSON.

python final.py BOARD_DIR SNAPSHOT OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from common import (
    M,
    board_runs,
    disorder_flags,
    energies,
    n_elements,
    snapshot_files,
    sv,
    unique_novel,
)
from scipy.stats import kendalltau, norm

B, SNAP, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
BOOT, rng = 1000, np.random.default_rng(0)
files = snapshot_files(SNAP)

rows = []
for name, r, sid in board_runs(B):
    t = pq.read_table(files[sid]).to_pandas()
    e, erel = energies(t)
    nel = n_elements(t)
    known, dup, parent = disorder_flags(
        t, sid
    )  # a known entry; a lower-energy ordering is kept; a decorated known compound
    un0 = unique_novel(t) & np.isfinite(erel)
    un = un0 & ~known & ~dup  # SUN v2's U and N use the disorder-aware check
    w = {  # per-structure credit of each score
        "board": (t["raw_sun"] == 1) + (t["raw_msun"] == 1),  # raw SUN + mSUN
        "rsun": sum((t[f"relaxed_sun_{m}"] == 1).to_numpy(float) for m in M)
        / 3,  # the board today: relaxed SUN, mean of 3 MLIPs
        "rsun_msun": sum(
            ((t[f"relaxed_sun_{m}"] == 1) | (t[f"relaxed_msun_{m}"] == 1)).to_numpy(
                float
            )
            for m in M
        )
        / 3,  # relaxed SUN + mSUN
        "sun_raw": (t["raw_sun"] == 1).to_numpy(float),  # today's SUN (unrelaxed)
        "hard": (un & (erel <= 0)).astype(float),
        "soft": np.where(un, norm.cdf(-erel / 0.03), 0),
        "soft20": np.where(un, norm.cdf(-erel / 0.02), 0),
        "soft50": np.where(un, norm.cdf(-erel / 0.05), 0),
        "cs": np.where(
            un, np.clip(1 - np.maximum(erel, 0) / 0.4289, 0, 1), 0
        ),  # xtalmet's cS ramp
    }
    w["board"] = w["board"].to_numpy(float)
    w["soft_le4"] = w["soft"] * (nel <= 4)
    w["soft_ge2"] = w["soft"] * (nel >= 2)  # the element rule SUN v2 dropped
    w["soft_guard"] = w["soft"] * sv.plausible(
        e
    )  # implausible-energy and MLIP-agreement guards, off for now
    w["soft_nodis"] = np.where(
        un0, norm.cdf(-erel / 0.03), 0
    )  # before the disorder check
    w["soft_nodup"] = np.where(
        un0 & ~known, norm.cdf(-erel / 0.03), 0
    )  # disorder-aware novelty only
    w["soft_par"] = w["soft"] * ~parent  # decorated known compounds removed too
    rows.append(
        {
            "run": name,
            "board_value": r["values"]["sun_msun"],
            "n": len(t),
            "w": w,
            "ge5": float(w["soft"][nel >= 5].sum() / max(w["soft"].sum(), 1e-9)),
            "gen_ge5": float((nel[t["valid"] == 1] >= 5).mean())
            if "valid" in t
            else None,
            "known": float(
                w["soft_nodis"][known].sum() / max(w["soft_nodis"].sum(), 1e-9)
            ),
            "dup": float(w["soft_nodup"][dup].sum() / max(w["soft_nodup"].sum(), 1e-9)),
            "parent": float(w["soft"][parent].sum() / max(w["soft"].sum(), 1e-9)),
            "parent_ge5": float(
                w["soft"][parent & (nel >= 5)].sum()
                / max(w["soft"][nel >= 5].sum(), 1e-9)
            ),
            "near": float(
                w["soft"][np.abs(erel) <= 0.005].sum() / max(w["soft"].sum(), 1e-9)
            ),
        }
    )

keys = list(rows[0]["w"])
point = {k: np.array([100 * x["w"][k].sum() / x["n"] for x in rows]) for k in keys}
boot = {k: np.empty((BOOT, len(rows))) for k in keys}
for b in range(BOOT):  # resample structures within every run, same draw for every score
    for j, x in enumerate(rows):
        idx = rng.integers(0, x["n"], x["n"])
        for k in keys:
            boot[k][b, j] = 100 * x["w"][k][idx].sum() / x["n"]
def rank(v):
    return (-v).argsort(-1).argsort(-1) + 1
out = {"runs": [], "tau": {}, "replica_tau": {}}
for k in keys:
    out["tau"][k] = {
        k2: float(kendalltau(point[k], point[k2]).statistic) for k2 in keys
    }
    out["replica_tau"][k] = float(
        np.mean(
            [
                kendalltau(boot[k][2 * i], boot[k][2 * i + 1]).statistic
                for i in range(BOOT // 2)
            ]
        )
    )
for j, x in enumerate(rows):
    d = {
        k: x[k]
        for k in ("run", "n", "ge5", "gen_ge5", "known", "dup", "parent", "parent_ge5")
    } | {"near5meV": x["near"]}
    for k in keys:
        rk = rank(boot[k])[:, j]
        d[k] = {
            "value": float(point[k][j]),
            "ci": np.percentile(boot[k][:, j], [2.5, 97.5]).tolist(),
            "rank": int(rank(point[k])[j]),
            "rank_ci": np.percentile(rk, [2.5, 97.5]).astype(int).tolist(),
        }
    out["runs"].append(d)
OUT.write_text(json.dumps(out, indent=1))
order = np.argsort(-point["soft"])
print(
    f"{'run':28} {'board#':>6} {'nodis':>5} {'#':>3} {'v2':>5} {'95% CI':>11} {'#':>3} {'rank CI':>7} {'known':>5} {'≥5el':>4} {'dec.':>4} {'dec≥5':>5} {'v2-dec':>6} {'#':>3}"
)
for j in order:
    d = out["runs"][j]
    def v(k, d=d):
        return d[k]["value"]
    def rk(k, d=d):
        return d[k]["rank"]
    print(
        f"{d['run'][:28]:28} {rk('board'):6d} {v('soft_nodis'):5.2f} {rk('soft_nodis'):3d} {v('soft'):5.2f} {d['soft']['ci'][0]:5.2f}-{d['soft']['ci'][1]:<5.2f} {rk('soft'):3d} "
        f"{d['soft']['rank_ci'][0]:3d}-{d['soft']['rank_ci'][1]:<3d} {100 * d['known']:4.0f}% {100 * d['ge5']:3.0f}% {100 * d['parent']:3.0f}% {100 * d['parent_ge5']:4.0f}% {v('soft_par'):6.2f} {rk('soft_par'):3d}"
    )
for k in ("soft_nodis", "soft_nodup", "soft", "soft_par", "hard"):
    print(
        k,
        f"tau vs board {out['tau'][k]['board']:.2f}, vs soft {out['tau'][k]['soft']:.2f}, "
        f"replica {out['replica_tau'][k]:.2f}",
    )
