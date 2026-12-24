# LeMat-GenBench leaderboard

The checkout contains the leaderboard source. Build the preview locally with read access to the GenBench results dataset, the Materialite Space and the MLIP hull dataset. The preset tabs also need the samples package and the training splits below. Run these commands from the repository root.

```sh
uv sync --locked
npm --prefix leaderboard ci
npm --prefix leaderboard run css
uv run python leaderboard/build_data.py
uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory leaderboard/site
```

Open http://127.0.0.1:8765. The builder writes its snapshot, statistics,
structures and hull files under `leaderboard/site/data/`. Keep that directory
on the local preview. The operator's inputs and caches go in
`leaderboard/local/`. Both directories are gitignored.

| Optional input under `leaderboard/local/` | Purpose |
| --- | --- |
| `models.json` | Curated model metadata |
| `compute.json` | Per-run compute measurements |
| `training_sets.json` | Reference distributions created by `build_training_sets.py`, which also writes the drift counts of MP-20, Alex-MP-20 and LeMat-Bulk to `src/lemat_genbench/v2/training_sets.json` |
| `primitive_sites.json.gz` | Seed cache for primitive-cell counts |
| `v2_runs/<submission_id>/` | Scored submissions: the `bundle` folder that `scripts/score_submission.py` writes |
| `materialite_samples_v1/` | Raw and relaxed geometry for the structure viewer, and the per-attempt tables the preset tabs read |
| `training/` | `mp_20/` and `alex_mp_20/` with `train.csv` and `val.csv`, for the drift bands and rediscoveries |
| `tabs/` | What the preset tabs read from each set, written by the build and recomputed when its inputs change |
| `rematched/` | Runs scored again with disorder-aware matching by `rematch.py`, used in place of the stored ones |
| `rescored_package/` | The samples package with the flags of `rematched/`, laid out by the build |
| `novelty_scores.json` | SF-SUN, ×-SUN, shuffled share and unique prototypes of the runs scored before their summaries had them |

`rematch.py` runs once per new set of results, before the build. The scores in
`novelty_scores.json` come from the evaluator, as
`{"<submission_id>": {"raw": {"sf_sun": 0.0, "x_sun": 0.0, "shuffles": 0.0}, "relaxed": {..., "structure_types": 0.0}}}`,
in percent of all attempts, and `shuffles` in percent of SF-SUN. A run that is
not in the file uses the rankings of its own summary, or shows a dash without
them.

Contributors can run `uv run --no-sync pytest leaderboard/test_build_data.py`
without access to private results.

The scoring dashboard in `scripts/hf_scoring.py` is a separate operator tool.
Its `check`, `score`, and `serve` commands use
`HF_SCORING_HOST`, `HF_SCORING_PARTITION`, and `HF_SCORING_WORK_DIR` for the
SSH alias, Slurm partition, and the host's configured ssync work directory.
Set `HF_SCORING_SSYNC_PROJECT` when running ssync from a source checkout.
Provide SSH and ssync configuration at runtime. The dashboard can submit
Slurm jobs and open a results pull request. Use the mocked tests for local
validation.

The container requires `HF_SCORING_PASSWORD` in its runtime environment.
Keep the published container port on loopback and sign in as `genbench`
with that password.

The dashboard scores the revision it inspected. Use a new submission folder
for an update to an already inspected upload. Run `check` again after fixing
an upload that could not be inspected.
