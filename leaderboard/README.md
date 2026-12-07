# LeMat-GenBench leaderboard

From the repository root, build the local preview with read access to the
GenBench results dataset, the Materialite Space and the MLIP hull dataset.

```sh
npm --prefix leaderboard ci
npm --prefix leaderboard run css
uv run --script leaderboard/build_data.py
uv run --no-sync python -m http.server 8765 --bind 127.0.0.1 --directory leaderboard/site
```

Open http://127.0.0.1:8765. The builder writes its snapshot, statistics,
structures and hull files under `site/data/`. Keep that directory local while
reviewing the preview. The builder can read additional local v2 bundles from
`v2_runs/` and optional raw and relaxed geometry from `materialite_samples_v1/`
beside the script. Generated snapshots and caches are gitignored.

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
