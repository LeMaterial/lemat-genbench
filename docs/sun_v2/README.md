# Running the SUN studies locally

The study scripts read local benchmark records and write scores, plots and
HTML reports to a directory you choose. Use an ignored directory such as
`results/sun-study/` for the inputs and outputs.

## Protocol v1

The scorer takes each job's `structures.jsonl.gz` and uses the LeMat-Bulk and
LeMat-Bulk-MLIP-Hull references. Put a `runs.json` in the output directory
with the paths and labels for the jobs you want to compare. Run the scripts
from the repository root.

```json
{
  "path/to/job-a": {"name": "Model A", "ranked": true},
  "path/to/job-b": {"name": "Model B", "ranked": true}
}
```

```sh
study=results/sun-study
uv run --no-sync python scripts/sun_study.py index "$study"
uv run --no-sync python scripts/sun_study.py features "$study" path/to/job-a path/to/job-b
uv run --no-sync python scripts/sun_study.py score "$study"
uv run --no-sync python scripts/sun_study_report.py "$study"
```

See `scripts/sun_study_relax.py` for optional relaxed reference energies.

## Protocol v2

Use the local leaderboard checkout as `BOARD`, the local evaluation snapshot
as `SNAP`, and the local per-attempt and relaxed structure tables as `PKG`.
Use an absolute `STUDY` path that contains the LeMat-Bulk index built above.
Set `HULL` to the local UMA reference parquet.

```sh
scripts="$PWD/scripts/sun_v2_board"
mkdir -p results/sun-study/v2
cd results/sun-study/v2
uv run --no-sync python "$scripts/disorder.py" "$BOARD" "$PKG" "$STUDY" disorder.parquet
uv run --no-sync python "$scripts/uniq_dis.py" "$PKG" uniq_dis.parquet
uv run --no-sync python "$scripts/final.py" "$BOARD" "$SNAP" sunv2.json
uv run --no-sync python "$scripts/soft_credit.py" "$BOARD" "$SNAP" soft_credit.html
uv run --no-sync python "$scripts/doc_figs.py" sunv2.json soft_credit.json figs
uv run --no-sync python "$scripts/coverage.py" "$BOARD" "$SNAP" "$HULL" figs/fig4_coverage.png
```
