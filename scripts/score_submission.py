"""Score one submission: relax and score its structures, then write its leaderboard entry.

    uv run scripts/score_submission.py SUBMISSION OUT [--training NAME]

SUBMISSION is the uploaded folder, with its manifest.yaml and structures file. OUT receives every file of the run, with
the leaderboard entry in OUT/bundle. If the run stops, the same command continues from the structures it finished.
Drift compares the run with the manifest's training_set, or with the training set NAME.
"""

import argparse
import json
import time
from pathlib import Path

import yaml
from hf_scoring import (
    BUNDLE,
    V2_ATTEMPTS,
    V2_CONFIG,
    V2_FILES,
    attempts_digest,
    manifest_problems,
    read_attempts,
    run_job,
    write_attempts,
    write_board_fields,
)

from lemat_genbench.v2.drift import training_sets


def prepare(submission, out):
    """Write the submission's attempts and board fields in out, unless an earlier run already did."""
    manifest = yaml.safe_load((submission / "manifest.yaml").read_text())
    if problems := manifest_problems(manifest):
        raise SystemExit("manifest.yaml: " + "; ".join(problems))
    files = [submission / name for name in V2_FILES if (submission / name).is_file()]
    if len(files) != 1:
        raise SystemExit(f"{submission} must hold exactly one of {', '.join(V2_FILES)}")
    attempts = read_attempts(files[0])
    if len(attempts) > V2_ATTEMPTS:
        raise SystemExit(f"{files[0]} has {len(attempts):,} attempts, more than {V2_ATTEMPTS:,}")
    digest = attempts_digest(attempts)
    written = out / "attempts.sha256"
    if written.exists():
        if written.read_text() != digest:
            raise SystemExit(f"{out} holds the run of other structures")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    else:
        write_attempts(out, files[0].name, attempts, v2=True)
        write_board_fields(out, submission.resolve().name, manifest, time.strftime("%Y%m%d_%H%M%S"))
        written.write_text(digest)


def problems_of(out):
    """What went wrong in the finished run in out, None if it has not finished."""
    scores = out / "scores.json"
    return json.loads(scores.read_text())["problems"] if scores.exists() else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("submission", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--training", choices=training_sets(), help="training set drift compares the run with")
    args = parser.parse_args()
    prepare(args.submission, args.out)
    if problems_of(args.out) != []:
        run_job(args.out, V2_CONFIG, training=args.training)
    if problems := problems_of(args.out):
        raise SystemExit("Finished with problems: " + "; ".join(problems))
    print(f"Leaderboard entry: {args.out / BUNDLE}")
