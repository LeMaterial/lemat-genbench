# LeMat-GenBench v2: submission form

What a submitter sends under the v2 protocol, how the Submit page helps write
it, and what the in-browser checker enforces. Companion to `design.md` (how
the board shows it) and `code.md` (how the scoring code reads it).

## Package

A submission is two files:

- `manifest.yaml`: the model, the run and the disclosures below;
- exactly one structures file:
  - `structures.csv`: a `structure` column holding one pymatgen `Structure`
    as JSON (`Structure.as_dict()`) per row, and an optional `id` column;
  - `structures.csv.gz`: the same, gzip-compressed;
  - `structures.zip`: only `.cif` files, one structure each.

One row (or CIF file) per attempt, **as the model produced it**: no MLIP or
DFT relaxation, no deduplication, no filtering except a rejection filter
disclosed in the manifest. An attempt that produced nothing, or something
that does not parse, stays in the file (an empty `structure` cell or an
empty `.cif`) and counts as a failed attempt. The file has exactly 10,000
rows. A file with fewer is scored out of 10,000, so the missing rows count
as failed attempts. A file with more is rejected.

The benchmark relaxes every structure with ORB, MACE and UMA. There is no
"relaxed" option any more.

## Manifest fields

Fields marked * are required. Any other key is an error. A text field, when
given, must not be empty.

### Route

| Field | Type | Rule |
|---|---|---|
| `route`* | `script`, `structures` | `script`: the structures come with the script that generated them. LeMat-GenBench reruns a few batches under its own seed, checks that they match the submitted structures and measures memory and GPU-hours. `structures`: scored the same way, but not checked against the model and with no compute |
| `recipe_url` | link | required with `route: script`, forbidden otherwise. A public repository or archive, or a private repository or image shared with LeMat-GenBench. Never stored with the results or published |

### Model

| Field | Type | Rule |
|---|---|---|
| `model_name`* | text | as shown on the board; at most 25 characters, so it fits on one line of the table |
| `family`* | `llm`, `autoregressive`, `diffusion`, `flow`, `other` | `design.md` §2 |
| `family_note` | text | required with `family: other` |
| `training_set`* | `mp-20`, `alex-mp-20`, `other` | |
| `training_set_note` | text | required with `training_set: other` |
| `post_training`* | `none`, `rl`, `other` | `rl`: tuned with a reward (PPO, GRPO, DPO on rewards…); `other`: any other fine-tuning after pretraining |
| `post_training_note` | text | required unless `post_training: none`; method and reward, e.g. "GRPO, reward = −E_hull from an MLIP" |

### Provenance

| Field | Type | Rule |
|---|---|---|
| `paper_url` | link | |
| `code_url` | link | |
| `checkpoint_url` | link | public weights the samples came from |

The run's mark follows from the route and the checkpoint. With
`route: script` it is ⭐ Checked once the rerun matches. Without a script, a
run with `checkpoint_url` is 🔓 Open checkpoint and a run without one is
🔒 Structures only. The checker states the mark the run will get.

### Sampling

| Field | Type | Rule |
|---|---|---|
| `rejection_sampling`* | true/false | whether any generated structure was discarded before submission |
| `n_drawn` | integer | with rejection: structures generated in total, at least the number of rows in the structures file |
| `rejection_filter` | text | with rejection: what was discarded and how, e.g. "SMACT charge balance" |
| `mlip_in_loop` | true/false | the model calls an MLIP or DFT during generation, for example for relaxation or guidance inside the sampling loop |

`n_drawn` and `rejection_filter` are required when `rejection_sampling` is
true and forbidden when it is false. The board shows the rejection rate
$1 - n_\text{rows}/n_\text{drawn}$, with $n_\text{rows}$ the rows in the
structures file. There is no `n_attempts` field. The file is the count.

No compute is self-reported. With `route: script`, LeMat-GenBench measures
memory and GPU-hours when it reruns the batches.

### Publication and contact

| Field | Type | Rule |
|---|---|---|
| `structures_visibility`* | `anonymous`, `public` | `anonymous` (the default): used for scoring and audit only, never shown. `public`: the submitter agrees to have the structures and the outcome of each attempt shown, under the model's name, in the leaderboard's structure viewer |
| `contact`* | email | never written into a result or shown |

### Attestations

| Field | Rule |
|---|---|
| `attest_raw`* | must be `true`: the structures are as generated, not relaxed |
| `attest_complete`* | must be `true`: every attempt is in the file, failures included, apart from a disclosed rejection filter |

## Changes from the v1 form

| v1 | v2 |
|---|---|
| 2,500 structures | 10,000 attempts, failures counted |
| `relaxed` flag in `metadata.json` | removed: raw only, the benchmark relaxes |
| `model_checkpoint` (identifier) | `checkpoint_url` (link) |
| `gpu_seconds_per_1000`, `timing_gpu` | removed: compute is measured by LeMat-GenBench on the script route |
| everything public | aggregate scores public; structures anonymous unless the submitter agrees to show them |
| — | `route`, `recipe_url`, `family`, `post_training`, `mlip_in_loop`, rejection disclosure, attestations |

## Submit page

The page is three numbered steps, with a stepper at the top that shows each
step's status (fields left, check result) and scrolls to it:

1. **Generate.** The package above in four rules (every attempt as
   generated, failures stay in, exactly 10,000 rows, one file in one of
   three formats) and a copyable pymatgen snippet that writes
   `structures.csv`, with empty cells for failed attempts.
2. **Describe the run.** One fieldset per group (Route, Model, Provenance,
   Sampling, Publication, Attestations), each field with a one-line hint and
   enum options in words. The Route fieldset says what the script must
   contain. The recipe link appears with `script`, the family note and the
   training note with `other`, the post-training note unless `none`, and
   `n_drawn` and `rejection_filter` with rejection sampling. Structures
   visibility is two choices, each spelled out as a sentence, with anonymous
   preselected. Picking public is the consent. The Publication note says
   that the results and every field except the email and the recipe link
   are published with the run. Beside the form,
   a sticky panel runs the manifest rules below as the form changes: the
   fields still needed (each a button that focuses its field), wrong values
   (also outlined in red), the warnings, then the `manifest.yaml` preview to
   copy or download.
3. **Check your files.** A drop zone for the structures file. The step 2
   manifest is checked, its problems counted as one line since they are
   listed in step 2, and the check reruns when the form changes. With no
   error the result reads "Ready to submit" and says which files to keep.

- **Checker** (in the browser, nothing uploaded). Errors (✕) block a
  submission, warnings (!) do not:
  - ✕ unknown key, missing required field, wrong type, empty text, link not
    http(s), conditional field missing or present when forbidden, an
    attestation not `true`, more than 10,000 rows, `n_drawn` below the
    number of rows, wrong file name, extra CSV columns, or non-CIF files in
    the zip.
  - ! fewer than 10,000 rows (the missing ones count as failed), rejection
    rate above 0 shown with the ✂️ mark it will get, unparseable rows (kept
    as failures), repeated ids, `n_drawn` equal to the number of rows with
    rejection on (no rejection happened).
  - ✓ the facts that pass: count, parse rate, protocol, the mark the run
    will get, structure visibility.
- Uploads stay closed on the preview board: the page prepares and checks.
