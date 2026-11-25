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
empty `.cif`) and counts as a failed attempt. The number of rows must equal
`n_attempts`; the protocol asks for 10,000.

The benchmark relaxes every structure with ORB, MACE and UMA. There is no
"relaxed" option any more.

## Manifest fields

Fields marked * are required. Any other key is an error. A text field, when
given, must not be empty.

### Model

| Field | Type | Rule |
|---|---|---|
| `model_name`* | text | as shown on the board; at most 25 characters, so it fits on one line of the table |
| `family`* | `llm`, `autoregressive`, `diffusion`, `flow`, `other` | `design.md` §2 |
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
| `reproduce_command` | text | the command that regenerates the samples from the checkpoint |
| `reevaluation_request` | true/false | ask LeMat-GenBench to sample the checkpoint itself; needs `checkpoint_url` and `reproduce_command` |

Without `paper_url` and without `checkpoint_url` the run is "samples only"
and hidden by default on the board. The checker says so as a warning, not
an error.

### Sampling

| Field | Type | Rule |
|---|---|---|
| `n_attempts`* | integer | rows in the structures file; 10,000 by protocol, other values marked ≠ |
| `sampling_note` | text | temperature, steps, guidance, conditioning |
| `rejection_sampling`* | true/false | whether any generated structure was discarded before submission |
| `n_drawn` | integer | with rejection: structures generated in total, ≥ `n_attempts` |
| `rejection_filter` | text | with rejection: what was discarded and how, e.g. "SMACT charge balance" |

`n_drawn` and `rejection_filter` are required when `rejection_sampling` is
true and forbidden when it is false. The board shows the rejection rate
$1 - n_\text{attempts}/n_\text{drawn}$.

### Compute (optional, self-reported)

| Field | Type | Rule |
|---|---|---|
| `gpu` | text | model, e.g. `H100 80GB` |
| `n_gpus` | integer | |
| `gpu_hours` | number ≥ 0 | total for all `n_drawn` (or `n_attempts`) generations; needs `gpu` |
| `batch_size` | integer | |
| `peak_vram_gb` | number ≥ 0 | peak `torch.cuda.max_memory_allocated` per GPU while sampling |
| `precision` | `fp32`, `tf32`, `bf16`, `fp16`, `mixed` | |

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
| `model_checkpoint` (identifier) | `checkpoint_url` (link) and `reproduce_command` |
| `gpu_seconds_per_1000`, `timing_gpu` | `gpu_hours`, `gpu`, `n_gpus`, `batch_size`, `peak_vram_gb`, `precision` |
| everything public | aggregate scores public; structures anonymous unless the submitter agrees to show them |
| — | `family`, `post_training`, rejection disclosure, attestations |

## Submit page

The page is three numbered steps, with a stepper at the top that shows each
step's status (fields left, check result) and scrolls to it:

1. **Generate.** The package above in three rules (every attempt as generated;
   failures stay in; one file in one of three formats) and a copyable
   pymatgen snippet that writes `structures.csv`, with empty cells for failed
   attempts.
2. **Describe the run.** One fieldset per group (Model, Provenance, Sampling,
   Compute, Publication, Attestations), each field with a one-line hint and
   enum options in words. Conditional fields: the training note appears with
   `other`, the post-training note unless `none`, `n_drawn` and
   `rejection_filter` with rejection sampling. Structures visibility is two
   choices, each spelled out as a sentence, with anonymous preselected;
   picking public is the consent. The Publication note says what is
   published: the results and every field except `contact`. Beside the form,
   a sticky panel runs the manifest rules below as the form changes: the
   fields still needed (each a button that focuses its field), wrong values
   (also outlined in red), the warnings, then the `manifest.yaml` preview to
   copy or download.
3. **Check your files.** A drop zone for the structures file and, optionally,
   a hand-written `manifest.yaml`; without one, the step 2 manifest is
   checked, its problems counted as one line since they are listed in step 2,
   and the check reruns when the form changes. With no error the result reads
   "Ready to submit" and says which files to keep.

Two folded sections close the page: "All manifest fields" (the field table,
for writing the YAML by hand) and "Coming from protocol v1?" (the changes
above).

- **Checker** (in the browser, nothing uploaded). Errors (✕) block a
  submission, warnings (!) do not:
  - ✕ unknown key; missing required field; wrong type; empty text; link not
    http(s); conditional field missing or present when forbidden;
    `n_drawn < n_attempts`; an attestation not `true`;
    `reevaluation_request` without `checkpoint_url` and `reproduce_command`;
    row count ≠ `n_attempts`; wrong file name, extra CSV columns, or non-CIF
    files in the zip.
  - ! `n_attempts` ≠ 10,000; no paper and no checkpoint (hidden by default);
    rejection rate above 0 shown with the `filtered` chip it will get;
    unparseable rows (kept as failures); repeated ids; `n_drawn =
    n_attempts` with rejection on (no rejection happened).
  - ✓ the facts that pass: count, parse rate, protocol.
- Uploads stay closed on the preview board: the page prepares and checks.
