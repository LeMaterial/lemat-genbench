# LeMat-GenBench v2: board design

How the board changes to answer the questions raised in the v2 meeting:
cherry-picking, reproducibility, model categories, raw-only submissions,
sampling and compute disclosure, anonymous structures and experimental metrics.
Companion documents: `submission-form.md` (what a submitter sends) and
`code.md` (what the scoring code computes).

## Principles

1. **Rank what can be checked; show the rest, labelled.** Provenance is a
   first-class attribute of a run, not a footnote.
2. **One protocol per ranking.** A protocol v2 run is 10,000 raw attempts,
   failures counted, relaxed by the benchmark. Protocol v1 runs stay one
   click away, ranked on their own.
3. **Established metrics by default, experimental behind a switch.** The
   default ranking is the one the public leaderboard already uses.
4. **Disclose, don't police.** Sampling, rejection and compute are
   self-reported; the board shows them as such and shows "not reported"
   when they are missing.

## 1. Provenance

A run has two independent facts:

- **Who generated the structures** (`sampled_by`): `benchmark` (LeMat-GenBench
  sampled the model from a public checkpoint), `submitter` (the authors sent
  the samples) or unknown (every protocol v1 run: protocol v1 did not
  record it).
- **What is public**: `paper`, `code` and `checkpoint` links.

The board derives one tier from them:

| Tier | Rule | Shown as | Default |
|---|---|---|---|
| Reproduced | `sampled_by = benchmark` | "sampled by LeMat-GenBench" | shown |
| Open checkpoint | a public checkpoint | "open checkpoint" | shown |
| Paper only | a paper, no public checkpoint | "paper, no checkpoint" | shown |
| Samples only | no paper and no checkpoint | "samples only" | **hidden**, with a "Samples-only runs" switch |

Code without a paper or checkpoint does not lift a run out of "samples only":
it cannot be re-run without retraining. Baselines have no tier.

**Re-evaluation path.** The model page's folded "Run details" section has a
"Reproduce this run" box:

- open checkpoint: "Ask LeMat-GenBench to sample it" opens a pre-filled
  GitHub issue; a run we sample ourselves becomes "Reproduced";
- paper only or samples only: "Release a checkpoint to make this run
  reproducible", with the same issue link.

## 2. Family and post-training

- `family`: `llm` (language model on crystal text), `autoregressive` (other
  sequence models, e.g. over Wyckoff or symmetry tokens), `diffusion`, `flow`
  (flow matching and stochastic interpolants), `other` (GFlowNets and the
  rest). Baselines keep their dataset and non-ML labels.
- `post_training`: none, or `rl` with a short method note (e.g. "GRPO with
  an MLIP energy reward"). RL-tuned models optimise the very quantities the
  benchmark measures, so they are flagged everywhere they appear: an `RL` chip
  next to the name, with the method in its tooltip.

Board controls: a **Family** pill row under "Trained on" (with counts) and an
**RL-tuned** switch (on by default). Ranks are recomputed over the rows the
filters keep (training set, family, RL, tier), so hiding RL-tuned runs gives a
pretrained-only ranking; search does not change ranks.

## 3. Ranking and the experimental switch

- **Overview and Discovery rank by SUN + mSUN**, as a share of all attempts, the same
  quantity the public leaderboard sorts by (MSUN+SUN). Its 95% interval is
  binomial, $\pm 1.96\sqrt{p(1-p)/n}$. When nothing was counted ($p = 0$)
  the cell shows "≤" and the one-sided Wilson bound $z^2/(n + z^2)$ (0.15% at
  2,500) instead of a zero-width interval. Two adjacent ranked rows are
  marked ≈ when $|p_1 - p_2| < 1.96\sqrt{\mathrm{SE}_1^2 + \mathrm{SE}_2^2}$;
  the tooltip names the row it is tied to.
- **Rank by**, above the filters, changes what orders the table: SUN + mSUN
  (default), SUN only, speed-adjusted and the overall score. The last two are
  hand-made and carry the flask, with a line under the control saying so. The
  choice is in the URL (`&rank=`) and remembered per browser. A run without a
  value for the chosen ranking is listed but not ranked; a ranking the protocol
  has no values for is not offered (v1 recorded no times). Model and compare
  pages keep SUN + mSUN as their headline.
- **Speed-adjusted** $= (\mathrm{SUN} + \mathrm{mSUN}) / (1 + t/10)$, with $t$
  the GPU-hours per 10,000 structures. Minutes cost almost nothing and 10 hours
  cost half. The 10 is picked by hand (`SPEED_ANCHOR` in `build_data.py`);
  benchmark runs are timed on a single NVIDIA L4 (24 GB) at tuned max batch size.
- **Radar**, beside the title on wide screens and above the table on narrow
  ones: the top five of the current ranking, or the picked rows, listed beside
  it so the card is no taller than the filters. Eight axes,
  each on a fixed 0 to 1 scale with better outward, so a model's shape does not
  depend on the others drawn: SUN + mSUN, valid, unique, novel, low energy
  (energy grade), like known data (1 − JS distance), symmetries (space-group
  coverage) and fast ($1/(1 + t/10)$). A missing value is a gap; an axis no run
  measures is dropped. The compare page draws the same radar.
- **Column names** are right-aligned with their numbers, on one line when there is
  room and on two balanced lines when there isn't. The flask stays with the first
  word, the direction arrow with the last, and a unit is the second line.
- The footer's **Question?** link opens the discussions of the public Space.
- **Phones and tablets**: below 64rem the header is one bar, with the links and
  the version, Relaxed | Raw and Experimental switches behind a menu button. On
  phones the table drops the ± from its cells (the model page has it) so three
  metrics fit beside the names, and scrolls in a box of 80% of the screen so its
  header row stays visible.
- **The ranking metric leads every view**, right after the model, so the rank
  is always explained by a number on screen. Cells hold numbers only (no bars
  or percentile shading, since rows are already in order), so the table is as
  wide as its columns. Headers are labels only; the unit line appears only for
  physical units (eV/atom, Å), because the caption states that rates are in %.
  Only the sorted column is tinted.
- **Overview** shows SUN and mSUN, then one headline per family, grouped
  under the tab it comes from: valid, unique and novel (whole submission),
  E above hull (energy), JS distance (distribution) and space-group coverage
  (diversity). View descriptions appear below the search bar. Overview leaves
  that description empty.
- **Comparing.** Clicking a row picks it (up to five, lettered A to E in pick
  order, each with its own colour, checked pairwise for colour-vision
  deficiency); the rank number is the keyboard toggle. Picks survive sorting
  and filtering. The compare page takes two to five models: with two it shows
  their difference and which is better per metric; with more, an ordering
  with ≈ where neighbours are within their 95% interval, and the best value
  per metric in bold.
- **Experimental switch** (off by default, remembered per browser). When on:
  - the provisional score v0.1 (column, Points view, score cards on model and
    compare pages) and the quality and speed grades. It does not change the
    board's order, which Rank by sets;
  - new metrics as their data lands: space-group JS distance to LeMat-Bulk,
    space-group retention after relaxation, the relaxed view (section 4).
- Every experimental column is marked with a flask glyph in its header and
  tooltip, so a screenshot cannot pass one off as an official number.

The composite score was never agreed on; keeping it experimental lets people
try it without the board endorsing it.

## 4. Protocol, raw submissions and the relaxed view

- Each run carries `protocol`: `v1` (current runs: 2,500 structures, raw or
  pre-relaxed) or `v2` (10,000 raw attempts, failures counted, relaxed by
  the benchmark with ORB, MACE and UMA). A run whose count differs from its
  protocol's shows "N structures" on its second line.
- **Protocol switch.** A "v2 | v1" control in the header, next to
  Experimental and without the word "Protocol", picks the protocol the board shows; v2 by default, the choice
  remembered per browser and carried in the board URL (`&protocol=v1`). Each
  protocol is ranked on its own and never mixed: board, comparison strips,
  ranks and compare pages all stay within one protocol. A model page follows
  its run's protocol and links to the same model's run under the other one;
  switching protocol there moves to that run (or the board when there is
  none). No per-row protocol chip is needed, since a table holds one protocol.
- A line under the intro states the protocol shown, with any caveat on its
  results (protocol v2 is provisional: the hull references were not relaxed).
- **Relaxed view (v2).** Validity, uniqueness, novelty, JS distance and
  selected diversity metrics are computed on the submitted structures and on
  the structures after relaxation. Relaxed values are the mean over the three
  MLIPs, with individual values in the tooltip. MMD and Fréchet distance use
  the submitted structures in both modes.
- **Pre-relaxed detection.** A v2 run whose structures barely move under
  relaxation (median RMSD near zero for all three MLIPs) is flagged "looks
  pre-relaxed" for review; the flag is shown on the model page.

## 5. Sampling and compute disclosure

The model page reads top to bottom: a header (facts line, paper, code and
checkpoint links), the SUN + mSUN result with where the attempts went, one
compact strip per metric against the other models (secondary numbers such as
spreads and counts in the hover of each value; every value in a CSV download),
then a folded "Run details" section. Each number appears once. The attempt
count (`n_attempts`) is in the header's facts line; "Run details" lists the
rest of the disclosure:

| Item | From the manifest |
|---|---|
| Rejection sampling | `n_drawn`, `rejection_filter`; rate $1 - n_\text{attempts}/n_\text{drawn}$ |
| Sampling settings | `sampling_note` |
| Compute | `gpu`, `n_gpus`, `gpu_hours`, `batch_size`, `peak_vram_gb`, `precision` |

A run that used rejection sampling gets a `filtered` chip with the rejection
rate. Protocol v1 runs show "not reported; protocol v1 runs predate these
fields". The speed-adjusted ranking (section 3) uses unified NVIDIA L4 (24 GB)
GPU-hours measured at tuned max batch size for benchmark runs (`local/compute.json`).

## 6. Structures: anonymous by default

Submitted structures are used for scoring and audit only and **never shown
unless the submitter agrees** (`structures_visibility: public`). The form
asks it as two spelled-out choices, anonymous preselected; picking public is
the consent to have the structures and the outcome of each attempt shown,
under the model's name, in the board's structure viewer. Aggregate scores and
the run record are always public. The model page shows "Structures:
anonymous" or a link to the run in the viewer.

**Structure viewer** (`#/s/<run>`). One page per public run, linked from its
model page. It lists every attempt, failed ones included, with its formula,
site count, space group (at 0.1 Å, as in the distribution metrics), energy
above hull and outcome: V valid, U unique, N novel, then S stable or mS
metastable, filled in the SUN color when the attempt counts towards SUN or
mSUN. Failed attempts show why they failed instead.

The outcome counts at the top are also filters. They combine with a formula
search, a "has all these elements" filter and ranges for sites and energy
above hull. Every column sorts. Filters, sort and the open attempt live in
the URL, so a view can be shared. Clicking an attempt opens a panel (a sheet
on phones) with its outcome in words, each validity check, and the energy
above hull, formation energy and relaxation RMSD from each energy model.
Arrow keys move through the list and Esc closes the panel. Attempts can be
selected and downloaded as CSV.

When a run comes with its atoms, the panel also shows the cell in 3D and
offers a CIF download, one file for a single attempt or for a selection. The
3D view is a small canvas renderer written for the board, with no library.

Since the Space is static, the snapshot carries one JSON file per public run
(outcomes by column) and, when atoms exist, a second file with the cells,
loaded only when an attempt is opened. Anonymous runs' structures never
leave the private submissions dataset.

## 7. Baselines

Dataset baselines (in and out of distribution) and non-ML generators stay,
unranked, as shaded rows sorted among the models (no rank number) and in
every comparison strip as reference points, so a reader sees where each model
sits against a dataset sample.
Under v2 they are redrawn at 10,000 attempts.

## 8. Metrics roadmap

| Metric | Status |
|---|---|
| Space-group JS distance to LeMat-Bulk | computed by the fork already (inside the averaged JS); exposed in v2 results, experimental |
| Space-group retention, raw → relaxed | new in v2 (`code.md`), experimental |
| Relaxed view of structural metrics | new in v2, experimental |
| MLIP disagreement | already reported (model disagreement); per-structure "uncertain SUN" later |
| DFT check of a sample of SUN structures | later |

## 9. Data model

`build_data.py` merges a curated `models.json` (one entry per model name, with
evidence links) into each run; v2 results carry the manifest fields directly.
New run fields:

```
family, post_training, post_training_note,
paper, code, checkpoint, sampled_by, tier, protocol,
fid_complete (v2),
sampling: {n_drawn, rejection_filter, note},
compute: {gpu, n_gpus, gpu_hours, batch_size, peak_vram_gb, precision},
structures: {visibility, url}
```

Columns gain `experimental: true` where it applies.

Views (`VIEWS` in `build_data.py`; the ranking metric is prepended by the
board): Overview (SUN + mSUN, SUN, mSUN; with Experimental, score and quality
too), Discovery, Energy, Distribution, Drift (Experimental), Diversity, Supply
risk, Points (Experimental) and Compute. Drift is the share of a run's SUN +
mSUN lost to space groups, element counts and elements it fills above its own
training set (training share plus 2 binomial sigmas, judged on all the run's
structures), with the SUN + mSUN left after each check in small grey. Runs
trained on other data show —. Discovery groups its columns under "Whole submission" (valid,
unique, novel: separate checks on every structure), "Stable" (stable → unique
→ SUN) and "Metastable" (0 < E above hull ≤ 0.1 eV/atom → unique → mSUN);
stable structures are not counted as metastable. Secondary numbers (validity
sub-checks, energy spreads, unique-within-set) sit in value tooltips, and the
CSV export includes them.

## 10. What ships now and what waits for v2 data

| Feature | Now (preview board) | With v2 results |
|---|---|---|
| Tiers, samples-only hidden, re-evaluation link | yes | `sampled_by` filled |
| Family pills, RL chip and switch | yes | from the manifest |
| SUN + mSUN ranking, experimental switch | yes | |
| Protocol switch, v2 by default | yes | |
| Disclosure card | "not reported" | filled |
| Structures visibility | "not shown" | anonymous, or a link to the viewer |
| Relaxed view, retention, SG JS | described on About | shown under Experimental |

## 11. Resubmission campaign

Before the conference deadlines, every model on the board gets a GitHub
message (an issue on its code repository, or on ours when it has none)
pointing to the v2 submission page, with a short reason: 10,000 raw attempts,
the benchmark relaxes, structures anonymous by default. Nothing is sent
without sign-off.

## Decisions to confirm

1. Default ranking on SUN + mSUN (public-board parity) rather than SUN alone.
2. Hide samples-only runs by default (the meeting's call); the runs it hides
   today are listed in the tooltip of the board's Samples only toggle.
3. Family taxonomy above.
4. RL-tuned runs: flagged and filterable, ranked with the others by default.
5. Speed-adjusted ranking: the formula, its 10-hour anchor, and whether it goes
   public before all models are timed on one GPU.
