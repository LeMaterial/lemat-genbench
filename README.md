![](assets/lematerial-logo.png)

# LeMat-GenBench: A Unified Evaluation Framework for Crystal Generative Models

A comprehensive benchmarking framework for evaluating material generation models across multiple metrics including validity, distribution, diversity, novelty, uniqueness, and stability. [[NeurIPS AI4Mat 2025 Spotlight](https://openreview.net/forum?id=ZfPGcTfDWn)]

[![Paper](https://img.shields.io/badge/arXiv-2512.04562-b31b1b.svg)](https://arxiv.org/abs/2512.04562)
[![Leaderboard](https://img.shields.io/badge/🤗%20HuggingFace-Leaderboard-yellow)](https://huggingface.co/spaces/LeMaterial/LeMat-GenBench)

---

> **⚠️ Known issue and ongoing recompute:**
> Previous configs used to launch the benchmark used the MACE model with no checkpoint specified (`mace_mp()`), which silently tracked `mace-torch`'s changing default rather than the checkpoint that produced
> `mace_mp_energy` in [`LeMat-Bulk-MLIP-Hull`](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk-MLIP-Hull)
> (`medium-0b3`). Every `mace_mp`-hull-based stability/SUN/MSUN result computed before this fix
> mixed two energy scales. The checkpoints are now pinned explicitly.
>
> **Affected historical results are being recomputed**, and the public
> [leaderboard](https://huggingface.co/spaces/LeMaterial/LeMat-GenBench) is being updated 
> with corrected numbers. If you're comparing against previously published SUN/MSUN/stability
> figures, treat them as provisional until this recompute lands — re-run with the
> current `main` if you need current results now.

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/LeMaterial/lemat-genbench.git
cd lemat-genbench

# Install dependencies
uv sync

# Activate the virtual environment (macOS/Linux)
source .venv/bin/activate

# Set up UMA access (required for stability and distribution benchmarks)
huggingface-cli login

# Run a quick benchmark
uv run scripts/run_benchmarks.py --cifs cif_folder --config comprehensive_multi_mlip_hull --name quick_test
```

---

## 📦 Installation

### Prerequisites

- **Python 3.11+**
- **uv** package manager (recommended)
- **HuggingFace account** (for UMA model access)

### Step-by-Step Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/LeMaterial/lemat-genbench.git
   cd lemat-genbench
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```

3. **Activate the virtual environment:**
   ```bash
   # On macOS/Linux:
   source .venv/bin/activate
   
   # On Windows:
   .venv\Scripts\activate
   ```

4. **Set up UMA model access** (required for stability and distribution benchmarks):
   ```bash
   # Request access to UMA model on HuggingFace
   # Visit: https://huggingface.co/facebook/UMA
   # Click "Request access" and wait for approval
   
   # Login to HuggingFace CLI
   huggingface-cli login
   ```

---

## 📊 Benchmark Metrics

| Family | Description | Cost |
|--------|-------------|------|
| `validity` | Structure validation (charge, distance, plausibility) | Low |
| `distribution` | Distribution similarity (JSD, MMD, Fréchet distance) | Medium |
| `diversity` | Structural diversity (element, space group, site number) | Low |
| `novelty` | Novelty vs. LeMat-Bulk reference dataset | Medium |
| `uniqueness` | Internal uniqueness within generated set | Low |
| `stability` | Thermodynamic stability (formation energy, e_above_hull) | High |
| `hhi` | Supply risk assessment (production/reserve concentration) | Low |
| `sun` | Composite metric (Stability + Uniqueness + Novelty) | High |

<details>
<summary><strong>📖 Detailed Metric Descriptions</strong></summary>

### 1. Validity Metrics
- **Charge Neutrality**: Ensures structures are charge-balanced using oxidation state analysis and bond valence calculations
- **Minimum Interatomic Distance**: Validates that atomic distances exceed minimum thresholds based on atomic radii
- **Coordination Environment**: Checks if coordination numbers match expected values for each element
- **Physical Plausibility**: Validates density, lattice parameters, crystallographic format, and symmetry

### 2. Distribution Metrics
- **Jensen-Shannon Distance (JSD)**: Measures similarity of categorical properties (space groups, crystal systems, elemental compositions) between generated and reference materials
- **Maximum Mean Discrepancy (MMD)**: Measures similarity of continuous properties (volume, density) between generated and reference materials using kernel methods
- **Fréchet Distance**: Measures similarity of learned structural representations (embeddings) from MLIPs (ORB, MACE, UMA) between generated and reference materials

> ⚠️ **Note**: MMD calculations use a **15K sample** from LeMat-Bulk dataset due to computational complexity.

### 3. Diversity Metrics
- **Element Diversity**: Measures variety of chemical elements using Vendi scores and Shannon entropy
- **Space Group Diversity**: Measures variety of crystal symmetries present in generated structures
- **Site Number Diversity**: Measures variety in the number of atomic sites per structure
- **Physical Size Diversity**: Measures variety in physical properties (density, lattice parameters, packing factor)

### 4. Novelty Metrics
- **Novelty Ratio**: Fraction of generated structures NOT present in LeMat-Bulk reference dataset
- **BAWL Fingerprinting**: Uses BAWL structure hashing to efficiently compare against ~5M known materials
- **Structure Matcher**: Alternative method using pymatgen StructureMatcher for structural comparison

### 5. Uniqueness Metrics
- **Uniqueness Ratio**: Fraction of unique structures within the generated set (internal diversity)
- **BAWL Fingerprinting**: Uses BAWL structure hashing to identify duplicate structures efficiently
- **Duplicate Detection**: Counts and reports duplicate structures within the generated set

### 6. Stability Metrics
- **Stability Ratio**: Fraction of structures with energy above hull ≤ 0 eV/atom (thermodynamically stable)
- **Metastability Ratio**: Fraction of structures with energy above hull ≤ 0.1 eV/atom (metastable)
- **Mean E_Above_Hull**: Average energy above hull across multiple MLIPs (ORB, MACE, UMA)
- **Formation Energy**: Average formation energy across multiple MLIPs
- **Relaxation Stability**: RMSE between original and relaxed atomic positions
- **Ensemble Statistics**: Mean and standard deviation across MLIP predictions for uncertainty quantification

The per-structure default is pymatgen's PhaseDiagram, as before. For new evaluations, we recommend setting `hull_method: linprog`
under `preprocessor_config` (or `LEMAT_HULL_METHOD=linprog`, or `method="linprog"` on `get_energy_above_hull` in Python).
This solves the same hull as a linear program, giving the same values to about 1e-13 eV/atom in milliseconds and
avoiding the timeouts that drop all of a model's values for structures with many elements. When present, the YAML
key sets the environment variable for the run.

> ⚠️ **Note**: Energy above hull calculations may fail for charged species (e.g., Cs+, Br-) as phase diagrams expect neutral compounds.

Loading ORB switches the whole process to TF32 matmuls, so MACE and UMA also run with TF32. `matmul_precision` under
`preprocessor_config` sets the float32 matmul precision after the models are loaded. The per-structure default, `null`, keeps
whatever the loaders set, as before. `highest` turns TF32 off and is recommended for new evaluations: with TF32 on,
the force noise is close to the relaxation convergence threshold, so many relaxations stall until the step limit.

`relaxation_config` sets the force threshold and the step limit, 0.02 eV/Å and 50 steps by default. The records keep
`relaxation_steps` and `relaxation_converged` for each model. `leaderboard_v2` is the configuration for protocol v2: up to
150 steps, `hull_method: linprog` and `matmul_precision: highest`. Its scores do not compare with v1's.

### 7. HHI (Herfindahl-Hirschman Index)
- **Production HHI**: Measures supply risk based on concentration of element production sources
- **Reserve HHI**: Measures long-term supply risk based on concentration of element reserves

### 8. SUN (Stability, Uniqueness, Novelty)
- **SUN Rate**: Fraction of structures that are simultaneously stable (e_above_hull ≤ 0), unique, and novel
- **MetaSUN Rate**: Fraction of structures that are simultaneously metastable (0 < e_above_hull ≤ 0.1), unique, and novel
- **Combined Rate**: Fraction of structures that are either stable or metastable, unique, and novel

</details>

---

## 🏃‍♂️ Usage

### Score a leaderboard submission

A submission is a folder with a `manifest.yaml` and one structures file of 10,000 unrelaxed structures, as described in
the [submission form](leaderboard/submission-form.md). On a machine with a GPU:

```bash
uv run scripts/score_submission.py path/to/submission path/to/out
```

This relaxes every structure with ORB, MACE and UMA and computes every leaderboard metric. Structures are saved as they
finish: if the run stops, the same command continues where it left off. `path/to/out/bundle` is the leaderboard entry.
Copy it to `leaderboard/local/v2_runs/<submission_id>/` and [build the board](leaderboard/README.md) to see it.

The first run downloads LeMat-Bulk, the energy hulls and the models. UMA needs access to
[facebook/UMA](https://huggingface.co/facebook/UMA) on Hugging Face.

### Basic Usage

These commands use the previous leaderboard's protocol, or run only some of the benchmarks.

```bash
# Run all benchmark families on CIF files in a directory
uv run scripts/run_benchmarks.py --cifs /path/to/cif/directory --config comprehensive_multi_mlip_hull --name my_benchmark

# Run specific benchmark families
uv run scripts/run_benchmarks.py --cifs structures.txt --config comprehensive_multi_mlip_hull --families validity novelty --name custom_run

# Load structures from CSV file
uv run scripts/run_benchmarks.py --csv my_structures.csv --config comprehensive_multi_mlip_hull --name csv_benchmark
```

> 💡 **Tip**: Use configuration `comprehensive_multi_mlip_hull` for results comparable to the previous version of the [leaderboard](https://huggingface.co/spaces/LeMaterial/LeMat-GenBench).

### Batched Multi-MLIP preprocessing

The Multi-MLIP stage evaluates every structure with ORB, MACE and UMA. By default
(`execution_mode: per_structure`) each worker process handles one structure at a
time with all three models. The `batched` mode runs one model at a time on the GPU,
with several worker processes that each evaluate many structures per model call.
Relaxations follow the same protocol as before (ASE `BFGSLineSearch` with
`FrechetCellFilter`, fmax 0.02 eV/Å, at most 50 steps): every structure keeps its
own optimizer, only the model calls are batched, and a finished relaxation's slot is
given to the next structure. Embeddings are still extracted one structure at a time.

Batched mode divides the GPU's free memory equally between workers after reserving
memory for CUDA and other processes. It reduces the worker count when needed, and
`max_atoms_per_worker: auto` sizes each worker's atom budget from its share; a
positive integer sets a fixed initial budget and `null` starts without one. On CPU,
`auto` has no atom budget. Batches that run out of memory are split and the worker
lowers its budget to a size that succeeded. Structures that still fail alone are
retried by one final worker with the whole GPU, restarting relaxations from the input.
Every value that is still missing after that, whatever the cause, is logged once as
a warning.

Batched mode does not use `n_jobs` (`MLIP_PREPROCESSOR_N_JOBS` in the runner) or
the per-structure `timeout`. Instead of a timeout, each relaxation is limited to
`max_requests` model calls; reaching it is recorded as a failed relaxation, as a
line-search failure is. After a worker dies, only the unfinished structures it held
are rerun one at a time in an isolated worker. A structure that kills its isolated
worker is set aside for that model, with a warning for each lost phase. Once those
structures are resolved, the pass resumes its sized worker count, memory shares,
atom budgets, and configured batch size for the remaining work. Repeated
worker deaths without an attributable structure still stop the run. `uma_fixes`
replaces two slow parts of fairchem's UMA code
for batches (the expert-mixing step and the graph construction) with equivalent
faster versions, validated against fairchem 2.3.0. If a source differs or required
attributes are missing, the adapter logs one warning and uses stock fairchem, as
with `uma_fixes: false`.

Per-structure mode is the reference. Batched mode defaults to TF32 off and the
linear-program hull; it matched per-structure mode to about 6e-6 eV/atom with no
label flips on two generators. A startup self-check compares the adapter with the
model's ASE calculator at the start of every run. Batched mode remains experimental
until these results are confirmed by others.

Each batched worker sets `matmul_precision` after loading its model: `highest` is
the default, `high` enables TF32, and `null` is rejected. Batched hull calculations
use `linprog` unless overridden by `hull_method` or `LEMAT_HULL_METHOD`. Explicit
`phase_diagram` emits one warning: it has no timeout here and can block the stage
on structures with many elements.

The self-check runs once per model on up to three structures from the first
assignment, skipping structures larger than the worker's atom budget or whose
predictions fail; it logs the number compared or reports that the check was skipped.
It captures calculator predictions before UMA fixes are applied and stops the run
on disagreement, naming the library version and suggesting `execution_mode: per_structure`.

To use batched mode, set these keys under `preprocessor_config`:

```yaml
preprocessor_config:
  execution_mode: batched
  batched:
    workers_per_model: 8
    structures_per_worker: 16
    max_atoms_per_worker: auto
    uma_fixes: true
    max_requests: 1000
```

### Command Line Options

| Option | Description |
|--------|-------------|
| `--cifs` | Path to directory or file list containing CIF files |
| `--csv` | Path to CSV file containing structures |
| `--config` | Configuration name (default: `comprehensive`) |
| `--name` | Name for this benchmark run (required) |
| `--families` | Specific benchmark families to run (optional) |
| `--fingerprint-method` | Method: `bawl`, `short-bawl`, `structure-matcher`, `pdd` |

<details>
<summary><strong>📥 Input Format Details</strong></summary>

#### Option 1: Directory of CIF Files
```bash
uv run scripts/run_benchmarks.py --cifs /path/to/cif/directory --config comprehensive_multi_mlip_hull --name my_run
```

#### Option 2: File List
Create a text file with CIF paths:
```txt
# my_structures.txt
path/to/structure1.cif
path/to/structure2.cif
path/to/structure3.cif
```

Then run:
```bash
uv run scripts/run_benchmarks.py --cifs my_structures.txt --config comprehensive_multi_mlip_hull --name my_run
```

#### Option 3: CSV File with Structures
```bash
uv run scripts/run_benchmarks.py --csv my_structures.csv --config comprehensive_multi_mlip_hull --name my_csv_run
```

**CSV Format Requirements:**
- Must contain a column named `structure`, `LeMatStructs`, or `cif_string`
- The structure column should contain either:
  - **JSON strings** (pymatgen Structure dictionaries) - recommended
  - **CIF strings** (CIF format text)

**Example CSV format:**
```csv
material_id,structure,other_metadata
0,"{""@module"": ""pymatgen.core.structure"", ""@class"": ""Structure"", ""lattice"": {...}, ""sites"": [...]}",metadata1
1,"{""@module"": ""pymatgen.core.structure"", ""@class"": ""Structure"", ""lattice"": {...}, ""sites"": [...]}",metadata2
```

> **Note:** You can only use one input method at a time (`--cifs` OR `--csv`, not both).

</details>

<details>
<summary><strong>🔧 Fingerprinting Methods</strong></summary>

| Method | Description | Speed | Memory |
|--------|-------------|-------|--------|
| `bawl` | Full BAWL fingerprinting | Fast | Low |
| `short-bawl` | Shortened BAWL fingerprinting (default) | Fast | Low |
| `structure-matcher` | PyMatGen StructureMatcher comparison | Slow | High |
| `pdd` | Packing density descriptor | Medium | Medium |

By default, novelty, uniqueness and SUN use upstream's matching loops. With `structure-matcher`, set the
top-level YAML option `use_reference_index: true` to prune comparisons by reduced composition when the matcher
supports it. Reference rows with 10,000 or more sites stay eligible if they pass the legacy element subset filter.

With indexed matching, novelty and SUN share the reference dataset, index and successful novelty answers
within each process for the same dataset, configuration and size limit. `cache_reference=False` disables
retention on the metric instance. To reload the shared index and recompute answers, call
`lemat_genbench.fingerprinting.reference_index.clear_reference_caches()` before the next evaluation.
Use a fresh metric instance if the previous one retained its reference data.

```bash
# Use structure-matcher for better accuracy (slower)
uv run scripts/run_benchmarks.py \
  --cifs submissions/test \
  --config comprehensive_structure_matcher \
  --name test_run \
  --fingerprint-method structure-matcher
```

</details>

<details>
<summary><strong>🎯 Running Specific Benchmark Families</strong></summary>

#### Single Family
```bash
# Run only validity checks
uv run scripts/run_benchmarks.py --cifs structures/ --config validity --families validity --name validity_only

# Run only stability analysis
uv run scripts/run_benchmarks.py --cifs structures/ --config stability --families stability --name stability_only
```

#### Multiple Families
```bash
# Run validity and novelty (low + medium cost)
uv run scripts/run_benchmarks.py --cifs structures/ --config comprehensive_multi_mlip_hull --families validity novelty --name validity_novelty

# Run diversity, uniqueness, and HHI (all low cost)
uv run scripts/run_benchmarks.py --cifs structures/ --config comprehensive_multi_mlip_hull --families diversity uniqueness hhi --name diversity_analysis

# Run distribution and stability (medium + high cost)
uv run scripts/run_benchmarks.py --cifs structures/ --config comprehensive_multi_mlip_hull --families distribution stability --name distribution_stability
```

#### All Families (Default)
```bash
uv run scripts/run_benchmarks.py --cifs structures/ --config comprehensive_multi_mlip_hull --name full_analysis
```

</details>

---

## 📁 Output

Results are saved to `results/` directory:

```
{run_name}_{config_name}_{timestamp}.json
```

<details>
<summary><strong>📄 Output Structure</strong></summary>

```json
{
  "run_info": {
    "run_name": "my_benchmark",
    "config_name": "comprehensive",
    "timestamp": "20241204_143022",
    "n_structures": 100,
    "benchmark_families": ["validity", "distribution", "diversity", "..."]
  },
  "results": {
    "validity": { "..." },
    "distribution": { "..." },
    "diversity": { "..." }
  },
  "coverage": { "..." }
}
```

`coverage` counts what preprocessing could not compute: structures each preprocessor dropped and, per MLIP, how
many structures have each value (energy, E_hull, embedding, relaxation) and, where the code records one, the reason
for a missing value. Every gap is also logged as a warning.
`run_info.provenance` records the loaded configuration after CLI overrides (including its version),
the hull-method environment override, software versions, Git commit and local modification status, and hardware.
Only `scripts/run_benchmarks.py` writes the coverage block and this run record.

</details>

<details>
<summary><strong>📊 Extract Metrics from JSON</strong></summary>

```bash
# Process a single file
uv run scripts/extract_benchmark_metrics.py results/my_run_comprehensive.json

# Process all JSON files in a directory
uv run scripts/extract_benchmark_metrics.py results_new/ --directory

# Specify custom output directory
uv run scripts/extract_benchmark_metrics.py results/my_run.json --output-dir custom_output/

# Process directory with custom pattern
uv run scripts/extract_benchmark_metrics.py final_results/ --directory --pattern "*comprehensive*.json"
```

</details>

---

<details>
<summary><strong>🔍 More Examples</strong></summary>

### Quick Validation Check
```bash
uv run scripts/run_benchmarks.py --cifs notebooks --config validity --name quick_validity
```

### Full Stability Analysis
```bash
uv run scripts/run_benchmarks.py --cifs my_structures/ --config stability --name stability_analysis
```

### Custom Benchmark Selection
```bash
uv run scripts/run_benchmarks.py --cifs structures.txt --config comprehensive_multi_mlip_hull --families validity novelty uniqueness --name custom_analysis
```

### CSV Input Examples
```bash
# Quick validation of CSV structures
uv run scripts/run_benchmarks.py --csv my_structures.csv --config validity --name csv_validity

# Full analysis of CSV structures
uv run scripts/run_benchmarks.py --csv generated_structures.csv --config comprehensive_multi_mlip_hull --name csv_full_analysis
```

</details>

<details>
<summary><strong>⚠️ Important Notes</strong></summary>

### Computational Requirements
- **MMD Reference Sample**: Uses 15K samples from LeMat-Bulk for computational efficiency
- **MLIP Models**: Requires significant computational resources for stability benchmarks
- **Memory Usage**: Large structure sets may require substantial RAM
- **Structure-Matcher**: More accurate but computationally expensive than BAWL fingerprinting

### Model Access
- **UMA Model**: Requires HuggingFace access approval
- **ORB Models**: Automatically downloaded on first use
- **MACE Models**: Cached locally after first download

### Charged Species Handling
- **Formation Energy**: Works with charged species (Cs+, Br-, etc.)
- **E_above_hull**: May fail for charged species (expected behavior)

### Performance Tips
- **Small Sets**: Use `--families` to run only needed benchmarks
- **Large Sets**: Consider running benchmarks separately for memory efficiency
- **Caching**: Models are cached locally for faster subsequent runs

</details>

<details>
<summary><strong>🛠 Troubleshooting</strong></summary>

### Common Issues

**1. UMA Access Denied:**
```bash
# Ensure you're logged in
huggingface-cli login

# Check access status
huggingface-cli whoami
```

**2. Memory Issues:**
```bash
# Run fewer families at once
uv run scripts/run_benchmarks.py --cifs structures/ --config validity --families validity --name memory_test
```

**3. Timeout Errors:**
- Reduce structure count
- Use faster MLIP models (ORB instead of UMA)
- Increase timeout in configuration

**4. Hull Reference Data:**
- Hull references load from `data/convex_hulls/{dft,mlip}_above_hull_dataset.parquet` when present, otherwise from the `LeMaterial/LeMat-Bulk-MLIP-Hull` dataset on the Hub

**5. Structure-Matcher Performance:**
- Structure-matcher is more accurate but much slower than BAWL
- Consider using for smaller datasets or when accuracy is critical

### Getting Help
- Check the [scripts documentation](scripts/README_benchmark_runner.md)
- Review example configurations in `src/config/`
- Examine test files for usage patterns

</details>

<details>
<summary><strong>📚 References</strong></summary>

### Datasets
- **LeMat-Bulk Dataset**: [HuggingFace](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk)  
  Siron, Martin, et al. "LeMat-Bulk: aggregating, and de-duplicating quantum chemistry materials databases." *AI for Accelerated Materials Design-ICLR 2025*.

### MLIP Models
- **UMA Model**: [HuggingFace](https://huggingface.co/facebook/UMA)  
  Wood, Brandon M., et al. "UMA: A Family of Universal Models for Atoms." *arXiv preprint arXiv:2506.23971* (2025).

- **ORB Models**: [GitHub](https://github.com/orbital-materials/orb-models)  
  Rhodes, Benjamin, et al. "Orb-v3: atomistic simulation at scale." *arXiv preprint arXiv:2504.06231* (2025).

- **MACE Models**: [GitHub](https://github.com/ACEsuit/mace)  
  Batatia, Ilyes, et al. "MACE: Higher order equivariant message passing neural networks for fast and accurate force fields." *Advances in Neural Information Processing Systems 35* (2022): 11423-11436.

### Core Metrics and Methods

**Distribution Metrics:**
- **Fréchet Distance**: [FCD Implementation](https://github.com/bioinf-jku/FCD/blob/master/fcd/utils.py)
- **Maximum Mean Discrepancy (MMD)**: [Gretton et al. (2012)](https://jmlr.org/papers/v13/gretton12a.html)  
  Gretton, Arthur, et al. "A kernel two-sample test." *JMLR 13.1* (2012): 723-773.
- **Jensen-Shannon Distance**: [Lin (1991)](https://ieeexplore.ieee.org/document/86638)  
  Lin, Jianhua. "Divergence measures based on the Shannon entropy." *IEEE Transactions on Information Theory 37.1* (2002): 145-151.

**Diversity Metrics:**
- **Vendi Score**: [Friedman & Dieng (2023)](https://arxiv.org/abs/2210.02410)  
  Friedman, Dan, and Adji Bousso Dieng. "The vendi score: A diversity evaluation metric for machine learning." *arXiv preprint arXiv:2210.02410* (2022).

**Supply Risk Metrics:**
- **Herfindahl-Hirschman Index (HHI)**: [Mansouri Tehrani et al.](https://link.springer.com/article/10.1007/s40192-017-0085-4)  
  Mansouri Tehrani, Aria, et al. "Balancing mechanical properties and sustainability in the search for superhard materials." *Integrating Materials and Manufacturing Innovation 6.1* (2017): 1-8.

</details>

---

## 📄 License

This project is licensed under the Apache License - see the [LICENSE](LICENSE) file for details.

---

## 📝 Citation

If you use LeMat-GenBench in your research, please cite:

```bibtex
@article{betala2025lemat,
  title     = {LeMat-GenBench: A Unified Evaluation Framework for Crystal Generative Models},
  author    = {Betala, Siddharth and Gleason, Samuel P. and Ramlaoui, Ali and Xu, Andy and 
               Channing, Georgia and Levy, Daniel and Fourrier, Cl{\'e}mentine and Kazeev, Nikita and 
               Joshi, Chaitanya K. and Kaba, S{\'e}kou-Oumar and Therrien, F{\'e}lix and 
               Hernandez-Garcia, Alex and Mercado, Roc{\'\i}o and Krishnan, N. M. Anoop and 
               Duval, Alexandre},
  journal   = {arXiv preprint arXiv:2512.04562},
  year      = {2025}
}
```
