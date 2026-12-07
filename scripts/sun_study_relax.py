"""Cluster side of the SUN study's relaxation checks: relax structures with one MLIP.

The benchmark measures relaxed candidates against hulls built from MLIP energies at the DFT
geometry, and caps the candidates' relaxation at 50 steps. This relaxes hull references and
step-capped candidates with the benchmark's settings (BFGSLineSearch on a FrechetCellFilter,
fmax 0.02) and records the energy at each checkpoint: a row with ``"checkpoints": [50, 150]``
reports the energy after 50 and after 150 steps of one continuous run. Rows already in the
output are skipped, so a preempted job resumes where it stopped.

python sun_study_relax.py MLIP rows.json out.jsonl
"""

import json
import sys
import time
from pathlib import Path

import torch
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGSLineSearch

from lemat_genbench.models.registry import get_calculator

# As in run_benchmarks.py's default MLIP configs.
CONFIGS = {
    "orb": {
        "model_type": "orb_v3_conservative_inf_omat",
        "hull_type": "orb_conserv_inf",
    },
    "mace": {"model_type": "mp", "hull_type": "mace_mp"},
    "uma": {"task": "omat", "hull_type": "uma"},
}
FMAX = 0.02

mlip, src, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
done = set()
if dest.exists():
    done = {json.loads(line)["id"] for line in dest.open() if line.endswith("\n")}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
calc = get_calculator(mlip, device=device, **CONFIGS[mlip])._get_ase_calculator()
rows = [r for r in json.loads(src.read_text()) if r["id"] not in done]
print(f"{mlip} on {device}: {len(done)} done, {len(rows)} to go", flush=True)
with dest.open("a") as out:
    for k, r in enumerate(rows):
        atoms = Atoms(
            r["species"], scaled_positions=r["frac_coords"], cell=r["lattice"], pbc=True
        )
        atoms.calc = calc
        start = time.time()
        row = {"id": r["id"], "n": len(atoms), "volume_0": atoms.get_volume()}
        try:
            row["e_0"] = float(atoms.get_potential_energy())
            dyn = BFGSLineSearch(FrechetCellFilter(atoms), logfile=None)
            for steps in r["checkpoints"]:
                dyn.run(fmax=FMAX, steps=steps - dyn.get_number_of_steps())
                row[f"e_{steps}"] = float(atoms.get_potential_energy())
                row[f"steps_{steps}"] = dyn.get_number_of_steps()
                row[f"volume_{steps}"] = atoms.get_volume()
        except Exception as e:  # noqa: BLE001 - record the failure and go on
            row["error"] = repr(e)[:300]
        row["seconds"] = round(time.time() - start, 2)
        out.write(json.dumps(row) + "\n")
        out.flush()
        if k % 500 == 0:
            print(f"{k}/{len(rows)} {row}", flush=True)
print("RELAX_DONE", flush=True)
