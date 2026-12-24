"""Shared reference data and PhaseDiagram comparisons for hull tests."""

import numpy as np
import pandas as pd
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition

from lemat_genbench.preprocess.reference_energies import one_hot_encode_composition

POOL = ["Li", "O", "Fe", "Mn", "P", "S", "Cu", "Zn", "Ga", "N", "Mg", "Si"]
TOL = 1e-9  # eV/atom


def random_entries(rng, elements, n_compounds):
    """Elemental polymorphs for every element plus random compounds, as (counts, total energy) pairs."""
    entries = []
    for el in elements:
        for _ in range(int(rng.integers(1, 3))):
            n = int(rng.integers(1, 5))
            entries.append(({el: n}, n * rng.normal(-3.0, 1.0)))
    for _ in range(n_compounds):
        k = int(rng.integers(2, len(elements) + 1)) if len(elements) > 1 else 1
        counts = {
            el: int(rng.integers(1, 5)) for el in rng.choice(elements, k, replace=False)
        }
        entries.append((counts, sum(counts.values()) * rng.normal(-3.5, 1.0)))
    return entries


def random_target(rng, elements):
    k = int(rng.integers(1, len(elements) + 1))
    return {
        el: int(rng.integers(1, 7)) for el in rng.choice(elements, k, replace=False)
    }


def fractions(counts, elements):
    total = sum(counts.values())
    return np.array([counts.get(el, 0) / total for el in elements])


def entries_dataframe(entries):
    """A reference table in the format of LeMat's hull datasets (float32 energies), and its element matrix."""
    df = pd.DataFrame(
        {
            "species_at_sites": [
                [el for el, n in c.items() for _ in range(n)] for c, _ in entries
            ],
            "energy": np.array([e for _, e in entries], dtype=np.float32),
        }
    )
    matrix = np.stack([one_hot_encode_composition(list(c)) for c, _ in entries])
    return df, matrix


def phase_diagram_e_above_hull(entries, composition, total_energy):
    """The previous implementation of get_energy_above_hull, on the same filtered entries.

    Table energies are rounded to float32, as stored in the table, and read back as floats, as the previous
    implementation did through DataFrame.iterrows.
    """
    elements = {str(el) for el in composition.elements}
    pd_entries = [
        PDEntry(Composition(c), float(np.float32(e)))
        for c, e in entries
        if set(c) <= elements
    ]
    diagram = PhaseDiagram(pd_entries)
    return diagram.get_decomp_and_e_above_hull(
        PDEntry(composition, total_energy), allow_negative=True
    )[1]
