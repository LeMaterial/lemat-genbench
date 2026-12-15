"""Tests for the linear program convex hull in ``preprocess/reference_energies.py``.

``hull_energy_per_atom`` must agree with pymatgen's ``PhaseDiagram`` to 1e-9 eV/atom, and
``get_energy_above_hull`` must return what the ``PhaseDiagram`` version returned, errors included.
"""

from collections import Counter

import numpy as np
import pytest
from hull_helpers import (
    POOL,
    TOL,
    fractions,
    phase_diagram_e_above_hull,
    random_entries,
    random_target,
)
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Species

from lemat_genbench.preprocess import reference_energies
from lemat_genbench.preprocess.reference_energies import get_energy_above_hull


@pytest.mark.parametrize("n_elements", [1, 2, 3, 4, 5])
def test_hull_energy_matches_phase_diagram(n_elements):
    from lemat_genbench.preprocess.reference_energies import hull_energy_per_atom

    rng = np.random.default_rng(n_elements)
    for _ in range(10):
        elements = [str(el) for el in rng.choice(POOL, n_elements, replace=False)]
        entries = random_entries(rng, elements, n_compounds=6 * n_elements)
        diagram = PhaseDiagram([PDEntry(Composition(c), e) for c, e in entries])
        ref_x = np.stack([fractions(c, elements) for c, _ in entries])
        ref_e = np.array([e / sum(c.values()) for c, e in entries])
        targets = [random_target(rng, elements) for _ in range(10)]
        targets += [
            entries[i][0] for i in rng.choice(len(entries), 3, replace=False)
        ]  # on reference points
        for target in targets:
            expected = diagram.get_hull_energy_per_atom(Composition(target))
            got = hull_energy_per_atom(ref_x, ref_e, fractions(target, elements))
            assert abs(got - expected) <= TOL, (target, got, expected)


def test_hull_energy_raises_when_infeasible():
    from lemat_genbench.preprocess.reference_energies import hull_energy_per_atom

    ref_x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]])
    ref_e = np.array([-3.0, -4.0, -4.2])
    with pytest.raises(ValueError):
        hull_energy_per_atom(ref_x, ref_e, np.array([0.4, 0.4, 0.2]))


@pytest.mark.parametrize("seed", range(5))
def test_energy_above_hull_matches_phase_diagram(patched_hull_data, seed):
    rng = np.random.default_rng(100 + seed)
    system = [str(el) for el in rng.choice(POOL, 6, replace=False)]
    entries = random_entries(rng, system, n_compounds=40)
    patched_hull_data(entries)
    for _ in range(20):
        counts = random_target(rng, system[:4])
        composition = Composition(counts)
        total_energy = composition.num_atoms * rng.normal(-3.3, 0.7)
        expected = phase_diagram_e_above_hull(entries, composition, total_energy)
        got = get_energy_above_hull(total_energy, composition, method="linprog")
        assert abs(got - expected) <= TOL, (counts, got, expected)


def test_energy_above_hull_with_charged_species(patched_hull_data):
    entries = [
        ({"Fe": 2}, -16.0),
        ({"O": 2}, -9.8),
        ({"Fe": 2, "O": 3}, -38.0),
        ({"Fe": 3, "O": 4}, -52.0),
    ]
    patched_hull_data(entries)
    charged = Composition({Species("Fe", 3): 2, Species("O", -2): 3})
    neutral = Composition({"Fe": 2, "O": 3})
    expected = phase_diagram_e_above_hull(entries, neutral, -37.5)
    assert abs(get_energy_above_hull(-37.5, charged, method="linprog") - expected) <= TOL
    assert abs(get_energy_above_hull(-37.5, neutral, method="linprog") - expected) <= TOL


def test_energy_above_hull_float32_energy(patched_hull_data):
    """A float32 total energy gives a float64 result, as with PhaseDiagram."""
    entries = [({"Fe": 2}, -16.0), ({"O": 2}, -9.8), ({"Fe": 2, "O": 3}, -38.0)]
    patched_hull_data(entries)
    composition = Composition("Fe3O4")
    energy = np.float32(-48.123457)
    got = get_energy_above_hull(energy, composition, method="linprog")
    assert isinstance(got, np.float64)
    assert abs(got - phase_diagram_e_above_hull(entries, composition, energy)) <= TOL


def test_energy_above_hull_missing_element_raises(patched_hull_data):
    patched_hull_data([({"Fe": 1}, -8.0), ({"O": 2}, -9.8), ({"Fe": 2, "O": 3}, -38.0)])
    with pytest.raises(ValueError):
        get_energy_above_hull(-30.0, Composition("LiFeO2"), method="linprog")


def test_energy_above_hull_missing_terminal_entry_raises(patched_hull_data):
    """No elemental reference for O: PhaseDiagram refused this, so the linear program must refuse it too."""
    patched_hull_data(
        [({"Fe": 1}, -8.0), ({"Fe": 1, "O": 1}, -12.0), ({"Fe": 2, "O": 3}, -38.0)]
    )
    with pytest.raises(ValueError):
        get_energy_above_hull(-40.0, Composition("Fe3O4"), method="linprog")


def test_energy_above_hull_with_duplicate_reference_index(patched_hull_data):
    entries = [
        ({"Fe": 1}, -8.0),
        ({"Li": 1}, -2.0),
        ({"O": 2}, -9.8),
        ({"Fe": 2, "O": 3}, -38.0),
    ]
    df, _ = patched_hull_data(entries)
    df.index = [4, 4, 2, 4]
    composition = Composition("Fe2O3")
    expected = phase_diagram_e_above_hull(entries, composition, -37.5)
    value = get_energy_above_hull(-37.5, composition, method="linprog")
    assert abs(value - expected) <= TOL


def test_energy_above_hull_rejects_matrix_shorter_than_table(
    patched_hull_data, monkeypatch
):
    """A matrix missing the last table row would silently drop that reference."""
    _, matrix = patched_hull_data(
        [
            ({"Fe": 1}, -8.0),
            ({"O": 2}, -9.8),
            ({"Fe": 2, "O": 3}, -38.0),
            ({"Fe": 3, "O": 4}, -60.0),
        ]
    )
    monkeypatch.setattr(
        reference_energies,
        "_retrieve_matrix",
        lambda hull_type="dft", threshold=0.001: matrix[:-1],
    )
    with pytest.raises(ValueError, match="composition matrix has 3 rows"):
        get_energy_above_hull(-37.5, Composition("Fe2O3"), method="linprog")


@pytest.mark.parametrize("fraction_sum", [1.0 - 1e-8, 1.0 + 1e-8, np.nan])
def test_energy_above_hull_rejects_corrupted_fraction_row(
    patched_hull_data, fraction_sum
):
    df, _ = patched_hull_data(
        [({"Fe": 1}, -8.0), ({"O": 2}, -9.8), ({"Fe": 2, "O": 3}, -38.0)]
    )
    fractions, _ = reference_energies._hull_reference_arrays(df, "dft", 0.001)
    fractions.data[fractions.indptr[2] : fractions.indptr[3]] *= fraction_sum
    with pytest.raises(ValueError, match="atomic fractions must sum to 1 within 1e-9"):
        get_energy_above_hull(-37.5, Composition("Fe2O3"), method="linprog")


def test_energy_above_hull_for_many_elements(patched_hull_data):
    """The linear program supports ten-element reference systems."""
    rng = np.random.default_rng(7)
    system = [str(el) for el in rng.choice(POOL, 10, replace=False)]
    entries = random_entries(rng, system, n_compounds=400)
    patched_hull_data(entries)
    composition = Composition(Counter({el: 1 for el in system}))
    value = get_energy_above_hull(-35.0, composition, method="linprog")
    assert np.isfinite(value)
