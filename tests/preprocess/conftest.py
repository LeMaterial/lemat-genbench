"""Fixtures for hull reference datasets."""

import pytest
from hull_helpers import entries_dataframe

from lemat_genbench.preprocess import reference_energies


@pytest.fixture
def patched_hull_data(monkeypatch):
    def install(entries):
        df, matrix = entries_dataframe(entries)
        monkeypatch.setattr(
            reference_energies,
            "_retrieve_df",
            lambda hull_type="dft", threshold=0.001: df,
        )
        monkeypatch.setattr(
            reference_energies,
            "_retrieve_matrix",
            lambda hull_type="dft", threshold=0.001: matrix,
        )
        return df, matrix

    return install
