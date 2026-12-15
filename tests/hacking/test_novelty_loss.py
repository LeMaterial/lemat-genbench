"""Novelty lost after relaxation on a hand-counted table."""

import pandas as pd
import pytest
from per_attempt_fixture import pairs, table, write_package

from lemat_genbench.hacking import novelty_loss


def synthetic():
    """Six attempts; 5 is invalid as submitted. Novel: 0, 1, 2, 4."""
    return table(
        6,
        novel=[True, True, True, False, True, None],
        unique=[True, True, False, True, True, None],
        relaxed_valid_orb=[True, True, True, True, False, False],
        relaxed_novel_orb=[True, False, True, False, False, False],
        relaxed_unique_orb=[True, True, True, False, False, False],
        relaxed_valid_mace=[True, True, True, True, True, False],
        relaxed_novel_mace=[True, True, True, False, True, False],
        relaxed_unique_mace=[True, True, False, True, True, False],
        relaxed_valid_uma=[True, True, False, True, True, False],
        relaxed_novel_uma=[False, False, False, False, True, False],
        relaxed_unique_uma=[True, True, False, True, True, False],
    )


def test_hand_count():
    row = novelty_loss.novelty_loss(synthetic())
    # Novel and relaxed-valid: orb 3 (keeps 2), mace 4 (keeps 4), uma 3 (keeps 1).
    assert row["L_orb_pct"] == pytest.approx(100 / 3)
    assert row["L_mace_pct"] == pytest.approx(0)
    assert row["L_uma_pct"] == pytest.approx(200 / 3)
    assert row["L_pct"] == pytest.approx(100 / 3)
    assert row["D_pt"] == pytest.approx(100 * (4 - 7 / 3) / 6)
    assert row["novel_raw_per_valid_pct"] == pytest.approx(80)
    assert row["unique_raw_per_valid_pct"] == pytest.approx(80)
    assert row["novel_relaxed_per_relaxedvalid_pct"] == pytest.approx(
        100 * (2 / 4 + 4 / 5 + 1 / 4) / 3
    )
    assert row["unique_relaxed_per_relaxedvalid_pct"] == pytest.approx(
        100 * (3 / 4 + 4 / 5 + 4 / 4) / 3
    )


def test_lost_per_attempt():
    # orb loses 1, uma loses 0 and 1, mace none: the numerators of L_m
    lost = novelty_loss.lost_per_attempt(synthetic())
    assert lost.tolist() == pytest.approx([1 / 3, 2 / 3, 0, 0, 0, 0])


def test_relaxed_novel_outside_novel_and_valid_is_an_error():
    t = synthetic()
    t.loc[3, "relaxed_novel_orb"] = True
    with pytest.raises(ValueError):
        novelty_loss.novelty_loss(t)


def test_command_line(tmp_path):
    write_package(tmp_path, "toy__mp20__fresh", synthetic(), pairs([]))
    out = tmp_path / "out.csv"
    novelty_loss.main(["--package", str(tmp_path), "--out", str(out)])
    got = pd.read_csv(out)
    assert got.loc[0, "set"] == "toy__mp20__fresh"
    assert got.loc[0, "L_pct"] == pytest.approx(100 / 3)
