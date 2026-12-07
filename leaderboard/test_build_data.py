import pytest
from build_data import prototype


@pytest.mark.parametrize(
    "cell",
    [
        (None, None, None),
        (float("nan"), float("nan"), ["Li"]),
        ([3, 0, 0, 0, 3, 0, 0, 0, 3], float("nan"), ["Li"]),
    ],
)
def test_missing_geometry_has_no_prototype(cell):
    assert prototype(cell) == ""


def test_valid_cell_has_a_prototype():
    assert prototype(([3, 0, 0, 0, 3, 0, 0, 0, 3], [0, 0, 0], ["Li"])) == "221:a"
