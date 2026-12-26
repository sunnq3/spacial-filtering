"""Rows A1-C7 of REQUIREMENTS.md: 24 photos x 5 seeds, worst case."""
import pytest

import photos


@pytest.fixture(scope="session")
def results():
    return photos.judge_all()


@pytest.mark.parametrize("row", photos.ROWS)
def test_worst_case(results, row):
    known = [(x["rows"][row], x["photo"], x["seed"]) for x in results if x["rows"][row] is not None]
    worst = (min if photos.ROWS[row][3] else max)(known)
    name, unit, limit, high = photos.ROWS[row]
    assert photos.passes(row, worst[0]), f"{name}: {worst[0]:.2f} {unit} (limit {limit}), photo {worst[1]} seed {worst[2]}"
