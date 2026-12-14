import numpy as np
import pytest

from jssp.validator import validate_schedule

from helpers import make_scenario

SCENARIO = make_scenario([[0, 1], [1, 0]], [[3, 2], [2, 1]], windows={0: [(10, 12)]})
START = np.array([[0, 3], [0, 3]])
END = np.array([[3, 5], [2, 4]])


def check(start=START, end=END, makespan=5):
    return validate_schedule(SCENARIO, start, end, makespan)


def test_accepts_valid_schedule():
    assert check() == []


@pytest.mark.parametrize(
    "cell, new_start, new_end, expected",
    [
        ((1, 1), 1, 2, "precedence"),  # before its predecessor ends
        ((1, 1), 2, 3, "overlaps"),  # collides with job 0 on machine 0
        ((1, 1), 9, 11, "duration"),
        ((1, 1), 11, 12, "breakdown"),
        ((1, 1), -1, -1, "not scheduled"),
    ],
)
def test_rejects_violations(cell, new_start, new_end, expected):
    start, end = START.copy(), END.copy()
    start[cell], end[cell] = new_start, new_end
    assert any(expected in e for e in check(start, end, int(end.max())))


def test_rejects_wrong_makespan():
    assert any("makespan" in e for e in check(makespan=4))


def test_rejects_early_start_of_arriving_job():
    scenario = make_scenario([[0]], [[2]], release=[5])
    errors = validate_schedule(scenario, np.array([[4]]), np.array([[6]]))
    assert any("release" in e for e in errors)
