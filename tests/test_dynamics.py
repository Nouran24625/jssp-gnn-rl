import numpy as np

from jssp.dynamics import Severity, sample_scenario, static_scenario
from jssp.instances import random_instance

from helpers import SEVERITIES

INST = random_instance(10, 10, np.random.default_rng(1))


def same(a, b):
    return a.windows == b.windows and all(
        np.array_equal(getattr(a, f), getattr(b, f))
        for f in ("machines", "times", "real_times", "release", "due")
    )


def test_deterministic():
    a = sample_scenario(INST, 3, SEVERITIES["medium"])
    assert same(a, sample_scenario(INST, 3, SEVERITIES["medium"]))
    assert not same(a, sample_scenario(INST, 4, SEVERITIES["medium"]))


def test_none_equals_static():
    assert same(sample_scenario(INST, 0, SEVERITIES["none"]), static_scenario(INST))


def test_windows_sorted_and_disjoint():
    scenario = sample_scenario(INST, 0, SEVERITIES["high"])
    assert any(scenario.windows)
    for windows in scenario.windows:
        previous_end = 0
        for start, end in windows:
            assert previous_end < start < end
            previous_end = end


def test_arrivals_and_noise():
    scenario = sample_scenario(INST, 0, SEVERITIES["medium"])
    assert scenario.n_jobs == 12 and scenario.n_initial == 10
    assert (scenario.release[:10] == 0).all() and (scenario.release[10:] > 0).all()
    assert scenario.real_times.min() >= 1
    assert not np.array_equal(scenario.real_times, scenario.times)


def test_cutting_arrivals_leaves_other_disruptions_unchanged():
    medium = SEVERITIES["medium"]
    without = Severity("no_arrivals", medium.mtbf_factor, medium.repair_factor, medium.sigma, 0.0)
    a, b = sample_scenario(INST, 5, medium), sample_scenario(INST, 5, without)
    assert a.windows == b.windows
    np.testing.assert_array_equal(a.real_times[:10], b.real_times)
