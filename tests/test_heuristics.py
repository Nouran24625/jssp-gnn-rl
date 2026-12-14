"""Dispatching rules: hand-worked choices, determinism, feasibility under every severity."""
import numpy as np
import pytest

from jssp.dynamics import sample_scenario
from jssp.env import VecEnv
from jssp.evaluate import schedule_metrics
from jssp.heuristics import RULES, run_rule, select
from jssp.instances import random_instance

from helpers import SEVERITIES, make_scenario

# Three jobs on three machines: distinct first durations, total work and due dates.
MACHINES = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
TIMES = [[2, 9, 9], [7, 1, 1], [4, 2, 2]]


@pytest.mark.parametrize(
    "rule, job",
    [("FIFO", 0), ("SPT", 0), ("LPT", 1), ("MWKR", 0), ("MOPNR", 0), ("CR", 0)],
)
def test_first_choice(rule, job):
    env = VecEnv()
    obs = env.reset([make_scenario(MACHINES, TIMES)])
    assert select(rule, env, obs["mask"])[0] == job * 3


def test_rules_follow_progress():
    env = VecEnv()
    obs = env.reset([make_scenario(MACHINES, TIMES)])
    obs, _, _ = env.step(np.array([0]))  # job0 has started: 2 operations left, 18 work
    mask = obs["mask"]
    # job0 cannot start its next operation before 2; jobs 1 and 2 can start at 0.
    assert env.candidate_starts()[0, [1, 3, 6]].tolist() == [2, 0, 0]
    assert select("MOPNR", env, mask)[0] == 3  # jobs 1 and 2 tie; lowest id wins
    assert select("MWKR", env, mask)[0] == 3  # job0 has most work (18) but would idle machines
    assert select("SPT", env, mask)[0] == 6  # 4 < 7


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("severity", ["none", "high"])
def test_rules_give_feasible_schedules(rule, severity):
    scenarios = [
        sample_scenario(random_instance(6, 6, np.random.default_rng(s)), s, SEVERITIES[severity])
        for s in range(3)
    ]
    env = run_rule(rule, scenarios, seed=1)
    again = run_rule(rule, scenarios, seed=1)
    for b, scenario in enumerate(scenarios):
        assert schedule_metrics(scenario, *env.schedule(b))["feasible"]
        np.testing.assert_array_equal(env.schedule(b)[0], again.schedule(b)[0])
