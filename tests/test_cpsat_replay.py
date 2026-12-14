"""CP-SAT: optimality on small cases, replay through the env, hindsight bound, causality."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("ortools")

from jssp.cpsat import plan_action, replan, run_reactive, solve_offline  # noqa: E402
from jssp.dynamics import sample_scenario
from jssp.env import VecEnv
from jssp.evaluate import schedule_metrics
from jssp.heuristics import RULES, run_rule
from jssp.instances import random_instance

from helpers import SEVERITIES, make_scenario, static_random


def test_hand_worked_optimum_with_breakdown():
    scenario = make_scenario([[0]], [[10]], windows={0: [(4, 7)]})
    result = solve_offline(scenario, 10, workers=1)
    assert (result.status, result.makespan, result.bound) == ("OPTIMAL", 17, 17)


@pytest.mark.parametrize("seed", range(5))
def test_replaying_the_optimal_start_order_reproduces_the_makespan(seed):
    scenario = static_random(seed, 6, 6)
    result = solve_offline(scenario, 30, workers=8)
    assert result.status == "OPTIMAL"
    assert schedule_metrics(scenario, result.start, result.end)["feasible"]
    env = VecEnv()
    obs = env.reset([scenario])
    while not env.done[0]:
        obs, _, _ = env.step(np.array([plan_action(result.start, env, obs["mask"])]))
    assert int(env.makespan()[0]) == result.makespan


@pytest.mark.parametrize("severity", ["medium", "high"])
def test_hindsight_bounds_every_online_method(severity):
    for seed in range(3):
        inst = random_instance(5, 5, np.random.default_rng(seed))
        scenario = sample_scenario(inst, seed, SEVERITIES[severity])
        best = solve_offline(scenario, 30, workers=8)
        assert best.status == "OPTIMAL"
        assert schedule_metrics(scenario, best.start, best.end)["feasible"]
        online = [run_rule(rule, [scenario]) for rule in RULES]
        online.append(run_reactive(scenario, 5, workers=1)[0])
        for env in online:
            metrics = schedule_metrics(scenario, *env.schedule(0))
            assert metrics["feasible"] and metrics["makespan"] >= best.makespan


def test_reactive_is_optimal_without_disruptions():
    scenario = static_random(2, 5, 5)
    env, stats = run_reactive(scenario, 10, workers=1)
    assert int(env.makespan()[0]) == solve_offline(scenario, 30).makespan
    assert stats.solves > 1 and stats.failed_solves == 0


def test_reactive_cannot_see_the_future():
    """A job arriving at tau and later breakdowns do not change any decision before tau."""
    inst = random_instance(5, 5, np.random.default_rng(4))
    scenario = sample_scenario(inst, 0, SEVERITIES["none"])
    tau = scenario.scale // 2
    later = replace(
        scenario,
        windows=tuple(((tau + 5, tau + 90),) for _ in range(5)),
    )

    def decisions(s):
        env, _ = run_reactive(s, 10, workers=1)
        start, _ = env.schedule(0)
        return start

    a, b = decisions(scenario), decisions(later)
    early = a < tau - 99  # started, hence decided, well before tau
    assert early.sum() >= 5
    np.testing.assert_array_equal(a[early], b[early])


def test_reactive_is_reproducible_even_when_the_limit_cuts_solves_off():
    inst = random_instance(10, 10, np.random.default_rng(0))
    scenario = sample_scenario(inst, 0, SEVERITIES["medium"])
    (a, stats_a), (b, stats_b) = (run_reactive(scenario, 0.01) for _ in range(2))
    assert stats_a.unproven_solves + stats_a.failed_solves > 0  # the limit did bind
    assert stats_a == stats_b
    np.testing.assert_array_equal(a.schedule(0)[0], b.schedule(0)[0])


def test_replan_breaks_makespan_ties_by_total_completion_time():
    # One machine: every order has makespan 9; only shortest-first gives the least total completion.
    env = VecEnv()
    env.reset([make_scenario([[0], [0], [0]], [[5], [1], [3]])])
    plan, status, tie_status = replan(env)
    assert (status, tie_status) == ("OPTIMAL", "OPTIMAL")
    assert plan.ravel().tolist() == [4, 0, 1]
