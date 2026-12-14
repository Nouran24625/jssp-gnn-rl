"""Transitions: hand-worked cases, static equivalence with L2D insertion, causality."""
from dataclasses import replace

import numpy as np
import pytest

from jssp.dynamics import Scenario, sample_scenario
from jssp.env import VecEnv, JSSPEnv
from jssp.instances import random_instance

from helpers import SEVERITIES, assert_feasible, make_scenario, rollout, static_random

M2 = [[0, 1], [1, 0]]


def test_insertion_into_gap():
    # job0: M0(3) then M1(2); job1: M1(2) then M0(1)
    env = JSSPEnv()
    env.reset(make_scenario(M2, [[3, 2], [2, 1]]))
    env.step(0)
    env.step(1)  # job0 op1 on M1 at 3
    obs, _, _ = env.step(2)  # job1 op0 fits before it, in [0, 2)
    start, end = env.schedule()
    assert (start[1, 0], end[1, 0], start[0, 1]) == (0, 2, 3)
    assert obs["mpred"][1] == 2 and obs["mpred"][2] == -1


def test_appends_when_gap_too_small():
    env = JSSPEnv()
    env.reset(make_scenario(M2, [[3, 2], [4, 1]]))
    env.step(0)
    env.step(1)
    env.step(2)  # needs 4 units, the gap before job0 op1 is only 3
    start, _ = env.schedule()
    assert (start[0, 1], start[1, 0]) == (3, 5)


def reference_insertion(scenario: Scenario, actions):
    """Independent plain-Python L2D left-shift for static instances."""
    m = scenario.n_machines
    intervals = [[] for _ in range(m)]
    job_end = [0] * scenario.n_jobs
    start = np.zeros((scenario.n_jobs, m), int)
    for action in actions:
        j, k = divmod(action, m)
        machine, p = scenario.machines[j, k], scenario.times[j, k]
        s = job_end[j]
        for busy_start, busy_end in sorted(intervals[machine]):
            if s + p <= busy_start:
                break
            s = max(s, busy_end)
        intervals[machine].append((s, s + p))
        job_end[j] = s + p
        start[j, k] = s
    return start


@pytest.mark.parametrize("seed", range(20))
def test_static_equals_l2d_insertion(seed):
    scenario = static_random(seed, 8, 5)
    env, _, _, actions = rollout(scenario, seed)
    np.testing.assert_array_equal(env.schedule()[0], reference_insertion(scenario, actions))


@pytest.mark.parametrize("severity", ["none", "low", "medium", "high"])
def test_random_rollouts_are_feasible_and_time_moves_forward(severity):
    for seed in range(8):
        inst = random_instance(6, 6, np.random.default_rng(seed))
        scenario = sample_scenario(inst, seed, SEVERITIES[severity])
        env, _, observations, actions = rollout(scenario, seed)
        assert_feasible(env, scenario)
        assert len(actions) == scenario.n_jobs * 6
        clock = [int(o["t"]) for o in observations]
        assert clock == sorted(clock)


def test_interrupted_operation_restarts_after_repair():
    scenario = make_scenario([[0]], [[10]], windows={0: [(4, 7)]})
    env = JSSPEnv()
    env.reset(scenario)
    _, _, done = env.step(0)
    start, end = env.schedule()
    assert done and (start[0, 0], end[0, 0]) == (7, 17)
    assert_feasible(env, scenario)


def test_noise_revealed_only_when_operation_starts():
    # job1 queues behind job0 on M0; job2 keeps a decision due at t = 0, so job1 has not started.
    machines = [[0, 1], [0, 1], [1, 0]]
    times = [[5, 1], [5, 1], [1, 1]]
    scenario = make_scenario(machines, times, real=[[8, 1], [2, 1], [1, 1]])
    env = JSSPEnv()
    obs = env.reset(scenario)
    assert not obs["x"][:, 5].any()
    obs, _, _ = env.step(0)  # job0 op0 starts at once: its real duration 8 is revealed
    assert obs["x"][0, 5] == 1 and obs["x"][0, 4] == pytest.approx(8 / 5)
    obs, _, _ = env.step(2)  # queued after job0
    start, _ = env.schedule()
    assert int(obs["t"]) == 0 and start[1, 0] == 8
    assert obs["x"][2, 5] == 0 and obs["x"][2, 4] == pytest.approx(5 / 5)


def test_arriving_job_hidden_until_release():
    scenario = make_scenario([[0, 1], [0, 1]], [[3, 3], [2, 2]], release=[0, 4])
    env = JSSPEnv()
    obs = env.reset(scenario)
    assert obs["present"].tolist() == [True, True, False, False]
    assert not obs["x"][2:].any()
    env.step(0)
    obs, _, _ = env.step(1)  # nothing left to decide: the clock jumps to the arrival
    assert int(obs["t"]) == 4 and obs["present"].all() and obs["mask"][2]


def test_future_is_invisible():
    """Two futures that agree before tau give identical observations before tau."""
    inst = random_instance(6, 6, np.random.default_rng(3))
    a = sample_scenario(inst, 11, SEVERITIES["high"])
    tau = a.scale // 2
    # Make sure one job arrives after tau, so there is a future arrival to hide.
    a = replace(a, release=np.append(a.release[:-1], tau + 20))

    def run(scenario):
        env = JSSPEnv()
        obs, done, seen = env.reset(scenario), False, []
        while not done:
            seen.append(obs)
            obs, _, done = env.step(int(np.flatnonzero(obs["mask"])[0]))
        return env, seen

    env_a, seen_a = run(a)
    # Change everything that only becomes known at or after tau: later breakdowns, the duration of
    # operations that have not started before tau, and the release of jobs that arrive later.
    windows = tuple(tuple(w for w in ws if w[0] < tau) for ws in a.windows)
    calm = replace(a, windows=windows)
    # With no later breakdowns, an operation starting at or after tau was never seen before tau,
    # unless it is a restart: those begin exactly where an earlier repair ends, so skip them.
    start = run(calm)[0].schedule()[0]
    restart = np.array(
        [
            [start[j, k] in [we for _, we in windows[a.machines[j, k]]] for k in range(6)]
            for j in range(a.n_jobs)
        ]
    )
    hidden = (start >= tau) & ~restart
    real = np.where(hidden, a.real_times + 7, a.real_times)
    release = np.where(a.release >= tau, a.release + 50, a.release)
    b = replace(calm, real_times=real, release=release)
    _, seen_b = run(b)
    assert b.windows != a.windows and not np.array_equal(b.real_times, a.real_times)
    assert hidden.sum() >= 20 and not np.array_equal(b.release, a.release)

    before_a = [o for o in seen_a if o["t"] < tau]
    before_b = [o for o in seen_b if o["t"] < tau]
    assert len(before_a) == len(before_b) > 5
    for oa, ob in zip(before_a, before_b):
        for key in oa:
            np.testing.assert_array_equal(oa[key], ob[key], err_msg=key)


def test_batch_matches_single_episodes():
    scenarios = [
        sample_scenario(
            random_instance(6, 6, np.random.default_rng(s)), s,
            SEVERITIES[["none", "medium", "high"][s % 3]],
        )
        for s in range(6)
    ]
    batch = VecEnv()
    obs = batch.reset(scenarios)
    done, totals = batch.done.copy(), np.zeros(6)
    while not done.all():
        actions = obs["mask"].argmax(axis=1)  # first eligible operation
        obs, reward, done = batch.step(actions)
        totals += reward
    for b, scenario in enumerate(scenarios):
        single = JSSPEnv()
        o, finished, total = single.reset(scenario), False, 0.0
        while not finished:
            o, r, finished = single.step(int(o["mask"].argmax()))
            total += r
        np.testing.assert_array_equal(batch.schedule(b)[0], single.schedule()[0])
        assert totals[b] == pytest.approx(total)
