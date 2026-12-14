"""Shared test utilities."""
from pathlib import Path

import numpy as np

from jssp.dynamics import Scenario, load_severities, static_scenario
from jssp.instances import Instance, random_instance
from jssp.env import JSSPEnv
from jssp.validator import validate_schedule

SEVERITIES, DUE_FACTOR = load_severities(Path(__file__).parents[1] / "configs" / "dynamics.yaml")


def make_scenario(machines, times, *, real=None, release=None, windows=None) -> Scenario:
    """Hand-written scenario; unspecified parts are undisturbed."""
    base = static_scenario(Instance(machines, times))
    fields = dict(base.__dict__)
    if real is not None:
        fields["real_times"] = np.array(real)
    if release is not None:
        fields["release"] = np.array(release)
        fields["n_initial"] = int((fields["release"] == 0).sum())
    if windows is not None:
        fields["windows"] = tuple(tuple(windows.get(i, ())) for i in range(base.n_machines))
    return Scenario(**fields)


def static_random(seed, n=6, m=6) -> Scenario:
    return static_scenario(random_instance(n, m, np.random.default_rng(seed)))


def rollout(scenario, seed=0):
    """Random valid actions until done; returns env, rewards and the observation list."""
    env, rng = JSSPEnv(), np.random.default_rng(seed)
    obs, done = env.reset(scenario), False
    observations, rewards, actions = [obs], [], []
    while not done:
        action = int(rng.choice(np.flatnonzero(obs["mask"])))
        obs, reward, done = env.step(action)
        observations.append(obs)
        rewards.append(reward)
        actions.append(action)
    return env, rewards, observations, actions


def assert_feasible(env, scenario):
    start, end = env.schedule()
    assert validate_schedule(scenario, start, end, env.makespan()) == []
