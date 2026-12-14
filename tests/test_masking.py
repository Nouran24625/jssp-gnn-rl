import numpy as np
import pytest

from jssp.dynamics import sample_scenario
from jssp.env import JSSPEnv
from jssp.instances import random_instance

from helpers import SEVERITIES, static_random


def test_initial_mask_is_first_operation_of_each_job():
    obs = JSSPEnv().reset(static_random(0, 5, 4))
    assert np.flatnonzero(obs["mask"]).tolist() == [0, 4, 8, 12, 16]


@pytest.mark.parametrize("seed", range(5))
def test_mask_is_next_unscheduled_op_of_present_jobs(seed):
    inst = random_instance(6, 6, np.random.default_rng(seed))
    scenario = sample_scenario(inst, seed, SEVERITIES["high"])
    env, rng = JSSPEnv(), np.random.default_rng(seed)
    obs, done = env.reset(scenario), False
    next_k = [0] * scenario.n_jobs
    while not done:
        t = int(obs["t"])
        expected = [
            j * 6 + k for j, k in enumerate(next_k) if k < 6 and scenario.release[j] <= t
        ]
        assert np.flatnonzero(obs["mask"]).tolist() == expected != []
        action = int(rng.choice(expected))
        next_k[action // 6] += 1
        obs, _, done = env.step(action)
    assert not obs["mask"].any()


def test_invalid_action_raises():
    env = JSSPEnv()
    env.reset(static_random(0, 3, 3))
    for bad in (1, -1, 99):
        with pytest.raises(ValueError):
            env.step(bad)
