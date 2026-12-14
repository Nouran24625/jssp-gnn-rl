import numpy as np
import pytest

from jssp.dynamics import sample_scenario
from jssp.env import JSSPEnv
from jssp.instances import random_instance

from helpers import SEVERITIES, make_scenario, rollout


def test_hand_computed_makespan_and_reward():
    # Both jobs need M0 first: H0 = 5, scheduling both gives C_max = 3 + 3 + 2 = 8.
    scenario = make_scenario([[0, 1], [0, 1]], [[3, 2], [3, 2]])
    env = JSSPEnv()
    env.reset(scenario)
    total = sum(env.step(a)[1] for a in (0, 1, 2, 3))
    assert env.makespan() == 8
    assert total == pytest.approx((5 - 8) / scenario.scale)


@pytest.mark.parametrize("severity", ["none", "medium", "high"])
def test_return_telescopes_to_initial_bound_minus_makespan(severity):
    for seed in range(6):
        inst = random_instance(6, 6, np.random.default_rng(seed))
        scenario = sample_scenario(inst, seed, SEVERITIES[severity])
        env, rewards, _, _ = rollout(scenario, seed)
        h0 = scenario.times[:6].sum(axis=1).max()  # longest initial job at t = 0
        assert sum(rewards) == pytest.approx((h0 - env.makespan()) / scenario.scale)


def test_lower_bound_never_exceeds_final_completion_in_static_case():
    inst = random_instance(8, 6, np.random.default_rng(0))
    env, _, observations, _ = rollout(sample_scenario(inst, 0, SEVERITIES["none"]))
    end = env.schedule()[1].ravel()
    for obs in observations:
        lb = obs["x"][:, 0] * inst.lower_bound() + obs["t"]
        assert (lb <= end + 1e-2).all()
