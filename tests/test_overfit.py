"""A tiny PPO run overfits one 6x6 instance to its CP-SAT optimum.

The instance and its optimum are stored in tests/fixtures/overfit_6x6.json, so the training test needs
no solver; test_fixture_optimum_is_cpsat_optimal re-proves the optimum where ortools is installed.
The best dispatching rule on this instance gives 497 (optimum 460).

Settings found in a small check during M2 (scratch runs, not part of the results): with GAE
lambda = 0.95 runs stalled at 476-505; lambda = 1 with entropy 0.05 reached 460 in 3 of 5 torch seeds;
lambda = 1 with entropy 0.1 (used here) reached 460 in 5 of 5 seeds, after 28-94 iterations.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from jssp.dynamics import static_scenario
from jssp.instances import Instance

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "overfit_6x6.json").read_text())
SCENARIO = static_scenario(Instance(np.array(FIXTURE["machines"]), np.array(FIXTURE["times"])))
OPTIMUM = FIXTURE["optimum"]


def test_fixture_optimum_is_cpsat_optimal():
    pytest.importorskip("ortools")
    from jssp.cpsat import solve_offline

    result = solve_offline(SCENARIO, 30, workers=8, seed=0)
    assert (result.status, result.makespan) == ("OPTIMAL", OPTIMUM)


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ppo_overfits_one_instance_to_its_optimum(seed):
    torch = pytest.importorskip("torch")
    from jssp.models.gnn import GraphActorCritic
    from jssp.rl.ppo import PPOConfig, collect, run_policy, update

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    policy = GraphActorCritic(layers=2, hidden=32)
    cfg = PPOConfig(lr=1e-3, ent_coef=0.1, gae_lambda=1.0, minibatch_size=512, epochs=4)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    cpu = torch.device("cpu")
    greedy = []
    for _ in range(300):
        update(policy, optimizer, collect(policy, [SCENARIO] * 64, cpu, gen), cfg, gen)
        greedy.append(int(run_policy(policy, [SCENARIO], cpu).makespan()[0]))
        if greedy[-1] == OPTIMUM:
            break
    assert min(greedy) >= OPTIMUM  # a makespan below a proven optimum would be a bug
    assert greedy[-1] == OPTIMUM, f"best greedy {min(greedy)} after {len(greedy)} iterations"
