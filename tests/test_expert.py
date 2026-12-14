"""CP-SAT expert data: the replayed pairs reproduce the optimal makespan (needs ortools)."""
import numpy as np
import pytest

pytest.importorskip("ortools")

from jssp.cpsat import solve_offline  # noqa: E402
from jssp.expert import replay_pairs  # noqa: E402

from helpers import static_random  # noqa: E402


@pytest.mark.parametrize("seed", range(3))
def test_expert_pairs_reproduce_the_cpsat_optimum(seed):
    scenario = static_random(seed, 6, 6)
    result = solve_offline(scenario, 30, workers=8)
    assert result.status == "OPTIMAL"
    pairs, replayed = replay_pairs(scenario, result.start)
    assert replayed == result.makespan
    n = len(pairs["action"])
    assert n == 36 and pairs["mask"][np.arange(n), pairs["action"]].all()
    # The expert takes the candidate with the earliest planned start.
    planned = result.start.ravel()
    for mask, a in zip(pairs["mask"], pairs["action"]):
        assert planned[a] == planned[mask].min()
