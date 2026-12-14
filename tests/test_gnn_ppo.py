"""GNN policy and PPO: masking, graph construction, GAE, resume."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jssp.dynamics import sample_scenario  # noqa: E402
from jssp.env import VecEnv  # noqa: E402
from jssp.evaluate import schedule_metrics  # noqa: E402
from jssp.instances import random_instance  # noqa: E402
from jssp.models.gnn import MASKED_LOGIT, GraphActorCritic, neighbours  # noqa: E402
from jssp.rl.ppo import gae, obs_to_torch, select_actions  # noqa: E402
from jssp.rl.trainer import train  # noqa: E402

from helpers import SEVERITIES  # noqa: E402

CPU = torch.device("cpu")
MODELS = {"gin2": dict(layers=2, conv="gin"), "gin0": dict(layers=0, conv="gin"),
          "gat2": dict(layers=2, conv="gat", heads=4)}


def dynamic_batch(seed, count=4, n=6, m=6, severity="high"):
    rng = np.random.default_rng(seed)
    return [sample_scenario(random_instance(n, m, rng), i, SEVERITIES[severity]) for i in range(count)]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("greedy", [True, False])
def test_policy_only_picks_candidates(name, greedy):
    """Breakdowns, noise and arrivals; sampled and greedy actions are always on the mask."""
    torch.manual_seed(0)
    policy = GraphActorCritic(hidden=32, **MODELS[name]).eval()
    scenarios = dynamic_batch(1)
    env = VecEnv()
    obs, done = env.reset(scenarios), env.done.copy()
    gen = torch.Generator().manual_seed(0)
    while not done.all():
        o = obs_to_torch(obs, CPU)
        with torch.no_grad():
            logits, value = policy(o)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        assert (logits[~o["mask"]] == MASKED_LOGIT).all()
        probs = torch.softmax(logits, -1)
        assert (probs[~o["mask"]] == 0).all()
        action = select_actions(logits, o["mask"], greedy, gen).numpy()
        live = ~done
        assert obs["mask"][np.flatnonzero(live), action[live]].all()
        obs, _, done = env.step(action)
    for b, sc in enumerate(scenarios):
        assert schedule_metrics(sc, *env.schedule(b))["feasible"]


def test_sampling_ignores_huge_logits_off_the_mask():
    mask = torch.zeros(3, 10, dtype=torch.bool)
    mask[0, [2, 7]] = mask[1, 0] = mask[2, 9] = True
    logits = torch.where(mask, torch.zeros(3, 10), torch.full((3, 10), 1e6))
    gen = torch.Generator().manual_seed(0)
    for _ in range(200):
        action = select_actions(logits.clone(), mask, greedy=False, generator=gen)
        assert mask[torch.arange(3), action].all()
    assert mask[torch.arange(3), select_actions(logits.clone(), mask, greedy=True)].all()


def test_neighbours_match_predecessor_lists():
    env = VecEnv()
    obs = env.reset(dynamic_batch(2, count=2, severity="medium"))
    rng = np.random.default_rng(0)
    for _ in range(15):  # part-way through, so some machine order exists
        action = np.where(obs["mask"], rng.random(obs["mask"].shape), -1).argmax(1)
        obs, _, _ = env.step(action)
    o = obs_to_torch(obs, CPU)
    nbr = neighbours(o["jpred"], o["mpred"]).numpy()
    N = obs["jpred"].shape[1]
    for b in range(2):
        for rel, pred in ((0, obs["jpred"][b]), (2, obs["mpred"][b])):
            for node in range(N):
                p = pred[node]
                assert nbr[b, node, rel] == (p if p >= 0 else N)
                successors = np.flatnonzero(pred == node)
                assert len(successors) <= 1
                assert nbr[b, node, rel + 1] == (successors[0] if len(successors) else N)
    assert (nbr[..., 2] < N).any()


def test_gae_with_lambda_one_is_return_to_go_minus_value():
    rewards = torch.tensor([[1.0, 0.5], [2.0, 0.0], [3.0, 9.0]])
    values = torch.tensor([[0.5, 1.0], [1.0, 1.0], [2.0, 4.0]])
    alive = torch.tensor([[True, True], [True, True], [True, False]])
    adv, ret = gae(rewards, values, alive, gamma=1.0, lam=1.0)
    expected_ret = torch.tensor([[6.0, 0.5], [5.0, 0.0], [3.0, 0.0]])
    assert torch.allclose(ret * alive, expected_ret)
    assert torch.allclose(adv, (expected_ret - values) * alive)


TINY = {
    "name": "tiny", "size": [4, 4], "severity": "medium", "batch": 4,
    "budget_transitions": 10_000, "device": "cpu",
    "model": {"conv": "gin", "layers": 1, "hidden": 16},
    "ppo": {"lr": 1e-3, "minibatch_size": 32, "epochs": 2},
    "val": {"count": 3, "scenarios": 1, "severities": ["none", "medium"], "select": "medium",
            "every": 1, "reference_csv": None},
}


def test_resume_reproduces_an_uninterrupted_run(tmp_path):
    straight = train(TINY, 0, tmp_path / "a", max_iterations=3, verbose=False)
    train(TINY, 0, tmp_path / "b", max_iterations=2, verbose=False)
    resumed = train(TINY, 0, tmp_path / "b", max_iterations=3, verbose=False)
    assert straight["transitions"] == resumed["transitions"]
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    import pandas as pd

    log_a, log_b = (pd.read_csv(tmp_path / d / "train_log.csv") for d in "ab")
    assert log_a["iteration"].tolist() == log_b["iteration"].tolist() == [1, 2, 3]
    assert log_a["train_makespan"].tolist() == log_b["train_makespan"].tolist()
    assert (tmp_path / "a" / "best.pt").exists()
