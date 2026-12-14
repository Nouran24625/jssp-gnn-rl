"""MLP-PPO baseline: masking, any instance size, padding invariance, no message passing, training."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jssp.dynamics import sample_scenario  # noqa: E402
from jssp.env import VecEnv  # noqa: E402
from jssp.evaluate import schedule_metrics  # noqa: E402
from jssp.instances import random_instance  # noqa: E402
from jssp.models import build_model  # noqa: E402
from jssp.models.gnn import MASKED_LOGIT  # noqa: E402
from jssp.models.mlp import CandidateMLPActorCritic, global_stats  # noqa: E402
from jssp.rl.ppo import obs_to_torch, run_policy, select_actions  # noqa: E402
from jssp.rl.trainer import train  # noqa: E402

from helpers import SEVERITIES  # noqa: E402

CPU = torch.device("cpu")


def scenarios(seed, count, n, m, severity="high"):
    rng = np.random.default_rng(seed)
    return [sample_scenario(random_instance(n, m, rng), i, SEVERITIES[severity]) for i in range(count)]


@pytest.mark.parametrize("greedy", [True, False])
def test_mlp_policy_only_picks_candidates(greedy):
    torch.manual_seed(0)
    policy = CandidateMLPActorCritic(hidden=32).eval()
    batch = scenarios(1, 4, 6, 6)
    env = VecEnv()
    obs, done = env.reset(batch), env.done.copy()
    gen = torch.Generator().manual_seed(0)
    while not done.all():
        o = obs_to_torch(obs, CPU)
        with torch.no_grad():
            logits, value = policy(o)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()
        assert (logits[~o["mask"]] == MASKED_LOGIT).all()
        action = select_actions(logits, o["mask"], greedy, gen).numpy()
        live = ~done
        assert obs["mask"][np.flatnonzero(live), action[live]].all()
        obs, _, done = env.step(action)
    for b, sc in enumerate(batch):
        assert schedule_metrics(sc, *env.schedule(b))["feasible"]


@pytest.mark.parametrize("n,m", [(6, 6), (10, 10), (15, 8)])
def test_same_weights_run_at_any_size(n, m):
    torch.manual_seed(0)
    policy = build_model({"type": "mlp", "hidden": 16})
    batch = scenarios(2, 3, n, m, "medium")
    env = run_policy(policy, batch, CPU, greedy=True)
    for b, sc in enumerate(batch):
        assert schedule_metrics(sc, *env.schedule(b))["feasible"]


def test_padding_does_not_change_the_outputs():
    """A scenario alone and in a batch padded by a larger one (arrivals) gives the same scores."""
    torch.manual_seed(0)
    policy = CandidateMLPActorCritic(hidden=16).eval()
    small = scenarios(3, 1, 5, 5, "none")[0]
    large = scenarios(4, 1, 8, 5, "high")[0]
    alone = obs_to_torch(VecEnv().reset([small]), CPU)
    padded = obs_to_torch(VecEnv().reset([small, large]), CPU)
    with torch.no_grad():
        la, va = policy(alone)
        lp, vp = policy({k: v[:1] for k, v in padded.items()})
    N = alone["x"].shape[1]
    assert torch.allclose(la, lp[:, :N], atol=1e-6) and torch.allclose(va, vp, atol=1e-6)
    assert (lp[:, N:] == MASKED_LOGIT).all()


def test_no_message_passing():
    """Edges are ignored; another node affects a node's score only through the fixed statistics."""
    torch.manual_seed(0)
    policy = CandidateMLPActorCritic(hidden=16).eval()
    obs = obs_to_torch(VecEnv().reset(scenarios(5, 1, 5, 5, "none")), CPU)
    rewired = {k: v.clone() for k, v in obs.items()}
    rewired["jpred"].fill_(-1)
    rewired["mpred"].fill_(-1)
    node, other = obs["mask"][0].nonzero()[:2, 0].tolist()
    changed = {k: v.clone() for k, v in obs.items()}
    changed["x"][0, other, 6] += 0.5
    with torch.no_grad():
        assert torch.equal(policy(obs)[0], policy(rewired)[0])
        assert not torch.equal(global_stats(obs), global_stats(changed))
        assert not torch.isclose(policy(obs)[0][0, node], policy(changed)[0][0, node])


TINY = {
    "name": "tiny_mlp", "size": [4, 4], "severity": "medium", "batch": 4,
    "budget_transitions": 10_000, "device": "cpu",
    "model": {"type": "mlp", "hidden": 16},
    "ppo": {"lr": 1e-3, "minibatch_size": 32, "epochs": 2},
    "val": {"count": 3, "scenarios": 1, "severities": ["none", "medium"], "select": "medium",
            "every": 1, "reference_csv": None},
}


def test_mlp_ppo_resume_reproduces_an_uninterrupted_run(tmp_path):
    straight = train(TINY, 0, tmp_path / "a", max_iterations=3, verbose=False)
    train(TINY, 0, tmp_path / "b", max_iterations=2, verbose=False)
    resumed = train(TINY, 0, tmp_path / "b", max_iterations=3, verbose=False)
    assert straight["transitions"] == resumed["transitions"]
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (tmp_path / "a" / "best.pt").exists()
