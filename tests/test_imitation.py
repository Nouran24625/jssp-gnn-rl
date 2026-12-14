"""Imitation GNN: expert replay pairs, the masked behaviour-cloning loss, training and resume.
The expert here is a dispatching rule's schedule (no ortools needed); CP-SAT experts: test_expert.py."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jssp.dynamics import static_scenario  # noqa: E402
from jssp.expert import concat_pairs, replay_pairs  # noqa: E402
from jssp.heuristics import run_rule  # noqa: E402
from jssp.imitation import bc_loss, load_expert, train_imitation  # noqa: E402
from jssp.instances import random_instance  # noqa: E402
from jssp.models.gnn import MASKED_LOGIT  # noqa: E402


def rule_expert(seed, n=4, m=4):
    sc = static_scenario(random_instance(n, m, np.random.default_rng(seed)))
    env = run_rule("MOPNR", [sc])
    start, _ = env.schedule(0)
    return sc, start, int(env.makespan()[0])


def test_replaying_a_schedule_gives_one_candidate_action_per_operation():
    sc, start, makespan = rule_expert(0, 5, 4)
    pairs, replayed = replay_pairs(sc, start)
    assert len(pairs["action"]) == 20 and replayed <= makespan
    assert pairs["mask"][np.arange(20), pairs["action"]].all()
    assert sorted(pairs["action"].tolist()) == list(range(20))  # every operation once


def test_bc_loss_is_cross_entropy_over_candidates():
    logits = torch.tensor([[1.0, 2.0, 0.5, 3.0]])
    mask = torch.tensor([[True, True, True, False]])
    masked = logits.masked_fill(~mask, MASKED_LOGIT)
    action = torch.tensor([1])
    loss, acc = bc_loss(masked, mask, action, 0.0)
    expected = -torch.log_softmax(logits[:, :3], -1)[0, 1]
    assert torch.isclose(loss, expected) and acc == 1.0
    smooth, _ = bc_loss(masked, mask, action, 0.3)
    logp = torch.log_softmax(logits[:, :3], -1)[0]
    assert torch.isfinite(smooth)
    assert torch.isclose(smooth, 0.7 * expected - 0.3 * logp.mean())


def write_expert(path, count=6):
    parts = [replay_pairs(*rule_expert(seed)[:2])[0] for seed in range(count)]
    np.savez_compressed(path, **concat_pairs(parts, list(range(count))))


def test_load_expert_takes_the_first_trajectories(tmp_path):
    write_expert(tmp_path / "e.npz")
    data = load_expert(tmp_path / "e.npz", 2, torch.device("cpu"))
    assert len(data["action"]) == 2 * 16
    with pytest.raises(ValueError):
        load_expert(tmp_path / "e.npz", 7, torch.device("cpu"))


TINY = {
    "name": "tiny_bc", "method": "imitation", "size": [4, 4], "device": "cpu",
    "model": {"type": "gnn", "conv": "gin", "layers": 1, "hidden": 16},
    "data": {"path": None, "instances": 6},
    "imitation": {"lr": 3e-3, "batch_size": 16, "epochs": 30},
    "val": {"count": 3, "scenarios": 1, "severities": ["none", "medium"], "select": "none",
            "every": 1, "reference_csv": None},
}


def tiny(tmp_path):
    write_expert(tmp_path / "e.npz")
    return {**TINY, "data": {"path": str(tmp_path / "e.npz"), "instances": 6}}


def test_imitation_fits_the_expert_and_resumes_exactly(tmp_path):
    cfg = tiny(tmp_path)
    train_imitation(cfg, 0, tmp_path / "a", max_epochs=3, verbose=False)
    train_imitation(cfg, 0, tmp_path / "b", max_epochs=2, verbose=False)
    train_imitation(cfg, 0, tmp_path / "b", max_epochs=3, verbose=False)
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (tmp_path / "a" / "best.pt").exists()

    import pandas as pd

    full = tmp_path / "full"
    train_imitation(cfg, 0, full, verbose=False)
    log = pd.read_csv(full / "train_log.csv")
    assert log["iteration"].tolist() == list(range(1, 31))
    assert log["loss"].iloc[-1] < 0.5 * log["loss"].iloc[0]
    assert log["accuracy"].iloc[-1] > 0.8
    val = pd.read_csv(full / "val_log.csv")
    assert (val["infeasible"] == 0).all()


def test_wall_clock_cap_stops_training(tmp_path):
    cfg = tiny(tmp_path)
    cfg["imitation"] = {**cfg["imitation"], "max_wall_s": 0.0}
    state = train_imitation(cfg, 0, tmp_path / "c", verbose=False)
    assert state["iteration"] == 0 and (tmp_path / "c" / "best.pt").exists()
