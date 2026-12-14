"""Imitation GNN (no RL; PLAN.md section 5): the GNN-PPO actor trained by behaviour cloning.

The model is the same GraphActorCritic as GNN-PPO (the critic is built but not trained or used).
Loss: cross-entropy of the masked policy over the candidates against the expert's action, with
optional label smoothing spread over the *candidates only* (spreading it over masked nodes would put
weight on log-probabilities of -1e9). Data: scripts/gen_expert_data.py (CP-SAT schedules replayed
through the env).

Selection, logging and checkpoints follow the PPO trainer, so runs are compared the same way:
greedy makespan on the validation split (test instances are never loaded), every schedule through
the validator, best.pt / last.pt, val_log.csv; train_log.csv has one row per epoch. Training stops
after `epochs` or once the training wall time passes `max_wall_s` (the GNN-PPO wall-clock cap).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from .expert import PAIR_KEYS
from .models import build_model, count_parameters
from .rl.trainer import (_append_csv, _truncate_csv, evaluate_greedy, load_configs, load_references,
                         rule_reference, size_of, validation_scenarios)
from .utils import ROOT, pick_device, results_root


@dataclass
class ImitationConfig:
    lr: float = 3e-4
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    batch_size: int = 256
    epochs: int = 50
    max_wall_s: float | None = None
    max_grad_norm: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> "ImitationConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown imitation settings: {sorted(unknown)}")
        return cls(**d)


def expert_path(cfg: dict) -> Path:
    data = cfg.get("data", {})
    if data.get("path"):
        path = Path(data["path"])
        return path if path.is_absolute() else ROOT / path
    n, m = size_of(cfg)
    return results_root() / "expert" / f"expert_{n}x{m}.npz"


def load_expert(path: Path, max_instances: int | None, device: torch.device) -> dict[str, torch.Tensor]:
    """The pairs of the first `max_instances` expert trajectories, as tensors on `device`."""
    raw = np.load(path)
    episode = raw["episode"]
    keep = np.ones(len(episode), bool)
    if max_instances is not None:
        ids = np.unique(episode)
        if len(ids) < max_instances:
            raise ValueError(f"{path} has {len(ids)} trajectories, {max_instances} requested")
        keep = episode <= ids[max_instances - 1]
    out = {
        "x": torch.from_numpy(raw["x"][keep]).float(),
        "present": torch.from_numpy(raw["present"][keep]),
        "mask": torch.from_numpy(raw["mask"][keep]),
        "jpred": torch.from_numpy(raw["jpred"][keep].astype(np.int64)),
        "mpred": torch.from_numpy(raw["mpred"][keep].astype(np.int64)),
        "time": torch.from_numpy(raw["time"][keep]).float(),
        "action": torch.from_numpy(raw["action"][keep].astype(np.int64)),
    }
    assert set(PAIR_KEYS) <= set(out)
    if not out["mask"].gather(1, out["action"][:, None]).all():
        raise ValueError(f"{path}: an expert action is not a candidate")
    return {k: v.to(device) for k, v in out.items()}


def bc_loss(logits: torch.Tensor, mask: torch.Tensor, action: torch.Tensor,
            smoothing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy over the candidates (masked logits) and the batch accuracy."""
    logp = torch.log_softmax(logits, -1)
    nll = -logp.gather(1, action[:, None]).squeeze(1)
    loss = nll
    if smoothing > 0:
        uniform = -(torch.where(mask, logp, torch.zeros_like(logp))).sum(-1) / mask.sum(-1)
        loss = (1 - smoothing) * nll + smoothing * uniform
    acc = (logits.argmax(-1) == action).float().mean()
    return loss.mean(), acc


def train_imitation(cfg: dict, seed: int, run_dir: Path, *, max_epochs: int | None = None,
                    device: str | None = None, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    base, severities, due_factor = load_configs()
    n, m = size_of(cfg)
    dev = pick_device(device or cfg.get("device", "auto"))
    icfg = ImitationConfig.from_dict(cfg.get("imitation", {}))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": seed}, sort_keys=False))

    path = expert_path(cfg)
    data = load_expert(path, cfg.get("data", {}).get("instances"), dev)
    meta_path = path.with_suffix(".json")
    if meta_path.exists():  # generation cost of the labels, kept with the run (E7)
        (run_dir / "expert_meta.json").write_text(meta_path.read_text())
    n_pairs = len(data["action"])

    torch.manual_seed(seed)
    policy = build_model(cfg.get("model", {})).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=icfg.lr, weight_decay=icfg.weight_decay)
    gen = torch.Generator().manual_seed(seed)

    val_cfg = cfg["val"]
    val_sets = validation_scenarios(cfg, base, severities, due_factor)
    refs = load_references(val_cfg.get("reference_csv"), n, m)

    state = {"iteration": 0, "samples": 0, "wall_s": 0.0, "best": math.inf, "best_iteration": -1}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        gen.set_state(ck["torch_gen"].cpu())  # map_location moved it
        state = ck["state"]
        for name in ("train_log.csv", "val_log.csv"):
            _truncate_csv(run_dir / name, state["iteration"])
        log(f"resumed {run_dir.name} at epoch {state['iteration']}")
    else:
        for name in ("train_log.csv", "val_log.csv"):
            (run_dir / name).unlink(missing_ok=True)
        rules = rule_reference(val_sets, refs)
        pd.DataFrame([{"severity": s, "rule": "MOPNR", **v} for s, v in rules.items()]).to_csv(
            run_dir / "val_rules.csv", index=False)
        log(f"{run_dir.name}: {count_parameters(policy):,} parameters, device {dev}, "
            f"{n_pairs:,} expert pairs from {path.name}; MOPNR on val: "
            + ", ".join(f"{s} {v['makespan']:.1f} (gap {v['gap_pct']:.2f}%)" for s, v in rules.items()))

    def validate_and_checkpoint() -> None:
        t0 = time.perf_counter()
        metrics = evaluate_greedy(policy, val_sets, refs, dev)
        val_s = time.perf_counter() - t0
        score = metrics[val_cfg["select"]]["makespan"]
        improved = score < state["best"]
        if improved:
            state["best"], state["best_iteration"] = score, state["iteration"]
            torch.save({"model": policy.state_dict(), "config": cfg, "seed": seed,
                        "iteration": state["iteration"], "transitions": 0, "samples": state["samples"],
                        "val": metrics}, run_dir / "best.pt")
        _append_csv(run_dir / "val_log.csv", [
            {"iteration": state["iteration"], "samples": state["samples"], "wall_s": state["wall_s"],
             "severity": s, **v, "best": improved, "val_s": val_s} for s, v in metrics.items()])
        torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "torch_gen": gen.get_state(), "state": state, "config": cfg, "seed": seed}, last)
        bad = sum(v["infeasible"] for v in metrics.values())
        log(f"  val epoch {state['iteration']:>4} | " + " | ".join(
            f"{s} {v['makespan']:.1f} gap {v['gap_pct']:.2f}%" for s, v in metrics.items())
            + f" | infeasible {bad}" + (" *" if improved else ""))

    if state["iteration"] == 0 and not (run_dir / "val_log.csv").exists():
        validate_and_checkpoint()

    stop = icfg.epochs if max_epochs is None else min(icfg.epochs, max_epochs)
    keys = ("x", "present", "mask", "jpred", "mpred", "time")
    while state["iteration"] < stop:
        if icfg.max_wall_s is not None and state["wall_s"] >= icfg.max_wall_s:
            log(f"wall-clock cap {icfg.max_wall_s:.0f} s reached at epoch {state['iteration']}")
            break
        t0 = time.perf_counter()
        policy.train()
        order = torch.randperm(n_pairs, generator=gen).to(dev)
        losses, accs = [], []
        for i in range(0, n_pairs, icfg.batch_size):
            idx = order[i : i + icfg.batch_size]
            obs = {k: data[k][idx] for k in keys}
            logits, _ = policy(obs)
            loss, acc = bc_loss(logits, obs["mask"], data["action"][idx], icfg.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), icfg.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
            accs.append(float(acc))
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()
        state["iteration"] += 1
        state["samples"] += n_pairs
        state["wall_s"] += time.perf_counter() - t0
        _append_csv(run_dir / "train_log.csv", [{
            "iteration": state["iteration"], "samples": state["samples"],
            "wall_s": round(state["wall_s"], 3), "loss": float(np.mean(losses)),
            "accuracy": float(np.mean(accs)), "lr": icfg.lr, "device": dev.type}])
        if state["iteration"] % val_cfg["every"] == 0 or state["iteration"] == stop:
            validate_and_checkpoint()
    if not (run_dir / "val_log.csv").exists() or \
            pd.read_csv(run_dir / "val_log.csv")["iteration"].max() < state["iteration"]:
        validate_and_checkpoint()  # stopped by the wall-clock cap between validations
    (run_dir / "run_info.json").write_text(json.dumps(
        {"method": "imitation", "expert_data": path.name, "pairs": n_pairs, **state}, indent=2) + "\n")
    capped = icfg.max_wall_s is not None and state["wall_s"] >= icfg.max_wall_s
    if state["iteration"] >= icfg.epochs or capped:  # complete (not stopped by max_epochs)
        (run_dir / "done.json").write_text(json.dumps({**state, "device": dev.type}) + "\n")
    return state
