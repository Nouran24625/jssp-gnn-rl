"""PPO training run: config + seed -> run directory with logs and checkpoints.

    run_dir/train_log.csv   one row per PPO iteration (losses, speed, train makespan)
    run_dir/val_log.csv     one row per (validation, severity): greedy makespan, gap, infeasible count
    run_dir/last.pt         full state, written at every validation; a run resumes from it
    run_dir/best.pt         model with the best mean greedy validation makespan (selection severity)
    run_dir/best_at_<T>.pt  best.pt as it was when the run first passed T transitions (ablation budget)

Budgets are counted in env transitions. Validation uses the validation split only; test instances
are never loaded here. Every validation schedule goes through the independent validator.
"""
from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..dynamics import load_severities, sample_scenario, static_scenario
from ..evaluate import schedule_metrics
from ..heuristics import run_rule
from ..instances import TrainSampler, assert_disjoint, make_split
from ..models.gnn import build_model, count_parameters
from ..utils import ROOT, pick_device
from .ppo import PPOConfig, collect, lr_lambda, run_policy, update


def load_configs() -> tuple[dict, dict, float]:
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    severities, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
    return base, severities, due_factor


def size_of(cfg: dict) -> tuple[int, int]:
    n, m = cfg["size"]
    return int(n), int(m)


def held_out_instances(base: dict, n: int, m: int, val_count: int) -> list:
    """Every evaluation instance of this size (checked pairwise disjoint); training rejects them."""
    key, root = f"{n}x{m}", base["root_seed"]
    splits = {
        "val": make_split("val", n, m, max(val_count, base["splits"]["val"]["count"]), root),
        "test": make_split("test", n, m, base["splits"]["test"]["count"], root),
    }
    if key in base["splits"]["gen"]:
        splits["gen"] = make_split("gen", n, m, base["splits"]["gen"][key], root)
    assert_disjoint(splits)
    return [inst for insts in splits.values() for inst in insts]


def validation_scenarios(cfg: dict, base: dict, severities: dict, due_factor: float) -> dict:
    """{severity: [(instance name, scenario index, Scenario)]}, same seeds as run_baselines.py."""
    n, m = size_of(cfg)
    val = cfg["val"]
    instances = make_split("val", n, m, val["count"], base["root_seed"])
    out = {}
    for sev in val["severities"]:
        if sev == "none":
            out[sev] = [(inst.name, 0, static_scenario(inst, due_factor)) for inst in instances]
        else:
            out[sev] = [(inst.name, i, sample_scenario(inst, i, severities[sev], due_factor))
                        for inst in instances for i in range(val["scenarios"])]
    return out


def load_references(path: str | None, n: int, m: int) -> dict:
    """(instance, severity, scenario) -> CP-SAT reference: static optimum or hindsight bound."""
    if not path:
        return {}
    df = pd.read_csv(ROOT / path)
    df = df[(df["method"] == "cpsat_offline") & (df["status"] == "ok") & (df["set"] == f"{n}x{m}")]
    ref = np.where(df["severity"] == "none", df["makespan"], df["cp_bound"])
    return dict(zip(zip(df["instance"], df["severity"], df["scenario"]), ref))


def evaluate_greedy(policy, val_sets: dict, refs: dict, device) -> dict:
    """{severity: metrics} of greedy dispatching; gap only if every scenario has a reference."""
    out = {}
    for sev, items in val_sets.items():
        scenarios = [s for _, _, s in items]
        env = run_policy(policy, scenarios, device, greedy=True)
        spans, gaps, infeasible = [], [], 0
        for b, (name, idx, sc) in enumerate(items):
            metrics = schedule_metrics(sc, *env.schedule(b))
            infeasible += not metrics["feasible"]
            spans.append(metrics["makespan"])
            ref = refs.get((name, sev, idx))
            gaps.append(np.nan if ref is None else 100 * (metrics["makespan"] / ref - 1))
        gap = float(np.mean(gaps)) if not np.isnan(gaps).any() else np.nan
        out[sev] = {"makespan": float(np.mean(spans)), "gap_pct": gap,
                    "infeasible": infeasible, "n": len(items)}
    return out


def rule_reference(val_sets: dict, refs: dict, rule: str = "MOPNR") -> dict:
    out = {}
    for sev, items in val_sets.items():
        env = run_rule(rule, [s for _, _, s in items])
        spans = env.makespan()
        gaps = [100 * (spans[b] / refs[(name, sev, idx)] - 1) if (name, sev, idx) in refs else np.nan
                for b, (name, idx, _) in enumerate(items)]
        out[sev] = {"makespan": float(spans.mean()),
                    "gap_pct": float(np.mean(gaps)) if not np.isnan(gaps).any() else np.nan}
    return out


def _append_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def _truncate_csv(path: Path, iteration: int) -> None:
    if path.exists():
        df = pd.read_csv(path)
        df[df["iteration"] <= iteration].to_csv(path, index=False)


def train(cfg: dict, seed: int, run_dir: Path, *, max_iterations: int | None = None,
          device: str | None = None, verbose: bool = True) -> dict:
    """Train (or resume) one run. `max_iterations` stops early (tests, timing); budget otherwise."""
    log = print if verbose else (lambda *a, **k: None)
    base, severities, due_factor = load_configs()
    n, m = size_of(cfg)
    dev = pick_device(device or cfg.get("device", "auto"))
    ppo_cfg = PPOConfig.from_dict(cfg.get("ppo", {}))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, "seed": seed}, sort_keys=False))

    torch.manual_seed(seed)
    policy = build_model(cfg.get("model", {})).to(dev)
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.lr)
    severity = cfg["severity"]
    batch = cfg["batch"]
    n_new = 0 if severity == "none" else math.ceil(severities[severity].arrival_frac * n - 1e-9)
    per_iteration = batch * (n + n_new) * m  # every episode commits every operation once
    total_iterations = math.ceil(cfg["budget_transitions"] / per_iteration)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(ppo_cfg, total_iterations))

    val_cfg = cfg["val"]
    val_sets = validation_scenarios(cfg, base, severities, due_factor)
    refs = load_references(val_cfg.get("reference_csv"), n, m)
    held = held_out_instances(base, n, m, val_cfg["count"])
    sampler = TrainSampler(n, m, base["root_seed"], seed, held)
    scen_rng = np.random.default_rng(np.random.SeedSequence([base["root_seed"], seed, 7]))
    gen = torch.Generator().manual_seed(seed)

    state = {"iteration": 0, "transitions": 0, "wall_s": 0.0, "best": math.inf,
             "best_iteration": -1, "snapshots": []}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        sampler.rng.bit_generator.state = ck["sampler_rng"]
        sampler.rejected = ck["sampler_rejected"]
        scen_rng.bit_generator.state = ck["scenario_rng"]
        gen.set_state(ck["torch_gen"])
        state = ck["state"]
        for name in ("train_log.csv", "val_log.csv"):
            _truncate_csv(run_dir / name, state["iteration"])
        log(f"resumed {run_dir.name} at iteration {state['iteration']} "
            f"({state['transitions']:,} transitions)")
    else:
        for name in ("train_log.csv", "val_log.csv"):
            (run_dir / name).unlink(missing_ok=True)
        rules = rule_reference(val_sets, refs)
        pd.DataFrame([{"severity": s, "rule": "MOPNR", **v} for s, v in rules.items()]).to_csv(
            run_dir / "val_rules.csv", index=False)
        log(f"{run_dir.name}: {count_parameters(policy):,} parameters, device {dev}, "
            f"{total_iterations} iterations x {per_iteration:,} transitions; MOPNR on val: "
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
                        "iteration": state["iteration"], "transitions": state["transitions"],
                        "val": metrics}, run_dir / "best.pt")
        for budget in cfg.get("snapshot_budgets", []):
            if state["transitions"] >= budget and budget not in state["snapshots"]:
                shutil.copy(run_dir / "best.pt", run_dir / f"best_at_{budget}.pt")
                state["snapshots"].append(budget)
        _append_csv(run_dir / "val_log.csv", [
            {"iteration": state["iteration"], "transitions": state["transitions"],
             "wall_s": state["wall_s"], "severity": s, **v, "best": improved, "val_s": val_s}
            for s, v in metrics.items()])
        torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "sampler_rng": sampler.rng.bit_generator.state,
                    "sampler_rejected": sampler.rejected, "scenario_rng": scen_rng.bit_generator.state,
                    "torch_gen": gen.get_state(), "state": state, "config": cfg, "seed": seed},
                   last)
        bad = sum(v["infeasible"] for v in metrics.values())
        log(f"  val it {state['iteration']:>5} | " + " | ".join(
            f"{s} {v['makespan']:.1f} gap {v['gap_pct']:.2f}%" for s, v in metrics.items())
            + f" | infeasible {bad}" + (" *" if improved else ""))

    if state["iteration"] == 0 and not (run_dir / "val_log.csv").exists():
        validate_and_checkpoint()

    stop = total_iterations if max_iterations is None else min(total_iterations, max_iterations)
    while state["iteration"] < stop:
        t0 = time.perf_counter()
        scenarios = []
        for _ in range(batch):
            inst = sampler.sample()
            if severity == "none":
                scenarios.append(static_scenario(inst, due_factor))
            else:
                scenarios.append(sample_scenario(
                    inst, int(scen_rng.integers(2**31)), severities[severity], due_factor))
        ro = collect(policy, scenarios, dev, gen)
        t1 = time.perf_counter()
        stats = update(policy, optimizer, ro, ppo_cfg, gen)
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        state["iteration"] += 1
        state["transitions"] += ro.transitions
        state["wall_s"] += t2 - t0
        _append_csv(run_dir / "train_log.csv", [{
            "iteration": state["iteration"], "transitions": state["transitions"],
            "wall_s": round(state["wall_s"], 3), "rollout_s": round(t1 - t0, 4),
            "update_s": round(t2 - t1, 4), "trans_per_s": round(ro.transitions / (t2 - t0), 1),
            "lr": lr, "train_makespan": float(ro.makespan.mean()), **stats,
            "rejected_instances": sampler.rejected, "device": dev.type}])
        if state["iteration"] % val_cfg["every"] == 0 or state["iteration"] == stop:
            validate_and_checkpoint()
    return state
