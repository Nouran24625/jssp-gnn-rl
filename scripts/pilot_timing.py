"""Speed pilot.

  --mode env  (M0) environment only, random valid actions, single CPU process -> results/pilot_env.csv
  --mode ppo  (M2) full GNN-PPO iterations (rollout of B episodes + PPO update) on each available
              device (cpu, mps, cuda) with configs/gnn_ppo.yaml -> results/pilot_ppo.csv

    python scripts/pilot_timing.py --mode ppo --sizes 6x6 10x10 --iterations 5
"""
from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.dynamics import load_severities, sample_scenario  # noqa: E402
from jssp.env import VecEnv  # noqa: E402
from jssp.instances import random_instance  # noqa: E402
from jssp.validator import validate_schedule  # noqa: E402


def run_batch(scenarios, rng):
    env = VecEnv()
    t0 = time.perf_counter()
    obs = env.reset(scenarios)
    done, transitions = env.done.copy(), 0
    while not done.all():
        transitions += int((~done).sum())
        actions = np.where(obs["mask"], rng.random(obs["mask"].shape), -1.0).argmax(axis=1)
        obs, _, done = env.step(actions)
    seconds = time.perf_counter() - t0
    violations = sum(
        bool(validate_schedule(s, *env.schedule(b), env.makespan()[b]))
        for b, s in enumerate(scenarios)
    )
    return transitions, seconds, violations


def ppo_pilot(args) -> list[dict]:
    """Time full PPO iterations: rollout (env on CPU + policy forward) and update, per device."""
    import torch
    import yaml

    from jssp.models import build_model, count_parameters
    from jssp.rl.ppo import PPOConfig, collect, update

    cfg = yaml.safe_load((ROOT / "configs" / "gnn_ppo.yaml").read_text())
    severities, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
    devices = args.devices or ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (
        ["cuda"] if torch.cuda.is_available() else [])
    ppo_cfg = PPOConfig.from_dict(cfg["ppo"])
    rows = []
    for size in args.sizes:
        n, m = (int(v) for v in size.split("x"))
        for device in devices:
            dev = torch.device(device)
            torch.manual_seed(0)
            policy = build_model(cfg["model"]).to(dev)
            opt = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.lr)
            gen = torch.Generator().manual_seed(0)
            rng = np.random.default_rng(0)
            times = []
            for it in range(args.iterations + 1):  # the first iteration is a warm-up
                scenarios = [sample_scenario(random_instance(n, m, rng), i, severities[cfg["severity"]],
                                             due_factor) for i in range(args.batch)]
                t0 = time.perf_counter()
                ro = collect(policy, scenarios, dev, gen, ppo_cfg.reward)
                t1 = time.perf_counter()
                update(policy, opt, ro, ppo_cfg, gen)
                if device == "mps":
                    torch.mps.synchronize()
                elif device == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                if it:
                    times.append((t1 - t0, t2 - t1, ro.transitions))
            rollout, upd, trans = (np.array(v) for v in zip(*times))
            per_it = rollout + upd
            name = torch.cuda.get_device_name() if device == "cuda" else platform.processor()
            rows.append({
                "size": size, "severity": cfg["severity"], "device": device, "device_name": name,
                "batch": args.batch, "iterations": args.iterations,
                "transitions_per_iteration": int(trans[0]),
                "s_per_iteration_mean": round(float(per_it.mean()), 3),
                "s_per_iteration_std": round(float(per_it.std(ddof=1)), 3),
                "rollout_s_mean": round(float(rollout.mean()), 3),
                "update_s_mean": round(float(upd.mean()), 3),
                "trans_per_s": round(float(trans.sum() / per_it.sum()), 1),
                "torch_threads": torch.get_num_threads(), "parameters": count_parameters(policy),
                "machine": f"{platform.system()} {platform.machine()}",
                "python": platform.python_version(), "torch": torch.__version__,
            })
            r = rows[-1]
            print(f"{size:>5} {device:<4} {r['s_per_iteration_mean']:.2f} ± {r['s_per_iteration_std']:.2f}"
                  f" s/iteration (rollout {r['rollout_s_mean']:.2f}, update {r['update_s_mean']:.2f})"
                  f"  {r['trans_per_s']:,.0f} transitions/s", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["env", "ppo"], default="env")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--sizes", nargs="+", default=["6x6", "10x10"], help="ppo mode")
    parser.add_argument("--iterations", type=int, default=5, help="ppo mode, after one warm-up")
    parser.add_argument("--devices", nargs="*", help="ppo mode; default: every available device")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "ppo":
        rows = ppo_pilot(args)
        out = args.out or ROOT / "results" / "pilot_ppo.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {out}")
        return
    args.out = args.out or ROOT / "results" / "pilot_env.csv"
    severities, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")

    rows = []
    for n, m in [(6, 6), (10, 10)]:
        for name in ["none", "medium", "high"]:
            rng = np.random.default_rng(0)
            per_repeat, sampling, transitions_total, violations = [], 0.0, 0, 0
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                scenarios = [
                    sample_scenario(random_instance(n, m, rng), i, severities[name], due_factor)
                    for i in range(args.batch)
                ]
                sampling += time.perf_counter() - t0
                transitions, seconds, bad = run_batch(scenarios, rng)
                per_repeat.append(transitions / seconds)
                transitions_total += transitions
                violations += bad
            rows.append({
                "size": f"{n}x{m}", "severity": name, "batch": args.batch,
                "repeats": args.repeats, "transitions": transitions_total,
                "trans_per_s_mean": round(float(np.mean(per_repeat))),
                "trans_per_s_std": round(float(np.std(per_repeat, ddof=1))),
                "scenario_ms_each": round(1000 * sampling / (args.repeats * args.batch), 3),
                "infeasible_schedules": violations,
                "machine": f"{platform.system()} {platform.machine()}",
                "python": platform.python_version(), "numpy": np.__version__,
            })
            print(
                f"{n:>2}x{m:<2} {name:<6} B={args.batch}  "
                f"{rows[-1]['trans_per_s_mean']:>7,} ± {rows[-1]['trans_per_s_std']:>5,} trans/s  "
                f"sampling {rows[-1]['scenario_ms_each']:.2f} ms/scenario  "
                f"infeasible {violations}/{args.repeats * args.batch}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
