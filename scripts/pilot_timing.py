"""Speed pilot. M0: environment only (random valid actions, single CPU process).

Writes results/pilot_env.csv. Neural-network timings (CPU / MPS / CUDA) are added with the models.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "pilot_env.csv")
    args = parser.parse_args()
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
