"""Evaluate trained checkpoints: greedy, and best-of-k sampling. One CSV row per
(checkpoint, instance, scenario, mode), in the same format as run_baselines.py, so the two CSVs can be
concatenated for tables. Every schedule (all k samples too) goes through the independent validator;
an infeasible sample is counted in `infeasible_samples` and never chosen as the best.

    python scripts/evaluate.py --runs results/runs/smoke_6x6_s0 --split val --sizes 6x6 \
        --count 20 --severities none medium --sample-k 32 --out results/eval_smoke.csv

Scenarios use the same seeds as run_baselines.py: scenario i of an instance is
sample_scenario(instance, i, severity); severity "none" is the static instance.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.dynamics import load_severities, sample_scenario, static_scenario  # noqa: E402
from jssp.evaluate import schedule_metrics  # noqa: E402
from jssp.instances import load_taillard, make_split  # noqa: E402
from jssp.models.gnn import build_model  # noqa: E402
from jssp.rl.ppo import run_policy  # noqa: E402
from jssp.utils import pick_device  # noqa: E402


def scenario_sets(args, severities, due_factor, root_seed):
    """[(set name, severity, [(instance name, scenario index, Scenario)])], grouped so that one
    group has a single graph size."""
    groups = []
    sets = []
    for size in args.sizes:
        n, m = (int(v) for v in size.split("x"))
        sets.append((size, make_split(args.split, n, m, args.count, root_seed)))
    for name in args.taillard:
        sets.append(("taillard", [load_taillard(ROOT / "data" / "taillard", name)]))
    for set_name, instances in sets:
        for sev in args.severities:
            if sev == "none":
                items = [(i.name, 0, static_scenario(i, due_factor)) for i in instances]
            else:
                items = [(i.name, k, sample_scenario(i, k, severities[sev], due_factor))
                         for i in instances for k in range(args.scenarios)]
            # One batch per instance shape (Taillard instances differ in size).
            for shape in sorted({(s.n_jobs, s.n_machines) for _, _, s in items}):
                groups.append((set_name, sev, [it for it in items
                                               if (it[2].n_jobs, it[2].n_machines) == shape]))
    return groups


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def evaluate_mode(policy, items, device, k, sample_seed, chunk):
    """Rows for greedy (k = 0) or best-of-k sampling."""
    rows = []
    gen = torch.Generator().manual_seed(sample_seed)
    for part in chunks(items, max(1, chunk // max(k, 1))):
        reps = max(k, 1)
        scenarios = [s for _, _, s in part for _ in range(reps)]
        t0 = time.perf_counter()
        env = run_policy(policy, scenarios, device, greedy=(k == 0), generator=gen)
        seconds = (time.perf_counter() - t0) / len(part)
        for j, (name, idx, sc) in enumerate(part):
            results = [schedule_metrics(sc, *env.schedule(j * reps + r)) for r in range(reps)]
            feasible = [r for r in results if r["feasible"]]
            best = min(feasible, key=lambda r: r["makespan"]) if feasible else results[0]
            rows.append({"instance": name, "scenario": idx, **best,
                         "infeasible_samples": len(results) - len(feasible),
                         "seconds": seconds})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True,
                        help="run directories (best.pt is used) or checkpoint files")
    parser.add_argument("--split", choices=["val", "test", "gen"], default="val")
    parser.add_argument("--sizes", nargs="*", default=["6x6"])
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--taillard", nargs="*", default=[])
    parser.add_argument("--severities", nargs="+", default=["none"])
    parser.add_argument("--scenarios", type=int, default=1, help="per instance and disrupted severity")
    parser.add_argument("--sample-k", type=int, nargs="*", default=[], help="e.g. 8 32")
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=512, help="episodes per batch")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "eval.csv")
    args = parser.parse_args()

    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    severities, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
    device = pick_device(args.device)
    groups = scenario_sets(args, severities, due_factor, base["root_seed"])

    rows = []
    for run in args.runs:
        path = run / "best.pt" if run.is_dir() else run
        ck = torch.load(path, map_location=device, weights_only=False)
        policy = build_model(ck["config"].get("model", {})).to(device)
        policy.load_state_dict(ck["model"])
        method = ck["config"]["name"]
        for set_name, sev, items in groups:
            for k in [0, *args.sample_k]:
                mode = "greedy" if k == 0 else f"sample{k}"
                common = {"set": set_name, "split": "" if set_name == "taillard" else args.split,
                          "severity": sev, "method": f"{method}/{mode}", "seed": ck["seed"],
                          "checkpoint": str(path), "checkpoint_iteration": ck["iteration"],
                          "sample_seed": args.sample_seed if k else None, "device": device.type}
                try:
                    for r in evaluate_mode(policy, items, device, k, args.sample_seed, args.chunk):
                        rows.append(common | r | {"status": "ok"})
                except Exception as error:  # recorded, never dropped
                    rows.append(common | {"status": "failed",
                                          "error": f"{type(error).__name__}: {error}"})
                    print(f"FAILED {path} {set_name} {sev} {mode}: {error}")
            print(f"done {path.parent.name} {set_name} {sev}", flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]
    summary = ok.groupby(["set", "severity", "method"], sort=False).agg(
        runs=("makespan", "size"), makespan=("makespan", "mean"),
        infeasible=("feasible", lambda s: int((~s.astype(bool)).sum())),
        infeasible_samples=("infeasible_samples", "sum"), seconds=("seconds", "mean"))
    print(summary.to_string(float_format=lambda v: f"{v:.2f}"))
    bad = int((df["status"] != "ok").sum()) + int((~ok["feasible"].astype(bool)).sum())
    print(f"\n{len(df)} rows, {bad} failed or infeasible\nwrote {args.out}")


if __name__ == "__main__":
    main()
