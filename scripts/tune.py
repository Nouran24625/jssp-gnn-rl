"""Hyperparameter tuning (configs/tune_grid.yaml): every learned method gets the same number of
configurations, 1 seed, budget T_tune, selected on the validation split only (the trainers never
evaluate test instances). Resumable: finished runs are skipped, unfinished ones continue.

    python scripts/tune.py                       # all methods, then writes best.yaml
    python scripts/tune.py --only gnn_ppo mlp_ppo

Output in <results>/tuning/: runs/<method>_c<i>/, tuning.csv (every configuration, including failed
ones) and best.yaml (the winner of each method, read by train_all.py).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.experiments import (apply_overrides, budgets, check_resumable, done_info,  # noqa: E402
                              expert_file, imitation_cap, load_experiments, load_yaml, method_config, train_run)


def configurations(grid: dict) -> list[dict]:
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--only", nargs="+", help="methods to run")
    parser.add_argument("--device")
    args = parser.parse_args()

    exp = load_experiments(args.config, args.results)
    spec = load_yaml(exp["tune_grid"])
    out = exp["results"] / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    grids = {m: configurations(v["grid"]) for m, v in spec["methods"].items()}
    sizes = {m: len(g) for m, g in grids.items()}
    if set(sizes.values()) != {spec["size_per_method"]}:
        raise ValueError(f"unequal tuning effort: {sizes}")
    if "imitation" in grids and not expert_file(exp).exists():
        raise FileNotFoundError(f"{expert_file(exp)} is missing: run scripts/gen_expert_data.py first")
    budget = budgets(exp)["tune"]
    seed = spec["seed"]

    for method, grid in grids.items():
        if args.only and method not in args.only:
            continue
        for i, params in enumerate(grid):
            path = out / "runs" / f"{method}_c{i}"
            print(f"=== {method} configuration {i + 1}/{len(grid)}: {params}", flush=True)
            try:
                cfg = apply_overrides(method_config(exp, method), params)
                if method == "imitation":
                    cap = imitation_cap([out / "runs" / f"gnn_ppo_c{j}"
                                         for j in range(len(grids["gnn_ppo"]))])
                    cfg = apply_overrides(cfg, {"data.path": str(expert_file(exp)),
                                                "imitation.max_wall_s": cap})
                else:
                    cfg |= {"budget_transitions": budget, "snapshot_budgets": []}
                cfg["name"] = f"tune_{method}_c{i}"
                check_resumable(path, cfg)  # also for finished runs: the grid may have changed
                if done_info(path) is None:
                    train_run(cfg, seed, path, args.device)
                (path / "failed.json").unlink(missing_ok=True)
            except Exception as error:  # recorded, never dropped
                print(f"FAILED {method} c{i}: {type(error).__name__}: {error}")
                path.mkdir(parents=True, exist_ok=True)
                (path / "failed.json").write_text(json.dumps(
                    {"error": f"{type(error).__name__}: {error}"}) + "\n")

    rows, best, incomplete = [], {}, []
    for method, grid in grids.items():
        scores = []
        for i, params in enumerate(grid):
            path = out / "runs" / f"{method}_c{i}"
            info = done_info(path)
            row = {"method": method, "config": i, "seed": seed, "params": json.dumps(params)}
            if info is None:
                failed = path / "failed.json"
                row |= {"status": "failed" if failed.exists() else "not_run",
                        "error": json.loads(failed.read_text())["error"] if failed.exists() else ""}
            else:
                row |= {"status": "ok", "val_makespan_medium": info["best"],
                        "best_iteration": info["best_iteration"], "wall_s": info["wall_s"],
                        "device": info["device"]}
                scores.append((info["best"], i, params))
            rows.append(row)
        if len(scores) == len(grid):
            _, i, params = min(scores, key=lambda s: s[:2])
            best[method] = params
            rows[-len(grid) + i]["selected"] = True
        else:
            incomplete.append(f"{method} ({len(scores)}/{len(grid)} finished)")
    pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)
    if incomplete:
        # No winner is chosen from a partial grid: that would be unequal tuning effort.
        print(f"incomplete grids, best.yaml not written: {', '.join(incomplete)}")
        sys.exit(1)
    (out / "best.yaml").write_text(yaml.safe_dump(best, sort_keys=False))
    print(f"wrote {out / 'tuning.csv'} and {out / 'best.yaml'}: {best}")


if __name__ == "__main__":
    main()
