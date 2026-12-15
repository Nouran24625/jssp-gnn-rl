"""Progress of every planned training run (tuning, main, ablations), read from the run folders.

    python scripts/progress.py                 # results/ or, on Colab, Drive

"active" means the log changed in the last 5 minutes. s/it is the mean of the last 10 iterations.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.experiments import (done_info, load_experiments, load_yaml, planned_runs,  # noqa: E402
                              run_dir)

ACTIVE_S = 300


def planned_paths(exp: dict) -> list[tuple[str, Path]]:
    grid = load_yaml(exp["tune_grid"])["methods"]
    out = []
    for method, spec in grid.items():
        size = 1
        for values in spec["grid"].values():
            size *= len(values)
        out += [(f"tune {method}_c{i}", exp["results"] / "tuning" / "runs" / f"{method}_c{i}")
                for i in range(size)]
    return out + [(f"{name}_s{seed}", run_dir(exp, name, seed)) for name, seed in planned_runs(exp)]


def describe(path: Path) -> dict:
    row = {"status": "-", "progress": "", "s/it": "", "min left": "", "device": ""}
    info = done_info(path)
    log = path / "train_log.csv"
    if info is not None:
        return row | {"status": "done", "progress": "100%", "device": info.get("device", "")}
    if not log.exists():
        if (path / "failed.json").exists():
            row["status"] = "failed"
        elif (path / "config.yaml").exists():
            row["status"] = "starting"
        return row
    row["status"] = "active" if time.time() - log.stat().st_mtime < ACTIVE_S else "stopped"
    try:
        data = pd.read_csv(log)
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        last = data.iloc[-1]
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, IndexError):
        return row  # being written right now
    row["device"] = last["device"]
    if "transitions" in data:  # PPO
        budget = cfg["budget_transitions"]
        per_iteration = last["transitions"] / last["iteration"]
        recent = data.tail(10)
        s_it = float((recent["rollout_s"] + recent["update_s"]).mean())
        left = max(budget - last["transitions"], 0) / per_iteration * s_it / 60
        row |= {"progress": f"{min(100 * last['transitions'] / budget, 100):.0f}%",
                "s/it": f"{s_it:.2f}", "min left": f"{left:.0f}"}
    else:  # imitation: epochs, or its wall-clock cap
        row["progress"] = f"epoch {int(last['iteration'])}/{cfg['imitation']['epochs']}"
    return row


def table(exp: dict, started_only: bool = False) -> str:
    rows = [{"run": name} | describe(path) for name, path in planned_paths(exp)]
    done = sum(r["status"] == "done" for r in rows)
    shown = [r for r in rows if r["status"] != "-"] if started_only else rows
    body = pd.DataFrame(shown).to_string(index=False) if shown else "(nothing started)"
    return f"{body}\n{done} of {len(rows)} runs done ({time.strftime('%H:%M:%S')})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    args = parser.parse_args()
    print(table(load_experiments(args.config, args.results)))


if __name__ == "__main__":
    main()
