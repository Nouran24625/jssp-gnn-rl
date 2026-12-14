"""Train the main runs (5 seeds per learned method) and the ablation runs (3 seeds each) listed in
configs/experiments.yaml, with the tuned hyperparameters. Resumable: finished runs are skipped and
unfinished ones continue from last.pt, so just run it again after a Colab disconnect.

    python scripts/train_all.py --group main
    python scripts/train_all.py --group ablations
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.experiments import (check_resumable, done_info, expert_file,  # noqa: E402
                              imitation_cap, load_experiments, run_dir, train_run, training_config,
                              tuned_overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--group", choices=["main", "ablations", "all"], default="all")
    parser.add_argument("--only", nargs="+", help="run names, e.g. gnn_ppo abl_k0")
    parser.add_argument("--seeds", type=int, nargs="+", help="a subset of the configured seeds")
    parser.add_argument("--no-tuning", action="store_true", help="use the default hyperparameters")
    parser.add_argument("--device")
    args = parser.parse_args()

    exp = load_experiments(args.config, args.results)
    tuned = {} if args.no_tuning else tuned_overrides(exp)
    jobs = []
    if args.group in ("main", "all"):
        # All GNN-PPO seeds come first: their wall time is the imitation cap.
        jobs += [(name, s) for name in exp["methods"] for s in exp["seeds"]]
    if args.group in ("ablations", "all"):
        jobs += [(name, s) for name in exp["ablations"] for s in exp["ablation_seeds"]]
    jobs = [(n, s) for n, s in jobs
            if (not args.only or n in args.only) and (args.seeds is None or s in args.seeds)]

    failed = []
    for i, (name, seed) in enumerate(jobs):
        path = run_dir(exp, name, seed)
        print(f"=== [{i + 1}/{len(jobs)}] {name} seed {seed}", flush=True)
        try:
            cap = None
            if name == "imitation":
                if not expert_file(exp).exists():
                    raise FileNotFoundError(f"{expert_file(exp)}: run scripts/gen_expert_data.py")
                cap = imitation_cap([run_dir(exp, "gnn_ppo", s) for s in exp["seeds"]])
            cfg = training_config(exp, name, tuned, cap)
            check_resumable(path, cfg)  # a finished run of another config is not reused
            if done_info(path) is None:
                train_run(cfg, seed, path, args.device)
            else:
                print("already complete")
        except Exception as error:  # reported at the end; the other runs still train
            traceback.print_exc()
            failed.append(f"{name}_s{seed}: {type(error).__name__}: {error}")
    if failed:
        print("\nFAILED RUNS:\n  " + "\n  ".join(failed))
        sys.exit(1)
    print(f"\nall {len(jobs)} runs complete")


if __name__ == "__main__":
    main()
