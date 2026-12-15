"""Run tuning or training runs in several processes at once on one GPU, with a progress table.

The environment (rollout) is CPU-bound, so a second process can use the idle GPU time. Each run is one
call of tune.py or train_all.py, so it resumes like them; logs go to <results>/logs/.

    python scripts/train_parallel.py --stage tune --only gnn_ppo
    python scripts/train_parallel.py --only gnn_ppo mlp_ppo --shard 1/2
    python scripts/train_parallel.py --group ablations --only abl_static --shard 1/2
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from progress import table  # noqa: E402

from jssp.experiments import (done_info, load_experiments, load_yaml, planned_runs,  # noqa: E402
                              run_dir, take_shard)


def jobs_of(exp: dict, args) -> list[tuple[str, str, Path, list[str]]]:
    """(name, script, run directory, its arguments) of every selected run."""
    if args.stage == "tune":
        grid = load_yaml(exp["tune_grid"])
        methods = [m for m in grid["methods"] if not args.only or m in args.only]
        if "imitation" in methods:
            sys.exit("tune imitation with tune.py --only imitation, after the GNN-PPO tuning runs exist")
        out = []
        for m in methods:
            size = 1
            for values in grid["methods"][m]["grid"].values():
                size *= len(values)
            out += [(f"tune_{m}_c{i}", "tune.py", exp["results"] / "tuning" / "runs" / f"{m}_c{i}",
                     ["--only", m, "--configs", str(i)]) for i in range(size)]
    else:
        runs = [(n, s) for n, s in planned_runs(exp, args.group)
                if n != "imitation" and (not args.only or n in args.only)]
        out = [(f"{n}_s{s}", "train_all.py", run_dir(exp, n, s),
                ["--only", n, "--seeds", str(s)] + (["--no-tuning"] if args.no_tuning else []))
               for n, s in runs]
    return take_shard(out, args.shard)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--stage", choices=["train", "tune"], default="train")
    parser.add_argument("--group", choices=["main", "ablations", "all"], default="main")
    parser.add_argument("--only", nargs="+", help="method or ablation names")
    parser.add_argument("--shard", help="i/n: of the selected runs, only every n-th from the i-th")
    parser.add_argument("--procs", type=int, default=2)
    parser.add_argument("--no-tuning", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--every", type=float, default=300, help="seconds between progress tables")
    args = parser.parse_args()

    exp = load_experiments(args.config, args.results)
    jobs = jobs_of(exp, args)
    pending = [j for j in jobs if done_info(j[2]) is None]
    print(f"{len(jobs)} runs selected, {len(jobs) - len(pending)} already done, "
          f"{len(pending)} to do with {args.procs} at once", flush=True)
    logs = exp["results"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"JSSP_CONCURRENT": str(min(args.procs, max(len(pending), 1))),
                        "PYTHONUNBUFFERED": "1"}
    if args.procs > 1:  # the processes share few CPU cores
        env |= {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    common = ["--config", str(args.config), "--results", str(exp["results"])]
    if args.device:
        common += ["--device", args.device]

    running: dict = {}
    failed, shown = [], time.time()
    try:
        while pending or running:
            while pending and len(running) < args.procs:
                name, script, _, extra = pending.pop(0)
                handle = (logs / f"{name}.log").open("a")
                process = subprocess.Popen([sys.executable, str(ROOT / "scripts" / script), *common,
                                            *extra], cwd=ROOT, env=env, stdout=handle, stderr=handle)
                running[process] = (name, handle)
                print(f"started {name} (log: {logs / (name + '.log')})", flush=True)
            time.sleep(min(5.0, args.every))
            for process in [p for p in running if p.poll() is not None]:
                name, handle = running.pop(process)
                handle.close()
                if process.returncode:
                    failed.append(name)
                print(f"{'FAILED' if process.returncode else 'finished'} {name}", flush=True)
            if time.time() - shown >= args.every:
                print(table(exp, started_only=True), flush=True)
                shown = time.time()
    finally:  # an interrupted cell must not leave processes writing to the run folders
        for process in running:
            process.terminate()

    if args.stage == "tune":  # both processes wrote tuning.csv; write it once more from all runs
        from tune import summarise_tuning

        best, _ = summarise_tuning(exp)
        print(f"best.yaml holds {best or 'nothing yet'}")
    print(table(exp, started_only=True))
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)} (see {logs})")


if __name__ == "__main__":
    main()
