"""Expert (state, action) pairs for the imitation baseline: CP-SAT schedules of static training
instances, replayed through the env (src/jssp/expert.py). Needs ortools, not torch; on the Mac run it
in .venv:

    .venv/bin/python scripts/gen_expert_data.py --size 10x10 --count 1000
    .venv/bin/python scripts/gen_expert_data.py --size 6x6 --count 200 --time-limit 10

Output, in <results>/expert/ (Google Drive on Colab, results/ otherwise):
    expert_<size>.npz    the pairs: x, present, mask, jpred, mpred, time, action, episode
    expert_<size>.csv    one row per instance: hash, CP-SAT status / makespan / bound / time,
                         replayed makespan, number of pairs
    expert_<size>.json   settings, versions, counts and the total generation wall time

Work is saved in shards of --shard instances; an interrupted run resumes at the first missing shard.
An instance without a CP-SAT solution is recorded in the CSV and has no pairs; nothing is dropped
silently. Offline CP-SAT uses several workers and a wall-clock limit, so another run can pick a
different optimal schedule (same makespan), hence different labels: the JSON records the settings.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ortools  # noqa: E402

from jssp.cpsat import solve_offline  # noqa: E402
from jssp.dynamics import load_severities, static_scenario  # noqa: E402
from jssp.expert import EXPERT_STREAM, concat_pairs, replay_pairs  # noqa: E402
from jssp.instances import TrainSampler, held_out_instances  # noqa: E402
from jssp.utils import results_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", default="10x10")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--time-limit", type=float, help="seconds per instance "
                        "(default: cpsat.time_limit_synthetic in configs/base.yaml)")
    parser.add_argument("--workers", type=int, help="default: cpsat.num_workers")
    parser.add_argument("--shard", type=int, default=100)
    parser.add_argument("--out", type=Path, help="directory (default: <results>/expert)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do nothing if a complete expert file with at least --count instances exists")
    args = parser.parse_args()

    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    _, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
    cp = base["cpsat"]
    limit = args.time_limit if args.time_limit is not None else cp["time_limit_synthetic"]
    workers = args.workers or cp["num_workers"]
    n, m = (int(v) for v in args.size.split("x"))
    out = args.out or results_root() / "expert"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"expert_{args.size}"
    if args.skip_existing and stem.with_suffix(".npz").exists() and stem.with_suffix(".json").exists():
        have = json.loads(stem.with_suffix(".json").read_text())["count"]
        if have >= args.count:
            print(f"{stem}.npz exists ({have} instances): nothing to do")
            return

    held = held_out_instances(base, n, m, base["splits"]["val"]["count"])
    sampler = TrainSampler(n, m, base["root_seed"], EXPERT_STREAM, held)
    instances = [sampler.sample() for _ in range(args.count)]

    shards = range(0, args.count, args.shard)
    for first in shards:
        shard = out / f".{stem.name}_shard{first // args.shard:04d}"
        if shard.with_suffix(".npz").exists() and shard.with_suffix(".csv").exists():
            continue
        parts, ids, rows = [], [], []
        for i in range(first, min(first + args.shard, args.count)):
            inst = instances[i]
            scenario = static_scenario(inst, due_factor)
            t0 = time.perf_counter()
            res = solve_offline(scenario, limit, workers=workers, seed=cp["random_seed"])
            solve_s = time.perf_counter() - t0
            row = {"index": i, "hash": inst.hash(), "status": res.status, "cp_makespan": res.makespan,
                   "cp_bound": res.bound, "solve_s": round(solve_s, 3), "lower_bound": inst.lower_bound()}
            if res.start is not None:
                t1 = time.perf_counter()
                pairs, replayed = replay_pairs(scenario, res.start)
                row |= {"replay_makespan": replayed, "pairs": len(pairs["action"]),
                        "replay_s": round(time.perf_counter() - t1, 3)}
                if replayed > res.makespan:  # impossible by the replay argument: a bug, stop
                    raise RuntimeError(f"instance {i}: replay {replayed} > plan {res.makespan}")
                parts.append(pairs)
                ids.append(i)
            else:
                row |= {"replay_makespan": None, "pairs": 0, "replay_s": 0.0}
            rows.append(row)
        if not parts:
            raise RuntimeError(f"no CP-SAT solution for any instance of shard {first // args.shard}")
        np.savez_compressed(shard.with_suffix(".npz"), **concat_pairs(parts, ids))
        pd.DataFrame(rows).to_csv(shard.with_suffix(".csv"), index=False)
        df = pd.DataFrame(rows)
        print(f"shard {first // args.shard}: instances {first}-{first + len(rows) - 1}, "
              f"{(df['status'] == 'OPTIMAL').sum()} optimal, solve {df['solve_s'].sum():.0f} s", flush=True)

    shard_files = [out / f".{stem.name}_shard{first // args.shard:04d}" for first in shards]
    data = [dict(np.load(f.with_suffix(".npz"))) for f in shard_files]
    pairs = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    table = pd.concat([pd.read_csv(f.with_suffix(".csv")) for f in shard_files], ignore_index=True)
    np.savez_compressed(stem.with_suffix(".npz"), **pairs)
    table.to_csv(stem.with_suffix(".csv"), index=False)
    meta = {
        "size": args.size, "count": args.count, "expert_stream": EXPERT_STREAM,
        "root_seed": base["root_seed"], "time_limit_s": limit, "limit_kind": "wall_clock",
        "num_workers": workers, "cp_random_seed": cp["random_seed"], "due_factor": due_factor,
        "pairs": int(len(pairs["action"])),
        "status_counts": {k: int(v) for k, v in table["status"].value_counts().items()},
        "replay_equals_cp_makespan": int((table["replay_makespan"] == table["cp_makespan"]).sum()),
        "replay_better_than_cp": int((table["replay_makespan"] < table["cp_makespan"]).sum()),
        "generation_wall_s": round(float(table["solve_s"].sum() + table["replay_s"].sum()), 1),
        "solve_wall_s": round(float(table["solve_s"].sum()), 1),
        "ortools": ortools.__version__, "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()}",
    }
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    for f in shard_files:
        f.with_suffix(".npz").unlink()
        f.with_suffix(".csv").unlink()
    print(json.dumps(meta, indent=2))
    print(f"wrote {stem}.npz / .csv / .json")


if __name__ == "__main__":
    main()
