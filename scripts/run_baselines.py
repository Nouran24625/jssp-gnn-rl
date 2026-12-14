"""Run the non-learned baselines and save one CSV row per (instance, scenario, method, seed).

Methods: the dispatching rules, cpsat_offline (static optimum / hindsight bound) and cpsat_reactive.
Every schedule goes through the independent validator. A method that raises is recorded with
status=failed and the run goes on. The summary table is computed from the saved CSV.

    python scripts/run_baselines.py --sizes 6x6 10x10 --count 10 --severities none medium
    python scripts/run_baselines.py --taillard ta01 ta02 --severities none
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.cpsat import run_reactive, solve_offline  # noqa: E402
from jssp.dynamics import load_severities, sample_scenario, static_scenario  # noqa: E402
from jssp.evaluate import schedule_metrics  # noqa: E402
from jssp.heuristics import RULES, run_rule  # noqa: E402
from jssp.instances import load_taillard, make_split  # noqa: E402

METHODS = (*RULES, "cpsat_offline", "cpsat_reactive")


def run_method(method, scenario, seed, cp, offline_limit):
    """Return (start, end, extra columns). CP-SAT always uses the configured solver seed."""
    if method in RULES:
        env = run_rule(method, [scenario], seed)
        return (*env.schedule(0), {})
    if method == "cpsat_offline":
        result = solve_offline(scenario, offline_limit, cp["num_workers"], cp["random_seed"])
        if result.start is None:
            raise RuntimeError(f"CP-SAT found no solution: {result.status}")
        return result.start, result.end, {"cp_status": result.status, "cp_bound": result.bound}
    env, stats = run_reactive(
        scenario, cp["reactive_deterministic_limit"], workers=cp["reactive_num_workers"],
        seed=cp["random_seed"],
    )
    extra = {"solves": stats.solves, "failed_solves": stats.failed_solves,
             "unproven_solves": stats.unproven_solves, "unproven_ties": stats.unproven_ties}
    return (*env.schedule(0), extra)


def solver_settings(method: str, cp: dict, offline_limit: float) -> dict:
    """The CP-SAT settings written to each result row (empty for the dispatching rules)."""
    if method == "cpsat_offline":
        limit, kind, workers = offline_limit, "wall_s", cp["num_workers"]
    elif method == "cpsat_reactive":
        limit, kind = cp["reactive_deterministic_limit"], "deterministic"
        workers = cp["reactive_num_workers"]
    else:
        return {"time_limit": None, "limit_kind": None, "num_workers": None, "cp_random_seed": None}
    return {"time_limit": limit, "limit_kind": kind, "num_workers": workers,
            "cp_random_seed": cp["random_seed"]}


def build_scenarios(args, severities, due_factor, root_seed):
    """Yield (set name, instance, severity, scenario index, scenario)."""
    sets = []
    for size in args.sizes:
        n, m = (int(v) for v in size.split("x"))
        sets.append((size, make_split(args.split, n, m, args.count, root_seed)))
    if args.taillard:
        directory = ROOT / "data" / "taillard"
        sets.append(("taillard", [load_taillard(directory, name) for name in args.taillard]))
    for set_name, instances in sets:
        for inst in instances:
            for severity in args.severities:
                if severity == "none":
                    yield set_name, inst, severity, 0, static_scenario(inst, due_factor)
                    continue
                for i in range(args.scenarios):
                    scenario = sample_scenario(inst, i, severities[severity], due_factor)
                    yield set_name, inst, severity, i, scenario


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (set, severity, method): means over scenarios; seeds give the std of Random.

    Gaps are relative to cpsat_offline on the same scenario: its makespan when there are no
    disruptions (`ref` = best found), its proven lower bound in the dynamic setting. Static Taillard
    gaps are relative to the published best known solution (`bks` column).
    """
    keys = ["set", "severity", "instance", "scenario"]
    ok = runs[runs["status"] == "ok"].copy()
    offline = ok[ok["method"] == "cpsat_offline"].set_index(keys)
    if len(offline):
        static = offline.index.get_level_values("severity") == "none"
        reference = offline["makespan"].where(static, offline["cp_bound"])
        ok = ok.join(reference.rename("ref"), on=keys)
        ok["gap_pct"] = 100 * (ok["makespan"] / ok["ref"] - 1)
    else:
        ok["gap_pct"] = np.nan
    if "bks" in ok:
        published = ok["bks"].notna() & (ok["severity"] == "none")
        ok.loc[published, "gap_pct"] = 100 * (ok["makespan"] / ok["bks"] - 1)[published]

    group = ["set", "severity", "method"]
    per_seed = ok.groupby([*group, "seed"], sort=False)[
        ["makespan", "gap_pct", "tardiness", "utilisation", "seconds"]
    ].mean()
    table = per_seed.groupby(group, sort=False).mean()
    table["makespan_std_seeds"] = per_seed.groupby(group, sort=False)["makespan"].std()
    counts = runs.groupby(group, sort=False).agg(
        runs=("status", "size"),
        failed=("status", lambda s: int((s != "ok").sum())),
        infeasible=("feasible", lambda s: int((s == False).sum())),  # noqa: E712
    )
    table = counts.join(table)
    if "cp_status" in runs:
        solved = runs[runs["method"] == "cpsat_offline"]
        table["proven_optimal"] = solved.assign(o=solved["cp_status"] == "OPTIMAL").groupby(
            group, sort=False
        )["o"].sum()
    return table.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=["val", "test", "gen"], default="val")
    parser.add_argument("--sizes", nargs="*", default=["6x6"], help="synthetic sizes, e.g. 10x10")
    parser.add_argument("--count", type=int, default=10, help="instances per synthetic size")
    parser.add_argument("--taillard", nargs="*", default=[], help="e.g. ta01 ta02")
    parser.add_argument("--severities", nargs="+", default=["none"])
    parser.add_argument("--scenarios", type=int, default=1, help="per instance and severity")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--time-limit", type=float, help="override the offline CP-SAT limit")
    parser.add_argument("--workers", type=int, help="override the offline CP-SAT threads per solve")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "baselines.csv")
    args = parser.parse_args()

    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    severities, due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
    cp = dict(base["cpsat"])
    if args.workers:
        cp["num_workers"] = args.workers

    bks = {}
    if args.taillard:
        table = pd.read_csv(ROOT / "data" / "taillard" / "bounds.csv")
        bks = dict(zip(table["instance"], table["bks"]))
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scenarios = build_scenarios(args, severities, due_factor, base["root_seed"])
    for set_name, inst, severity, index, scenario in scenarios:
        key = "time_limit_taillard" if set_name == "taillard" else "time_limit_synthetic"
        limit = args.time_limit or cp[key]
        for method in args.methods:
            seeds = range(base["random_rule_seeds"]) if method == "Random" else [0]
            for seed in seeds:
                row = {
                    "set": set_name, "split": "" if set_name == "taillard" else args.split,
                    "instance": inst.name, "severity": severity, "scenario": index,
                    "method": method, "seed": seed, "bks": bks.get(inst.name),
                    **solver_settings(method, cp, limit),
                }
                t0 = time.perf_counter()
                try:
                    start, end, extra = run_method(method, scenario, seed, cp, limit)
                    row |= schedule_metrics(scenario, start, end) | extra | {"status": "ok"}
                except Exception as error:  # recorded in the CSV, never dropped
                    row |= {"status": "failed", "error": f"{type(error).__name__}: {error}"}
                    print(f"FAILED {scenario.name or inst.name} {method}: {error}")
                row["seconds"] = time.perf_counter() - t0
                rows.append(row)
        pd.DataFrame(rows).to_csv(args.out, index=False)  # keep partial results
        print(f"done {inst.name} {severity} #{index}", flush=True)

    table = summarise(pd.read_csv(args.out))
    summary = args.out.with_name(args.out.stem + "_summary.csv")
    table.to_csv(summary, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    bad = sum(r["status"] != "ok" or not r["feasible"] for r in rows)
    print(f"\n{len(rows)} runs, {bad} failed or infeasible\nwrote {args.out} and {summary}")


if __name__ == "__main__":
    main()
