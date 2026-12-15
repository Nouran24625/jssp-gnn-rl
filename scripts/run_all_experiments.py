"""Run the experiments of configs/experiments.yaml from saved checkpoints (nothing is trained here).

    python scripts/run_all_experiments.py                       # everything
    python scripts/run_all_experiments.py --only baselines      # rules + CP-SAT: CPU only, no torch
    python scripts/run_all_experiments.py --only learned        # trained policies: GPU if present
    python scripts/run_all_experiments.py --experiments e1_main e5_runtime
    python scripts/run_all_experiments.py --aggregate-only

Resumable: one CSV per (instance set, severity, method, seed) under <results>/raw/, saved as it
grows. A schedule is recomputed only if it is missing, failed, or was made with a different
checkpoint or setting. Every schedule goes through the independent validator.

Written to <results>/: e1_main.csv ... e4_ablations.csv (incl. e3b_recovery.csv) (one row per schedule), e5_runtime.csv,
e5_training.csv, stats_wilcoxon.csv and runs_status.csv (what is complete, failed or missing).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.analysis import wilcoxon_tests  # noqa: E402
from jssp.dynamics import (load_severities, probe_scenario, sample_scenario,  # noqa: E402
                           static_scenario)
from jssp.evaluate import schedule_metrics  # noqa: E402
from jssp.experiments import budgets, done_info, load_experiments, load_yaml, run_dir  # noqa: E402
from jssp.heuristics import RULES, run_rule  # noqa: E402
from jssp.instances import assert_disjoint, load_taillard, make_split  # noqa: E402

RUNTIME = "e5_runtime"
CPSAT = ("cpsat_offline", "cpsat_reactive")


class Runner:
    def __init__(self, exp: dict, device: str = "auto"):
        self.exp, self.out, self.device_name = exp, exp["results"], device
        self.base = load_yaml("configs/base.yaml")
        self.severities, self.due_factor = load_severities(ROOT / "configs" / "dynamics.yaml")
        self.cp = self.base["cpsat"] | exp.get("cpsat", {})
        self._instances: dict[str, list] = {}
        self._policies: dict[Path, tuple] = {}

    # ------------------------------------------------------------------ what to compute

    def methods(self, names: list[str]) -> list[str]:
        out = []
        for name in names:
            out += self.exp["rules"] if name == "rules" else [name]
        return out

    def kind(self, method: str) -> str:
        if method in RULES:
            return "rule"
        return "cpsat" if method in CPSAT else "learned"

    def seeds(self, method: str) -> list[int]:
        if method == "Random":
            return list(range(self.base["random_rule_seeds"]))
        if self.kind(method) != "learned":
            return [0]
        if method in self.exp["ablations"] or method.endswith("@abl"):
            return self.exp["ablation_seeds"]
        return self.exp["seeds"]

    def checkpoint(self, method: str, seed: int) -> Path | None:
        """The checkpoint of a *finished* run, else None."""
        if method.endswith("@abl"):
            path = run_dir(self.exp, method[:-4], seed)
            file = path / f"best_at_{budgets(self.exp)['abl']}.pt"
        else:
            path = run_dir(self.exp, method, seed)
            file = path / "best.pt"
        return file if done_info(path) is not None and file.exists() else None

    def instances(self, set_name: str) -> list:
        if set_name not in self._instances:
            spec = self.exp["sets"][set_name]
            if "taillard" in spec:
                lo, hi = spec["taillard"]
                insts = [load_taillard(ROOT / "data" / "taillard", f"ta{i:02d}")
                         for i in range(lo, hi + 1)]
            else:
                n, m = (int(v) for v in spec["size"].split("x"))
                insts = make_split(spec["split"], n, m, spec["count"], self.base["root_seed"])
            self._instances[set_name] = insts
            assert_disjoint(self._instances)  # test and generalisation sets never overlap
        return self._instances[set_name]

    def items(self, set_name: str, severity: str) -> list[dict]:
        """One entry per (instance, scenario), with the scenario every method is run on."""
        spec = self.exp["sets"][set_name]
        bks = {}
        if "taillard" in spec:
            table = pd.read_csv(ROOT / "data" / "taillard" / "bounds.csv")
            bks = dict(zip(table["instance"], table["bks"]))
        out = []
        for inst in self.instances(set_name):
            count = 1 if severity in ("none", "probe") else spec.get("scenarios", 1)
            for i in range(count):
                breakdown = {}
                if severity == "none":
                    scenario = static_scenario(inst, self.due_factor)
                elif severity == "probe":
                    scenario, breakdown = probe_scenario(inst, due_factor=self.due_factor,
                                                         **self.exp["probe"])
                else:
                    scenario = sample_scenario(inst, i, self.severities[severity], self.due_factor)
                size = f"{inst.n_jobs}x{inst.n_machines}"
                out.append({"set": set_name, "severity": severity, "instance": inst.name,
                            "scenario": i, "size": size,
                            "group": f"taillard_{size}" if "taillard" in spec else set_name,
                            "bks": bks.get(inst.name), "instance_hash": inst.hash(),
                            "sc": scenario} | breakdown)
        return out

    def cp_settings(self, method: str) -> tuple[float, int]:
        """(deterministic-time limit, workers) of a CP-SAT method."""
        if method == "cpsat_reactive":
            return self.cp["reactive_deterministic_limit"], self.cp["reactive_num_workers"]
        return self.cp["method_deterministic_limit"], self.cp["method_num_workers"]

    def fingerprint(self, severity: str, method: str, seed: int) -> str | None:
        """Everything that determines a unit's schedules; None if its checkpoint is not there."""
        if severity == "none":
            disruption = None
        elif severity == "probe":
            disruption = {"probe": self.exp["probe"]}
        else:
            disruption = asdict(self.severities[severity])
        what = {"method": method, "seed": seed, "due_factor": self.due_factor, "severity": disruption}
        if method in CPSAT:
            what["cpsat"] = [*self.cp_settings(method), self.cp["random_seed"], "deterministic"]
        elif self.kind(method) == "learned":
            file = self.checkpoint(method, seed)
            if file is None:
                return None
            what["checkpoint"] = hashlib.sha1(file.read_bytes()).hexdigest()
        return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]

    def unit_path(self, set_name, severity, method, seed, timing: bool) -> Path:
        folder = self.out / "raw" / ("timing" if timing else "") / set_name
        return folder / severity / f"{method}_s{seed}.csv"

    def saved(self, path: Path, items: list[dict], fingerprint: str) -> dict:
        """{(instance, scenario): row} of the rows in `path` that are still valid."""
        if not path.exists():
            return {}
        hashes = {(i["instance"], i["scenario"]): i["instance_hash"] for i in items}
        rows = {}
        for row in pd.read_csv(path, dtype={"fingerprint": str, "instance_hash": str}).to_dict("records"):
            key = (row["instance"], row["scenario"])
            if row["fingerprint"] == fingerprint and row["instance_hash"] == hashes.get(key):
                rows[key] = row
        return rows

    # ------------------------------------------------------------------ computing

    def policy(self, method: str, seed: int):
        import torch

        from jssp.models import build_model
        from jssp.utils import pick_device

        file = self.checkpoint(method, seed)
        if file not in self._policies:
            device = pick_device(self.device_name)
            ck = torch.load(file, map_location=device, weights_only=False)
            model = build_model(ck["config"].get("model", {})).to(device)
            model.load_state_dict(ck["model"])
            self._policies[file] = (model, device, ck["iteration"])
        return self._policies[file]

    def solve(self, item: dict, method: str, seed: int) -> tuple:
        """(start, end, extra columns) of one schedule by a rule or CP-SAT."""
        scenario = item["sc"]
        if method in RULES:
            return (*run_rule(method, [scenario], seed).schedule(0), {})
        from jssp.cpsat import run_reactive, solve_offline

        limit, workers = self.cp_settings(method)
        cap = {"time_limit": limit, "limit_kind": "deterministic", "num_workers": workers}
        if method == "cpsat_offline":
            result = solve_offline(scenario, limit, workers, self.cp["random_seed"],
                                   deterministic=True)
            if result.start is None:
                raise RuntimeError(f"CP-SAT found no solution: {result.status}")
            return result.start, result.end, \
                cap | {"cp_status": result.status, "cp_bound": result.bound}
        env, stats = run_reactive(scenario, limit, workers=workers, seed=self.cp["random_seed"])
        return (*env.schedule(0),
                cap | {"solves": stats.solves, "failed_solves": stats.failed_solves})

    def compute(self, batch: list[dict], method: str, seed: int) -> list[dict]:
        """Result columns for each item of `batch` (one item unless the method is learned)."""
        columns = {}
        t0 = time.perf_counter()
        try:
            if self.kind(method) == "learned":
                from jssp.rl.ppo import run_policy

                model, device, iteration = self.policy(method, seed)
                env = run_policy(model, [i["sc"] for i in batch], device, greedy=True)
                schedules = [(*env.schedule(b), {}) for b in range(len(batch))]
                columns = {"device": device.type, "checkpoint_iteration": iteration}
            else:
                schedules = [self.solve(batch[0], method, seed)]
                columns = {"device": "cpu"}
            seconds = (time.perf_counter() - t0) / len(batch)
            return [columns | extra | schedule_metrics(i["sc"], start, end)
                    | {"status": "ok", "seconds": seconds}
                    for i, (start, end, extra) in zip(batch, schedules)]
        except Exception as error:  # recorded, never dropped; retried on the next invocation
            print(f"FAILED {method} seed {seed} {batch[0]['instance']}: {error}", flush=True)
            return [{"status": "failed", "error": f"{type(error).__name__}: {error}",
                     "seconds": (time.perf_counter() - t0) / len(batch)} for _ in batch]

    def run_unit(self, set_name, severity, method, seed, *, timing=False, count=None) -> None:
        fingerprint = self.fingerprint(severity, method, seed)
        if fingerprint is None:
            print(f"skip {method} seed {seed}: no finished run", flush=True)
            return
        items = self.items(set_name, severity)
        if count:
            items = items[:count]
        path = self.unit_path(set_name, severity, method, seed, timing)
        rows = self.saved(path, items, fingerprint)
        todo = [i for i in items if rows.get((i["instance"], i["scenario"]), {}).get("status") != "ok"]
        if not todo:
            return
        t0 = time.perf_counter()
        learned = self.kind(method) == "learned"
        if timing and learned:  # warm-up: model load and first-call overheads are not timed
            self.compute(todo[:1], method, seed)
        if learned and not timing:  # one batch per instance shape
            batches = []
            for size in dict.fromkeys(i["size"] for i in todo):
                same = [i for i in todo if i["size"] == size]
                batches += [same[k : k + 100] for k in range(0, len(same), 100)]
        else:
            batches = [[i] for i in todo]
        path.parent.mkdir(parents=True, exist_ok=True)
        saved_at = time.perf_counter()
        for n, batch in enumerate(batches):
            for item, result in zip(batch, self.compute(batch, method, seed)):
                meta = {k: v for k, v in item.items() if k != "sc"}
                rows[(item["instance"], item["scenario"])] = meta | {
                    "method": method, "seed": seed, "fingerprint": fingerprint,
                    "experiment_config": self.exp["name"],
                    "machine": f"{platform.system()} {platform.machine()}"} | result
            # CP-SAT solves can take minutes, so save often; cheap methods every few seconds.
            if time.perf_counter() - saved_at > 10 or n == len(batches) - 1:
                tmp = path.with_suffix(".tmp")
                pd.DataFrame(list(rows.values())).to_csv(tmp, index=False)
                tmp.replace(path)
                saved_at = time.perf_counter()
        print(f"{set_name} {severity} {method} s{seed}: {len(todo)} schedules "
              f"in {time.perf_counter() - t0:.1f} s", flush=True)

    # ------------------------------------------------------------------ experiments

    def units(self, name: str):
        """(set, severity, method, seed, timing, count) of one experiment."""
        if name == RUNTIME:
            spec = self.exp["runtime"]
            for set_name in spec["sets"]:
                for method in self.methods(spec["methods"]):
                    yield set_name, "none", method, self.seeds(method)[0], True, spec["instances"]
            return
        spec = self.exp["experiments"][name]
        for set_name in spec["sets"]:
            for severity in spec["severities"]:
                for method in self.methods(spec["methods"]):
                    for seed in self.seeds(method):
                        yield set_name, severity, method, seed, False, None

    def aggregate(self) -> None:
        """Collect the unit files into one CSV per experiment, the status table and the tests."""
        status, stats = [], []
        has_scipy = importlib.util.find_spec("scipy") is not None  # not in a CP-SAT-only environment
        for name in [*self.exp["experiments"], RUNTIME]:
            frames = []
            for set_name, severity, method, seed, timing, count in self.units(name):
                entry = {"experiment": name, "set": set_name, "severity": severity,
                         "method": method, "seed": seed, "experiment_config": self.exp["name"]}
                try:
                    items = self.items(set_name, severity)[:count]
                except FileNotFoundError as error:
                    status.append(entry | {"status": "missing_instances", "error": str(error)})
                    continue
                fingerprint = self.fingerprint(severity, method, seed)
                if fingerprint is None:
                    status.append(entry | {"status": "missing_checkpoint", "expected": len(items)})
                    continue
                path = self.unit_path(set_name, severity, method, seed, timing)
                rows = list(self.saved(path, items, fingerprint).values())
                ok = sum(r["status"] == "ok" for r in rows)
                bad = sum(r["status"] == "ok" and not r["feasible"] for r in rows)
                status.append(entry | {
                    "status": "complete" if ok == len(items) else "incomplete",
                    "expected": len(items), "ok": ok, "failed": len(rows) - ok, "infeasible": bad})
                frames += rows
            table = pd.DataFrame(frames)
            target = self.out / f"{name}.csv"
            if table.empty:
                target.unlink(missing_ok=True)
                continue
            table.to_csv(target, index=False)
            compare = self.exp["experiments"].get(name, {}).get("compare")
            if compare and has_scipy:
                reference, others = compare
                tests = wilcoxon_tests(table, reference, self.methods(others))
                if len(tests):
                    stats.append(tests.assign(experiment=name, experiment_config=self.exp["name"]))
        self.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(status).to_csv(self.out / "runs_status.csv", index=False)
        stats_path = self.out / "stats_wilcoxon.csv"
        if stats:
            pd.concat(stats).to_csv(stats_path, index=False)
        elif not has_scipy:
            print("scipy is not installed: Wilcoxon tests skipped (--aggregate-only elsewhere)")
        else:
            stats_path.unlink(missing_ok=True)
        self.training_times()
        open_units = sum(s["status"] != "complete" for s in status)
        failed = sum(s.get("failed", 0) for s in status)
        infeasible = sum(s.get("infeasible", 0) for s in status)
        print(f"\n{len(status)} units: {len(status) - open_units} complete, {open_units} not; "
              f"{failed} failed schedules, {infeasible} infeasible. See {self.out / 'runs_status.csv'}")

    def training_times(self) -> None:
        """Training wall time of every finished run (E5), from the runs' done.json."""
        rows = []
        for folder, stage in ((self.out / "runs", "train"), (self.out / "tuning" / "runs", "tune")):
            for marker in sorted(folder.glob("*/done.json")):
                info = json.loads(marker.read_text())
                rows.append({"run": marker.parent.name, "stage": stage,
                             "experiment_config": self.exp["name"], "device": info.get("device"),
                             "concurrent": info.get("concurrent", 1),
                             "wall_s": info["wall_s"], "iterations": info["iteration"],
                             "transitions": info.get("transitions"), "samples": info.get("samples"),
                             "best_val_makespan": info["best"],
                             "best_iteration": info["best_iteration"]})
        pd.DataFrame(rows).to_csv(self.out / "e5_training.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--experiments", nargs="+", help=f"e.g. e1_main {RUNTIME}; default: all")
    parser.add_argument("--only", choices=["baselines", "learned"])
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    exp = load_experiments(args.config, args.results)
    runner = Runner(exp, args.device)
    names = args.experiments or [*exp["experiments"], RUNTIME]
    unknown = set(names) - {*exp["experiments"], RUNTIME}
    if unknown:
        parser.error(f"unknown experiments {sorted(unknown)}")

    if not args.aggregate_only:
        done = set()
        for name in names:
            print(f"=== {name}", flush=True)
            for unit in runner.units(name):
                set_name, severity, method, seed, timing, count = unit
                wanted = args.only is None or \
                    (args.only == "learned") == (runner.kind(method) == "learned")
                if unit in done or not wanted:
                    continue
                done.add(unit)
                try:
                    runner.run_unit(set_name, severity, method, seed, timing=timing, count=count)
                except FileNotFoundError as error:  # e.g. Taillard not downloaded
                    print(f"FAILED {set_name} {method}: {error}", flush=True)
    runner.aggregate()


if __name__ == "__main__":
    main()
