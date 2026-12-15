"""Add finished Colab runs (default: the GAT and sparse ablations) to results/ without touching anything else.

    python scripts/merge_colab_runs.py ~/Downloads/results-3            # a folder or a .zip of the Drive results
    python scripts/merge_colab_runs.py DIR --dry-run                     # only report what would happen

What it does, in this order, and never partly:
  1. reads the Drive copy (a folder, or a zip: unpacked to a temporary folder);
  2. copies results/ to results_new_<stamp>/ and adds to the copy every FINISHED run (done.json) whose name
     starts with one of --prefixes (default abl_gat_s, abl_sparse_s) and has the budget of the current config;
     unfinished runs are listed and skipped; a run already in results/ is kept (identical) or reported as a
     conflict (different: nothing is merged);
  3. renames results/ to results_backup_<stamp>/ (the backup: nothing is copied or deleted) and results_new_<stamp>/
     to results/.
Nothing else from the Drive copy is used: other Colab runs, tuning and baselines stay as they are.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from merge_results import budget_error, same_run  # noqa: E402

from jssp.experiments import budgets, done_info, load_experiments  # noqa: E402


def find_results_dir(root: Path) -> Path:
    """The folder that contains runs/ (the zip may add a level or two)."""
    if (root / "runs").is_dir():
        return root
    hits = sorted(p.parent for p in root.rglob("runs") if p.is_dir() and p.parent.name != "tuning")
    if len(hits) != 1:
        sys.exit(f"cannot find exactly one folder with runs/ in {root} (found {len(hits)})")
    return hits[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="Drive results folder or .zip")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--prefixes", nargs="+", default=["abl_gat_s", "abl_sparse_s"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    results = args.results.resolve()
    if not results.is_dir():
        sys.exit(f"{results} does not exist")
    exp = load_experiments(args.config, results)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    scratch = tempfile.TemporaryDirectory()
    try:
        source = args.source.expanduser()
        if source.suffix == ".zip":
            with zipfile.ZipFile(source) as z:
                z.extractall(scratch.name)
            source = Path(scratch.name)
        source = find_results_dir(source)
        if source.resolve() == results:
            sys.exit("the source is the results folder itself")

        take, problems, rows = [], [], []
        for run in sorted((source / "runs").glob("*")):
            if not run.is_dir() or not any(run.name.startswith(p) for p in args.prefixes):
                continue
            target = results / "runs" / run.name
            if done_info(run) is None:
                rows.append((run.name, "SKIPPED: not finished on Drive (no done.json)"))
                continue
            kind = "abl" if run.name.startswith("abl_") else "main"
            error = budget_error(run, budgets(exp)[kind], False)
            if error:
                problems.append(f"{run.name}: {error}")
                continue
            if target.exists():
                if same_run(run, target):
                    rows.append((run.name, "already in results/, identical"))
                else:
                    problems.append(f"{run.name}: differs from the copy in results/")
                continue
            take.append(run)
            rows.append((run.name, "ADD"))
        width = max([len(n) for n, _ in rows] + [4])
        for name, what in rows:
            print(f"  {name:<{width}}  {what}")
        if problems:
            sys.exit("PROBLEMS, nothing merged:\n  " + "\n  ".join(problems))
        if not take:
            print("nothing to add")
            return
        if args.dry_run:
            print(f"dry run: would add {len(take)} runs")
            return

        new = results.with_name(f"results_new_{stamp}")
        backup = results.with_name(f"results_backup_{stamp}")
        shutil.copytree(results, new)
        for run in take:
            shutil.copytree(run, new / "runs" / run.name)
            log = source / "logs" / f"{run.name}.log"
            if log.exists():
                (new / "logs").mkdir(exist_ok=True)
                shutil.copy2(log, new / "logs" / f"colab_{run.name}.log")
        (new / "colab_merge.json").write_text(json.dumps(
            {"stamp": stamp, "source": str(args.source), "added": [r.name for r in take]}, indent=1) + "\n")
        results.rename(backup)
        new.rename(results)
        print(f"added {len(take)} runs. The old folder is {backup.name}/ (delete it when satisfied).")
    finally:
        scratch.cleanup()


if __name__ == "__main__":
    main()
