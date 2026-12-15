"""Merge results folders (e.g. the Drive folders of two Colab accounts) into one.

    python scripts/merge_results.py DIR_A DIR_B --out results

Run folders: a new one is copied; of two copies of one run, the finished or further one is kept. Two
different finished (or equally far) copies are a conflict: nothing is chosen, and the script fails.
Runs made with another budget than the current config are refused. Afterwards tuning.csv and best.yaml
are rebuilt from all tuning runs. Sources are never modified.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tune import summarise_tuning  # noqa: E402

from jssp.experiments import budgets, done_info, load_experiments  # noqa: E402


def progress_of(run: Path) -> tuple[int, int]:
    log = run / "train_log.csv"
    iterations = 0
    if log.exists() and log.stat().st_size > 1:
        iterations = int(pd.read_csv(log)["iteration"].max())
    return int(done_info(run) is not None), iterations


def same_run(a: Path, b: Path) -> bool:
    names = ("done.json", "train_log.csv", "val_log.csv", "config.yaml")
    read = lambda p: p.read_bytes() if p.exists() else None  # noqa: E731
    return all(read(a / n) == read(b / n) for n in names)


def budget_error(run: Path, expected: int, tuning: bool) -> str | None:
    config = run / "config.yaml"
    if not config.exists():
        return None
    cfg = yaml.safe_load(config.read_text())
    if cfg.get("method") == "imitation":
        return None
    got = cfg.get("budget_transitions")
    return None if got == expected else f"budget {got}, expected {expected}"


def merge_runs(source: Path, out: Path, exp: dict, problems: list[str], tuning: bool) -> None:
    folder = Path("tuning") / "runs" if tuning else Path("runs")
    for run in sorted((source / folder).glob("*")):
        if not run.is_dir():
            continue
        target = out / folder / run.name
        planned = tuning or any(run.name.startswith(f"{n}_s") for n in [*exp["methods"],
                                                                        *exp["ablations"]])
        if planned:
            kind = "tune" if tuning else ("abl" if run.name.startswith("abl_") else "main")
            error = budget_error(run, budgets(exp)[kind], tuning)
            if error:
                problems.append(f"{run}: {error}; not merged")
                continue
        if target.exists():
            if same_run(run, target):
                continue
            new, old = progress_of(run), progress_of(target)
            if new == old or (new[0] and old[0]):
                problems.append(f"{run} and {target} differ and neither is further: not merged")
                continue
            if new < old:
                print(f"kept the further copy of {folder / run.name}")
                continue
            shutil.rmtree(target)  # the copy in `out` is behind the source
            print(f"replaced {folder / run.name} with the further copy")
        shutil.copytree(run, target)


def merge_files(source: Path, out: Path, index: int) -> None:
    """Everything that is not a run folder: copy what is new, keep both versions of logs."""
    for file in sorted(p for p in source.rglob("*") if p.is_file()):
        relative = file.relative_to(source)
        if relative.parts[0] == "runs" or relative.parts[:2] == ("tuning", "runs") \
                or relative.parts[0] == "tuning" or file.name.startswith("."):
            continue
        target = out / relative
        if target.exists():
            if target.read_bytes() == file.read_bytes():
                continue
            if relative.parts[0] == "logs" or file.name.startswith("environment"):
                target = target.with_name(f"{target.stem}_from{index}{target.suffix}")
            else:
                print(f"kept the existing {relative} (the one in {source} differs)")
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    args = parser.parse_args()
    exp = load_experiments(args.config, args.out)
    out = exp["results"]
    problems: list[str] = []
    for index, source in enumerate(args.sources, 1):
        if not source.is_dir():
            sys.exit(f"{source} is not a folder")
        if source.resolve() == out:
            sys.exit(f"{source} is the output folder itself")
        merge_runs(source, out, exp, problems, tuning=False)
        merge_runs(source, out, exp, problems, tuning=True)
        merge_files(source, out, index)
    if (out / "tuning" / "runs").is_dir():
        best, incomplete = summarise_tuning(exp)
        print(f"{out / 'tuning' / 'best.yaml'} holds {best or 'nothing yet'}")
        if incomplete:
            print(f"incomplete tuning grids: {', '.join(incomplete)}")
    if problems:
        sys.exit("PROBLEMS:\n  " + "\n  ".join(problems))
    print(f"merged into {out}")


if __name__ == "__main__":
    main()
