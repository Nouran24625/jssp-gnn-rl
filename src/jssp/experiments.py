"""Shared logic of the experiment pipeline (tune.py, train_all.py, run_all_experiments.py).

Everything is derived from configs/experiments.yaml: which training runs exist, their configs and
budgets (T_main from the GNN-PPO config, T_abl = T_main / 2, T_tune = T_main / 4), and where they
live under the results directory:

    <results>/expert/expert_<n>x<m>.npz     expert pairs (imitation)
    <results>/tuning/{runs/, tuning.csv, best.yaml}
    <results>/runs/<method>_s<seed>/        main and ablation runs; done.json once complete

No torch import here: the CP-SAT and rule baselines also run where torch is not installed.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

from .utils import ROOT, results_root


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else ROOT / path).read_text())


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """A copy of `cfg` with {"a.b": value} entries set."""
    out = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = copy.deepcopy(value)
    return out


def load_experiments(path: str | Path, results: Path | None = None) -> dict:
    exp = load_yaml(path)
    exp["results"] = Path(results).resolve() if results else results_root()
    return exp


def method_config(exp: dict, method: str) -> dict:
    """A main method's config file with the experiment-wide overrides."""
    return apply_overrides(load_yaml(exp["methods"][method]), exp.get("overrides"))


def budgets(exp: dict) -> dict[str, int]:
    main = int(method_config(exp, "gnn_ppo")["budget_transitions"])
    if "mlp_ppo" in exp["methods"]:
        mlp = int(method_config(exp, "mlp_ppo")["budget_transitions"])
        if mlp != main:
            raise ValueError(f"unequal budgets: gnn_ppo {main}, mlp_ppo {mlp}")
    return {"main": main, "abl": main // 2, "tune": main // 4}


def expert_file(exp: dict) -> Path:
    n, m = method_config(exp, "imitation")["size"]
    return exp["results"] / "expert" / f"expert_{n}x{m}.npz"


def run_dir(exp: dict, method: str, seed: int) -> Path:
    return exp["results"] / "runs" / f"{method}_s{seed}"


def planned_runs(exp: dict, group: str = "all") -> list[tuple[str, int]]:
    """(name, seed) of the main and/or ablation training runs, in training order."""
    runs = []
    if group in ("main", "all"):
        # All GNN-PPO seeds come first: their wall time is the imitation cap.
        runs += [(name, s) for name in exp["methods"] for s in exp["seeds"]]
    if group in ("ablations", "all"):
        runs += [(name, s) for name in exp.get("ablations", {}) for s in exp["ablation_seeds"]]
    return runs


def parse_shard(text: str) -> tuple[int, int]:
    """"i/n" -> (i, n), 1-based."""
    i, _, n = text.partition("/")
    if not (i.isdigit() and n.isdigit() and 1 <= int(i) <= int(n)):
        raise ValueError(f"--shard must be i/n with 1 <= i <= n, got {text!r}")
    return int(i), int(n)


def take_shard(items: list, shard: str | None) -> list:
    """Every n-th item starting at the i-th, so each shard gets a mix of methods."""
    if not shard:
        return items
    i, n = parse_shard(shard)
    return items[i - 1::n]


def done_info(path: Path) -> dict | None:
    """done.json of a finished training run, or None."""
    marker = path / "done.json"
    return json.loads(marker.read_text()) if marker.exists() else None


def imitation_cap(gnn_dirs: list[Path]) -> int:
    """Imitation wall-clock cap: the mean training wall time of the matching GNN-PPO runs."""
    infos = [done_info(d) for d in gnn_dirs]
    missing = [d.name for d, info in zip(gnn_dirs, infos) if info is None]
    if missing:
        raise RuntimeError(f"train GNN-PPO first (imitation gets its wall time): unfinished {missing}")
    return max(1, round(sum(i["wall_s"] for i in infos) / len(infos)))


def tuned_overrides(exp: dict, required: bool = True) -> dict[str, dict]:
    path = exp["results"] / "tuning" / "best.yaml"
    if path.exists():
        return yaml.safe_load(path.read_text())
    if required:
        raise FileNotFoundError(f"{path} is missing: run scripts/tune.py first (or pass --no-tuning)")
    return {}


def training_config(exp: dict, name: str, tuned: dict, cap: int | None = None) -> dict:
    """Config of the main or ablation run `name`."""
    ablation = exp.get("ablations", {}).get(name)
    base = "gnn_ppo" if ablation is not None else name
    cfg = apply_overrides(method_config(exp, base), tuned.get(base))
    if base == "imitation":
        cfg = apply_overrides(cfg, {"data.path": str(expert_file(exp)),
                                    "imitation.max_wall_s": cap})
    else:
        b = budgets(exp)
        cfg["budget_transitions"] = b["abl" if ablation is not None else "main"]
        cfg["snapshot_budgets"] = [] if ablation is not None else [b["abl"]]
    if ablation is not None:
        cfg = apply_overrides(cfg, ablation)
    cfg["name"] = name
    return cfg


def check_resumable(path: Path, cfg: dict) -> None:
    """Refuse to resume a run directory that was started with a different config."""
    saved = path / "config.yaml"
    if not saved.exists() or not (path / "last.pt").exists():
        return
    old = yaml.safe_load(saved.read_text())
    ignore = {"seed", "device"}
    # The expert file's location may differ between machines; its contents are the same data.
    strip = lambda c: apply_overrides({k: v for k, v in c.items() if k not in ignore},  # noqa: E731
                                      {"data.path": None} if "data" in c else {})
    if strip(old) != strip(cfg):
        changed = sorted(k for k in set(strip(old)) | set(strip(cfg))
                         if strip(old).get(k) != strip(cfg).get(k))
        raise RuntimeError(f"{path} was started with a different config (changed: {changed}); "
                           "move or delete it to retrain")


def train_run(cfg: dict, seed: int, path: Path, device: str | None = None) -> dict:
    """Train or resume one run to completion."""
    check_resumable(path, cfg)
    if cfg.get("method", "ppo") == "imitation":
        from .imitation import train_imitation

        return train_imitation(cfg, seed, path, device=device)
    from .rl.trainer import train

    return train(cfg, seed, path, device=device)
