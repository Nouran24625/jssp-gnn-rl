"""Train one run from a config and a seed; resumes automatically from the run's last.pt.
`method: imitation` in the config trains the imitation GNN (expert data from gen_expert_data.py);
otherwise PPO, with the policy from `model.type` (gnn or mlp).

    python scripts/train.py --config configs/smoke_6x6.yaml --seed 0
    python scripts/train.py --config configs/gnn_ppo.yaml --seed 3 --device cuda
    python scripts/train.py --config configs/imitation.yaml --seed 0

Runs go to <results>/runs/<config name>_s<seed>/, where <results> is Google Drive on Colab
(/content/drive/MyDrive/jssp-gnn-rl/results, if mounted) and results/ otherwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.imitation import train_imitation  # noqa: E402
from jssp.rl.trainer import train  # noqa: E402
from jssp.utils import results_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", help="override the config: auto | cuda | mps | cpu")
    parser.add_argument("--out", type=Path, help="run directory (default: <results>/runs/<name>_s<seed>)")
    parser.add_argument("--max-iterations", type=int,
                        help="stop early (timing / debugging): PPO iterations or imitation epochs")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config entries, e.g. ppo.lr=1e-4 model.layers=0")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    run_dir = args.out or results_root() / "runs" / f"{cfg['name']}_s{args.seed}"
    if cfg.get("method", "ppo") == "imitation":
        state = train_imitation(cfg, args.seed, run_dir, max_epochs=args.max_iterations,
                                device=args.device)
        print(f"done: epoch {state['iteration']}, {state['samples']:,} samples, "
              f"{state['wall_s']:.0f} s training; best val {state['best']:.1f} at epoch "
              f"{state['best_iteration']}; logs in {run_dir}")
        return
    state = train(cfg, args.seed, run_dir, max_iterations=args.max_iterations, device=args.device)
    print(f"done: iteration {state['iteration']}, {state['transitions']:,} transitions, "
          f"{state['wall_s']:.0f} s training; best val {state['best']:.1f} at iteration "
          f"{state['best_iteration']}; logs in {run_dir}")


if __name__ == "__main__":
    main()
