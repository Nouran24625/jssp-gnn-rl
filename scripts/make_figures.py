"""results/figures/*.png from the CSVs written by run_all_experiments.py and the training logs.
Error bars and bands are the standard deviation across seeds. The numbers are in RESULTS.md.

    python scripts/make_figures.py [--results DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.analysis import load_experiment, recovery, summarise  # noqa: E402
from jssp.utils import results_root  # noqa: E402

GREY = "#8a8a8a"
# Fixed colour per method in every figure (CVD-checked categorical order); MOPNR is the grey
# dispatching-rule reference.
STYLE = {
    "gnn_ppo": ("GNN-PPO", "#257de0", "o"),
    "mlp_ppo": ("MLP-PPO", "#f47230", "s"),
    "imitation": ("Imitation GNN", "#00b894", "^"),
    "cpsat_reactive": ("CP-SAT re-planning", "#6a4ce2", "D"),
    "gnn_ppo@abl": ("GNN-PPO, disruption-trained", "#257de0", "o"),
    "abl_static": ("GNN-PPO, static-trained", "#ee7fac", "v"),
    "MOPNR": ("MOPNR rule", GREY, "x"),
}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7})


def save(fig, folder: Path, name: str, smoke: bool) -> None:
    if smoke:
        fig.text(0.5, 0.5, "SMOKE TEST: not results", ha="center", va="center", rotation=25,
                 fontsize=28, color="#d00000", alpha=0.18)
    fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {folder / name}.png")


def bars(ax, part: pd.DataFrame, title: str) -> None:
    """Gap of each method, smallest on top; the proposed method in colour."""
    part = part.dropna(subset=["gap_pct"]).sort_values("gap_pct", ascending=False)
    y = np.arange(len(part))
    colors = [STYLE["gnn_ppo"][1] if m.startswith("gnn_ppo") else GREY for m in part["method"]]
    ax.barh(y, part["gap_pct"], xerr=part["gap_pct_std"].fillna(0), color=colors, height=0.7,
            error_kw={"elinewidth": 1})
    ax.set_yticks(y, [STYLE.get(m, (m,))[0] if m != "MOPNR" else "MOPNR" for m in part["method"]])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("gap to reference (%)")
    ax.set_title(title)


def bar_figure(rows: pd.DataFrame, drop: tuple = ("cpsat_offline",)):
    summary = summarise(rows[~rows["method"].isin(drop)])
    groups = list(summary.groupby(["group", "severity"], sort=False))
    height = 0.35 * summary["method"].nunique() + 1
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), height), squeeze=False)
    for ax, ((group, severity), part) in zip(axes[0], groups):
        bars(ax, part, f"{group}, severity {severity}")
    fig.tight_layout()
    return fig


def lines(ax, summary: pd.DataFrame, x: str, order: list, methods: list, value: str) -> None:
    for method in methods:
        part = summary[summary["method"] == method].set_index(x).reindex(order)
        if part[value].isna().all():
            continue
        label, color, marker = STYLE[method]
        ax.errorbar(range(len(order)), part[value], yerr=part[f"{value}_std"].fillna(0), label=label,
                    color=color, marker=marker, capsize=2, linestyle="--" if method == "MOPNR" else "-")
    ax.set_xticks(range(len(order)), order, rotation=20)
    ax.set_ylabel("gap to reference (%)")


def e2_figure(rows: pd.DataFrame):
    summary = summarise(rows)
    order = list(summary["group"].unique())
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(order) + 3), 4.2))
    lines(ax, summary, "group", order, ["gnn_ppo", "mlp_ppo", "imitation", "MOPNR"], "gap_pct")
    ax.set_title("Size generalisation (trained on 10x10)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def e3_figure(rows: pd.DataFrame):
    summary = summarise(rows)
    order = [s for s in ("none", "low", "medium", "high") if s in set(summary["severity"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    lines(axes[0], summary, "severity", order,
          ["gnn_ppo", "mlp_ppo", "imitation", "cpsat_reactive", "MOPNR"], "gap_pct")
    axes[0].set_title("Methods")
    lines(axes[1], summary, "severity", order, ["gnn_ppo@abl", "abl_static"], "gap_pct")
    axes[1].set_title("Static vs disruption training (same budget)")
    for ax in axes:
        ax.set_xlabel("disruption severity")
        ax.legend()
    fig.tight_layout()
    return fig


def e3b_figure(rows: pd.DataFrame):
    """Share of the repair delay that reaches the makespan, smallest on top."""
    part = recovery(rows).sort_values("share", ascending=False)
    groups = part["group"].unique()
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 0.35 * len(part) + 1),
                             squeeze=False)
    for ax, group in zip(axes[0], groups):
        p = part[part["group"] == group]
        y = np.arange(len(p))
        colors = [STYLE["gnn_ppo"][1] if m == "gnn_ppo" else GREY for m in p["method"]]
        ax.barh(y, p["share"], xerr=p["share_std"].fillna(0), color=colors, height=0.7,
                error_kw={"elinewidth": 1})
        ax.set_yticks(y, [STYLE.get(m, (m,))[0] if m != "MOPNR" else "MOPNR" for m in p["method"]])
        ax.grid(axis="y", visible=False)
        ax.axvline(1, color="#444444", linewidth=1, linestyle=":")
        ax.set_xlabel("makespan increase / repair length")
        ax.set_title(f"Single breakdown, {group}")
    fig.tight_layout()
    return fig


def e5_figure(rows: pd.DataFrame):
    ok = rows[rows["status"] == "ok"]
    seconds = ok.groupby(["method", "group"], sort=False)["seconds"].mean()
    order = list(ok["group"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for method in ["gnn_ppo", "mlp_ppo", "imitation", "cpsat_reactive", "MOPNR"]:
        if method in seconds.index.get_level_values(0):
            label, color, marker = STYLE[method]
            ax.plot(range(len(order)), seconds[method].reindex(order), label=label, color=color,
                    marker=marker, linestyle="--" if method == "MOPNR" else "-")
    ax.set_xticks(range(len(order)), order)
    ax.set_yscale("log")
    ax.set_ylabel("seconds per instance (log)")
    ax.set_title("Runtime, one instance at a time")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return fig


def training_figure(results: Path):
    """Validation makespan at severity medium against training transitions, mean ± std over seeds."""
    curves = {}
    for method in ("gnn_ppo", "mlp_ppo"):
        logs = [pd.read_csv(p) for p in sorted(results.glob(f"runs/{method}_s*/val_log.csv"))]
        if logs:
            df = pd.concat(logs)
            curves[method] = df[df["severity"] == "medium"].groupby("transitions")["makespan"].agg(
                ["mean", "std", "size"])
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for method, c in curves.items():
        c = c[c["size"] == c["size"].max()]  # only points that every seed reached
        label, color, _ = STYLE[method]
        ax.plot(c.index, c["mean"], color=color, label=f"{label} ({c['size'].max()} seeds)")
        ax.fill_between(c.index, c["mean"] - c["std"].fillna(0), c["mean"] + c["std"].fillna(0),
                        color=color, alpha=0.2, linewidth=0)
    ax.set_xlabel("training transitions")
    ax.set_ylabel("validation makespan (medium)")
    ax.legend()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    args = parser.parse_args()
    results = args.results or results_root()
    folder = results / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    status = pd.read_csv(results / "runs_status.csv")
    smoke = set(status["experiment_config"]) != {"main"}

    makers = {"e1_main": bar_figure, "e2_generalisation": e2_figure, "e3_robustness": e3_figure,
              "e3b_recovery": e3b_figure, "e4_ablations": bar_figure, "e5_runtime": e5_figure}
    for name, make in makers.items():
        rows = load_experiment(results, name)
        if rows is None:
            print(f"no rows for {name}: figure skipped")
        else:
            save(make(rows), folder, name, smoke)
    fig = training_figure(results)
    if fig is not None:
        save(fig, folder, "training_curves", smoke)


if __name__ == "__main__":
    main()
