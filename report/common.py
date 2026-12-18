"""What the report and the slides share: results read from the CSVs, tables, result sentences,
diagrams, figures and references.

Every number about an experiment comes from a file under the results directory, and every setting
from configs/. A result that does not exist, or is only partly computed, reads "[pending run]".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import make_figures  # noqa: E402

from jssp.analysis import load_experiment, recovery, summarise  # noqa: E402

PENDING = "[pending run]"
TO_FILL = "[to fill in]"
RULES = ("FIFO", "SPT", "LPT", "MWKR", "MOPNR", "CR", "Random")
TAILLARD_SIZES = ("15x15", "20x15", "20x20", "30x15", "30x20", "50x15", "50x20", "100x20")
NAMES = {"gnn_ppo": "GNN-PPO (proposed)", "mlp_ppo": "MLP-PPO (RL, no GNN)",
         "imitation": "Imitation GNN (GNN, no RL)", "cpsat_offline": "CP-SAT (offline, capped)",
         "cpsat_reactive": "CP-SAT re-planning", "gnn_ppo@abl": "GNN-PPO, ablation budget",
         "abl_static": "Static-trained GNN-PPO", "abl_k0": "No message passing (K = 0)",
         "abl_gat": "GATv2 instead of GIN", "abl_sparse": "Sparse terminal reward"}

REPO_URL = "https://github.com/Nouran24625/jssp-gnn-rl"
RUN_COMMANDS = [
    "pip install -r requirements.txt && pip install --no-deps -e .",
    "python scripts/download_taillard.py",
    "python scripts/gen_expert_data.py --size 10x10 --count 1000 --skip-existing",
    "python scripts/tune.py",
    "python scripts/train_all.py --group main",
    "python scripts/train_all.py --group ablations",
    "python scripts/run_all_experiments.py",
    "python scripts/make_tables.py && python scripts/make_figures.py",
    "python report/build_report.py && python report/build_slides.py",
    "python report/update_readme.py",
]

# Appendix C of the report and the same section of the README. {l2d} is the citation of L2D.
STATEMENT = [
    "Method. The formulation (GIN on the disjunctive graph, PPO, choice of the next operation of a "
    "job) follows L2D {l2d}. The implementation was written for this project; no code was copied "
    "from the L2D repository or other scheduling projects, and no pretrained model is used.",
    "Libraries. PyTorch, NumPy, pandas, SciPy, matplotlib, PyYAML, OR-Tools (CP-SAT), pytest, "
    "python-docx and python-pptx.",
    "Data. Taillard instances and bounds from thomasWeise/jsspInstancesAndResults (GPL-3.0), "
    "downloaded at run time.",
    "AI assistance. Claude Code (Anthropic) was used to help plan the design and to write the source "
    "code, tests, configuration files, documentation and the first draft of this report and of the "
    "slides, under the student's direction. The student is responsible for the submitted work.",
]

# (key, reference). [VERIFY] = the details were not confirmed; check before submitting.
REFERENCES = [
    ("Zhang2020", "Zhang, C., Song, W., Cao, Z., Zhang, J., Tan, P. S., & Xu, C. (2020). Learning to "
     "dispatch for job shop scheduling via deep reinforcement learning. Advances in Neural "
     "Information Processing Systems, 33."),
    ("Park2021", "Park, J., Chun, J., Kim, S. H., Kim, Y., & Park, J. (2021). Learning to schedule "
     "job-shop problems: representation and policy learning using graph neural network and "
     "reinforcement learning. International Journal of Production Research, 59(11), 3360-3377."),
    ("Song2023", "Song, W., Chen, X., Li, Q., & Cao, Z. (2023). Flexible job-shop scheduling via graph "
     "neural network and deep reinforcement learning. IEEE Transactions on Industrial Informatics, "
     "19(2), 1600-1610."),
    ("Schulman2017", "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). "
     "Proximal policy optimization algorithms. arXiv:1707.06347."),
    ("Schulman2016", "Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). "
     "High-dimensional continuous control using generalized advantage estimation. International "
     "Conference on Learning Representations."),
    ("Xu2019", "Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). How powerful are graph neural "
     "networks? International Conference on Learning Representations."),
    ("Velickovic2018", "Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. "
     "(2018). Graph attention networks. International Conference on Learning Representations."),
    ("Brody2022", "Brody, S., Alon, U., & Yahav, E. (2022). How attentive are graph attention "
     "networks? International Conference on Learning Representations."),
    ("Gilmer2017", "Gilmer, J., Schoenholz, S. S., Riley, P. F., Vinyals, O., & Dahl, G. E. (2017). "
     "Neural message passing for quantum chemistry. International Conference on Machine Learning."),
    ("Roy1964", "Roy, B., & Sussmann, B. (1964). Les problèmes d'ordonnancement avec contraintes "
     "disjonctives. Note DS No. 9 bis, SEMA, Paris."),
    ("Balas1969", "Balas, E. (1969). Machine sequencing via disjunctive graphs: an implicit "
     "enumeration algorithm. Operations Research, 17(6), 941-957."),
    ("Blazewicz2000", "Błażewicz, J., Pesch, E., & Sterna, M. (2000). The disjunctive graph machine "
     "representation of the job shop scheduling problem. European Journal of Operational Research, "
     "127(2), 317-331."),
    ("Garey1976", "Garey, M. R., Johnson, D. S., & Sethi, R. (1976). The complexity of flowshop and "
     "jobshop scheduling. Mathematics of Operations Research, 1(2), 117-129."),
    ("Panwalkar1977", "Panwalkar, S. S., & Iskander, W. (1977). A survey of scheduling rules. "
     "Operations Research, 25(1), 45-61."),
    ("Vieira2003", "Vieira, G. E., Herrmann, J. W., & Lin, E. (2003). Rescheduling manufacturing "
     "systems: a framework of strategies, policies, and methods. Journal of Scheduling, 6(1), 39-62."),
    ("Ouelhadj2009", "Ouelhadj, D., & Petrovic, S. (2009). A survey of dynamic scheduling in "
     "manufacturing systems. Journal of Scheduling, 12(4), 417-431."),
    ("Taillard1993", "Taillard, E. (1993). Benchmarks for basic scheduling problems. European Journal "
     "of Operational Research, 64(2), 278-285."),
    ("Weise", "Weise, T. jsspInstancesAndResults [data set and software, GPL-3.0]. "
     "https://github.com/thomasWeise/jsspInstancesAndResults (commit 29a50db; bounds dated 2020-11)."),
    ("ORTools", "Google. OR-Tools and the CP-SAT solver, version 9.15 [software]. "
     "https://developers.google.com/optimization"),
    ("Paszke2019", "Paszke, A., et al. (2019). PyTorch: an imperative style, high-performance deep "
     "learning library. Advances in Neural Information Processing Systems, 32."),
]
_NUMBER = {key: i + 1 for i, (key, _) in enumerate(REFERENCES)}


def cite(*keys: str) -> str:
    return "[" + ", ".join(str(_NUMBER[k]) for k in keys) + "]"


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else ROOT / path).read_text())


def fmt(mean: float, std: float = np.nan, digits: int = 1) -> str:
    return f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}")


def read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 1 else None


class Results:
    def __init__(self, results: Path, config: Path):
        self.dir = Path(results)
        self.exp = load_yaml(config)
        self.status = read_csv(self.dir / "runs_status.csv")
        if self.status is not None and set(self.status["experiment_config"]) != {self.exp["name"]}:
            raise ValueError(f"{self.dir} holds results of another experiment config than {config}")
        self.smoke = self.exp["name"] != "main"
        self.stats = read_csv(self.dir / "stats_wilcoxon.csv")
        self._rows: dict = {}
        self._summary: dict = {}

    # ------------------------------------------------------------------ structure from the config

    def methods(self, experiment: str) -> list[str]:
        out = []
        for name in self.exp["experiments"][experiment]["methods"]:
            out += self.exp["rules"] if name == "rules" else [name]
        return out

    def severities(self, experiment: str) -> list[str]:
        return self.exp["experiments"][experiment]["severities"]

    def groups(self, experiment: str) -> list[tuple[str, str]]:
        """(set, group) pairs; a Taillard set is split into one group per size."""
        out = []
        for name in self.exp["experiments"][experiment]["sets"]:
            spec = self.exp["sets"][name]
            if "taillard" in spec:
                lo, hi = spec["taillard"]
                sizes = dict.fromkeys((i - 1) // 10 for i in range(lo, hi + 1))
                out += [(name, f"taillard_{TAILLARD_SIZES[s]}") for s in sizes]
            else:
                out.append((name, name))
        return out

    def test_group(self) -> str:
        return self.exp["experiments"]["e1_main"]["sets"][0]

    # ------------------------------------------------------------------ values

    def pending(self, experiment: str, set_name: str, severity: str, method: str) -> bool:
        """True unless every unit of this cell was evaluated (failures count as evaluated)."""
        s = self.status
        if s is None:
            return True
        units = s[(s["experiment"] == experiment) & (s["set"] == set_name)
                  & (s["severity"] == severity) & (s["method"] == method)]
        if units.empty or units["status"].str.startswith("missing").any():
            return True
        done = units.get("ok", 0).fillna(0) + units.get("failed", 0).fillna(0)
        return bool((done < units["expected"]).any())

    def rows(self, experiment: str) -> pd.DataFrame | None:
        if experiment not in self._rows:
            self._rows[experiment] = load_experiment(self.dir, experiment)
        return self._rows[experiment]

    def summary_row(self, experiment, set_name, group, severity, method):
        if self.pending(experiment, set_name, severity, method):
            return None
        if experiment not in self._summary:
            self._summary[experiment] = summarise(self.rows(experiment))
        s = self._summary[experiment]
        hit = s[(s["group"] == group) & (s["severity"] == severity) & (s["method"] == method)]
        return None if hit.empty else hit.iloc[0]

    def value(self, experiment, set_name, group, severity, method, metric="gap_pct"):
        row = self.summary_row(experiment, set_name, group, severity, method)
        return None if row is None or pd.isna(row[metric]) else float(row[metric])

    def cell(self, experiment, set_name, group, severity, method, metric, digits=1) -> str:
        row = self.summary_row(experiment, set_name, group, severity, method)
        if row is None:
            return PENDING
        if pd.isna(row[metric]):
            return "n/a"
        mark = f" ({int(row['failed'])} failed)" if row["failed"] else ""
        return fmt(row[metric], row[f"{metric}_std"], digits) + mark

    def test(self, experiment, set_name, group, severity, reference, other):
        """The Wilcoxon row of reference vs other, only if both cells are complete."""
        if self.stats is None or self.pending(experiment, set_name, severity, reference) \
                or self.pending(experiment, set_name, severity, other):
            return None
        s = self.stats
        hit = s[(s["experiment"] == experiment) & (s["group"] == group) & (s["severity"] == severity)
                & (s["reference"] == reference) & (s["other"] == other)]
        return None if hit.empty else hit.iloc[0]

    def best_rule(self, experiment, set_name, group, severity) -> tuple[str, float] | None:
        rules = [m for m in self.methods(experiment) if m in RULES]
        values = {r: self.value(experiment, set_name, group, severity, r, "makespan") for r in rules}
        if not values or any(v is None for v in values.values()):
            return None
        best = min(values, key=values.get)
        return best, values[best]

    # ------------------------------------------------------------------ tables: (header, rows)

    def main_table(self, severity: str, methods: list[str] | None = None, experiment="e1_main"):
        set_name = group = self.test_group()
        header = ["Method", "Makespan", "Gap %", "Tardiness", "Utilisation", "Feasible %"]
        out = []
        for m in methods or self.methods(experiment):
            key = (experiment, set_name, group, severity, m)
            row = self.summary_row(*key)
            feasible = PENDING if row is None else \
                f"{100 * (1 - row['infeasible'] / max(row['rows'] - row['failed'], 1)):.1f}"
            out.append([NAMES.get(m, m), self.cell(*key, "makespan"), self.cell(*key, "gap_pct", 2),
                        self.cell(*key, "tardiness"), self.cell(*key, "utilisation", 3), feasible])
        return header, out

    def generalisation_table(self, methods=None, metric="gap_pct", digits=2):
        groups = self.groups("e2_generalisation")
        header = ["Method"] + [g.replace("gen_", "").replace("taillard_", "ta ") for _, g in groups]
        rows = [[NAMES.get(m, m)] + [self.cell("e2_generalisation", s, g, "none", m, metric, digits)
                                     for s, g in groups]
                for m in methods or self.methods("e2_generalisation")]
        return header, rows

    def robustness_table(self, metric="gap_pct", digits=2, methods=None):
        set_name, group = self.groups("e3_robustness")[0]
        severities = self.severities("e3_robustness")
        rows = [[NAMES.get(m, m)] + [self.cell("e3_robustness", set_name, group, sev, m, metric,
                                               digits) for sev in severities]
                for m in methods or self.methods("e3_robustness")]
        return ["Method", *severities], rows

    def recovery_values(self, method: str):
        set_name, group = self.groups("e3b_recovery")[0]
        if any(self.pending("e3b_recovery", set_name, sev, method) for sev in ("none", "probe")):
            return None
        r = recovery(self.rows("e3b_recovery"))
        hit = r[(r["group"] == group) & (r["method"] == method)]
        return None if hit.empty else hit.iloc[0]

    def recovery_table(self, methods=None):
        header = ["Method", "Makespan increase", "Share of repair delay", "No increase %"]
        out = []
        for m in methods or self.methods("e3b_recovery"):
            r = self.recovery_values(m)
            out.append([NAMES.get(m, m)] + ([PENDING] * 3 if r is None else
                       [fmt(r["delta"], r["delta_std"]), fmt(r["share"], r["share_std"], 2),
                        fmt(r["absorbed"], r["absorbed_std"])]))
        return header, out

    def repair_length(self) -> str:
        for m in self.methods("e3b_recovery"):
            r = self.recovery_values(m)
            if r is not None:
                return f"{r['repair_length']:.1f}"
        return PENDING

    def ablation_table(self):
        set_name, group = self.groups("e4_ablations")[0]
        severities = self.severities("e4_ablations")
        header = ["Method"] + [f"{m} ({sev})" for sev in severities for m in ("Makespan", "Gap %")]
        rows = []
        for method in self.methods("e4_ablations"):
            row = [NAMES.get(method, method)]
            for sev in severities:
                key = ("e4_ablations", set_name, group, sev, method)
                row += [self.cell(*key, "makespan"), self.cell(*key, "gap_pct", 2)]
            rows.append(row)
        return header, rows

    def runtime_table(self, methods=None):
        spec = self.exp["runtime"]
        sets = spec["sets"]
        expanded = []
        for name in spec["methods"]:
            expanded += self.exp["rules"] if name == "rules" else [name]
        rows_df = self.rows("e5_runtime")
        rows = []
        for m in methods or expanded:
            row = [NAMES.get(m, m)]
            for s in sets:
                if self.pending("e5_runtime", s, "none", m):
                    row.append(PENDING)
                    continue
                hit = rows_df[(rows_df["method"] == m) & (rows_df["group"] == s)
                              & (rows_df["status"] == "ok")]["seconds"]
                row.append(f"{hit.mean():.3f}" if len(hit) else "failed")
            rows.append(row)
        return ["Seconds per instance"] + [s.replace("gen_", "") for s in sets], rows

    def training_time_table(self):
        data = read_csv(self.dir / "e5_training.csv")
        header = ["Method", "Runs finished", "Training minutes", "Device"]
        out = []
        runs = {m: len(self.exp["seeds"]) for m in self.exp["methods"]}
        runs |= {m: len(self.exp["ablation_seeds"]) for m in self.exp["ablations"]}
        for method, expected in runs.items():
            t = None
            if data is not None and self.status is not None:
                t = data[(data["stage"] == "train")
                         & (data["run"].str.rsplit("_s", n=1).str[0] == method)]
            if t is None or len(t) < expected:
                out.append([NAMES.get(method, method), PENDING, PENDING, PENDING])
                continue
            minutes = t["wall_s"] / 60
            out.append([NAMES.get(method, method), str(len(t)),
                        fmt(minutes.mean(), minutes.std() if len(t) > 1 else np.nan),
                        ", ".join(sorted(set(t["device"])))
                        + (f" ({int(t['concurrent'].max())} runs at once)"
                           if "concurrent" in t and t["concurrent"].max() > 1 else "")])
        return header, out

    def devices_sentence(self) -> str:
        data = read_csv(self.dir / "e5_training.csv")
        if data is None or self.status is None:
            return f"Training devices: {PENDING}."
        t = data[data["stage"] == "train"]
        used = t.groupby(t["run"].str.rsplit("_s", n=1).str[0])["device"].apply(
            lambda d: "/".join(sorted(set(d))))
        out = "Training devices: " + ", ".join(f"{NAMES.get(m, m)} {d}" for m, d in used.items()) + "."
        if t["device"].nunique() > 1:
            out += (" Reinforcement-learning budgets are counted in transitions, so the device changes "
                    "only wall time. The imitation cap is a wall time measured on the GNN-PPO device, "
                    "so it does not mean equal computation across devices.")
        return out

    def tuning_table(self):
        grid = load_yaml(self.exp["tune_grid"])
        data = read_csv(self.dir / "tuning" / "tuning.csv") if self.status is not None else None
        header = ["Method", "Configuration", "Val. makespan (medium)", "Selected"]
        out = []
        for method, spec in grid["methods"].items():
            names = list(spec["grid"])
            combos = [[]]
            for name in names:
                combos = [c + [(name.split(".")[-1], v)] for c in combos for v in spec["grid"][name]]
            for i, combo in enumerate(combos):
                score, selected = PENDING, ""
                if data is not None:
                    hit = data[(data["method"] == method) & (data["config"] == i)]
                    if len(hit) and hit.iloc[0]["status"] == "ok":
                        score = f"{hit.iloc[0]['val_makespan_medium']:.1f}"
                        selected = "yes" if str(hit.iloc[0].get("selected")) == "True" else ""
                    elif len(hit) and hit.iloc[0]["status"] == "failed":
                        score = "failed"
                out.append([NAMES.get(method, method),
                            ", ".join(f"{k} {v:g}" for k, v in combo), score, selected])
        return header, out

    # ------------------------------------------------------------------ sentences from the results

    def headline(self, severity: str) -> str:
        set_name = group = self.test_group()
        key = ("e1_main", set_name, group, severity)
        label = "static" if severity == "none" else f"{severity}-disruption"
        parts = []
        for m, name in (("gnn_ppo", "GNN-PPO"), ("mlp_ppo", "MLP-PPO"), ("imitation", "the imitation GNN"),
                        ("cpsat_reactive", "CP-SAT re-planning")):
            v = self.value(*key, m)
            parts.append(f"{name} {PENDING if v is None else f'{v:.2f}%'}")
        best = self.best_rule(*key)
        gap = None if best is None else self.value(*key, best[0])
        parts.append(f"the best dispatching rule {PENDING}" if gap is None else
                     f"the best dispatching rule ({best[0]}) {gap:.2f}%")
        reference = "CP-SAT" if severity == "none" else "the CP-SAT hindsight bound"
        return f"Mean gap to {reference} on the {label} test set: " + ", ".join(parts) + "."

    def comparison(self, other: str, severity: str, experiment="e1_main", reference="gnn_ppo") -> str:
        set_name, group = self.groups(experiment)[0]
        label = "without disruptions" if severity == "none" else f"at {severity} severity"
        a, b = NAMES.get(reference, reference), NAMES.get(other, other)
        t = self.test(experiment, set_name, group, severity, reference, other)
        if t is None:
            return f"{a} against {b} {label}: {PENDING}."
        direction = "shorter" if t["mean_diff_pct"] < 0 else "longer"
        verdict = "significant" if t["p_holm"] < 0.05 else "not significant"
        return (f"{label.capitalize()}, {a} has a mean makespan of {t['mean_reference']:.1f} against "
                f"{t['mean_other']:.1f} for {b}, so {a}'s schedules are {abs(t['mean_diff_pct']):.2f}% "
                f"{direction} per instance (Holm-adjusted p = {t['p_holm']:.2g}, {verdict} at 0.05).")

    def generalisation_sentence(self, method: str) -> str:
        values = [self.value("e2_generalisation", s, g, "none", method)
                  for s, g in self.groups("e2_generalisation")]
        if any(v is None for v in values):
            return f"{NAMES[method]} across sizes: {PENDING}."
        return (f"{NAMES[method]}: mean gap between {min(values):.2f}% and {max(values):.2f}% "
                "across the generalisation sets.")

    def recovery_sentence(self) -> str:
        values = {m: self.recovery_values(m) for m in self.methods("e3b_recovery")}
        if any(v is None for v in values.values()):
            return f"Share of the repair delay that reaches the makespan, by method: {PENDING}."
        low = min(values, key=lambda m: values[m]["share"])
        high = max(values, key=lambda m: values[m]["share"])
        return (f"The share of the repair delay that reaches the makespan ranges from "
                f"{values[low]['share']:.2f} ({NAMES.get(low, low)}) to {values[high]['share']:.2f} "
                f"({NAMES.get(high, high)}); GNN-PPO's is {values['gnn_ppo']['share']:.2f}.")

    def losses(self) -> list[str]:
        """Comparisons in which the proposed method is longer than another method."""
        if self.status is None or self.stats is None or (self.status["status"] != "complete").any():
            return [f"Cases where the proposed method is worse than a baseline: {PENDING}."]
        s = self.stats[self.stats["reference"].isin(["gnn_ppo", "gnn_ppo@abl"])]
        worse = s[s["mean_diff_pct"] > 0]
        out = [f"In {len(worse)} of {len(s)} paired comparisons the proposed method has the longer "
               "mean makespan."]
        for r in worse.sort_values("mean_diff_pct", ascending=False).head(8).itertuples():
            out.append(f"Longer than {NAMES.get(r.other, r.other)} by {r.mean_diff_pct:.2f}% on "
                       f"{r.group}, severity {r.severity} (Holm p = {r.p_holm:.2g}).")
        return out

    def completeness(self) -> str:
        if self.status is None:
            return f"Evaluation units completed: {PENDING}."
        s = self.status
        failed = int(s.get("failed", pd.Series(dtype=float)).fillna(0).sum())
        infeasible = int(s.get("infeasible", pd.Series(dtype=float)).fillna(0).sum())
        return (f"{int((s['status'] == 'complete').sum())} of {len(s)} evaluation units are complete, "
                f"with {failed} failed and {infeasible} infeasible schedules.")

    def software(self) -> list[list[str]]:
        rows = {"Python": PENDING, "torch": PENDING, "GPU": PENDING, "ortools": PENDING}
        path = self.dir / "environment.txt"
        if path.exists():
            for line in path.read_text().splitlines():
                key, _, value = line.partition(": ")
                for name in rows:
                    if key.lower() == name.lower():
                        rows[name] = value
        return [[k, v] for k, v in rows.items()]

    def expert_sentence(self) -> str:
        n = "x".join(map(str, load_yaml(self.exp["methods"]["imitation"])["size"]))
        path = self.dir / "expert" / f"expert_{n}.json"
        if not path.exists():
            return f"Expert data ({n}): {PENDING}."
        m = json.loads(path.read_text())
        optimal = m["status_counts"].get("OPTIMAL", 0)
        return (f"Expert data: {m['count']} static {n} training instances, {optimal} solved to proven "
                f"optimality by CP-SAT ({m['pairs']} state-action pairs, {m['generation_wall_s']:.0f} s "
                f"on {m['machine']}).")

    # ------------------------------------------------------------------ figures

    def figure(self, name: str, folder: Path) -> Path | None:
        """A results figure, or None while its experiment is incomplete."""
        if self.status is None:
            return None
        if name == "training_curves":
            done = all((self.dir / "runs" / f"{m}_s{s}" / "done.json").exists()
                       for m in ("gnn_ppo", "mlp_ppo") for s in self.exp["seeds"])
            fig = make_figures.training_figure(self.dir) if done else None
        else:
            units = self.status[self.status["experiment"] == name]
            if units.empty or any(self.pending(name, u.set, u.severity, u.method)
                                  for u in units.itertuples()):
                return None
            maker = {"e1_main": make_figures.bar_figure, "e2_generalisation": make_figures.e2_figure,
                     "e3_robustness": make_figures.e3_figure, "e3b_recovery": make_figures.e3b_figure,
                     "e4_ablations": make_figures.bar_figure,
                     "e5_runtime": make_figures.e5_figure}[name]
            fig = maker(self.rows(name))
        if fig is None:
            return None
        make_figures.save(fig, folder, name, self.smoke)
        return folder / f"{name}.png"


# ---------------------------------------------------------------------- diagrams

def disjunctive_graph_figure(path: Path) -> Path:
    """A 3-job, 3-machine example: the classical disjunctive graph, and the graph the policy sees
    after a few dispatching decisions (taken from the real environment)."""
    from jssp.dynamics import static_scenario
    from jssp.env import VecEnv
    from jssp.heuristics import select
    from jssp.instances import Instance

    inst = Instance([[0, 1, 2], [1, 0, 2], [2, 1, 0]], [[3, 2, 2], [4, 3, 1], [2, 3, 4]], "example")
    env = VecEnv()
    obs = env.reset([static_scenario(inst)])
    for _ in range(5):
        obs, _, _ = env.step(select("MOPNR", env, obs["mask"]))
    colors = ("#257de0", "#f47230", "#00b894")
    pos = {j * 3 + k: (k * 1.6, -j) for j in range(3) for k in range(3)}

    def draw(ax, title):
        for node, (x, y) in pos.items():
            j, k = divmod(node, 3)
            machine = int(inst.machines[j, k])
            done = title.startswith("(b)") and bool(env.committed[0, node])
            ax.scatter([x], [y], s=900, color=colors[machine] if done else "white",
                       edgecolor=colors[machine], linewidth=2.5, zorder=3)
            ax.text(x, y, f"M{machine + 1}\n{inst.times[j, k]}", ha="center", va="center", fontsize=8,
                    color="white" if done else "black", zorder=4)
        for j in range(3):
            ax.text(-0.55, -j, f"J{j + 1}", ha="center", va="center", fontsize=9)
            for k in range(2):
                ax.annotate("", pos[j * 3 + k + 1], pos[j * 3 + k],
                            arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.5,
                                        "shrinkA": 17, "shrinkB": 17})
        ax.set_title(title, fontsize=10)
        ax.set_xlim(-0.8, 3.7)
        ax.set_ylim(-2.6, 0.6)
        ax.axis("off")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    draw(axes[0], "(a) Disjunctive graph of the instance")
    machines = inst.machines.ravel()
    for a in range(9):
        for b in range(a + 1, 9):
            if machines[a] == machines[b]:
                axes[0].annotate("", pos[b], pos[a], arrowprops={
                    "arrowstyle": "-", "linestyle": "--", "color": colors[machines[a]], "lw": 1.2,
                    "connectionstyle": "arc3,rad=0.25", "shrinkA": 17, "shrinkB": 17})
    draw(axes[1], "(b) Graph seen by the policy after 5 decisions")
    for node in range(9):
        before = int(obs["mpred"][0, node])
        if before >= 0:
            axes[1].annotate("", pos[node], pos[before], arrowprops={
                "arrowstyle": "-|>", "color": colors[machines[node]], "lw": 1.8,
                "connectionstyle": "arc3,rad=0.25", "shrinkA": 17, "shrinkB": 17})
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def architecture_figure(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, text, color="#eef3fb"):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#333333", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(a, b):
        ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#333333", "lw": 1.2})

    box(0.1, 2.0, 1.6, 1.2, "Environment state\nnode features\n(15 per operation)\n+ edges", "#f3f3f3")
    box(2.1, 2.2, 1.3, 0.8, "Node MLP\n(64)")
    box(3.8, 2.2, 1.7, 0.8, "2 × GIN layers\n4 relation types")
    box(5.9, 2.2, 1.2, 0.8, "Node\nvectors h_o")
    box(5.9, 0.9, 1.2, 0.8, "Mean pool\nh_G")
    box(7.6, 2.2, 1.0, 0.8, "Actor MLP\n[h_o, h_G]")
    box(7.6, 0.9, 1.0, 0.8, "Critic MLP\nh_G")
    box(8.9, 2.2, 1.0, 0.8, "Masked\nsoftmax", "#fdeee3")
    box(8.9, 0.9, 1.0, 0.8, "Value\nV(s)", "#fdeee3")
    for a, b in (((1.7, 2.6), (2.1, 2.6)), ((3.4, 2.6), (3.8, 2.6)), ((5.5, 2.6), (5.9, 2.6)),
                 ((6.5, 2.2), (6.5, 1.7)), ((7.1, 2.6), (7.6, 2.6)), ((7.1, 1.5), (7.6, 2.3)),
                 ((7.1, 1.3), (7.6, 1.3)), ((8.6, 2.6), (8.9, 2.6)), ((8.6, 1.3), (8.9, 1.3))):
        arrow(a, b)
    ax.plot([9.4, 9.4, 0.9], [3.0, 3.8, 3.8], color="#333333", lw=1.2)
    arrow((0.9, 3.8), (0.9, 3.2))
    ax.text(5.0, 3.95, "action: next operation to dispatch; the simulator updates times and edges",
            ha="center", fontsize=8.5)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
