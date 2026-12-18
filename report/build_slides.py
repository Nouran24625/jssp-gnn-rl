"""report/JSSP_GNN_RL_Slides.pptx: 12 slides with speaker notes, about 9 minutes.

    python report/build_slides.py [--results DIR]

Numbers come from the same CSVs as the report; what does not exist yet reads "[pending run]".
The look (colours, fonts, decoration) is applied last by report/theme.py from the `theme:` block of
report/meta.yaml; `python report/theme.py report/JSSP_GNN_RL_Slides.pptx` restyles a built deck.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from common import (PENDING, REPO_URL, ROOT, TO_FILL, Results, architecture_figure,
                    disjunctive_graph_figure, load_yaml)
from jssp.utils import results_root
from theme import apply_theme, load_theme

NAVY = RGBColor(0x14, 0x2D, 0x4E)
SHORT = ["gnn_ppo", "mlp_ppo", "imitation", "cpsat_reactive", "MWKR", "MOPNR"]


class Deck:
    def __init__(self, smoke: bool):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.smoke = smoke

    def slide(self, title: str, notes: str):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # title only
        shape = slide.shapes.title
        shape.left, shape.top, shape.width, shape.height = Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.9)
        shape.text = title
        p = shape.text_frame.paragraphs[0]
        p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, NAVY
        slide.notes_slide.notes_text_frame.text = notes
        if self.smoke:
            self.text(slide, ["SMOKE TEST: not results"], 9.5, 0.05, 3.7, 0.4, size=14,
                      color=RGBColor(0xC0, 0, 0))
        return slide

    def text(self, slide, items, left, top, width, height, size=20, bullets=False, color=None,
             bold=False):
        frame = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width),
                                         Inches(height)).text_frame
        frame.word_wrap = True
        for i, item in enumerate(items):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            p.text = ("•  " if bullets else "") + item
            p.font.size, p.font.bold = Pt(size), bold
            p.space_after = Pt(8)
            if color is not None:
                p.font.color.rgb = color

    def table(self, slide, data, left, top, width, size=14, row_height=0.38, first_width=None):
        header, rows = data
        shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(left), Inches(top),
                                       Inches(width), Inches(row_height * (len(rows) + 1)))
        table = shape.table
        if first_width:
            table.columns[0].width = Inches(first_width)
            for i in range(1, len(header)):
                table.columns[i].width = Inches((width - first_width) / (len(header) - 1))
        for r, values in enumerate([header, *rows]):
            for c, value in enumerate(values):
                cell = table.cell(r, c)
                cell.text = str(value)
                cell.text_frame.paragraphs[0].font.size = Pt(size)

    def picture(self, slide, path: Path | None, left, top, width, height):
        """Fit the picture inside the box, or say that it is pending."""
        if path is None:
            self.text(slide, [f"{PENDING} (figure)"], left, top + height / 2 - 0.3, width, 0.6, size=20)
            return
        w, h = Image.open(path).size
        scale = min(width / w, height / h)
        slide.shapes.add_picture(str(path), Inches(left + (width - w * scale) / 2), Inches(top),
                                 Inches(w * scale), Inches(h * scale))


def build(results: Path, config: Path, out: Path) -> Path:
    res = Results(results, config)
    meta = load_yaml(ROOT / "report" / "meta.yaml")
    deck = Deck(res.smoke)
    probe = res.exp["probe"]
    with tempfile.TemporaryDirectory() as tmp:
        figures = Path(tmp)

        # 1
        s = deck.slide(meta["title"], (
            "Introduce yourself and the project: scheduling a job shop that changes while the "
            "schedule is being built, with a graph neural network and reinforcement learning."))
        deck.text(s, [f"{meta['project']}  |  {meta['course']}",
                      f"{meta['student']}  ({meta['student_id']})",
                      f"Instructor: {meta['instructor'] or TO_FILL}"], 0.8, 2.6, 11.5, 2.5, size=24)

        # 2
        s = deck.slide("Problem and research questions", (
            "A job is a chain of operations, each needing one machine. We minimise the makespan. In a "
            "real shop machines fail, durations vary and jobs arrive, so a fixed plan goes stale. "
            "Rules are instant but short-sighted; re-optimising costs time at every event. The question "
            "is whether a learned policy that re-reads the graph at each decision is a good middle "
            "ground."))
        deck.text(s, [
            "Job-shop scheduling: order operations on machines, minimise makespan (NP-hard)",
            "Dynamic: breakdowns, processing-time noise, new jobs",
            "RQ1  Does GNN + PPO beat MLP-PPO, imitation and dispatching rules?",
            "RQ2  Does a 10×10 policy transfer to larger instances?",
            "RQ3  How robust is it, and how well does it recover from a breakdown?",
            "RQ4  Which components matter, and what does each method cost?",
        ], 0.8, 1.6, 11.8, 5.2, size=22, bullets=True)

        # 3
        s = deck.slide("Dataset and graph", (
            "Instances are synthetic in Taillard's style; Taillard's own 80 benchmarks are used only "
            "for testing. Point to the figure: nodes are operations, solid arrows are job order. The "
            "classical graph has a dashed edge for every pair on a machine; ours adds a directed edge "
            "only once the order has been decided."))
        deck.picture(s, disjunctive_graph_figure(figures / "disjunctive.png"), 0.8, 1.4, 11.7, 3.8)
        deck.text(s, [
            "Train on random 10×10; validation 100, test 100; 15×15 to 30×20 and Taillard ta01-ta80",
            "Node = operation with 15 features; edges = job order + decided machine order",
        ], 0.8, 5.5, 11.8, 1.6, size=18, bullets=True)

        # 4
        s = deck.slide("Environment: state, action, reward", (
            "The key design point is causality: the agent only sees events that have happened. An "
            "action fixes where an operation sits in its machine's sequence, not its clock time, so a "
            "later breakdown can move it. Masking means infeasible choices cannot be made, and an "
            "independent validator checks every schedule anyway."))
        deck.text(s, [
            "State: current disjunctive graph, candidate mask, clock",
            "Action: next operation of one job (all others masked: always feasible)",
            "Transition: insert at the earliest known gap; re-time when events are revealed",
            "Reward: decrease of the makespan lower bound / S  (γ = 1)",
            "Disruptions: breakdowns (restart after repair), noisy durations, job arrivals",
            "Same pre-sampled scenarios for every method; independent schedule validator",
        ], 0.8, 1.6, 11.8, 5.2, size=22, bullets=True)

        # 5
        s = deck.slide("GNN + PPO architecture", (
            "Each node is embedded, then two GIN layers pass messages with separate weights for job "
            "and machine edges in each direction. The actor scores each candidate from its own "
            "embedding plus the pooled graph; the critic uses the pooled graph. Because no weight "
            "depends on size, the same policy runs on larger shops. The formulation follows L2D by "
            "Zhang and colleagues; the implementation is ours."))
        deck.picture(s, architecture_figure(figures / "architecture.png"), 0.8, 1.4, 11.7, 4.6)
        deck.text(s, ["Masked PPO with GAE; 64 parallel instances; formulation after L2D "
                      "(Zhang et al., NeurIPS 2020)"], 0.8, 6.4, 11.8, 0.6, size=18)

        # 6
        s = deck.slide("Experimental setup and baselines", (
            "The baselines separate the two ingredients: MLP-PPO is RL without a graph network, the "
            "imitation model is a graph network without RL. All learned methods get the same budget "
            "and the same number of tuning configurations, tuned on validation only. CP-SAT is capped "
            "so the whole study is affordable, and its results repeat exactly."))
        deck.table(s, (["Method", "Role"], [
            ["FIFO, SPT, LPT, MWKR, MOPNR, CR, Random", "dispatching rules"],
            ["CP-SAT offline / re-planning (capped)", "classical reference and online baseline"],
            ["MLP-PPO", "RL without GNN"],
            ["Imitation GNN", "GNN without RL"],
            ["GNN-PPO", "proposed"],
        ]), 0.8, 1.6, 11.7, size=18, row_height=0.5, first_width=6.5)
        deck.text(s, [
            f"{len(res.exp['seeds'])} seeds; equal training budget; 4 tuning configurations each, "
            "validation only",
            "Mean ± std across seeds; paired Wilcoxon tests with Holm correction",
        ], 0.8, 5.2, 11.8, 1.6, size=18, bullets=True)

        # 7
        methods = [m for m in SHORT if m in res.methods("e1_main")]
        methods.insert(len(methods), "cpsat_offline")
        s = deck.slide("Main results: 10×10 test set", " ".join(
            [res.headline("none"), res.headline("medium"), res.comparison("mlp_ppo", "medium"),
             res.comparison("imitation", "medium")]))
        for i, severity in enumerate(res.severities("e1_main")):
            header, rows = res.main_table(severity, methods)
            left = 0.5 + i * 6.3
            deck.text(s, ["No disruptions" if severity == "none" else f"{severity.title()} disruptions"],
                      left, 1.35, 6, 0.4, size=18, bold=True)
            deck.table(s, (["Method", "Makespan", "Gap %"], [row[:3] for row in rows]), left, 1.85, 6,
                       size=13, row_height=0.45, first_width=2.9)
        deck.text(s, ["MLP-PPO is the best learned method; GNN-PPO is behind it at both severities "
                      "(Holm-adjusted p < 0.001) and does not beat the best rule."],
                  0.6, 6.0, 12.1, 1.2, size=15)

        # 8
        s = deck.slide("Generalisation to larger instances", " ".join(
            res.generalisation_sentence(m) for m in ("gnn_ppo", "mlp_ppo", "imitation"))
            + " Taillard gaps are to the best known solutions from 2020; the synthetic large sets are "
              "compared with a time-capped CP-SAT run, which is not optimal.")
        deck.picture(s, res.figure("e2_generalisation", figures), 0.8, 1.3, 11.7, 3.3)
        deck.table(s, res.generalisation_table([m for m in ("gnn_ppo", "mlp_ppo", "imitation", "MOPNR")
                                                if m in res.methods("e2_generalisation")]),
                   0.4, 4.8, 12.5, size=10, row_height=0.42, first_width=2.3)

        # 9
        s = deck.slide("Robustness and recovery", (
            res.recovery_sentence() + f" The probe is one breakdown on the busiest machine, at "
            f"{probe['at']:g} times the lower bound, lasting {probe['repair']:g} mean processing "
            "times. A share of 1 means the whole repair time was added to the makespan. "
            + res.comparison("abl_static", "high", "e3_robustness", "gnn_ppo@abl")))
        deck.picture(s, res.figure("e3_robustness", figures), 0.5, 1.3, 12.3, 3.2)
        header, rows = res.recovery_table([m for m in SHORT if m in res.methods("e3b_recovery")])
        deck.text(s, ["Single breakdown: share of the repair delay that reaches the makespan"],
                  0.8, 4.6, 11.8, 0.4, size=16, bold=True)
        deck.table(s, (header, rows), 0.8, 5.0, 11.7, size=11, row_height=0.32, first_width=4.2)

        # 10
        s = deck.slide("Ablations and runtime", " ".join(
            res.comparison(m, "medium", "e4_ablations", "gnn_ppo@abl")
            for m in ("abl_k0", "abl_gat", "abl_sparse")))
        deck.text(s, ["Ablations (half budget, 3 seeds)"], 0.6, 1.3, 12, 0.4, size=16, bold=True)
        deck.table(s, res.ablation_table(), 0.6, 1.75, 12.1, size=11, row_height=0.36, first_width=3.3)
        deck.text(s, ["Seconds to schedule one instance"], 0.6, 4.2, 12, 0.4, size=16, bold=True)
        deck.table(s, res.runtime_table([m for m in ("gnn_ppo", "mlp_ppo", "cpsat_reactive", "MOPNR")
                                         if m in ("gnn_ppo", "mlp_ppo", "cpsat_reactive")
                                         or m in res.exp["rules"]]),
                   0.6, 4.65, 12.1, size=12, row_height=0.4, first_width=3.3)

        # 11
        s = deck.slide("Limitations, conclusion, future work", (
            "Be direct about the limits: simulated disruptions, one training size, light tuning, "
            "capped CP-SAT. " + res.headline("medium")))
        deck.text(s, ["Simulated disruptions; restart-after-repair breakdowns",
                      "Trained on 10×10 and one severity; light tuning (4 configurations, 1 seed)",
                      "Time-capped CP-SAT; one breakdown probe setting"],
                  0.8, 1.5, 11.8, 1.8, size=20, bullets=True)
        deck.text(s, ["Conclusion",
                      "GNN-PPO did not beat MLP-PPO: worse on 10×10 and on all 11 larger sets",
                      "K = 0 and GATv2 beat GIN; static training beat disruption training",
                      "MLP-PPO beats CP-SAT re-planning at medium and high severity, 27× faster",
                      "Rules (MWKR, MOPNR) still win on 50- and 100-job Taillard instances"],
                  0.8, 3.3, 11.8, 2.8, size=16)
        deck.text(s, ["Future work: machine nodes, multi-size training, delayable or revocable actions"],
                  0.8, 6.2, 11.8, 0.6, size=18)

        # 12
        s = deck.slide("Reproducibility and references", (
            "The repository contains the code, configurations, tests and a Colab notebook. Every table "
            "and figure is generated from saved CSV files. Then invite questions."))
        deck.text(s, [f"Code: {REPO_URL}",
                      "Fixed seeds, pinned solver, one command per phase, results from CSVs only"],
                  0.8, 1.5, 11.8, 2.0, size=20, bullets=True)
        deck.text(s, [
            "Zhang et al. Learning to dispatch for job shop scheduling via deep RL. NeurIPS 2020.",
            "Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.",
            "Xu et al. How powerful are graph neural networks? ICLR 2019.",
            "Taillard. Benchmarks for basic scheduling problems. EJOR 64(2), 1993.",
            "Google OR-Tools (CP-SAT). PyTorch (Paszke et al., NeurIPS 2019).",
        ], 0.8, 3.9, 11.8, 3.0, size=16)

        out.parent.mkdir(parents=True, exist_ok=True)
        apply_theme(deck.prs, load_theme(), figures)  # colours and fonts: theme block in meta.yaml
        deck.prs.save(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "JSSP_GNN_RL_Slides.pptx")
    args = parser.parse_args()
    print(f"wrote {build(args.results or results_root(), args.config, args.out)}")


if __name__ == "__main__":
    main()
