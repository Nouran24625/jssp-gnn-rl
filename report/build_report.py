"""report/JSSP_GNN_RL_Report.docx, following the 11 sections of the assignment brief.

    python report/build_report.py [--results DIR]

Re-run after new experiments: tables, figures and result sentences come from the CSVs; what does not
exist yet reads "[pending run]". Text edits belong in this file (a rebuild overwrites the .docx).
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from common import (NAMES, PENDING, REFERENCES, REPO_URL, ROOT, RUN_COMMANDS, STATEMENT, TO_FILL,
                    Results,
                    architecture_figure, cite, disjunctive_graph_figure, load_yaml)
from jssp.utils import results_root

FEATURES = [
    ("0", "Lower bound of the operation's completion time minus the clock, / S"),
    ("1-3", "Status: committed but not started, in progress, done (all zero: unscheduled)"),
    ("4", "Processing time / largest processing time (realised value once revealed)"),
    ("5", "Realised duration has been revealed"),
    ("6", "Uncommitted work left in the job, / S"),
    ("7", "Fraction of the job's operations left"),
    ("8", "Is a candidate (next operation of an arrived job)"),
    ("9", "Earliest start minus the clock, / S (candidates only)"),
    ("10", "Its machine is down now"),
    ("11", "Known remaining repair time of its machine, / S"),
    ("12", "Uncommitted load of its machine, / S"),
    ("13", "Time until its machine is free under the current plan, / S"),
    ("14", "Due date minus the clock, / S"),
]

PSEUDOCODE = """\
Input: policy and value network (theta); budget of T environment transitions
while transitions < T:
    sample B = 64 training instances and, for each, a disruption scenario
    # rollout: B episodes in lock-step
    while some episode is not finished:
        encode the current graph; mask every non-candidate operation
        sample a ~ pi_theta(. | s); store (s, a, log pi(a|s), V(s))
        the simulator commits a, reveals due events, re-times operations
        r = (H(s) - H(s')) / S          # H = makespan lower bound
    compute advantages with GAE(lambda), gamma = 1
    for 4 epochs, over minibatches of 1024 transitions:
        L = -min(ratio * A, clip(ratio, 0.8, 1.2) * A)
            + 0.5 * (V(s) - return)^2 / 2 - c_ent * entropy
        Adam step with gradient norm clipped to 0.5
    every 10 iterations: greedy validation; keep the best checkpoint"""


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(1))
        normal = self.doc.styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(11)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.1
        self.tables = self.figures = 0
        self._page_number(section)

    @staticmethod
    def _page_number(section) -> None:
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        p._p.append(field)

    def heading(self, text: str, level: int = 1) -> None:
        self.doc.add_heading(text, level)

    def text(self, *paragraphs: str) -> None:
        for paragraph in paragraphs:
            self.doc.add_paragraph(paragraph)

    def bullets(self, items: list[str]) -> None:
        for item in items:
            self.doc.add_paragraph(item, style="List Bullet")

    def code(self, text: str) -> None:
        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.name, run.font.size = "Courier New", Pt(8.5)
        p.paragraph_format.line_spacing = 1.0

    def table(self, data, caption: str, size: float = 9) -> None:
        header, rows = data
        self.tables += 1
        p = self.doc.add_paragraph(f"Table {self.tables}. {caption}", style="Caption")
        p.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, values in enumerate([header, *rows]):
            cells = table.rows[0].cells if i == 0 else table.add_row().cells
            for cell, value in zip(cells, values):
                cell.text = str(value)
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(size)
                cell.paragraphs[0].paragraph_format.space_after = 0
        self.doc.add_paragraph()

    def figure(self, path: Path | None, caption: str, width: float = 6.3) -> None:
        self.figures += 1
        if path is None:
            self.doc.add_paragraph(f"{PENDING} (figure not yet available)")
        else:
            self.doc.add_picture(str(path), width=Inches(width))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.doc.add_paragraph(f"Figure {self.figures}. {caption}", style="Caption")

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def title_page(r: Report, res: Results, meta: dict) -> None:
    def line(text, size=12, bold=False, space=6, color=None):
        p = r.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        run = p.add_run(text)
        run.font.size, run.bold = Pt(size), bold
        if color:
            run.font.color.rgb = RGBColor.from_string(color)

    line("", space=72)
    line(meta["title"], 22, True, 12)
    line(f"{meta['project']}: experimental results report", 13, space=48)
    line(meta["course"])
    line(f"Department: {meta['department'] or TO_FILL}", space=36)
    line(meta["student"], 14, True)
    line(f"Student ID: {meta['student_id']}", space=36)
    line(f"Instructor: {meta['instructor'] or TO_FILL}")
    line(f"Submission date: {meta['submission_date'] or TO_FILL}")
    if res.smoke:
        line("SMOKE TEST BUILD: the numbers come from tiny test runs and are not results.", 14, True,
             color="C00000")
    r.page_break()


FINDINGS = (
    "The graph encoder did not pay off in this setting. MLP-PPO, the same PPO without a graph network, "
    "gave shorter schedules than GNN-PPO on the 10×10 test set without disruptions (904.0 against "
    "956.4) and at medium severity (1473.9 against 1519.9), and on all 11 larger sets; GNN-PPO also "
    "varied more across seeds. In the ablations, removing message passing (K = 0) or replacing GIN "
    "with GATv2 made GNN-PPO better, and training without disruptions was better at every severity. "
    "The positive result is MLP-PPO: it beat every dispatching rule on 10×10 and on the larger sets up "
    "to 20×20, and at medium and high severity it beat CP-SAT re-planning (gap 19.62% and 23.79% "
    "against 21.63% and 28.62%) and schedules a 10×10 instance about 27 times faster. On Taillard instances with 50 or more "
    "jobs the MWKR and MOPNR rules beat every learned policy.")


def abstract(r: Report, res: Results) -> None:
    r.heading("2. Abstract")
    r.text(
        "Job-shop schedules built in advance lose quality when machines break down, processing times "
        "vary and new jobs arrive. This project studies a policy that re-reads the disjunctive graph "
        "of the shop at every decision: a graph isomorphism network encodes the graph and a policy "
        "trained with proximal policy optimisation picks the next operation to dispatch, with action "
        "masking so that every schedule is feasible. It is trained on synthetic 10×10 instances with "
        "disruptions and compared with dispatching rules, CP-SAT, a reinforcement-learning baseline "
        "without a graph encoder, and a graph network trained by imitation. Evaluation covers unseen "
        "and larger instances (including Taillard's benchmarks), a sweep of disruption severity, a "
        "single-breakdown recovery probe, ablations and runtime, over five training seeds.")
    r.text(" ".join([res.headline("none"), res.headline("medium")]))
    r.text("Conclusion. " + FINDINGS)


def introduction(r: Report, res: Results) -> None:
    r.heading("3. Introduction and problem definition")
    r.heading("Motivation and application", 2)
    r.text(
        "In a job shop, each job is a fixed sequence of operations, each on a particular machine, "
        "and a machine processes one operation at a time. Minimising the time at which the last job "
        f"finishes (the makespan) is NP-hard {cite('Garey1976')}. Real workshops add disturbances: a "
        "machine fails, an operation takes longer than planned, an urgent order arrives. A plan made "
        "beforehand then has to be repaired or recomputed "
        f"{cite('Vieira2003', 'Ouelhadj2009')}. Priority dispatching rules react instantly but look "
        f"only at local information {cite('Panwalkar1977')}; re-solving an optimisation model reacts "
        "with more foresight but costs time at every disturbance. A learned dispatching policy is a "
        "candidate middle ground: the cost is paid once, in training, and each decision is one "
        "forward pass.")
    r.heading("Objective and research questions", 2)
    r.text("The objective is a policy that produces short, feasible schedules and recovers from "
           "disruptions. The questions are:")
    r.bullets([
        "RQ1. Does a graph encoder with PPO give shorter makespans than the same PPO without one, "
        "than imitation of an optimal solver, and than dispatching rules?",
        "RQ2. Does a policy trained on 10×10 instances transfer to larger instances?",
        "RQ3. How do the methods degrade as disruptions become more severe, how much of a single "
        "repair delay reaches the makespan, and does training with disruptions help?",
        "RQ4. Which parts of the method matter (message passing, GIN against GAT, dense reward), "
        "and what does each method cost to run?",
    ])
    r.heading("Scope and contribution", 2)
    r.text(
        "Combining a graph network with PPO for job-shop scheduling is not new; the formulation "
        f"follows L2D {cite('Zhang2020')}, re-implemented here. What this project adds is modest: "
        "(i) a causal, event-driven extension of that decision process to a dynamic shop, in which "
        "actions fix machine sequence positions and a simulator reveals breakdowns, duration noise "
        "and arrivals only when they happen; (ii) pre-sampled disruption scenarios shared by all "
        "methods, so that comparisons are paired and an offline bound is valid; and (iii) an "
        "evaluation protocol that includes a single-breakdown recovery probe. The setting is a "
        "simulator: no claim is made about a real factory.")


def related_work(r: Report) -> None:
    r.heading("4. Related work")
    r.heading("Scheduling and disjunctive graphs", 2)
    r.text(
        "The disjunctive graph represents the job shop with one node per operation, directed "
        "conjunctive arcs for job precedence and disjunctive edges between operations that share a "
        f"machine {cite('Roy1964', 'Balas1969')}; a schedule corresponds to an acyclic orientation of "
        f"the disjunctive edges {cite('Blazewicz2000')}. Exact and constraint-programming solvers "
        f"such as CP-SAT {cite('ORTools')} are strong on small instances. Dispatching rules are "
        f"surveyed in {cite('Panwalkar1977')}, and strategies for rescheduling under disturbances in "
        f"{cite('Vieira2003', 'Ouelhadj2009')}.")
    r.heading("Graph neural networks and reinforcement learning", 2)
    r.text(
        f"Graph neural networks compute node embeddings by message passing {cite('Gilmer2017')}. The "
        f"graph isomorphism network (GIN) sums neighbour messages before an MLP {cite('Xu2019')}; "
        f"graph attention networks weight neighbours by attention {cite('Velickovic2018')}, and GATv2 "
        f"makes that attention more expressive {cite('Brody2022')}. PPO is a policy-gradient method "
        f"with a clipped objective {cite('Schulman2017')}, usually with generalised advantage "
        f"estimation {cite('Schulman2016')}. Both are implemented here in PyTorch {cite('Paszke2019')}.")
    r.heading("Learning to schedule", 2)
    r.text(
        f"L2D {cite('Zhang2020')} learns a size-agnostic dispatching policy with a GIN on the "
        f"disjunctive graph and PPO. Park et al. {cite('Park2021')} also combine a graph network with "
        f"reinforcement learning for the job shop, and Song et al. {cite('Song2023')} extend the idea "
        "to the flexible job shop with a heterogeneous graph of operations and machines. These works "
        "are mainly concerned with static instances; this project keeps their formulation small and "
        "studies what happens when the shop changes during the episode.")


def dataset(r: Report, res: Results, figures: Path) -> None:
    base = load_yaml("configs/base.yaml")
    r.heading("5. Dataset and graph construction")
    r.heading("Sources, licences and preprocessing", 2)
    r.text(
        "Training, validation and test instances are synthetic, generated in the style of Taillard "
        f"{cite('Taillard1993')}: integer processing times uniform on 1-99 and a random machine order "
        "for each job. They have no external licence. Taillard's instances ta01-ta80 (15×15 to "
        "100×20) are used for testing only. They and their lower bounds and best known solutions are "
        f"downloaded at run time from a pinned commit of a GPL-3.0 repository {cite('Weise')}, checked "
        "by SHA-256, and not redistributed. The bounds are a 2020-11 snapshot, so later improvements "
        "could make the reported gaps slightly optimistic or pessimistic relative to today's best "
        "known solutions. No other preprocessing is applied; the features are normalised by the "
        "instance's makespan lower bound S (longest job or most loaded machine).")
    sets = base["splits"]
    r.table((["Split", "Instances", "Size", "Scenarios per disrupted severity", "Use"], [
        ["Train", "sampled on the fly", "10×10", "new per episode", "PPO training"],
        ["Validation", sets["val"]["count"], "10×10", sets["val"]["scenarios"],
         "tuning, checkpoint selection"],
        ["Test", sets["test"]["count"], "10×10", sets["test"]["scenarios"], "E1, E3, E3b, E4"],
        ["Generalisation", "50 per size", "15×15, 20×15, 30×20", "static", "E2, E5"],
        ["Taillard", 80, "15×15 to 100×20", "static", "E2"],
    ]), "Data splits. Each split uses its own random stream; instances are hashed and the code "
        "asserts that the splits are disjoint.")
    r.heading("Graph definition", 2)
    r.text(
        "Each operation is a node. Directed conjunctive edges join consecutive operations of a job. A "
        "disjunctive edge is added only once two operations are ordered on their machine, from the "
        "machine predecessor to the operation, and is rewired when an operation is inserted into a "
        "gap. The graph is therefore directed, acyclic and dynamic: features change at every step, "
        "edges appear, and new nodes appear when jobs arrive. It has one node type and four relation "
        "types for message passing (job predecessor and successor, machine predecessor and "
        "successor). There are no edge features and no separate machine nodes; machine state is "
        "broadcast to the operation nodes. A mean over the present nodes serves as the global feature.")
    r.figure(disjunctive_graph_figure(figures / "disjunctive.png"),
             "A 3-job, 3-machine example (colour = machine, number = processing time). Filled nodes "
             "in (b) have been dispatched.")
    r.table((["Feature", "Meaning (t = clock, S = lower bound)"], [list(f) for f in FEATURES]),
            "The 15 node features.")
    r.text("Limitations of the data: uniform processing times and random routings are standard for "
           "benchmarks but unlike many real shops, and all disruptions are synthetic.")


def methodology(r: Report, res: Results, figures: Path) -> None:
    r.heading("6. Methodology")
    r.heading("Decision process", 2)
    r.bullets([
        "State: the current graph, the candidate mask and the clock.",
        "Action: the next uncommitted operation of one arrived, unfinished job. All other nodes are "
        "masked, so every action respects precedence; an invalid action raises an error.",
        "Transition: the operation is inserted at the earliest gap of its machine that the known "
        "information allows (left-shift). The action fixes its position in the machine sequence; its "
        "times are recomputed when events are revealed. The clock then advances to the next moment "
        "at which a decision is possible.",
        "Reward: the decrease of the makespan lower bound, divided by S. The sum over an episode is "
        "(initial bound - final makespan) / S, so maximising the return minimises the makespan.",
        "Discount: 1. Termination: every operation of every job, including arrivals, is complete.",
    ])
    r.text(
        "The environment is a synthetic simulator written for this project, vectorised in NumPy so "
        "that a batch of instances advances per step. An independent validator, sharing no code with "
        "it, checks precedence, release times, machine overlap, breakdown windows and the reported "
        "makespan of every evaluated schedule.")
    dynamics = load_yaml("configs/dynamics.yaml")
    r.table((["Severity", "Mean up-time (× S)", "Repair (× mean p)", "Duration noise σ",
              "Extra jobs (fraction)"],
             [[name, v["mtbf_factor"] or "no breakdowns", v["repair_factor"], v["sigma"],
               v["arrival_frac"]] for name, v in dynamics["severities"].items()]),
            "Disruption levels. Up-times are exponential, repair times uniform in ±50% of the value "
            "shown, noise is log-normal with mean preserved, arrivals are uniform in [0, 0.5 S]. An "
            "interrupted operation restarts from the beginning after the repair.")
    r.heading("Network and training", 2)
    r.figure(architecture_figure(figures / "architecture.png"), "Actor-critic architecture and loop.")
    r.text(
        "A two-layer MLP embeds each node (width 64). Two GIN layers follow, "
        "h' = MLP((1 + ε) h + Σ_r W_r h_nbr(r)), with a separate weight matrix W_r for each of the "
        "four relations. The actor scores each candidate from its embedding concatenated with the "
        "graph embedding; the critic reads the graph embedding only. No weight depends on the number "
        "of jobs or machines, so a trained policy runs on any size. At test time the policy is greedy.")
    r.code(PSEUDOCODE)
    r.text(
        "The imitation baseline uses the same actor, trained by cross-entropy on the choices of an "
        "optimal CP-SAT schedule replayed through the environment. " + res.expert_sentence())


def setup(r: Report, res: Results) -> None:
    gnn = load_yaml(res.exp["methods"]["gnn_ppo"])
    imit = load_yaml(res.exp["methods"]["imitation"])
    base = load_yaml("configs/base.yaml")
    cp = base["cpsat"] | res.exp.get("cpsat", {})
    budget = load_yaml(res.exp["methods"]["gnn_ppo"])["budget_transitions"]
    budget = res.exp.get("overrides", {}).get("budget_transitions", budget)
    r.heading("7. Experimental setup")
    r.heading("Baselines and ablations", 2)
    r.table((["Method", "Type", "Description"], [
        ["FIFO, SPT, LPT, MWKR, MOPNR, CR, Random", "heuristic",
         "non-delay dispatching rules; Random over 5 seeds"],
        ["CP-SAT (offline)", "classical", "whole scenario known; optimum or bound, capped"],
        ["CP-SAT re-planning", "classical, online",
         "re-solves at breakdowns, arrivals and periodically, using only current knowledge"],
        ["MLP-PPO", "RL without GNN", "per-candidate MLP on node features and global statistics"],
        ["Imitation GNN", "GNN without RL", "same actor, behaviour cloning of CP-SAT"],
        ["GNN-PPO", "proposed", "GIN actor-critic trained with masked PPO"],
        ["Ablations", "3 seeds, half budget",
         "K = 0 (no message passing), GATv2 (matched parameter count), sparse reward, "
         "static-only training"],
    ]), "Methods compared. All use the same environment and placement rule.")
    r.heading("Hyperparameters and tuning", 2)
    ppo = gnn["ppo"]
    r.table((["Setting", "Value"], [
        ["Main training budget (transitions)", f"{budget:,} (ablations: half; tuning: a quarter)"],
        ["Parallel episodes per iteration", gnn["batch"]],
        ["PPO learning rate, clip, epochs, minibatch",
         f"{ppo['lr']:g}, {ppo['clip']}, {ppo['epochs']}, {ppo['minibatch_size']}"],
        ["Value coefficient, max gradient norm, discount",
         f"{ppo['vf_coef']}, {ppo['max_grad_norm']}, {ppo['gamma']:g}"],
        ["GAE λ, entropy coefficient", "tuned (below)"],
        ["Imitation batch size, maximum epochs",
         f"{imit['imitation']['batch_size']}, {imit['imitation']['epochs']}; wall time capped at "
         "that of GNN-PPO"],
        ["Validation", "greedy on 100 instances; best checkpoint at medium severity"],
    ]), "Fixed settings (configs/).")
    r.text(res.devices_sentence())
    r.table(res.tuning_table(), "Tuning: four configurations for each learned method, one seed, "
            "validation set only.")
    r.heading("Protocol, metrics and statistics", 2)
    r.text(
        f"Main methods use training seeds {res.exp['seeds']} and ablations {res.exp['ablation_seeds']}. "
        "Test instances are not used for training or tuning. Every method sees the same scenarios. "
        "Metrics are makespan, gap to a reference, total tardiness (due date: release plus 1.5 times "
        "the job's work), machine utilisation, feasibility rate, recovery from a breakdown and "
        "runtime. Tables give the mean and standard deviation across seeds; differences are tested "
        "with the paired Wilcoxon signed-rank test on per-instance makespans, Holm-corrected within "
        "each set and severity.")
    r.text(
        "Gap reference: static synthetic instances, CP-SAT's makespan; disrupted instances, CP-SAT's "
        "hindsight lower bound; Taillard, the best known solution. CP-SAT is capped at "
        f"{cp['method_deterministic_limit']} deterministic time units per instance "
        f"({cp['method_num_workers']} interleaved workers) offline and "
        f"{cp['reactive_deterministic_limit']} per re-solve when re-planning (1 worker), so its "
        "results repeat exactly on one platform. The re-planning limit was chosen on 8 validation "
        "instances. On the larger synthetic sets the capped CP-SAT run is not optimal, and no best "
        "known solutions exist for them; gaps there are relative to that run and may be negative.")
    r.heading("Hardware and software", 2)
    r.table((["Component", "Version"], res.software()), "Recorded by scripts/record_environment.py.")


def results_section(r: Report, res: Results, figures: Path) -> None:
    r.heading("8. Results and analysis")
    r.text(res.completeness())
    r.heading("8.1 Main comparison on the test set (E1)", 2)
    for severity in res.severities("e1_main"):
        label = "static" if severity == "none" else f"{severity} severity"
        r.table(res.main_table(severity), f"Test set, {label}. Mean ± std across seeds.", size=8.5)
    r.figure(res.figure("e1_main", figures), "Gap to the reference on the test set.")
    r.text(res.headline("none"), res.headline("medium"))
    for other in ("mlp_ppo", "imitation", "cpsat_reactive"):
        r.text(" ".join(res.comparison(other, s) for s in res.severities("e1_main")))
    r.figure(res.figure("training_curves", figures),
             "Validation makespan during training (medium severity), mean ± std over seeds.", 5.0)
    r.heading("8.2 Size generalisation (E2)", 2)
    r.table(res.generalisation_table(), "Gap % by size; policies trained on 10×10.", size=7)
    r.figure(res.figure("e2_generalisation", figures), "Gap against instance size.")
    r.text(*[res.generalisation_sentence(m) for m in ("gnn_ppo", "mlp_ppo", "imitation")])
    r.text("MLP-PPO has a smaller gap than GNN-PPO on all 11 sets. It beats the best rule up to "
           "20×20, is level with it on the Taillard sets with 30 jobs, and loses on those with 50 and "
           "100 jobs (taillard_100x20: 12.60% against 8.31% for MWKR).")
    r.heading("8.3 Robustness to disruption severity (E3)", 2)
    r.table(res.robustness_table(), "Gap % by severity (test set).", size=8)
    r.figure(res.figure("e3_robustness", figures), "Left: methods. Right: disruption-trained against "
             "static-trained GNN-PPO at the same budget and seeds.")
    r.text("Training with disruptions against static training. " + " ".join(
        res.comparison("abl_static", s, "e3_robustness", "gnn_ppo@abl")
        for s in res.severities("e3_robustness")))
    r.heading("8.4 Recovery from a single breakdown (E3b)", 2)
    probe = res.exp["probe"]
    r.text(
        f"One breakdown hits the most loaded machine, starting at {probe['at']:g} × S and lasting "
        f"{probe['repair']:g} × the mean processing time (on average {res.repair_length()} time "
        "units), with no other disruption. The makespan increase over the same method's schedule "
        "without the breakdown, divided by the repair length, is the share of the delay that reaches "
        "the makespan: 0 means fully absorbed, 1 means passed on in full, and more than 1 is possible "
        "because the interrupted operation restarts.")
    r.table(res.recovery_table(), "Recovery probe (test set).")
    r.figure(res.figure("e3b_recovery", figures), "Share of the repair delay reaching the makespan.", 5.0)
    r.text(res.recovery_sentence())
    r.heading("8.5 Ablations (E4)", 2)
    r.table(res.ablation_table(), "Ablations at half budget, 3 seeds, against GNN-PPO at the same "
            "budget and seeds.", size=8)
    r.figure(res.figure("e4_ablations", figures), "Ablations.")
    for other in ("abl_k0", "abl_gat", "abl_sparse"):
        r.text(" ".join(res.comparison(other, s, "e4_ablations", "gnn_ppo@abl")
                        for s in res.severities("e4_ablations")))
    r.heading("8.6 Runtime (E5)", 2)
    r.table(res.runtime_table(), "Time to schedule one static instance, one at a time.", size=8)
    r.figure(res.figure("e5_runtime", figures), "Runtime against size.", 5.0)


def discussion(r: Report, res: Results) -> None:
    r.heading("9. Discussion and limitations")
    r.heading("Failure cases", 2)
    r.bullets(res.losses())
    r.heading("Threats to validity and limitations", 2)
    r.bullets([
        "All disruptions are simulated with chosen distributions; breakdowns restart the interrupted "
        "operation, which penalises long operations.",
        "Policies are trained on 10×10 only, with one disruption level (medium).",
        "Tuning is light: four configurations per learned method, one seed, a quarter of the budget.",
        "Ablations use three seeds at half budget, so small differences cannot be resolved.",
        "CP-SAT is time-capped; it is not a reference optimum on large instances, and the best known "
        "Taillard solutions date from 2020.",
        "The recovery probe is one breakdown at one time and of one length.",
        "Actions can only choose the order of operations: the method cannot idle a machine on purpose "
        "beyond what insertion allows, and a commitment cannot be undone.",
        "Machine information is given as operation features; machine nodes were not modelled.",
        "Deterministic runs repeat on one platform; GPU training is not bit-for-bit reproducible "
        "across device types.",
    ])
    r.heading("Computational cost", 2)
    r.text("A learned policy costs training time once and a forward pass per decision; re-planning "
           "costs a solver call at every event. Measured values are in section 8.6.")
    r.heading("Ethical and safety issues", 2)
    r.text("No personal data is used. A scheduler in a real plant would affect workers' shifts and "
           "safety-critical equipment; this policy is a simulator study and would need validation, "
           "human oversight and a fallback rule before any use.")


def conclusion(r: Report, res: Results) -> None:
    r.heading("10. Conclusion and future work")
    r.text(FINDINGS)
    r.text(res.headline("medium"))
    r.text(" ".join(res.comparison(m, "medium") for m in ("mlp_ppo", "imitation", "cpsat_reactive")))
    r.text(res.recovery_sentence())
    r.text("Future work: a heterogeneous graph with machine nodes; training on several sizes and "
           "severities; actions that may delay or revoke a commitment; uncertainty-aware features "
           "such as time since the last failure; decoding with sampling; and recovery probes that "
           "vary the breakdown time and length.")


def references_and_appendices(r: Report, res: Results) -> None:
    r.page_break()
    r.heading("11. References and appendices")
    r.heading("References", 2)
    for i, (_, text) in enumerate(REFERENCES, 1):
        p = r.doc.add_paragraph(f"[{i}] {text}")
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.4)
    r.heading("Appendix A. Additional results", 2)
    r.table(res.generalisation_table(metric="makespan", digits=1), "Generalisation: makespan.", size=7)
    r.table(res.robustness_table("makespan", 1), "Makespan by severity (test set).", size=8)
    r.table(res.training_time_table(), "Training wall time per run, validation excluded.")
    r.table(res.robustness_table("tardiness", 1), "Total tardiness by severity.", size=8)
    r.table(res.robustness_table("utilisation", 3), "Machine utilisation by severity.", size=8)
    r.heading("Appendix B. Reproducibility", 2)
    r.text(f"Code: {REPO_URL}. Root seed 320230066. Settings are in configs/; every table and figure "
           "is generated from CSV files. colab/run_all.ipynb runs the same commands on Google Colab:")
    r.code("\n".join(RUN_COMMANDS))
    r.heading("Appendix C. Reused code, libraries and AI-assisted contributions", 2)
    r.text(*[paragraph.format(l2d=cite("Zhang2020")) for paragraph in STATEMENT])


def build(results: Path, config: Path, out: Path) -> Path:
    res = Results(results, config)
    meta = load_yaml(ROOT / "report" / "meta.yaml")
    r = Report()
    with tempfile.TemporaryDirectory() as tmp:
        figures = Path(tmp)
        title_page(r, res, meta)
        abstract(r, res)
        introduction(r, res)
        related_work(r)
        dataset(r, res, figures)
        methodology(r, res, figures)
        setup(r, res)
        results_section(r, res, figures)
        discussion(r, res)
        conclusion(r, res)
        references_and_appendices(r, res)
        out.parent.mkdir(parents=True, exist_ok=True)
        r.doc.save(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="default: Drive on Colab, else results/")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "JSSP_GNN_RL_Report.docx")
    args = parser.parse_args()
    print(f"wrote {build(args.results or results_root(), args.config, args.out)}")


if __name__ == "__main__":
    main()
