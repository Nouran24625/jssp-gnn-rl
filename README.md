# Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling

**Student:** Nouran Ahmed Ahmed Ali Elshikh, ID 320230066
**Course:** Graph Neural Networks + Reinforcement Learning (undergraduate project), Project 2

## Problem

Jobs are chains of operations, each needing a particular machine; the goal is a short makespan. In a
dynamic shop, machines break down, processing times vary and new jobs arrive while the schedule is being
built. Here a graph isomorphism network (GIN) encodes the disjunctive graph of the shop, and a PPO policy
picks the next operation to dispatch at every decision. Action masking keeps every choice feasible, and an
independent validator checks every evaluated schedule. The formulation follows L2D (Zhang et al.,
"Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning", NeurIPS 2020); the
implementation is this project's own.

The policy is compared with dispatching rules, CP-SAT (offline and re-planning), PPO without a GNN
(MLP-PPO) and a GNN trained by imitating CP-SAT. Design details are in [docs/PLAN.md](docs/PLAN.md).

## Results summary

<!-- BEGIN results -->
Main comparison (E1) on the 100 test instances (10×10), mean ± std across seeds. Evaluation units completed: [pending run].

**No disruptions**

| Method | Makespan | Gap % | Tardiness | Utilisation | Feasible % |
| --- | --- | --- | --- | --- | --- |
| FIFO | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| SPT | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| LPT | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MWKR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MOPNR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| Random | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CP-SAT (offline, capped) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CP-SAT re-planning | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| GNN-PPO (proposed) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MLP-PPO (RL, no GNN) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| Imitation GNN (GNN, no RL) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |

**Medium disruptions**

| Method | Makespan | Gap % | Tardiness | Utilisation | Feasible % |
| --- | --- | --- | --- | --- | --- |
| FIFO | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| SPT | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| LPT | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MWKR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MOPNR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CR | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| Random | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CP-SAT (offline, capped) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| CP-SAT re-planning | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| GNN-PPO (proposed) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| MLP-PPO (RL, no GNN) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
| Imitation GNN (GNN, no RL) | [pending run] | [pending run] | [pending run] | [pending run] | [pending run] |
<!-- END results -->

All other results (generalisation, robustness, recovery, ablations, runtime) are written to
`results/RESULTS.md` and `results/figures/` by the commands below.

## Software requirements

- Python 3.11 or newer (Google Colab's default runtime is the target).
- The packages in [requirements.txt](requirements.txt): PyTorch, NumPy, pandas, SciPy, matplotlib, PyYAML,
  pytest, OR-Tools 9.15.6755, python-docx 1.2.0, python-pptx 1.0.2. The first group is deliberately
  unpinned so that Colab keeps its preinstalled builds; `scripts/record_environment.py` records the exact
  versions of a run in `results/environment.txt`.
- Training is meant for a GPU (Colab T4). CP-SAT and the dispatching rules need only a CPU.

## Installation

### Local

```bash
git clone https://github.com/Nouran24625/jssp-gnn-rl.git
cd jssp-gnn-rl
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
python -m pytest -q -m "not slow"
```

### Google Colab

Open [colab/run_all.ipynb in Colab](https://colab.research.google.com/github/Nouran24625/jssp-gnn-rl/blob/master/colab/run_all.ipynb),
choose a T4 GPU, run the setup cells, set `ACCOUNT`, then run one cell per phase. The notebook clones this repository,
installs it, and saves everything to `MyDrive/jssp-gnn-rl/results`. Every phase resumes after a disconnect.

## Data

| Data | Source | License |
|---|---|---|
| Training, validation, test and larger synthetic instances | generated by [src/jssp/instances.py](src/jssp/instances.py) in the style of Taillard (times uniform on 1-99, random machine order) from the root seed | no external data |
| Taillard ta01-ta80 with lower bounds and best known solutions | [thomasWeise/jsspInstancesAndResults, commit 29a50db](https://github.com/thomasWeise/jsspInstancesAndResults/tree/29a50db4b0e9b83469f1d262fe6a1d27f2991135) | GPL-3.0 (that repository) |

- The Taillard files are downloaded by `scripts/download_taillard.py`, checked by SHA-256, stored in
  `data/` (git-ignored) and **not redistributed** here.
- The best known solutions are a **snapshot dated 2020-11**; later improvements are not included.
- Instances: E. Taillard, "Benchmarks for basic scheduling problems", EJOR 64(2), 1993.

## Reproducing the experiments

Run from the repository root. Results go to `results/` (on Colab, to Google Drive). Finished work is
skipped when a command is run again. Times are estimates for a T4, not measurements.

### Main experiment (E1: 10×10 test set, no and medium disruptions)

```bash
python scripts/gen_expert_data.py --size 10x10 --count 1000 --skip-existing
python scripts/tune.py
python scripts/train_all.py --group main
python scripts/run_all_experiments.py --experiments e1_main
python scripts/make_tables.py
python scripts/make_figures.py
```

Expert data (for imitation) takes minutes on a CPU, PPO tuning about 1 h on a T4, and the 10 main PPO runs
about 5.5 h one at a time. The table appears in `results/RESULTS.md` under E1.

### Splitting the work between machines

Training can be divided with `--shard i/n` (e.g. two Colab accounts), run two at a time on one GPU with
`scripts/train_parallel.py`, followed with `scripts/progress.py`, and combined with
`python scripts/merge_results.py DIR_A DIR_B --out results`. The plan used here is in section 7 of
[docs/PLAN.md](docs/PLAN.md).

### All other experiments

The ablations (needed for E3 and E4) are trained once, and Taillard (for E2) is downloaded once:

```bash
python scripts/train_all.py --group ablations
python scripts/download_taillard.py
```

Then, after the E1 commands above:

| Experiment | Command |
|---|---|
| E2 size generalisation (15×15, 20×15, 30×20, Taillard) | `python scripts/run_all_experiments.py --experiments e2_generalisation` |
| E3 robustness to disruption severity | `python scripts/run_all_experiments.py --experiments e3_robustness` |
| E3b recovery from a single breakdown | `python scripts/run_all_experiments.py --experiments e3b_recovery` |
| E4 ablations | `python scripts/run_all_experiments.py --experiments e4_ablations` |
| E5 runtime | `python scripts/run_all_experiments.py --experiments e5_runtime` |
| everything, E1 to E5 | `python scripts/run_all_experiments.py` |

Then regenerate the tables, figures, report, slides and this README:

```bash
python scripts/make_tables.py
python scripts/make_figures.py
python report/build_report.py
python report/build_slides.py
python report/update_readme.py
```

`--only baselines` (rules and CP-SAT, no GPU) and `--only learned` (trained policies) split
`run_all_experiments.py` across machines. All CP-SAT work is capped at about 1.5 h on an Apple M3 (estimate).

## Configuration, hyperparameters and seeds

| File | Contents |
|---|---|
| [configs/experiments.yaml](configs/experiments.yaml) | experiments, instance sets, seeds, ablations, CP-SAT caps, recovery probe |
| [configs/gnn_ppo.yaml](configs/gnn_ppo.yaml) | GNN and PPO hyperparameters, training budget |
| [configs/mlp_ppo.yaml](configs/mlp_ppo.yaml) | MLP-PPO baseline |
| [configs/imitation.yaml](configs/imitation.yaml) | imitation baseline |
| [configs/tune_grid.yaml](configs/tune_grid.yaml) | tuning grid (4 configurations per learned method, validation set only) |
| [configs/dynamics.yaml](configs/dynamics.yaml) | disruption severities |
| [configs/base.yaml](configs/base.yaml) | root seed, split sizes, CP-SAT settings |

**Seeds:** root seed 320230066 (instances and scenarios, independent streams per split); training seeds 0-4;
ablation seeds 0-2; 5 seeds for the Random rule; CP-SAT random seed 0. Runs repeat on one platform; GPU
training is not bit-for-bit reproducible across device types.

**Checkpoints** are not stored in Git. Training writes them under `runs/` in the results directory.

## Hardware

Development, tests and expert data: an Apple M3 Mac. Training target: Google Colab T4.

<!-- BEGIN hardware -->
| Recorded from the runs | Value |
| --- | --- |
| Training and evaluation: Python | [pending run] |
| Training and evaluation: torch | [pending run] |
| Training and evaluation: GPU | [pending run] |
| Training and evaluation: ortools | [pending run] |

Expert data: 1000 static 10x10 training instances, 1000 solved to proven optimality by CP-SAT (100000 state-action pairs, 118 s on Darwin arm64).
<!-- END hardware -->

## Repository layout

```
src/jssp/         environment, instances, dynamics, validator, rules, CP-SAT, evaluation, analysis
src/jssp/models/  GNN and MLP actor-critics
src/jssp/rl/      PPO and the training loop
scripts/          data, tuning, training, experiments, tables, figures
configs/          all settings and hyperparameters
tests/            pytest unit and end-to-end tests
colab/            run_all.ipynb, a thin runner for Colab
report/           builders for the report, the slides and the generated README blocks
results/          CSV results, figures and run logs
docs/             design (PLAN.md) and open tasks (NEXT.md)
```

## Reused code, libraries and AI-assisted contributions

<!-- BEGIN statement -->
Method. The formulation (GIN on the disjunctive graph, PPO, choice of the next operation of a job) follows L2D (Zhang et al., NeurIPS 2020). The implementation was written for this project; no code was copied from the L2D repository or other scheduling projects, and no pretrained model is used.

Libraries. PyTorch, NumPy, pandas, SciPy, matplotlib, PyYAML, OR-Tools (CP-SAT), pytest, python-docx and python-pptx.

Data. Taillard instances and bounds from thomasWeise/jsspInstancesAndResults (GPL-3.0), downloaded at run time.

AI assistance. Claude Code (Anthropic) was used to help plan the design and to write the source code, tests, configuration files, documentation and the first draft of this report and of the slides, under the student's direction. The student is responsible for the submitted work.
<!-- END statement -->
