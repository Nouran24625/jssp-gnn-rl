# Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling

**Student:** Nouran Ahmed Ahmed Ali Elshikh, ID 320230066
**Course:** AID 428 New Trends in AI, Project 2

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
Main comparison (E1) on the 100 test instances (10×10), mean ± std across seeds. 428 of 428 evaluation units are complete, with 0 failed and 0 infeasible schedules.

**No disruptions**

| Method | Makespan | Gap % | Tardiness | Utilisation | Feasible % |
| --- | --- | --- | --- | --- | --- |
| FIFO | 992.8 | 22.38 | 845.8 | 0.504 | 100.0 |
| SPT | 991.7 | 22.34 | 478.6 | 0.505 | 100.0 |
| LPT | 1091.2 | 34.62 | 1247.8 | 0.460 | 100.0 |
| MWKR | 948.1 | 16.86 | 1085.3 | 0.527 | 100.0 |
| MOPNR | 951.8 | 17.35 | 895.2 | 0.525 | 100.0 |
| CR | 1013.6 | 25.02 | 669.9 | 0.494 | 100.0 |
| Random | 1022.6 ± 3.3 | 26.12 ± 0.38 | 843.8 ± 27.0 | 0.490 ± 0.001 | 100.0 |
| CP-SAT (offline, capped) | 811.0 | 0.00 | 532.9 | 0.615 | 100.0 |
| CP-SAT re-planning | 813.5 | 0.30 | 446.0 | 0.613 | 100.0 |
| GNN-PPO (proposed) | 956.4 ± 23.9 | 17.96 ± 2.96 | 820.6 ± 124.5 | 0.522 ± 0.013 | 100.0 |
| MLP-PPO (RL, no GNN) | 904.0 ± 3.5 | 11.42 ± 0.42 | 800.9 ± 51.7 | 0.552 ± 0.002 | 100.0 |
| Imitation GNN (GNN, no RL) | 933.1 ± 3.4 | 15.05 ± 0.43 | 761.9 ± 63.1 | 0.535 ± 0.002 | 100.0 |

**Medium disruptions**

| Method | Makespan | Gap % | Tardiness | Utilisation | Feasible % |
| --- | --- | --- | --- | --- | --- |
| FIFO | 1602.1 | 30.23 | 5169.4 | 0.380 | 100.0 |
| SPT | 1600.8 | 30.20 | 4119.7 | 0.381 | 100.0 |
| LPT | 1752.7 | 42.72 | 5876.6 | 0.348 | 100.0 |
| MWKR | 1535.4 | 24.78 | 5595.4 | 0.397 | 100.0 |
| MOPNR | 1528.6 | 24.21 | 5359.8 | 0.399 | 100.0 |
| CR | 1713.6 | 39.29 | 4711.5 | 0.357 | 100.0 |
| Random | 1655.2 ± 1.9 | 34.58 ± 0.08 | 5029.5 ± 19.2 | 0.369 ± 0.000 | 100.0 |
| CP-SAT (offline, capped) | 1234.2 | 0.00 | 3408.5 | 0.491 | 100.0 |
| CP-SAT re-planning | 1497.0 | 21.63 | 4613.3 | 0.407 | 100.0 |
| GNN-PPO (proposed) | 1519.9 ± 23.4 | 23.52 ± 1.95 | 5001.0 ± 245.6 | 0.400 ± 0.006 | 100.0 |
| MLP-PPO (RL, no GNN) | 1473.9 ± 3.1 | 19.62 ± 0.24 | 5266.1 ± 59.3 | 0.414 ± 0.001 | 100.0 |
| Imitation GNN (GNN, no RL) | 1536.9 ± 5.8 | 24.87 ± 0.44 | 5030.1 ± 180.6 | 0.397 ± 0.001 | 100.0 |
<!-- END results -->

All other results (generalisation, robustness, recovery, ablations, runtime) are written to
`results/RESULTS.md` and `results/figures/` by the commands below.

### Key figures

![Gap to the reference on the 10×10 test set](results/figures/e1_main.png)
Main comparison on the 10×10 test set, without disruptions and at medium severity: MLP-PPO is the best learned method, and GNN-PPO (blue) is behind it at both severities.

![Validation makespan during training](results/figures/training_curves.png)
Validation makespan at medium severity during training, five seeds each: MLP-PPO settles lower than GNN-PPO.

![Gap against instance size](results/figures/e2_generalisation.png)
Policies trained on 10×10 and tested on larger instances, including Taillard's: MLP-PPO has a smaller gap than GNN-PPO on all 11 larger sets.

![Gap against disruption severity](results/figures/e3_robustness.png)
Gap as disruptions get stronger (left), and GNN-PPO trained with and without disruptions (right): training without disruptions is better at every severity.

![Effect of a single breakdown](results/figures/e3b_recovery.png)
One machine breakdown: the share of the repair time that ends up added to the makespan. The learned policies absorb about half of it; CP-SAT re-planning passes on almost all of it.

![Ablations](results/figures/e4_ablations.png)
Ablations: removing message passing (K = 0) or using GATv2 instead of GIN gives a smaller gap than the full GNN-PPO, and a sparse terminal reward gives a larger one.

![Runtime per instance](results/figures/e5_runtime.png)
Time to schedule one instance (log scale): the learned policies take under a second, while CP-SAT re-planning takes seconds and grows with instance size.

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
| Training and evaluation: Python | 3.13.18 |
| Training and evaluation: torch | 2.14.1+cu130 |
| Training and evaluation: GPU | Tesla T4 |
| Training and evaluation: ortools | 9.15.6755 |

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
report/           builders for the report, the slides (theme in theme.py and meta.yaml) and the README blocks
results/          CSV results, figures and run logs
docs/             design (PLAN.md)
```

## Reused code and libraries

<!-- BEGIN statement -->
Method. The formulation (GIN on the disjunctive graph, PPO, choice of the next operation of a job) follows L2D (Zhang et al., NeurIPS 2020). The implementation was written for this project; no code was copied from the L2D repository or other scheduling projects, and no pretrained model is used.

Libraries. PyTorch, NumPy, pandas, SciPy, matplotlib, PyYAML, OR-Tools (CP-SAT), pytest, python-docx and python-pptx.

Data. Taillard instances and bounds from thomasWeise/jsspInstancesAndResults (GPL-3.0), downloaded at run time.
<!-- END statement -->
