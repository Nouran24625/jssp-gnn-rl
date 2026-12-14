# PLAN — Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling

Project 2 of the GNN + RL course assignment (`docs/brief.txt`).
Student: Nouran Ahmed Ahmed Ali Elshikh (ID 320230066).
Status: **design proposal, awaiting approval. No code yet.**

The design follows L2D (Zhang et al., NeurIPS 2020, "Learning to Dispatch for Job Shop Scheduling via Deep
Reinforcement Learning"): a GIN on the disjunctive graph, PPO, actions that pick the next operation of a job,
and left-shift placement. We write our own implementation and cite L2D for the formulation.

**What is new here, stated modestly (brief §6):** GIN + PPO is not new. The project's own contributions are:
(i) a *causal, event-driven* extension of the L2D MDP to dynamic JSSP, where actions commit machine *sequence
positions* and the start times are produced by a simulator that reveals breakdowns, duration noise and job
arrivals only once they occur; (ii) exogenous, pre-sampled disruption scenarios with common random numbers,
so every method faces exactly the same disruptions and an offline CP-SAT hindsight bound is valid; and
(iii) a controlled evaluation protocol that includes a single-breakdown "absorption" probe.

---

## 1. Disjunctive-graph formulation

**Instance.** There are n jobs and m machines. Job j is a chain of m operations O_j1 → … → O_jm. Operation
o has a machine μ(o) and a nominal integer processing time p(o). In the dynamic setting, operation o also
has a realised time p̃(o), and job j has a release time r_j: 0 for initial jobs, the arrival time for new jobs.

**Nodes** = operations. We use no dummy source or sink: the graph embedding is a mean-pool over the nodes,
which plays the role of a global node. Arrays are padded to N_max = (n + n_arrivals_max)·m. A `present` mask
marks the nodes that exist, so nodes of jobs that have not arrived yet are absent and invisible.

**Edges** (directed; message passing uses both directions plus self-loops, as in L2D):
- *Conjunctive*: O_jk → O_j,k+1 (job precedence). These edges are fixed.
- *Disjunctive, fixed only once ordered*: when an operation is committed on machine M, we add an edge from
  its machine predecessor to it and from it to its machine successor. If it was inserted into a gap between
  a and b, the edge a→b is replaced by a→o→b. Operations that are not yet ordered have no disjunctive
  edges, as in L2D. The machine sequences are always chains, so the graph stays acyclic.

**Node features** (each normalised by an instance scale S = the initial makespan lower bound, so the same
features work for every instance size; *t* = current clock):

| # | feature | notes |
|---|---|---|
| 1 | LB of completion time C_LB(o) − t, divided by S | L2D's main feature. Uses realised end times for done ops, planned times for committed ops, and job-chain propagation with nominal p for the rest |
| 2 | status one-hot: unscheduled / committed-not-started / in progress / done | |
| 3 | processing time p(o)/S (the realised p̃ once known, else nominal) | plus a flag saying whether p is realised |
| 4 | job remaining work / S, and the job's remaining-operation fraction | |
| 5 | candidate flag (operation is eligible now) | |
| 6 | EST(o) − t, divided by S | earliest feasible start, for candidates (0 otherwise) |
| 7 | machine μ(o) is down (0/1), and its remaining known repair time / S | broadcast from the machine |
| 8 | machine μ(o) remaining unscheduled load / S, and its time until free / S | broadcast from the machine |
| 9 | job release slack (r_j − t)⁺/S, and job due-date slack (d_j − t)/S | due dates are used for tardiness and CR only |

**The graph is dynamic.** At every step, features change, disjunctive edges appear or are rewired, and the
node set grows when jobs arrive. The policy re-encodes the whole current graph at every decision.

A heterogeneous graph with explicit machine nodes is a possible extension. In the core design, machine
state reaches the operations as broadcast features 7–8.

## 2. MDP

- **State s_t**: the current disjunctive graph (features, edges, present-mask), the candidate mask and the clock t.
- **Action a_t**: one candidate operation. The candidates are the next uncommitted operation of each arrived,
  unfinished job, so there are at most n_present actions. A mask over N_max nodes makes the logits of
  non-candidates −∞. Every action is feasible by construction, and no penalty for invalid actions is needed.
- **Transition (left-shift, L2D-style):** the chosen operation o is placed at its *earliest feasible start*
  on μ(o). The search looks for the earliest gap ≥ max(job-predecessor end, r_j, t) on μ(o) that is at least
  p(o) long and does not overlap a *known* down window. If no such gap exists, o goes after the last operation
  on that machine. This produces active schedules.
  - **Actions commit the sequence position, not the exact time.** Start times come from a forward timing pass
    over the committed job and machine sequences. Operations that have already started are fixed. The other
    operations start at max(predecessor ends, r_j, t), pushed past any known down window.
  - **Clock:** after each action, t ← max(t, min over candidates of EST). The simulator then processes events
    in time order up to t: an operation starting (its p̃ is revealed), a completion, a breakdown, a repair or
    an arrival. After each event it re-times the committed sequences and recomputes EST. This repeats until a
    decision is due, so t never decreases and decisions use only information revealed before t.
  - **Static case:** min-EST over the candidates is already ≥ t, so the clock constraint never binds. The
    transition then reduces *exactly* to L2D's insertion-based action. A unit test checks this.
- **Reward (default, dense):** r_t = H(s_t) − H(s_{t+1}), where H(s) = max over present operations of C_LB.
  After the last decision, the simulator runs to completion and the final H equals the realised makespan
  C_max. The return is H(s_0) − C_max. H(s_0) does not depend on the policy, so maximising the return is the
  same as minimising C_max. Arrivals raise H without any action causing it; the sum still telescopes. Rewards
  are divided by S.
- **Discount** γ = 1. GAE λ = 0.95 (tuned in a small range).
- **Termination:** all present and future operations are committed and no arrivals remain. The episode ends
  after the final simulation flush.

## 3. Dynamics (exogenous, seeded, documented in `src/jssp/dynamics.py`)

A **scenario** is sampled from `(instance_seed, scenario_seed, severity)` *before* the episode starts, and it
does not depend on the policy. It holds the per-machine breakdown windows, p̃ for every operation, and the
arriving jobs with their release times. Every method is evaluated on the same scenarios (common random
numbers). Training samples a fresh scenario for each episode.

| disruption | model | revealed to the agent |
|---|---|---|
| Machine breakdowns | Per machine, a Poisson process over time with MTBF = β_b · S. Repair time ~ U[0.5, 1.5] · ρ · p̄, where p̄ is the mean p. **Preempt-repeat semantics**: an operation interrupted by a breakdown loses its progress and restarts after the repair, keeping its place in the machine sequence. | when the breakdown happens (at time τ, with its repair end) |
| Processing-time noise | p̃ = max(1, round(p · exp(σZ − σ²/2))) with Z ~ N(0,1). Mean-preserving, integer. | when the operation starts |
| New job arrivals | k = ⌈α·n⌉ extra jobs, Poisson-timed over [0, 0.5·S]. Taillard-style operations. | when the job arrives |

Severity levels are `none`, `low`, `medium` and `high`. Each level fixes (β_b, ρ, σ, α); the values will be
set in `configs/dynamics.yaml` and frozen before any main run. Training "with disruptions" uses `medium`,
plus severity randomisation as an option.

**Why preempt-repeat:** in hindsight, a schedule never needs to start an operation that will be interrupted.
The final processing intervals of *any* online schedule are therefore feasible for a hindsight model in which
operations may not overlap down windows. This makes the offline CP-SAT value a valid bound. Preempt-resume
would break that argument.

**Due dates** (synthetic and Taillard-derived): d_j = r_j + f · Σ_k p(O_jk), with tightness f = 1.5. They are
used for the tardiness metric and the CR rule only. The training objective stays makespan.

## 4. Data

- **Synthetic generator** (`instances.py`): Taillard-style. p ~ U{1..99}, and each job's machine order is a
  random permutation. Each split gets its own stream from `np.random.SeedSequence(root).spawn`:
  train = spawn key 0, val = 1, test = 2, generalisation = 3.
  - Train: generated on the fly (6×6 and 10×10).
  - Validation: 100 instances per training size, each with 2 fixed scenarios per severity.
  - Test: 100 instances per size (6×6, 10×10), each with 3 fixed scenarios per severity.
  - Generalisation test: 50 instances each of 15×15, 20×15, 20×20 and 30×20.
  - **Disjointness:** each instance is identified by a SHA-1 hash of its (machines, times) arrays. Before
    training and evaluation the code asserts that the val, test and generalisation hash sets are pairwise
    disjoint. The training generator rejects any instance whose hash is in the val or test sets, and
    counts and logs such rejections.
- **Public Taillard ta01–ta80** (15×15 up to 100×20), used for *testing only* and never for tuning.
  `scripts/download_taillard.py` fetches them from **thomasWeise/jsspInstancesAndResults**
  (GitHub, **GPL-3.0**, last updated 2020-11), pinned to a commit hash. That repo has the instance data in
  OR-Library format plus a per-instance LB and BKS table with literature references. The script checks
  SHA-256 hashes and cross-checks the files against tamy0612/JSPLIB (no license file; facts only, last
  updated 2014). The data is downloaded at run time into `data/` (git-ignored) and is never committed. The
  README will state the source, the license, the commit, and that the **BKS values are a 2020 snapshot**:
  later improvements may make the gaps against them slightly pessimistic. We record whatever the snapshot
  contains and do not edit it by hand.

## 5. Methods

All methods run through **the same environment** with the same placement rule, so only the *choice of
operation* differs. Every produced schedule goes through the independent validator.

| method | kind | notes |
|---|---|---|
| FIFO, SPT, LPT, MWKR, MOPNR, CR, Random | dispatching rules | Priority among the candidates. FIFO = earliest job-ready time. CR = (d_j − t) / remaining work. Ties go to the lowest job id. Random is run with 5 seeds. |
| CP-SAT static | exact / anytime | OR-Tools interval model with NoOverlap per machine. Time limit 60 s (synthetic) or 300 s (Taillard). Reports the UB, the proven LB and the status. |
| CP-SAT reactive (dynamic) | periodic re-optimisation | Re-solves the remaining problem at every breakdown or arrival, and at least every p̄ time units to absorb noise. Started operations are fixed, known windows block their machines, and nominal p is used for unstarted operations. The previous plan is the warm-start hint. Limit 2 s per solve. The env follows the plan's start order. Total solve time is reported. |
| CP-SAT hindsight (dynamic) | offline bound | Full scenario known in advance: windows, p̃, arrivals. Gives a hindsight UB and a proven LB. The LB is a valid lower bound for every online method (see §3). Limit 60 s. |
| MLP-PPO | RL, no GNN | A flat MLP over a fixed-size job-level state (n_max × k features: the next op's features and job aggregates). It outputs n_max masked logits, uses the same PPO and budget, and runs at its training size only. Generalisation results are listed as N/A, not hidden. |
| Imitation GNN | GNN, no RL | The same GIN actor, trained by behaviour cloning on CP-SAT expert trajectories (static, 60 s limit; the optimality status is logged). Expert action = the candidate with the smallest CP-SAT start time. **Lemma:** replaying the optimal start order through our insertion env gives each operation a start ≤ its optimal start, so the replay reproduces the optimal makespan. A unit test checks this. Datasets: 2000 instances for 6×6 and 1000 for 10×10, cached as files. |
| **GNN-PPO (proposed)** | GNN + RL | A GIN encoder (K = 2 layers, hidden 64, sum aggregation, edges in both directions with separate weights for conjunctive and disjunctive edges). The actor is an MLP on [h_o ‖ h_G] giving masked logits; the critic is an MLP on h_G. Inference is greedy (argmax). |

**Ablations** (10×10, 5 seeds each; same hyperparameters as the proposed model, no extra tuning):
1. **K = 0** message-passing layers: node MLP plus mean pool. This isolates message passing while keeping
   size generality, which is how it differs from MLP-PPO.
2. **GIN vs GAT** (GATv2, 4 heads), with the parameter count matched within ±10 %.
3. **Static-trained vs disruption-trained**: the same model trained at severity `none` vs `medium`,
   evaluated at every severity.
4. **Reward variant**: dense LB-decrease vs sparse terminal −C_max/S.

**Models** use PyTorch Geometric layers (`GINConv`, `GATv2Conv`) on batched sparse graphs, so the same model
runs on Taillard instances of up to 2000 nodes.

## 6. Training, experiments and metrics

**PPO** (`rl/ppo.py`): B = 64 parallel instances in a NumPy vectorised env (state arrays shaped B × N_max).
Event handling loops only over the environments that have an event due. Clip 0.2, 4 epochs, Adam, value
clipping, advantage normalisation, gradient-norm clip 0.5. Validation every X updates (greedy, val set at
the training severity). The checkpoint with the best validation score is kept. Checkpoints go to Google Drive
on Colab and runs resume automatically.

**Fair budget:** every learned method gets the **same number of env transitions** for its size; the numbers
are fixed after the pilot run (see the compute plan). Wall time is logged too. Imitation learning gets the
same wall-clock cap.

**Tuning:** each learned method (GNN-PPO, MLP-PPO, Imitation) gets the **same 8-trial grid**:
- PPO: lr ∈ {1e-4, 3e-4, 1e-3} × entropy ∈ {0, 0.01}, plus 2 GAE-λ variants.
- Imitation: lr × weight decay × batch size.

Tuning runs on 6×6 with 1 seed and half the budget. The selection metric is **validation** mean makespan.
The chosen configuration is then frozen and used for 10×10. Test sets are not loaded during tuning; the code
enforces this with a split guard.

**Experiments**
- **E1, static:** synthetic 6×6 and 10×10 test sets.
- **E2, generalisation:** models trained on 6×6 and 10×10, evaluated on 15×15 … 30×20 and on Taillard
  ta01–ta80. Gap vs BKS.
- **E3, dynamic:** all methods at severities low, medium and high on the 10×10 and 6×6 tests. Also each
  disruption type on its own (breakdowns only, noise only, arrivals only).
- **E4, robustness:** a severity sweep, with the static-trained vs dynamic-trained curve.
- **E5, recovery probe:** exactly one breakdown on the bottleneck machine at 25 % or 50 % of the horizon,
  with repair length ∈ {0.5, 1, 2, 4}·p̄.
- **E6, ablations** (see §5).
- **E7, cost:** training time, inference time, and CP-SAT time.

**Metrics** (all computed from the validated schedule):
- Makespan.
- Optimality gap = (C − ref)/ref, where ref is the CP-SAT optimum or best UB (status reported), the BKS
  (Taillard), or the hindsight bound (dynamic).
- Total tardiness.
- Machine utilisation = Σ p̃ / (m · C_max), reported with and without downtime excluded.
- Feasibility rate (expected 100 %; any validator failure is reported).
- **Breakdown degradation** ΔC = C(scenario) − C(same instance and policy, no disruptions).
- **Absorption ratio** (E5): slope of ΔC against repair length. 1 means the whole delay propagated to the
  makespan; 0 means it was fully absorbed.
- Inference time per instance (batch size 1, CPU and T4, plus batched throughput).
- Training wall time.

**Statistics:** for learned methods, the mean per seed over the test set, then mean ± std across 5 seeds and
a 95 % t-CI. Paired per-instance comparisons use the Wilcoxon signed-rank test on seed-averaged makespans.
Deterministic rules are reported once. Every table and figure is produced by `scripts/make_tables.py` and
`scripts/make_figures.py` from the saved CSVs. Failed runs are listed in a `runs_status.csv` table.

## 7. Compute plan (free Colab T4, each run ≤ ~40 min)

These are **planning estimates, not measurements.** A pilot (`scripts/pilot_timing.py`) measures the
transitions per second for each model and size. The per-run budgets are then fixed in the configs *before*
any main run.

Rough estimate: a 10×10 episode is 100 decisions; B = 64 gives 6400 transitions per rollout. This should take
about 1–2 s per PPO iteration (rollout plus 4 epochs), which means about 3–5 M transitions in 35 min. Target
budgets: **6×6 ≈ 1.5 M transitions (~15 min)** and **10×10 ≈ 4 M transitions (~35 min)**.

| block | runs | est. GPU-h |
|---|---|---|
| Tuning: 3 methods × 8 trials (6×6, half budget) | 24 | ~3.5 |
| GNN-PPO, disruption-trained: {6×6, 10×10} × 5 seeds | 10 | ~4.2 |
| GNN-PPO, static-trained (ablation 3): {6×6, 10×10} × 5 | 10 | ~4.2 |
| MLP-PPO: {6×6, 10×10} × 5 | 10 | ~4.2 (probably less) |
| Ablations K=0, GAT, sparse reward: 10×10 × 5 | 15 | ~8.8 |
| Imitation GNN: {6×6, 10×10} × 5 | 10 | ~1.7 |
| **Total training** | **79** | **≈ 27 GPU-h** |

CPU-only work (it can run locally or on Colab CPU in parallel with training):
- CP-SAT expert labels: about 3000 instances at ≤ 60 s each, but most 6×6 and 10×10 instances solve in
  seconds. Estimate 2–4 h.
- CP-SAT test runs: Taillard 80 × 300 s ≈ 6.7 h.
- Reactive and hindsight CP-SAT on the dynamic tests: about 3–6 h.

**Feasibility and risk.** Free-tier GPU quota varies and is not guaranteed. Every run is an independent,
resumable job; a runner skips finished runs (Drive markers). The pilot will check whether 2 runs can share
one T4, since the GPU is underused with small graphs and Colab has 2 vCPUs. If the quota is not enough, this
**reduction order is declared in advance**, so that nothing is dropped selectively after we see results:
1. Reduce ablations GAT and sparse-reward to 3 seeds, and say so in the report.
2. Drop the 6×6 static-trained runs.
3. Shorten the Taillard CP-SAT limit to 60 s.

The 5-seed rule is never relaxed for the main comparison (GNN-PPO vs MLP-PPO vs Imitation vs rules vs CP-SAT).

## 8. Validator and tests

`validator.py` is independent of the env: it only reads the final schedule and the scenario. It checks:
- every present operation is scheduled exactly once with its realised duration;
- job precedence and release times;
- no overlap on any machine;
- no processing inside a down window;
- that the makespan equals the maximum end time.

The validator runs on **every** schedule in evaluation; a failure is logged and counted, never silently
dropped.

**pytest:**
- env transitions (hand-worked 3×3 cases, insertion into a gap, the clock never decreasing);
- masking (only candidates are valid, and it is never empty before the episode ends);
- validator (accepts valid schedules, rejects each kind of violation);
- makespan and LB computation, and the reward telescoping to H₀ − C_max;
- static equivalence to L2D-style insertion;
- the CP-SAT replay lemma on small instances;
- instance loading and parsing against the known Taillard ta01 header and its hash;
- split disjointness;
- scenario determinism (same seed gives the same scenario, independent of the policy);
- preempt-repeat handling.

## 9. Milestones

- **M0:** env, validator, instances, tests.
- **M1:** dispatching rules and CP-SAT static, with E1 numbers for the non-learned methods.
- **M2:** GNN-PPO, static 6×6, as a sanity check.
- **M3:** dynamics and the reactive and hindsight CP-SAT methods.
- **M4:** MLP-PPO and Imitation.
- **M5:** pilot timing, then the budgets are frozen, then tuning.
- **M6:** main runs.
- **M7:** evaluation, tables and figures.
- **M8:** README, the Word report, and the slide deck.

## 10. File layout (to be created)

```
README.md                      # title, author, install, data source + license, exact commands, AI-assistance statement
requirements.txt               # pinned versions
pyproject.toml                 # installs src/jssp as a package
configs/
  base.yaml                    # seeds, paths, Drive dir, split sizes, eval settings
  dynamics.yaml                # severity levels (β_b, ρ, σ, α), due-date factor
  gnn_ppo.yaml  mlp_ppo.yaml  imitation.yaml
  ablation_k0.yaml  ablation_gat.yaml  ablation_sparse.yaml
  tune_grid.yaml               # identical-size grids for each learned method
src/jssp/
  __init__.py
  instances.py                 # generator, split seeds, hashing, Taillard parser
  dynamics.py                  # scenario sampling (breakdowns, p̃, arrivals, due dates)
  env.py                       # vectorised NumPy env: insertion, event simulation, features, graph
  validator.py                 # independent feasibility checker
  heuristics.py                # FIFO, SPT, LPT, MWKR, MOPNR, CR, Random
  cpsat.py                     # static, reactive, hindsight models
  models/gnn.py                # GIN / GAT encoder (K layers), actor-critic heads
  models/mlp.py                # flat MLP actor-critic
  rl/ppo.py                    # PPO with masking, GAE, checkpoint/resume
  imitation.py                 # expert trajectory generation + behaviour cloning
  evaluate.py                  # runs any policy on a split/scenario set → CSV rows
  plots.py                     # figure helpers
  utils.py                     # seeding, Drive/paths, logging, timers
scripts/
  download_taillard.py  make_splits.py  gen_expert_data.py  pilot_timing.py
  tune.py  train.py  run_baselines.py  evaluate.py  run_all_experiments.py
  make_tables.py  make_figures.py
tests/
  test_env.py  test_masking.py  test_validator.py  test_makespan_reward.py
  test_instances.py  test_dynamics.py  test_cpsat_replay.py  test_splits.py
colab/run_all.ipynb            # clone → pip install → mount Drive → call scripts
results/                       # CSVs (committed), figures, runs_status.csv
report/                        # generated tables/figures for the .docx and .pptx
docs/PLAN.md  docs/brief.txt
```

## 11. Decisions to confirm

1. **Preempt-repeat** breakdown semantics (§3). This is what makes the hindsight bound valid.
2. **About 27 GPU-hours** of training over several Colab sessions, plus about 15 CPU-hours of CP-SAT work
   that can run locally. Also confirm the declared reduction order.
3. Data source: **thomasWeise/jsspInstancesAndResults (GPL-3.0)**, downloaded and not redistributed, with
   its 2020 BKS snapshot.
4. Machine information as broadcast features on a graph of operations only, rather than a heterogeneous
   graph with machine nodes.
