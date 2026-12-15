# PLAN — Self-Adaptive Graph RL for Dynamic Job-Shop Scheduling

Project 2 of the GNN + RL course assignment (`docs/brief.txt`).
Student: Nouran Ahmed Ahmed Ali Elshikh (ID 320230066).
Status: **approved 2026-12-14 with revisions (v2). M0 in progress.** Discussion: Sunday 2026-12-20.

The design follows L2D (Zhang et al., NeurIPS 2020, "Learning to Dispatch for Job Shop Scheduling via Deep
Reinforcement Learning"): a GIN on the disjunctive graph, PPO, actions that pick the next operation of a job,
and left-shift placement. We write our own implementation and cite L2D for the formulation.

**What is new here, stated modestly (brief §6):** GIN + PPO is not new. The project's own contributions are:
(i) a *causal, event-driven* extension of the L2D MDP to dynamic JSSP, where actions commit machine *sequence
positions* and the start times are produced by a simulator that reveals breakdowns, duration noise and job
arrivals only once they occur; (ii) exogenous, pre-sampled disruption scenarios with common random numbers,
so every method faces exactly the same disruptions and an offline CP-SAT hindsight bound is valid; and
(iii) a controlled evaluation protocol that includes a single-breakdown "absorption" probe.

### Changes in v2 (approved revisions)
- Compute cut to **about 8 GPU-hours**. Training is on **10×10 only**; 6×6 is used for smoke tests and as a
  smaller-size generalisation test.
- The main comparison keeps 5 seeds. Ablations use 3 seeds at a smaller budget, and the report says so.
  Tuning uses 4 configurations per learned method (3 in v2, briefly 18 in M3; see section 6).
- All CP-SAT work runs on the Mac CPU in parallel with training. `pilot_timing` compares training speed on
  the Mac (CPU and MPS) with the T4, and the code runs on either.
- MLP-PPO now scores each candidate operation with an MLP, so it works at any instance size and takes part
  in the generalisation experiments.
- The cut order is written down below, and new job arrivals are the first thing cut.
- Separate machine nodes (a heterogeneous GNN) are listed as future work.

---

## 1. Disjunctive-graph formulation

**Instance.** There are n jobs and m machines. Job j is a chain of m operations O_j1 → … → O_jm. Operation
o has a machine μ(o) and a nominal integer processing time p(o). In the dynamic setting, operation o also
has a realised time p̃(o), and job j has a release time r_j: 0 for initial jobs, the arrival time for new jobs.

**Nodes** = operations. Node id = j·m + k. There are no dummy source or sink nodes: a mean-pool over the
nodes gives the graph embedding and plays the role of a global node. Arrays are padded to
N_max = J_max·m, where J_max = n + the largest possible number of arrivals. A `present` mask hides the
operations of jobs that do not exist or have not arrived yet.

**Edges** (directed; message passing uses both directions plus self-loops, as in L2D):
- *Conjunctive*: O_jk → O_j,k+1 (job precedence), fixed.
- *Disjunctive, only once ordered*: when an operation is committed on machine M, we add an edge from its
  machine predecessor to it. Inserting it into a gap a→b gives a→o→b. Operations that are not yet ordered
  have no disjunctive edges, as in L2D. The env exposes this as `mpred[o]` (−1 if none), and the edge lists
  are built from `jpred` and `mpred`. The graph stays acyclic.

**Node features.** Times are divided by the instance scale S = the initial makespan lower bound
(max of the largest job's total work and the largest machine's load). Durations are divided by p_max.
*t* is the current clock.

| # | feature |
|---|---|
| 0 | (C_LB(o) − t)/S. The lower bound of the completion time: the end time for committed operations, otherwise propagated along the job chain with nominal p, starting at ≥ t (L2D) |
| 1–3 | status one-hot: committed-not-started, in progress, done (all zero = unscheduled) |
| 4 | p(o)/p_max, using p̃ once it is revealed |
| 5 | flag: p̃ revealed |
| 6 | the job's remaining (uncommitted) work / S |
| 7 | the job's remaining-operation fraction |
| 8 | candidate flag |
| 9 | (EST(o) − t)/S for candidates, 0 otherwise |
| 10 | machine μ(o) is down now (0/1) |
| 11 | remaining known repair time on μ(o) / S |
| 12 | uncommitted load on μ(o) / S |
| 13 | (time μ(o) becomes free under the current plan − t)⁺ / S |
| 14 | (d_j − t)/S, the due-date slack |

**The graph is dynamic.** At every step, features change, disjunctive edges appear or are rewired, and nodes
appear when jobs arrive. The policy re-encodes the whole current graph at every decision.

*Future work:* a heterogeneous graph with explicit machine nodes (operation–machine edges, machine state on
the machine nodes). In this project, machine state reaches the operations as broadcast features 10–13.

## 2. MDP

- **State s_t**: the current graph (features, `jpred`, `mpred`, `present`), the candidate mask and the clock t.
- **Action a_t**: a node id. The candidates are the next uncommitted operation of each arrived, unfinished
  job (at most one per job). Non-candidates are masked, so every action is feasible by construction. An
  invalid action raises an error and is never silently fixed.
- **Transition (left-shift insertion, L2D-style):** o is placed at the earliest start
  s ≥ max(end of its job predecessor, r_j, t) such that [s, s+p) fits in a gap on μ(o) and does not overlap
  a *known* down window. If no gap fits, it goes after the last operation on that machine.
  - **Actions commit the sequence position, not the exact time.** Times come from re-timing the committed
    job and machine chains. Operations that have started are fixed. Every other committed operation starts
    at the earliest window-free fit ≥ max(predecessor ends, r_j, t). Re-timing is incremental: a worklist
    propagates any change in an end time to the operation's successors.
  - **Clock and events:** after each action, the simulator first reveals everything due at time ≤ t: new
    down windows (an operation they interrupt restarts after the repair), arrivals, and operations whose
    planned start ≤ t (these start, and their p̃ is revealed). It then re-times. Let T = max(t, min EST over
    the candidates) and let e = the next event (window start, arrival or planned operation start).
    If e ≤ T, the clock moves to e and the loop repeats. Otherwise the clock moves to T and the next decision
    is due. So t never decreases, and the agent only ever sees what has happened by time t.
  - **Static case:** with no disruptions, min EST over the candidates never decreases, so the constraint
    s ≥ t never binds and the transition is exactly L2D's insertion. A unit test compares against an
    independent reference implementation.
  - **Causality test:** two scenarios that agree up to time τ give identical observations at every decision
    with t < τ.
- **Reward (default, dense):** r_t = (H(s_t) − H(s_{t+1}))/S, where H = max over present operations of
  C_LB. Once every operation is committed, the simulator runs to completion, so the final H equals the
  realised makespan C_max. The return is (H(s_0) − C_max)/S, where H(s_0) does not depend on the policy.
  Arrivals raise H without any action causing it; the sum still telescopes.
- **Discount** γ = 1. GAE λ is tuned.
- **Termination:** every operation of every job, including later arrivals, has been committed and completed.

## 3. Dynamics (exogenous, seeded; `src/jssp/dynamics.py`, `configs/dynamics.yaml`)

A **scenario** is sampled from `(instance, scenario_seed, severity)` *before* the episode starts, and it does
not depend on the policy. It holds the arriving jobs and their release times, p̃ for every operation, the
down windows of each machine, and the due dates. Every method is evaluated on the same scenarios (common
random numbers). Training samples a fresh scenario for each episode.

| disruption | model | revealed |
|---|---|---|
| Machine breakdowns | Per machine, up-times ~ Exp(MTBF) with MTBF = β_b·S. Repair ~ U[0.5, 1.5]·ρ·p̄ (integer, ≥ 1). Windows are sampled in [0, 4S]. **Restart after repair (preempt-repeat)**: an interrupted operation loses its progress and restarts after the repair, keeping its place in the machine sequence. | when the breakdown happens |
| Processing-time noise | p̃ = max(1, round(p·exp(σZ − σ²/2))), Z ~ N(0,1) | when the operation starts |
| New job arrivals | k = ⌈α·n⌉ Taillard-style jobs, with release times i.i.d. U[0, 0.5·S] (a Poisson process conditioned on k) | when the job arrives |

Severity levels are `none`, `low`, `medium` and `high`; the values are in `configs/dynamics.yaml`. Training
"with disruptions" uses `medium`.

**Why restart-after-repair:** the final processing intervals of *any* online schedule never overlap a down
window. They are therefore feasible for the hindsight model, in which windows are blocked intervals, so the
offline CP-SAT lower bound is a valid lower bound for every online method.

**Due dates:** d_j = r_j + ⌈1.5·Σ_k p(O_jk)⌉. They are used for the tardiness metric and the CR rule only.

## 4. Data

- **Synthetic generator** (`instances.py`): Taillard-style. p ~ U{1..99}, and each job's machine order is a
  random permutation. Each split gets its own stream from `SeedSequence(root).spawn`:
  train = 0, val = 1, test = 2, generalisation = 3.
  - Train: 10×10, generated on the fly.
  - Validation: 100 instances of 10×10, each with 2 fixed scenarios per severity.
  - Test: 100 instances of 10×10, each with 3 fixed scenarios per severity.
  - Generalisation: 6×6 (100 instances), and 15×15, 20×15, 20×20 and 30×20 (50 instances each).
  - 6×6 instances from the train stream are also used for smoke tests.
  - **Disjointness:** each instance has a SHA-1 hash of its arrays. The code asserts that the val, test and
    generalisation hash sets are pairwise disjoint, and the training sampler rejects and counts any instance
    whose hash is in the val or test sets.
- **Taillard ta01–ta80** (15×15 to 100×20), used for *testing only*.
  - `scripts/download_taillard.py` (M1) fetches them at run time from **thomasWeise/jsspInstancesAndResults**
    (GitHub, **GPL-3.0**), pinned to a commit and checked with SHA-256. They are saved to `data/`, which is
    git-ignored, and never committed.
  - The LB and BKS come from that repo's table, a **snapshot dated 2020-11** (the repo's last update).
    The README and the report state this date and cite the repo and Taillard (1993). Later improvements
    to the BKS could make our gaps slightly pessimistic.

## 5. Methods

All methods run through **the same env** with the same placement rule, so only the choice of operation
differs. Every produced schedule goes through the independent validator.

| method | kind | notes |
|---|---|---|
| FIFO, SPT, LPT, MWKR, MOPNR, CR, Random | dispatching rules | **Non-delay** (M1): priority among the candidates that can start earliest; ties go to the lowest job id. Random: 5 seeds. |
| CP-SAT static | exact / anytime | Interval model with NoOverlap. In the experiments: **capped at 5 deterministic time units per instance**, 8 interleaved workers (repeatable). Reports UB, proven LB and status. **Runs on the Mac CPU.** |
| CP-SAT reactive | periodic re-optimisation | Re-solves at every breakdown or arrival, and at least every p̄ time units. Started operations are fixed, committed ones keep their machine order (the env cannot undo a commitment), known windows are blocked, nominal p is used. Warm-started from the previous plan. Objective, lexicographic: makespan, then **sum of job completion times** (tie-break). **1 worker, `max_deterministic_time` = 0.2** per re-solve (2 in M1; see §6), shared by the two stages (no wall-clock limit), so runs repeat exactly. Mac CPU. |
| CP-SAT hindsight | offline bound | The full scenario is known in advance: UB and a valid LB, same cap as static. Mac CPU. |
| **MLP-PPO** (RL, no GNN) | per-candidate MLP | Each candidate is scored by an MLP over [its own node features (which already include job and machine aggregates: features 4–14) ‖ fixed global statistics (mean and max of the present nodes' raw features, number of candidates, t/S)]. The critic is an MLP over the fixed global statistics. There is no message passing and no learned aggregation over the graph. It works at any size, so it is included in the generalisation experiments. Same PPO, same budget, same tuning grid. |
| Imitation GNN (GNN, no RL) | behaviour cloning | The same GIN actor, trained on CP-SAT expert trajectories: 1000 static 10×10 instances, labels made on the Mac (`scripts/gen_expert_data.py`, OR-Tools in `.venv`; all 1000 solved to optimality, 118 s in total, see `results/expert/expert_10x10.json`). The instances come from the training stream with run seed 999, which no RL run uses, and val/test/gen instances are rejected. The expert picks the candidate with the smallest CP-SAT start. Replaying an optimal start order through our insertion env reproduces the optimal makespan (proof sketch in the code; tested in M1, and checked on all 1000 expert instances). Loss: cross-entropy over the candidates, with optional label smoothing over the candidates only. |
| **GNN-PPO (proposed)** | GNN + RL | GIN encoder (K = 2, hidden 64, separate weights for conjunctive and disjunctive edges). The actor is an MLP on [h_o ‖ h_G] giving masked logits; the critic is an MLP on h_G. Greedy at test time. |

**Ablations** (10×10, **3 seeds, ablation budget**; the proposed model's hyperparameters with no extra
tuning):
1. **K = 0** message-passing layers (node MLP plus learned mean pool). This is the same architecture and
   hyperparameters as the proposed model with only message passing removed. MLP-PPO is the separately tuned,
   feature-engineered baseline. The two are expected to be close; the ablation is the cleaner test.
2. **GIN vs GAT** (GATv2, 4 heads, hidden 72: 75,530 parameters against GIN's 75,460 at hidden 64).
3. **Static-trained vs disruption-trained** (severity `none` vs `medium`).
4. **Reward**: dense LB-decrease vs sparse terminal −C_max/S.

**Fair reference for ablations:** each main GNN-PPO run also saves its best-validation checkpoint *at the
ablation budget*. The ablations are compared with seeds 0–2 of those checkpoints, at the same budget, seeds
and hyperparameters. The learning rate is kept constant, with no schedule, so this snapshot is equivalent to
a shorter run.

## 6. Training, experiments and metrics

**PPO:** B = 64 parallel instances (`VecEnv`, NumPy). Clip 0.2, 4 epochs, Adam, advantage normalisation,
gradient-norm clip 0.5, constant learning rate. Greedy validation at fixed intervals; the best-validation
checkpoint is kept. Checkpoints go to Drive on Colab (or to `results/` on the Mac) and runs resume
automatically. `device: auto | cuda | mps | cpu`; the device and wall time are logged for every run.

**Fair budget:** every learned method gets the same number of env transitions:
- main: T_main (`budget_transitions` in `configs/gnn_ppo.yaml`; MLP-PPO must match);
- ablation: T_abl = T_main/2;
- tuning: T_tune = T_main/4.

Imitation gets the mean training wall time of the matching GNN-PPO runs as its cap (`train_all.py`,
`tune.py`). T_main = 4,000,000 from the T4 pilot: about 30 min of training per run (section 7).

**Tuning** (validation only, 1 seed, T_tune; `scripts/tune.py`, `configs/tune_grid.yaml`). Each learned
method gets a grid of the **same size, 2 × 2 = 4 configurations**:
- PPO methods (GNN-PPO, MLP-PPO): GAE λ ∈ {0.95, 1.0} × entropy coefficient ∈ {0.01, 0.1}, at the default
  learning rate 3e-4.
- Imitation: lr ∈ {3e-4, 1e-4} (default, default/3) × weight decay ∈ {0, 1e-4}. No label smoothing.

The selection metric is mean validation makespan at severity `medium`. The trainers evaluate validation
instances only; test instances are generated during tuning solely to reject them from training by hash. No
winner is picked for a method until its whole grid has finished. The grid is small, so the report says that
tuning was light.

**Experiments** (`scripts/run_all_experiments.py`, `configs/experiments.yaml`; greedy decoding, from saved
checkpoints):
- **E1, main comparison:** the 10×10 test set, static and `medium`.
- **E2, generalisation:** the 10×10-trained models on 15×15, 20×15, 30×20 and Taillard ta01–ta80 (gap vs
  BKS), static.
- **E3, dynamic robustness:** severity sweep none/low/medium/high, including static-trained vs
  disruption-trained GNN-PPO at T_abl with 3 seeds.
- **E4, ablations:** k0, GAT and sparse reward, 3 seeds, against GNN-PPO's T_abl checkpoints.
- **E5, runtime:** seconds per instance, one at a time, and training wall time.

- **E3b, recovery probe** (the brief's "recovery time after disruptions"): the 10×10 test instances with a
  single breakdown on the most loaded machine, starting at 0.5 × S and lasting 2 × p̄, no other disruption.
  Reported per method against the same instance without it: makespan increase, the share of the repair delay
  that reaches the makespan (increase / repair length; can exceed 1 because the operation restarts) and the
  share of instances with no increase. Rules, CP-SAT re-planning and the three learned methods.

Not in the pipeline (dropped for time): 6×6 and 20×20 generalisation and disruption types one at a time;
both are config entries away.

**CP-SAT cost cap** (`configs/experiments.yaml`; all CP-SAT together about 1.5 h on the Mac, estimated from
measured per-instance times): offline solves stop at 5 deterministic time units, re-planning at 0.2 per
re-solve. 10×10 hindsight solves are still proven optimal (15 of 15 checked on validation instances). The
re-planning limit was chosen on 8 validation instances: mean makespan at medium 1570.5 / 1563.5 / 1577.0 and
at high 2708.6 / 2588.9 / 2489.6 for limits 2 / 0.5 / 0.2, so no worse, and high severity fell from 16 s to
6 s per instance. **Gap reference for large instances:** Taillard uses the best known solutions. The
synthetic 20×15 and 30×20 sets have none, so their reference is the capped CP-SAT run itself: not optimal,
and other methods' gaps there can be negative.

**Metrics:**
- Makespan.
- Gap vs the reference: the CP-SAT optimum or UB with its status, the BKS for Taillard, or the hindsight
  bound in the dynamic setting.
- Total tardiness.
- Machine utilisation = Σp̃/(m·C_max).
- Feasibility rate.
- Breakdown degradation ΔC = C(scenario) − C(same instance and policy, no disruptions).
- Absorption ratio: the slope of ΔC against repair length.
- Inference time per instance.
- Training wall time.

**Statistics:** mean ± std across seeds, with a 95 % t-CI. Paired Wilcoxon signed-rank tests on seed- and
scenario-averaged per-instance makespans, Holm-corrected within each set and severity. All tables and figures are generated from saved CSVs, and failed runs are listed in
`results/runs_status.csv`.

**CP-SAT reproducibility.** Settings are in `configs/base.yaml` (`cpsat`) and are written to every CP-SAT
row (`time_limit`, `limit_kind`, `num_workers`, `cp_random_seed`); the OR-Tools version is pinned.
- **Re-planning** uses 1 worker, a fixed seed and a limit in CP-SAT's deterministic time, so it returns the
  same schedules on every run, including when the limit cuts a solve off (unit test).
- **Offline / hindsight** keeps 8 workers and a wall-clock limit. A proven optimal makespan is the same every
  time, but the schedule attaining it is not, so its **tardiness can differ between runs**. If a solve hits
  the limit, its solution and bound also depend on the machine.

Checked on the Mac (two full local runs: 20 validation instances of 6×6 and 10×10, severities none and
medium, 1040 rows each): every column except wall time was identical for the rules and re-planning (with the tie-break). Offline
makespans and bounds were identical; offline tardiness differed on 44 of 80 rows. Deterministic results are
for this OR-Tools version on one platform; another platform may give different ones.

**Tie-break.** Different optimal-makespan plans lead to different outcomes under disruptions, so re-planning
breaks ties by the sum of job completion times. The second stage keeps the first stage's makespan and uses
the rest of the deterministic limit (added on validation data, M1). Mean realised makespan, 1 worker, 20
validation instances, medium, without → with: 6×6 1079.1 → 1021.0 (10 instances better, 4 equal, 6 worse);
10×10 1532.5 → 1514.7 (8 better, 5 equal, 7 worse). No significance test on this sample. Of 1293 re-solves,
all makespan stages were proven optimal and 8 tie-break stages were not.

## 7. Compute plan (≈ 8 GPU-hours across 2 Google accounts, plus the Mac, by Saturday 12-19)

### Measured
| what | value | source |
|---|---|---|
| GNN-PPO iteration, 10×10 medium (7,680 transitions), T4 | 3.35 ± 0.44 s (rollout 2.20, update 1.15), 2,294 transitions/s | T4 pilot, 12-15 |
| the same on the Mac CPU | 10.88 s | `results/pilot_ppo.csv` |
| imitation on the Mac CPU | 50.9 ms per batch, 19.9 s per epoch, 16.6 min for 50 epochs | 40 batches, 12-15 |
| greedy decoding on the Mac CPU | 100 instances of 10×10 in 1.0 s, 10 of 100×20 in 43 s | untrained GNN, 12-15 |
| CP-SAT, capped | about 1.5 h in total | estimate from per-instance timings (section 6) |

### Budgets
T_main = **4,000,000** transitions (521 iterations, **29 min** of training on a T4), the same for GNN-PPO and
MLP-PPO. T_abl = 2,000,000 (261 iterations, 15 min), T_tune = 1,000,000 (131 iterations, 7 min).

### GPU (one run at a time)
The pilot excludes validation; 4 min per main run is an **estimate**. MLP-PPO was not timed and is assumed to
cost the same as GNN-PPO (it does less work on the GPU).

| block | account | runs | min each | GPU-h |
|---|---|---|---|---|
| tuning GNN-PPO / MLP-PPO | 1 / 2 | 4 + 4 | 8.5 | 1.1 |
| main: GNN-PPO and MLP-PPO, `--shard 1/2` and `2/2` | 1 and 2 | 10 | 33 | 5.5 |
| `abl_static` | 1 and 2 | 3 | 17 | 0.8 |
| setup in new sessions | both | | | 0.3 |
| **total** | | | | **7.7 (about 3.9 per account)** |

**Two runs per T4** (`scripts/train_parallel.py`): the rollout is CPU-bound, so a second process can fill the
idle GPU time, but a free Colab runtime has few CPU cores and **the gain has not been measured**. It is not
needed to fit the table above. With 2 processes: up to 4.6 s per iteration is at least 1.45 times the
throughput with each run under 40 min; from 6.7 s there is no gain and `PROCS = 1` is right. The number of
processes is stored in each run's `done.json` and shown with the training times.

### Mac CPU
| block | runs | hours (measured rates) |
|---|---|---|
| ablations k0, GATv2, sparse reward (3 seeds each, 47 min per run) | 9 | 7.1 |
| imitation tuning and 5 seeds (about 20 min each with validation) | 9 | 3.0 |
| CP-SAT and rules (`--only baselines`, needs no trained model) | | 1.5 |
| evaluating the learned models (E1–E5) | | about 0.5 (estimate) |
| **total** | | **about 12** |

Runtime measurements (E5) need an otherwise idle Mac.

### Order
1. **12-15:** tuning on both accounts. Mac: `run_all_experiments.py --only baselines`.
2. Merge the tuning folders, upload `best.yaml` to both Drives.
3. **12-16:** main runs, then `abl_static`.
4. **12-16/17:** merge; Mac: ablations overnight, then imitation.
5. **12-18:** evaluation, tables, figures, report. **12-19:** buffer.

Free-tier Colab limits are not published or guaranteed; if an account is cut off, its runs resume later or
move to the Mac (94 min per main run).

### Consequences of the split, to state in the report
- Every ablation keeps all its seeds on one device. PPO budgets are in transitions, so the device changes only
  wall time; results are bit-for-bit repeatable only within one device type.
- Imitation trains on the Mac CPU under a cap equal to GNN-PPO's T4 wall time: equal wall time on different
  hardware is not equal computation. It is expected to finish its 50 epochs first (17 min). If its validation
  curve is still falling at 50 epochs, say so.
- Training wall times are not comparable between devices or between 1 and 2 processes per GPU.

### Cut order (declared before any results; apply top-down only if time or quota runs short)
0. No loss of science: move `abl_static`, then unfinished main runs, from the T4 to the Mac.
1. Drop the GATv2 ablation (2.4 Mac-hours).
2. Drop the sparse-reward ablation (2.4 Mac-hours).
3. Drop the K = 0 ablation (2.4 Mac-hours; MLP-PPO still tests the graph encoder).
4. Drop `abl_static` (RQ3 then has no static-training comparison).
5. Drop severity `high` and Taillard ta51–ta80 (CP-SAT and evaluation time only).

A dropped run stays in the tables as missing, and the report says why.

**Never cut:** the 5 seeds of GNN-PPO, MLP-PPO and imitation, equal tuning effort, the validator on every
schedule, and reporting of failed runs.

## 8. Validator and tests

`validator.py` is independent: it does not import env code. It reads the final schedule and the scenario and
checks:
- every present operation is scheduled exactly once with its realised duration;
- job precedence and release times;
- no overlap on any machine;
- no processing inside any down window;
- that the reported makespan equals the maximum end time.

The validator runs on **every** evaluated schedule; a failure is counted and logged, never dropped.

**M0 tests:**
- instances: generator, hashing, split disjointness, OR-Library and Taillard parsers;
- dynamics: determinism, sorted non-overlapping windows, the static scenario;
- env: hand-worked insertion cases, the clock never decreasing, equivalence with a reference L2D-style
  scheduler in the static case, restart after repair, p̃ revealed only at start, arrivals hidden until they
  are released, and the causality test;
- masking: candidates only, non-empty until done, invalid actions raise;
- validator: accepts valid schedules and rejects each kind of violation;
- makespan and reward: the reward sum equals (H₀ − C_max)/S, and the env makespan equals the validator's;
- random rollouts: static and dynamic rollouts always produce validated schedules.

## 9. Milestones (target dates)

- **M0, 12-14:** env, validator, instances, dynamics, tests, env benchmark.
- **M1, 12-15:** rules, CP-SAT (static, reactive, hindsight), Taillard download. The Mac CP-SAT jobs start.
- **M2, 12-15/16:** GNN-PPO and MLP-PPO, smoke test on 6×6, full pilot timing, T_main frozen.
  *Status 12-14:* GNN-PPO done (`models/gnn.py`, `rl/ppo.py`, `rl/trainer.py`, `scripts/train.py`,
  `scripts/evaluate.py`). Smoke test passed on the Mac CPU: `results/runs/smoke_6x6_s0/`,
  `results/eval_smoke_6x6.csv`. Mac pilot: `results/pilot_ppo.csv`. Still to do: MLP-PPO, the T4 pilot,
  freezing T_main.
  Implementation notes: (a) message passing is written in plain PyTorch on a dense (B, N, 4)
  neighbour index (each node has at most a job predecessor and successor and a machine predecessor and
  successor), so torch_geometric is not used; (b) the GIN has separate weights per edge type *and
  direction* (job pred, job succ, machine pred, machine succ); (c) `lr_schedule` supports `linear`, but
  the configs keep `constant`, as planned.
- **M3, 12-16:** imitation, then tuning.
  *Status 12-14:* MLP-PPO (`models/mlp.py`, `configs/mlp_ppo.yaml`; the observation now also carries
  t/S as `time`) and the imitation GNN (`expert.py`, `imitation.py`, `scripts/gen_expert_data.py`,
  `configs/imitation.yaml`; `scripts/train.py` runs either) are done. Expert data: 1000 × 10×10 and
  200 × 6×6 (smoke), all optimal (`results/expert/*.json`). Smoke tests on 6×6, Mac CPU:
  `results/runs/smoke_mlp_6x6_s0/` (600k transitions, same settings as the GNN-PPO smoke test) and
  `results/runs/smoke_imitation_6x6_s0/` (10 epochs), evaluated in
  `results/eval_smoke_mlp_imitation_6x6.csv`. These are pipeline checks at tiny budgets, not results.
  torch_geometric is out of requirements.txt.
  *Status 12-15:* tuning grid cut to 4 per method; the experiment pipeline is written (`tune.py`,
  `train_all.py`, `run_all_experiments.py`, `make_tables.py`, `make_figures.py`, the Colab notebook) and
  checked end to end on 6×6 with tiny budgets. Still to do: the T4 pilot and confirming T_main.
  Also 12-15: recovery probe (E3b), CP-SAT cost cap, `report/build_report.py` and `report/build_slides.py`.
  Also 12-15: T4 pilot done, T_main = 4M, run sharding and merging (section 7).
- **M4, 12-16/18:** main runs and ablations (Colab plus the Mac).
- **M5, 12-18/19:** evaluation, tables, figures, README, the Word report and the slides.

## 10. File layout

```
README.md  requirements.txt  pyproject.toml
configs/   base.yaml dynamics.yaml gnn_ppo.yaml mlp_ppo.yaml imitation.yaml smoke_{,mlp_,imitation_}6x6.yaml
           tune_grid.yaml experiments.yaml experiments_smoke.yaml
src/jssp/  __init__.py instances.py dynamics.py env.py validator.py heuristics.py cpsat.py
           models/{gnn.py,mlp.py} rl/{ppo.py,trainer.py} expert.py imitation.py evaluate.py experiments.py
           analysis.py utils.py
scripts/   download_taillard.py gen_expert_data.py pilot_timing.py record_environment.py tune.py train.py
           train_all.py train_parallel.py progress.py merge_results.py run_baselines.py evaluate.py run_all_experiments.py make_tables.py make_figures.py
tests/     test_instances.py test_dynamics.py test_env.py test_masking.py test_validator.py
           test_makespan_reward.py test_cpsat_replay.py test_pipeline.py ...
colab/run_all.ipynb   results/   report/   docs/
```

## 11. Decisions (approved 2026-12-14)

1. Restart-after-repair breakdowns: **approved**.
2. Taillard instances from thomasWeise (GPL-3.0), downloaded at run time, with the 2020-11 BKS snapshot
   stated: **approved**.
3. Machine information as operation-node features, with machine nodes as future work: **approved**.
4. Compute about 8 GPU-hours, with the cut order above (arrivals cut first): **approved**.
5. MLP-PPO as a per-candidate MLP that works at any size: **approved**.
