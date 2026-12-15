# FINISH.md — everything left after 2026-12-15, without Claude Code

All commands run from the repository root, in Terminal:
```bash
cd ~/Projects/jssp-gnn-rl
```

## State at the end of 2026-12-15
- **Trained and complete (in `results/runs/`):** `gnn_ppo` s0–s4 (Colab T4, 4M), `mlp_ppo` s0–s4 (Mac CPU, 4M),
  `imitation` s0–s4 (Mac CPU, wall-time cap = mean GNN-PPO wall time), `abl_static` s0–s2 (Colab T4, 2M),
  `abl_k0` s0–s2 (Mac CPU, 2M).
- **Colab GPU quota ended on 2026-12-15 (Colab is no longer used).** `abl_gat` s0 and s1 had reached iteration
  140 of 261 (1,075,200 of 2M transitions, partial: no `done.json`); `abl_sparse` never started. The Colab
  checkpoints of `abl_gat_s0`/`s1` (from `~/Downloads/results-3`) were copied into `results/runs/` so they
  resume on the Mac. Those two runs therefore trained their first ~50% on the T4 (`device` column of
  `train_log.csv`: cuda) and the rest on the Mac CPU; `done.json` says `cpu`. Say this in the report.
- **Running on the Mac from the night of 2026-12-15 (CPU, 6 processes, 1 thread each):** `abl_gat` s0 s1 (resumed)
  s2 and `abl_sparse` s0 s1 s2. Started by `results/logs/mac_ablations.sh` under `nohup caffeinate -i`
  (PID in `results/logs/mac_ablations.pid`, log `results/logs/mac_ablations.log`, per-run logs
  `results/logs/abl_*.log`). Measured speed at the start: about 100 s per iteration per run with 6 runs at once
  (the Mac was at load ~9 on 8 cores), 261 iterations per run: the fresh runs need roughly 6–8 hours, the
  resumed ones about half that. Same budget (2M) and the same `best.yaml` as everything else.
- **Baselines (rules, CP-SAT) are done**: they are cached in `results/raw/`. Tuning is done (`results/tuning/`).
- `results_backup_2026-12-15/` is the copy of `results/` from before the Colab merge. Delete it at the very end.
- Learned-method evaluation (E1–E5, E3b) has **not** been run on the real checkpoints. The CSVs now in
  `results/` (`e1_main.csv` …) come from the earlier rules/CP-SAT-only aggregation.

## Which Python for which step
There is no single environment with everything. Use these two (full paths, so no activation is needed):

| step | Python |
|---|---|
| anything with torch (merge helper, learned evaluation, aggregation, tables, figures) | `/opt/anaconda3/bin/python` ("conda") |
| anything with OR-Tools (CP-SAT baselines; already cached, only needed to recompute them) | `.venv/bin/python` ("venv") |
| report and slides | conda, after the one-time install below |

One-time install for the report and slides (they need `python-docx` and `python-pptx`; neither environment has them):
```bash
/opt/anaconda3/bin/python -m pip install python-docx==1.2.0 python-pptx==1.0.2
```

## 1. Check that imitation finished
It did (5 runs, about 2,310–2,330 s each). Re-check any time:
```bash
tail -n 2 results/logs/mac_imitation.log
ls results/runs/imitation_s*/done.json
```
Expect `imitation main done, failures=0` and 5 files. If a seed is missing, rerun just that seed (it resumes):
```bash
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python scripts/train_all.py --only imitation --seeds 3 --device cpu
```
Training is finished for every other method; the same command pattern resumes any run that has no `done.json`
(`--only mlp_ppo`, `--only gnn_ppo` and so on, on a T4 for GNN-PPO).

## 2. Check the GAT / sparse ablations (running on the Mac) and finish them
```bash
tail -n 3 results/logs/mac_ablations.log
ls results/runs/abl_gat_s*/done.json results/runs/abl_sparse_s*/done.json
/opt/anaconda3/bin/python scripts/progress.py
ps -p $(cat results/logs/mac_ablations.pid)
```
Expect 6 `done.json` files (`abl_gat` s0–s2, `abl_sparse` s0–s2) and `ablations script exit 0` in the log.
Progress per run (iteration of 261): `tail -qn 1 results/runs/abl_*/train_log.csv | cut -d, -f1-3`.

**If the Mac was restarted or the process died, or some runs are unfinished:** the runs resume from `last.pt`
(written at every validation), so just start the same thing again; finished runs are skipped:
```bash
nohup caffeinate -i results/logs/mac_ablations.sh > /dev/null 2>&1 &
echo $! > results/logs/mac_ablations.pid
```
Make sure it is not already running first (`ps aux | grep train_parallel | grep -v grep`). To stop: `kill $(cat
results/logs/mac_ablations.pid)` and `pkill -f "scripts/train_all.py"`. With fewer than 6 runs left, edit
`--procs` in `mac_ablations.sh` to the number left (at most 6); with the Mac otherwise idle each run is faster.

**Deadline (Thursday 2026-12-17):** if some ablation runs are still unfinished when you must start the
evaluation, do not wait and do not estimate. Evaluate what is finished (step 3 skips unfinished runs and lists
them as missing) and follow step 7. Never evaluate the E5 timing while the ablations are still training
(they share the CPU): stop them first (`kill` above), run E5, and restart them if time allows.

(Optional, not needed any more: more Colab time can still add finished runs. Download the Drive results folder
and run `/opt/anaconda3/bin/python scripts/merge_colab_runs.py <zip or folder> --dry-run`, then without
`--dry-run`. It adds only finished `abl_gat_s*`/`abl_sparse_s*` runs that are not in `results/` yet, builds the
merged folder separately and keeps `results_backup_<stamp>/`. Do not use it for a run that is already
running on the Mac: it would report a conflict.)

Rules (same as 2026-12-15): GNN-PPO, `abl_static` are from Colab; MLP-PPO, imitation, `abl_k0`, `abl_gat`
(second half), `abl_sparse`, tuning and baselines are from the Mac. Duplicate Colab `mlp_ppo` runs are ignored.

## 3. Full evaluation of the learned methods on the Mac
Nothing is trained here; it evaluates the saved checkpoints on the validated schedules (every schedule goes
through the independent validator). It is **resumable**: one CSV per (set, severity, method, seed) in
`results/raw/`, so just start it again after an interruption. Run it after the ablations in step 2 are done, or twice
(a second run only computes what is new, e.g. ablation seeds that finish later).
Do not run anything else heavy at the same time: E5 measures wall time.
```bash
nohup caffeinate -i /opt/anaconda3/bin/python -u scripts/run_all_experiments.py --only learned --device cpu \
  > results/logs/eval_learned.log 2>&1 &
echo $! > results/logs/eval_learned.pid
```
Check, and stop if needed:
```bash
tail -n 5 results/logs/eval_learned.log
ps -p $(cat results/logs/eval_learned.pid)
kill $(cat results/logs/eval_learned.pid)
```
It covers E1 (main), E2 (generalisation, incl. Taillard), E3 (robustness), E3b (recovery probe), E4
(ablations) and E5 (runtime and training cost). The Taillard files must exist (`python scripts/download_taillard.py`
with conda; they are in `data/`, git-ignored). Time: not measured on the real checkpoints — expect hours, not minutes.

CP-SAT and the rules are cached in `results/raw/`. To recompute them (only if a config changed), use the venv:
```bash
.venv/bin/python scripts/run_all_experiments.py --only baselines
```

## 4. Aggregation with the Wilcoxon tests
`run_all_experiments.py` aggregates at the end of step 3 and writes `e1_main.csv` … `e5_*.csv`,
`stats_wilcoxon.csv` and `runs_status.csv`. To redo only the aggregation (needs scipy: conda):
```bash
/opt/anaconda3/bin/python scripts/run_all_experiments.py --aggregate-only
/opt/anaconda3/bin/python scripts/make_tables.py
/opt/anaconda3/bin/python scripts/make_figures.py
```
This writes `results/RESULTS.md` and the figures in `results/figures/`.

## 5. Rebuild README, report and slides
First fill `report/meta.yaml` (department, instructor, submission date). Then:
```bash
/opt/anaconda3/bin/python report/update_readme.py --results results
/opt/anaconda3/bin/python report/build_report.py --results results
/opt/anaconda3/bin/python report/build_slides.py --results results
```
Outputs: `README.md` (result blocks), `report/JSSP_GNN_RL_Report.docx`, `report/JSSP_GNN_RL_Slides.pptx`.
A rebuild overwrites the .docx and .pptx: put text edits in `report/build_report.py` / `report/build_slides.py`.

## 6. What to check in the outputs
- `results/runs_status.csv`: every row `complete`; look for `failed`, `missing` and `infeasible > 0`
  (`grep -v complete results/runs_status.csv`). Infeasible must be 0 in every row.
- `results/RESULTS.md`: seeds per method are 5 (ablations 3); numbers are mean ± std; missing/failed runs are
  listed, not hidden.
- Test instances were never used for tuning or checkpoint choice (the code asserts disjoint splits).
- The figures in `results/figures/`, the report (page count in Word: brief asks for 8–15) and the slides:
  none has been looked at visually yet.
- Report text still to do: your own interpretation of the results; the statement on reused code and AI assistance
  (appendix C, slide 12) — confirm it is true; the two references marked `[VERIFY]` (Roy & Sussmann 1964,
  Balas 1969); `report/meta.yaml`.
- Fairness caveat to state in the report: imitation's wall-time cap is the mean GNN-PPO time measured on the T4
  (about 2,300 s) but imitation trained on the Mac CPU; tuning used the Mac GNN-PPO time (about 1,545 s).
- Checkpoints (`*.pt`) are git-ignored; decide how to hand them in (the brief says "where feasible").
- Remove the backups at the very end: `rm -rf results_backup_*`.

## 7. If a GAT / sparse seed is missing
Do **not** estimate or copy a seed. Report what exists, honestly:
1. Run step 3 with whatever is finished (step 2 checks); unfinished seeds are skipped and listed as
   missing in `runs_status.csv` and `RESULTS.md`.
2. A method with fewer than 3 ablation seeds is reported with its real n (e.g. "n = 2") in the report text and
   in the E4 table caption; std over 2 seeds is weak and 1 seed has no std at all — say so. The Wilcoxon test
   for it is on the paired seeds that exist (and has little power); say that too.
3. Write one sentence in the report's limitations section naming the missing runs and why (Colab quota),
   and keep `results/colab_merge.json` and `results/logs/colab_*.log` as the record.
   A resumed `abl_gat` run that is unfinished is not usable: its half-trained checkpoint must not be evaluated
   as if it were a 2M run. Report it as missing.
4. If the runs finish after you have already built the report: run step 3 again (it evaluates only the new runs),
   then steps 4–5.
