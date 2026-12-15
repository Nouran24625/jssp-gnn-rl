# FINISH.md — everything left after 2026-12-15, without Claude Code

All commands run from the repository root, in Terminal:
```bash
cd ~/Projects/jssp-gnn-rl
```

## State at the end of 2026-12-15
- **Trained and complete (in `results/runs/`):** `gnn_ppo` s0–s4 (Colab T4, 4M), `mlp_ppo` s0–s4 (Mac CPU, 4M),
  `imitation` s0–s4 (Mac CPU, wall-time cap = mean GNN-PPO wall time), `abl_static` s0–s2 (Colab T4, 2M),
  `abl_k0` s0–s2 (Mac CPU, 2M).
- **Still training on Colab (Drive):** `abl_gat` and `abl_sparse` (3 seeds each, 2M). `abl_gat` s0 and s1 were
  partial at the last download.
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

## 2. Download the Colab GAT / sparse runs and merge them
1. In Colab, let the phase-3 cell finish (or stop it). Runs resume if you start it again; see `colab/run_all.ipynb`.
   Ablation cell: `!python scripts/train_parallel.py --group ablations --procs 2 --device cuda`.
   (It skips finished runs, including `abl_static` and `abl_k0`'s absence is harmless: it would train `abl_k0`
   again, so add `--only abl_gat abl_sparse` to the command to avoid that: `abl_k0` was trained on the Mac.)
2. In Google Drive, download the folder `MyDrive/jssp-gnn-rl/results` (right-click, Download). You get a zip.
3. Look at what would happen, then do it (the helper never touches anything except `abl_gat_s*` and `abl_sparse_s*`):
```bash
/opt/anaconda3/bin/python scripts/merge_colab_runs.py ~/Downloads/results-3.zip --dry-run
/opt/anaconda3/bin/python scripts/merge_colab_runs.py ~/Downloads/results-3.zip
```
   (use the real zip or unzipped-folder path; both work). What it does:
   - copies `results/` to `results_new_<stamp>/`, adds only **finished** runs (with `done.json`) of the
     right budget (2M), then renames `results/` to `results_backup_<stamp>/` and the new folder to `results/`;
   - lists unfinished runs as SKIPPED, and stops without changing anything if a run already in `results/` differs
     from the Drive copy or has the wrong budget.
   It is safe to run again after a later download: runs that are already in are reported as identical.
4. Check: `ls results/runs | grep -E "abl_(gat|sparse)"` and `cat results/colab_merge.json`.
   Colab logs of the added runs are in `results/logs/colab_*.log`.
5. When the merge is fine, delete the extra backups: `rm -rf results_backup_<stamp>` (keep
   `results_backup_2026-12-15` until the end).

Rules (same as 2026-12-15): GNN-PPO, `abl_static`, `abl_gat`, `abl_sparse` are from Colab; MLP-PPO, imitation,
`abl_k0`, tuning and baselines are from the Mac. Ignore any duplicate Colab `mlp_ppo` run so all MLP seeds share one device.

## 3. Full evaluation of the learned methods on the Mac
Nothing is trained here; it evaluates the saved checkpoints on the validated schedules (every schedule goes
through the independent validator). It is **resumable**: one CSV per (set, severity, method, seed) in
`results/raw/`, so just start it again after an interruption. Run it after the merge in step 2, or twice
(a second run only computes what is new, e.g. the GAT/sparse seeds that arrive later).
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
1. Merge whatever is finished (step 2) and run step 3 again; unfinished seeds are skipped and listed as
   missing in `runs_status.csv` and `RESULTS.md`.
2. A method with fewer than 3 ablation seeds is reported with its real n (e.g. "n = 2") in the report text and
   in the E4 table caption; std over 2 seeds is weak and 1 seed has no std at all — say so. The Wilcoxon test
   for it is on the paired seeds that exist (and has little power); say that too.
3. Write one sentence in the report's limitations section naming the missing runs and why (Colab quota),
   and keep `results/colab_merge.json` and `results/logs/colab_*.log` as the record.
4. If you do get more Colab time later: run the ablation cell with `--only abl_gat abl_sparse`, download again,
   `merge_colab_runs.py`, then step 3 (it only evaluates the new runs), then steps 4–5.
