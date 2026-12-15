# Next steps

## Verify on Colab (not checked locally)
No local environment has both torch and ortools, so on 12-15 the 6×6 pipeline was run split across two:
expert data and rules/CP-SAT in `.venv`, training, trained-policy evaluation, tables and figures in the base
conda environment (CPU, `configs/experiments_smoke.yaml`). All 168 evaluation units completed with 0 failed
and 0 infeasible schedules, and a rerun computed nothing.

- [ ] **verify on Colab:** the single-process end-to-end test (needs both):
      `python scripts/download_taillard.py && python -m pytest -q tests/test_pipeline.py`
- [ ] **verify on Colab:** `colab/run_all.ipynb` has never been run.
- [ ] **verify on Colab:** resuming a training run on CUDA. A bug that broke resume on a GPU was fixed and
      checked on the Mac GPU (MPS) only.

## The real runs (PLAN.md section 7; about 3.9 GPU-hours per account, about 12 h on the Mac)
- [ ] **Today, Mac:** `python scripts/download_taillard.py && python scripts/run_all_experiments.py --only baselines`
      (needs OR-Tools; about 1.5 h).
- [ ] **Account 1 and 2:** notebook setup, set `ACCOUNT`, phase 1 (tuning, about 35 min each).
      Watch `s/it` in the first progress table and keep or lower `PROCS`.
- [ ] Download both `results` folders, `python scripts/merge_results.py A B --out results`, upload
      `results/tuning/best.yaml` to both Drives.
- [ ] **Account 1 and 2:** phase 2 (main runs, up to 2 h 45 min each) and phase 3 (`abl_static`).
- [ ] Download and merge again. **Mac:** ablations (7 h, overnight; `caffeinate -i` keeps it awake), then
      imitation tuning and training (3 h).
- [ ] **Mac:** `run_all_experiments.py --only learned --device cpu`, then tables, figures, report.
- [ ] The Mac needs one environment with torch, pandas, scipy, matplotlib, PyYAML, OR-Tools, python-docx and
      python-pptx (`pip install -r requirements.txt` in a new venv), or keep using two as on 12-15.

Still estimates: validation time per run, MLP-PPO speed, the gain from 2 processes, evaluation time.

## After the real runs
- [ ] Put the results (the CSVs, `runs/`, `tuning/`, `environment.txt`) in `results/`, then:
      `python report/build_report.py --results results && python report/build_slides.py --results results`
- [ ] Open the figures, the report and the slides: none has been looked at visually. Check the page count in
      Word (estimated 15 pages for sections 2-10, at the top of the brief's 8-15) and slide layout.
- [ ] Fill `report/meta.yaml` (department, instructor, submission date), then rebuild.
- [ ] Edit the statement on reused code and AI assistance (report appendix C, slide 12) and confirm it is true.
- [ ] Check the two references marked [VERIFY] (Roy & Sussmann 1964, Balas 1969).
- [ ] Add your own interpretation to the results and discussion: the builder only states what the CSVs
      show. Text edits go in `report/build_report.py`, since a rebuild overwrites the .docx.
- [ ] Refresh the README tables: `python report/update_readme.py --results results`.
- [ ] The brief asks for saved checkpoints "where feasible": they are git-ignored; decide how to hand them in.
