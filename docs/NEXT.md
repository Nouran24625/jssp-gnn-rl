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

## Before the real runs
- [ ] Run the notebook's phase 0 pilot and confirm one run takes at most about 40 min. T_main
      (`budget_transitions`, 6.4M) is still provisional. On the Mac CPU it would take far longer than that.
- [ ] All phase times in the notebook and PLAN.md §7 are estimates. CP-SAT (about 1.5 h on the Mac, from
      measured per-instance times) will be slower on Colab's 2 CPUs.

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
