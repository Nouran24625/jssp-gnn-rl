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
- [ ] Open the figures once real results exist: they were generated but not looked at.
- [ ] All phase times in the notebook and PLAN.md §7 are estimates.
