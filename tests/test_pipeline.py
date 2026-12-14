"""Experiment pipeline: statistics, sparse reward, and one tiny end-to-end run on 6x6."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jssp.analysis import add_gap, holm, wilcoxon_tests

ROOT = Path(__file__).resolve().parents[1]


def test_gap_reference_depends_on_severity_and_bks():
    rows = pd.DataFrame([
        {"group": "g", "severity": s, "instance": "i", "scenario": 0, "method": m, "status": "ok",
         "makespan": mk, "cp_bound": bound, "bks": bks}
        for s, m, mk, bound, bks in [("none", "cpsat_offline", 100, 90, None),
                                     ("none", "SPT", 120, None, None),
                                     ("medium", "cpsat_offline", 160, 150, None),
                                     ("medium", "SPT", 180, None, None),
                                     ("none", "MOPNR", 150, None, 125)]])
    gap = add_gap(rows)["gap_pct"].round(3).tolist()
    assert gap == [0.0, 20.0, round(100 * (160 / 150 - 1), 3), 20.0, 20.0]


def test_holm_is_monotone_and_capped():
    assert holm([0.04, 0.01, 0.5]) == pytest.approx([0.08, 0.03, 0.5])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_wilcoxon_pairs_only_complete_instances():
    pytest.importorskip("scipy")
    rows = [{"group": "g", "severity": "none", "instance": f"i{i}", "method": method,
             "makespan": 100 + i + (5 if method == "b" else 0), "status": "ok"}
            for method in "ab" for i in range(10) for _ in range(2)]
    rows[0]["status"] = "failed"  # instance i0 of method a is then incomplete
    out = wilcoxon_tests(pd.DataFrame(rows), "a", ["b"])
    assert out.loc[0, "n_instances"] == 9 and out.loc[0, "wins"] == 9
    assert out.loc[0, "p"] < 0.05


def test_sparse_reward_is_terminal_makespan():
    torch = pytest.importorskip("torch")
    from jssp.dynamics import static_scenario
    from jssp.instances import random_instance
    from jssp.models import build_model
    from jssp.rl.ppo import collect

    rng = np.random.default_rng(0)
    batch = [static_scenario(random_instance(4, 4, rng)) for _ in range(3)]
    torch.manual_seed(0)
    ro = collect(build_model({"hidden": 16}), batch, torch.device("cpu"),
                 torch.Generator().manual_seed(0), reward_kind="sparse")
    assert int((ro.rewards != 0).sum()) == 3
    expected = [-ro.makespan[b] / s.scale for b, s in enumerate(batch)]
    np.testing.assert_allclose(ro.rewards.sum(0).numpy(), expected, rtol=1e-6)


@pytest.mark.slow
def test_pipeline_end_to_end_on_6x6(tmp_path):
    """gen_expert_data -> tune -> train_all -> run_all_experiments -> tables and figures, with the
    tiny budgets of configs/experiments_smoke.yaml. Needs data/taillard (download_taillard.py)."""
    pytest.importorskip("torch")
    pytest.importorskip("ortools")
    pytest.importorskip("matplotlib")
    if not (ROOT / "data" / "taillard" / "ta01.txt").exists():
        pytest.skip("Taillard instances not downloaded")
    config = ["--config", "configs/experiments_smoke.yaml", "--results", str(tmp_path)]

    def run(script, *args):
        done = subprocess.run([sys.executable, f"scripts/{script}", *args], cwd=ROOT,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        return done.stdout

    run("gen_expert_data.py", "--size", "6x6", "--count", "20", "--time-limit", "5",
        "--out", str(tmp_path / "expert"))
    run("tune.py", *config, "--device", "cpu")
    run("train_all.py", *config, "--device", "cpu")
    run("run_all_experiments.py", *config, "--device", "cpu")
    status = pd.read_csv(tmp_path / "runs_status.csv")
    assert (status["status"] == "complete").all() and status["infeasible"].sum() == 0
    again = run("run_all_experiments.py", *config, "--device", "cpu")
    assert "schedules in" not in again  # everything is resumed, nothing recomputed
    run("make_tables.py", "--results", str(tmp_path))
    run("make_figures.py", "--results", str(tmp_path))
    assert "SMOKE TEST" in (tmp_path / "RESULTS.md").read_text()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 6
