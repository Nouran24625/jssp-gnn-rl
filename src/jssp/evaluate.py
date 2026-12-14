"""Metrics of one schedule, with the independent feasibility check."""
from __future__ import annotations

import numpy as np

from .dynamics import Scenario
from .validator import validate_schedule


def schedule_metrics(scenario: Scenario, start: np.ndarray, end: np.ndarray) -> dict:
    """Validate a complete schedule and measure it. Infeasibility is reported, never hidden."""
    violations = validate_schedule(scenario, start, end, int(np.max(end)))
    makespan = int(np.max(end))
    completion = np.asarray(end)[:, -1]
    return {
        "makespan": makespan,
        "tardiness": int(np.maximum(completion - scenario.due, 0).sum()),
        "utilisation": float(scenario.real_times.sum() / (scenario.n_machines * makespan)),
        "feasible": not violations,
        "violations": len(violations),
    }
