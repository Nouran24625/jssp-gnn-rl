"""Independent schedule checker. Deliberately shares no code with the environment."""
from __future__ import annotations

import numpy as np

from .dynamics import Scenario


def validate_schedule(
    scenario: Scenario, start: np.ndarray, end: np.ndarray, makespan: int | None = None
) -> list[str]:
    """Return every violation found (an empty list means the schedule is feasible).

    start/end have shape (n_jobs, n_machines) in job-operation order; -1 marks an unscheduled
    operation.
    """
    shape = (scenario.n_jobs, scenario.n_machines)
    start, end = np.asarray(start), np.asarray(end)
    if start.shape != shape or end.shape != shape:
        return [f"schedule shape {start.shape}/{end.shape} != {shape}"]

    errors: list[str] = []
    per_machine: list[list[tuple[int, int, int, int]]] = [[] for _ in range(shape[1])]
    for j in range(shape[0]):
        ready = int(scenario.release[j])
        for k in range(shape[1]):
            s, e = int(start[j, k]), int(end[j, k])
            if s < 0 or e < 0:
                errors.append(f"job {j} op {k}: not scheduled")
                continue
            duration = int(scenario.real_times[j, k])
            if e - s != duration:
                errors.append(f"job {j} op {k}: duration {e - s} != {duration}")
            if s < ready:
                what = "release" if k == 0 else "precedence"
                errors.append(f"job {j} op {k}: {what} violated (start {s} < {ready})")
            ready = e
            per_machine[int(scenario.machines[j, k])].append((s, e, j, k))

    for machine, intervals in enumerate(per_machine):
        busy_until = 0
        for s, e, j, k in sorted(intervals):
            if s < busy_until:
                errors.append(f"job {j} op {k}: overlaps another operation on machine {machine}")
            busy_until = max(busy_until, e)
            for ws, we in scenario.windows[machine]:
                if s < we and e > ws:
                    errors.append(
                        f"job {j} op {k}: runs during breakdown [{ws}, {we}) of machine {machine}"
                    )

    if makespan is not None and int(makespan) != int(end.max()):
        errors.append(f"reported makespan {makespan} != schedule makespan {int(end.max())}")
    return errors
