"""CP-SAT baselines: offline (static optimum / hindsight bound) and periodic re-planning.

solve_offline    the whole scenario is known. With no disruptions this is the static JSSP; with
                 disruptions it is the hindsight bound (realised durations, release times,
                 breakdown windows blocked). Every online schedule satisfies these constraints, so
                 `bound` is a valid lower bound on the makespan of every online method.
run_reactive     an online method. It plans with what is known at time t and dispatches through the
                 env, always taking the candidate with the earliest planned start.

Replaying a schedule's start order through the env: by induction the env places every operation no
later than the plan does (the plan's slot is a free gap at or after the operation's ready time, and
insertion takes the earliest such gap). So an optimal static plan is reproduced at its makespan.

Reproducibility: run_reactive defaults to one worker and a limit in CP-SAT's deterministic time, so it
returns the same schedule on every run. solve_offline uses several workers and a wall-clock limit: an
optimal makespan is stable, but the schedule attaining it (and anything cut off by the limit) is not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from .dynamics import Scenario
from .env import INF, VecEnv
from .expert import plan_action  # noqa: F401  (re-exported)


@dataclass(frozen=True)
class SolveResult:
    start: np.ndarray | None  # (J, m), None if no solution was found
    end: np.ndarray | None
    makespan: int | None
    bound: float  # proven lower bound on the makespan
    status: str  # OPTIMAL, FEASIBLE, UNKNOWN, INFEASIBLE, MODEL_INVALID
    wall_time: float


def _solver(
    limit: float, workers: int, seed: int, deterministic: bool = False
) -> cp_model.CpSolver:
    """`limit` is wall-clock seconds, or CP-SAT deterministic time units if `deterministic`."""
    solver = cp_model.CpSolver()
    if deterministic:
        solver.parameters.max_deterministic_time = float(limit)
    else:
        solver.parameters.max_time_in_seconds = float(limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed) % (2**31 - 1)
    return solver


def solve_offline(
    scenario: Scenario, time_limit: float = 60.0, workers: int = 8, seed: int = 0,
    deterministic: bool = False,
) -> SolveResult:
    """With `deterministic`, `time_limit` is in CP-SAT deterministic time and the workers are
    interleaved, so the same schedule comes back on every run."""
    J, m = scenario.n_jobs, scenario.n_machines
    last_window = max((we for windows in scenario.windows for _, we in windows), default=0)
    horizon = int(last_window + scenario.release.max() + scenario.real_times.sum())

    model = cp_model.CpModel()
    starts, ends = [], []
    per_machine: list[list] = [[] for _ in range(m)]
    for j in range(J):
        ready = int(scenario.release[j])
        for k in range(m):
            p = int(scenario.real_times[j, k])
            start = model.new_int_var(int(scenario.release[j]), horizon, f"s{j}_{k}")
            model.add(start >= ready)
            per_machine[int(scenario.machines[j, k])].append(
                model.new_fixed_size_interval_var(start, p, f"i{j}_{k}")
            )
            ready = start + p
            starts.append(start)
            ends.append(ready)
    for machine in range(m):
        blocked = [
            model.new_fixed_size_interval_var(int(ws), int(we - ws), f"w{machine}_{i}")
            for i, (ws, we) in enumerate(scenario.windows[machine])
        ]
        model.add_no_overlap(per_machine[machine] + blocked)
    makespan = model.new_int_var(0, horizon, "makespan")
    for j in range(J):
        model.add(makespan >= ends[j * m + m - 1])
    model.minimize(makespan)

    solver = _solver(time_limit, workers, seed, deterministic)
    if deterministic and workers > 1:
        solver.parameters.interleave_search = True
    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        bound = solver.best_objective_bound if status == cp_model.UNKNOWN else float("nan")
        return SolveResult(None, None, None, bound, name, solver.wall_time)
    start = np.array([solver.value(s) for s in starts], np.int64).reshape(J, m)
    return SolveResult(
        start,
        start + scenario.real_times,
        int(solver.value(makespan)),
        solver.best_objective_bound,
        name,
        solver.wall_time,
    )


def replan(
    env: VecEnv,
    previous: np.ndarray | None = None,
    deterministic_limit: float = 2.0,
    workers: int = 1,
    seed: int = 0,
) -> tuple[np.ndarray | None, str, str]:
    """Plan the unfinished work of a single-episode env using only what is known at time t.

    Started operations are fixed. Committed but not started operations keep their machine order
    (the env cannot undo a commitment) but may move in time. Unarrived jobs and future breakdowns
    are unknown; a machine that is down is blocked until its revealed repair time. Durations are
    nominal unless already revealed.

    The objective is lexicographic: minimum makespan, then minimum sum of job completion times,
    solved in two stages. The second stage gets whatever is left of `deterministic_limit` and keeps
    the makespan of the first, so it can only break ties.

    Returns planned starts (J, m) (INF for jobs that have not arrived), or None, the status of the
    makespan stage and the status of the tie-break stage (SKIPPED if it did not run).
    """
    m, N, t = env.m, env.N, int(env.t[0])
    present = np.repeat(env.release[0] <= t, m)
    committed, revealed = env.committed[0], env.revealed[0]
    mach, env_start, env_end = env.mach[0], env.start[0], env.end[0]
    down_until = env.down_until[0]
    duration = np.where(revealed, env.p_real[0], env.p_nom[0])
    started = committed & (env_start <= t)

    horizon = int(max(t, down_until.max(), env_end[committed].max(initial=0)))
    horizon += int(duration[present].sum())

    model = cp_model.CpModel()
    start: list = [None] * N
    end: list = [None] * N
    per_machine: list[list] = [[] for _ in range(m)]
    for o in np.flatnonzero(present):
        machine = int(mach[o])
        if started[o]:
            start[o], end[o] = int(env_start[o]), int(env_end[o])
            if end[o] > t:
                per_machine[machine].append(
                    model.new_fixed_size_interval_var(start[o], end[o] - start[o], f"i{o}")
                )
        else:
            lo = int(max(t, down_until[machine]))
            start[o] = model.new_int_var(lo, horizon, f"s{o}")
            end[o] = start[o] + int(duration[o])
            per_machine[machine].append(
                model.new_fixed_size_interval_var(start[o], int(duration[o]), f"i{o}")
            )
            if previous is not None and previous.ravel()[o] < INF:
                model.add_hint(start[o], int(np.clip(previous.ravel()[o], lo, horizon)))
    makespan = model.new_int_var(0, horizon, "makespan")
    for o in np.flatnonzero(present):
        if o % m and not started[o]:
            model.add(start[o] >= end[o - 1])
        if o % m == m - 1:
            model.add(makespan >= end[o])
    for machine in range(m):
        model.add_no_overlap(per_machine[machine])
        sequence = env.seq[0, machine, : env.seq_len[0, machine]]
        for a, b in zip(sequence[:-1], sequence[1:]):
            if not started[b]:
                model.add(start[b] >= end[a])
    model.minimize(makespan)

    solver = _solver(deterministic_limit, workers, seed, deterministic=True)
    status = solver.solve(model)
    name = solver.status_name(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name, "SKIPPED"

    free = [o for o in np.flatnonzero(present) if not started[o]]
    values = {o: solver.value(start[o]) for o in free}
    tie_name = "SKIPPED"
    remaining = deterministic_limit - solver.response_proto.deterministic_time
    if remaining > 0:
        completions = [end[o] for o in np.flatnonzero(present) if o % m == m - 1]
        first_total = sum(solver.value(c) for c in completions)
        best = solver.value(makespan)
        model.clear_hints()
        for o in free:
            model.add_hint(start[o], values[o])
        model.add_hint(makespan, best)
        model.add(makespan <= best)
        model.minimize(sum(completions))
        second = _solver(remaining, workers, seed, deterministic=True)
        status2 = second.solve(model)
        tie_name = second.status_name(status2)
        if status2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            if second.value(sum(completions)) <= first_total:
                values = {o: second.value(start[o]) for o in free}

    plan = np.full(N, INF, np.int64)
    for o in np.flatnonzero(present):
        plan[o] = start[o] if started[o] else values[o]
    return plan.reshape(env.J, m), name, tie_name


@dataclass
class ReactiveStats:
    solves: int = 0
    failed_solves: int = 0  # no solution within the limit: the previous plan was kept
    unproven_solves: int = 0  # makespan stage stopped by the limit, solution not proven optimal
    unproven_ties: int = 0  # tie-break stage not run or not proven optimal


def run_reactive(
    scenario: Scenario,
    deterministic_limit: float = 2.0,
    period: int | None = None,
    workers: int = 1,
    seed: int = 0,
) -> tuple[VecEnv, ReactiveStats]:
    """Re-solve at every breakdown or arrival and at least every `period` time units.

    `period` defaults to the mean nominal processing time of the initial jobs. Events are picked up
    at the next decision point, which is the first moment they can change an action.
    """
    if period is None:
        period = max(1, round(float(scenario.times[: scenario.n_initial].mean())))
    env = VecEnv()
    obs = env.reset([scenario])
    stats = ReactiveStats()
    plan, last_solve, last_down, last_jobs = None, 0, None, 0
    done = bool(env.done[0])
    while not done:
        t = int(env.t[0])
        jobs = int((env.release[0] <= t).sum())
        down = env.down_until[0]
        if (
            plan is None
            or t - last_solve >= period
            or jobs != last_jobs
            or not np.array_equal(down, last_down)
        ):
            new_plan, status, tie_status = replan(env, plan, deterministic_limit, workers, seed)
            stats.solves += 1
            stats.unproven_solves += status == "FEASIBLE"
            stats.unproven_ties += new_plan is not None and tie_status != "OPTIMAL"
            if new_plan is None:
                stats.failed_solves += 1
                if plan is None:
                    plan = np.full((env.J, env.m), INF, np.int64)
            else:
                plan = new_plan
            last_solve, last_jobs, last_down = t, jobs, down.copy()
        obs, _, finished = env.step(np.array([plan_action(plan, env, obs["mask"])]))
        done = bool(finished[0])
    return env, stats
