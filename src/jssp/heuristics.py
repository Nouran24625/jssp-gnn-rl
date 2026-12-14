"""Non-delay priority dispatching rules. The env does the placement.

As in textbook dispatching, a rule only chooses among the candidates that can start earliest (no
machine is kept idle to wait for a preferred operation). Without that restriction SPT, for example,
would pick a short operation that cannot start until much later.

A rule scores every node of the batch; the highest-scoring eligible candidate wins and ties go to the
lowest job id (candidates are ordered by job). Rules use only what is known at time t: nominal
durations of uncommitted operations, release times and due dates of jobs that have arrived.

    FIFO   earliest time the job's next operation became ready (waited longest)
    SPT    shortest processing time
    LPT    longest processing time
    MWKR   most work remaining in the job (including this operation)
    MOPNR  most operations remaining
    CR     smallest critical ratio (due date - t) / work remaining
    Random uniform among candidates
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .dynamics import Scenario
from .env import INF, VecEnv

RULES = ("FIFO", "SPT", "LPT", "MWKR", "MOPNR", "CR", "Random")


def scores(rule: str, env: VecEnv, rng: np.random.Generator | None = None) -> np.ndarray:
    """Priority of every node, shape (B, N); only entries of candidates are meaningful."""
    B, J, m, N = env.B, env.J, env.m, env.N
    if rule == "Random":
        if rng is None:
            raise ValueError("Random needs a generator")
        return rng.random((B, N))
    if rule == "SPT":
        return -env.p_nom.astype(np.float64)
    if rule == "LPT":
        return env.p_nom.astype(np.float64)
    if rule == "FIFO":
        # Ready time of a job's next operation: end of the previous one, or the job's release.
        release = np.repeat(env.release, m, axis=1)
        previous = np.concatenate([env.end, np.zeros((B, 1), np.int64)], axis=1)[:, env.jpred]
        first = np.arange(N) % m == 0
        return -np.where(first, release, previous).astype(np.float64)

    remaining_ops = np.repeat(m - env.next_k, m, axis=1)
    if rule == "MOPNR":
        return remaining_ops.astype(np.float64)
    work = np.where(env.committed, 0, env.p_nom).reshape(B, J, m).sum(axis=2)
    work = np.repeat(work, m, axis=1)
    if rule == "MWKR":
        return work.astype(np.float64)
    if rule == "CR":
        slack = np.repeat(env.due, m, axis=1) - env.t[:, None]
        return -slack / np.maximum(work, 1)
    raise ValueError(f"unknown rule {rule!r}")


def select(rule: str, env: VecEnv, mask: np.ndarray, rng=None) -> np.ndarray:
    """One action per episode (0 for finished episodes, where the env ignores it)."""
    starts = np.where(mask, env.candidate_starts(), INF)
    earliest = mask & (starts == starts.min(axis=1, keepdims=True))
    return np.where(earliest, scores(rule, env, rng), -np.inf).argmax(axis=1)


def run_rule(rule: str, scenarios: Sequence[Scenario], seed: int = 0) -> VecEnv:
    """Dispatch a whole batch to completion and return the finished env."""
    env = VecEnv()
    obs = env.reset(scenarios)
    rng = np.random.default_rng(seed) if rule == "Random" else None
    done = env.done.copy()
    while not done.all():
        obs, _, done = env.step(select(rule, env, obs["mask"], rng))
    return env
