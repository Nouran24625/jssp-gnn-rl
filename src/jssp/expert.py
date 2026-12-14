"""Expert demonstrations for the imitation baseline (PLAN.md section 5). No torch here.

An expert trajectory replays a CP-SAT schedule of a static instance through the env: at every
decision the expert action is the candidate with the smallest planned start (ties: lowest job id).
The env then places every operation no later than the plan does (proof in cpsat.py), so replaying an
optimal plan reproduces the optimal makespan; a FEASIBLE plan is reproduced at its makespan or better.

Every decision is stored as a (state, expert action) pair: the observation arrays the policy sees,
exactly as in RL, and the node id of the expert's choice.

Expert instances come from the training stream (`TrainSampler`) with its own run seed
EXPERT_STREAM, which no RL run uses (RL runs use their seed, 0-4), and val/test/gen instances of
the size are rejected, as in RL training.
"""
from __future__ import annotations

import numpy as np

from .dynamics import Scenario
from .env import VecEnv

EXPERT_STREAM = 999
PAIR_KEYS = ("x", "present", "mask", "jpred", "mpred", "time")


def plan_action(plan: np.ndarray, env: VecEnv, mask: np.ndarray, b: int = 0) -> int:
    """The candidate of episode b with the earliest planned start (ties: lowest job id)."""
    nodes = np.flatnonzero(mask[b])
    return int(nodes[np.argmin(plan.ravel()[nodes])])


def replay_pairs(scenario: Scenario, plan_start: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    """Replay a plan (start times, shape (J, m)) through the env.

    Returns the (state, action) pairs, stacked over the n*m decisions, and the replayed makespan.
    """
    env = VecEnv()
    obs = env.reset([scenario])
    steps: list[dict[str, np.ndarray]] = []
    while not env.done[0]:
        action = plan_action(plan_start, env, obs["mask"])
        steps.append({k: obs[k][0] for k in PAIR_KEYS} | {"action": np.int64(action)})
        obs, _, _ = env.step(np.array([action]))
    pairs = {k: np.stack([s[k] for s in steps]) for k in steps[0]}
    return compact(pairs), int(env.makespan()[0])


def compact(pairs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Smaller dtypes for the cache (node ids < 32768); features stay float32."""
    out = dict(pairs)
    for k in ("jpred", "mpred", "action"):
        out[k] = pairs[k].astype(np.int16)
    out["x"] = pairs["x"].astype(np.float32)
    out["time"] = pairs["time"].astype(np.float32)
    return out


def concat_pairs(parts: list[dict[str, np.ndarray]], episodes: list[int]) -> dict[str, np.ndarray]:
    """Stack the pairs of several trajectories; `episode` holds each pair's trajectory id."""
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["episode"] = np.concatenate([np.full(len(p["action"]), e, np.int32)
                                     for p, e in zip(parts, episodes)])
    return out
