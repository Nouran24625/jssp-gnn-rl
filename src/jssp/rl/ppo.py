"""Masked PPO on the vectorised env (PLAN.md section 6).

One iteration = one batch of B complete episodes (B scenarios run in a VecEnv in lock-step), then
`epochs` passes of clipped-PPO minibatch updates over all their transitions. gamma = 1 by default,
advantages from GAE(lambda), normalised per minibatch. Every action is drawn from a categorical over
the candidate operations only: non-candidates have logit MASKED_LOGIT, so their probability is
exactly 0 in float32 and they can never be sampled.

The policy is any nn.Module mapping an observation dict of tensors to (masked logits (B,N), values (B,)).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn

from ..dynamics import Scenario
from ..env import VecEnv

OBS_KEYS = ("x", "present", "mask", "jpred", "mpred", "time")


@dataclass
class PPOConfig:
    lr: float = 3e-4
    lr_schedule: str = "constant"  # constant | linear (decays to lr_final_frac * lr)
    lr_final_frac: float = 0.0
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 1024  # transitions per gradient step
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    gamma: float = 1.0
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5
    normalize_adv: bool = True
    reward: str = "dense"  # dense (lower-bound decrease) | sparse (terminal -C_max / S; ablation)

    @classmethod
    def from_dict(cls, d: dict) -> "PPOConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown PPO settings: {sorted(unknown)}")
        return cls(**d)


def obs_to_torch(obs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    out = {k: torch.from_numpy(np.ascontiguousarray(obs[k])) for k in OBS_KEYS}
    out["x"] = out["x"].float()
    return {k: v.to(device, non_blocking=True) for k, v in out.items()}


def entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    return -(torch.where(mask, logp.exp() * logp, torch.zeros_like(logp))).sum(-1)


def select_actions(logits: torch.Tensor, mask: torch.Tensor, greedy: bool,
                   generator: torch.Generator | None = None) -> torch.Tensor:
    """Greedy argmax or a sample, restricted to the mask (rows with an empty mask return 0)."""
    logits = logits.masked_fill(~mask, float("-inf"))
    empty = ~mask.any(-1)
    logits[empty] = 0.0
    if greedy:
        return logits.argmax(-1)
    # Sampled on the CPU so that a CPU generator makes runs repeatable on every device.
    probs = torch.softmax(logits.float(), -1).cpu()
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1).to(logits.device)


@dataclass
class Rollout:
    obs: dict[str, torch.Tensor]  # each (T, B, ...)
    actions: torch.Tensor  # (T, B)
    logp: torch.Tensor  # (T, B)
    values: torch.Tensor  # (T, B)
    rewards: torch.Tensor  # (T, B)
    alive: torch.Tensor  # (T, B) bool: the episode had not ended before this step
    makespan: np.ndarray  # (B,)
    transitions: int


@torch.no_grad()
def collect(policy: nn.Module, scenarios: Sequence[Scenario], device: torch.device,
            generator: torch.Generator | None = None, reward_kind: str = "dense") -> Rollout:
    """Run B complete episodes, sampling from the policy."""
    if reward_kind not in ("dense", "sparse"):
        raise ValueError(f"unknown reward {reward_kind!r}")
    env = VecEnv()
    obs = env.reset(scenarios)
    done = env.done.copy()
    steps: list[dict] = []
    policy.eval()
    while not done.all():
        o = obs_to_torch(obs, device)
        logits, value = policy(o)
        action = select_actions(logits, o["mask"], greedy=False, generator=generator)
        logp = torch.log_softmax(logits, -1).gather(1, action[:, None]).squeeze(1)
        alive = torch.from_numpy(~done)
        obs, reward, done = env.step(action.cpu().numpy())
        steps.append({**o, "actions": action, "logp": logp, "values": value,
                      "rewards": torch.from_numpy(reward).float(), "alive": alive})
    stack = {k: torch.stack([s[k].to(device) for s in steps]) for k in steps[0]}
    if reward_kind == "sparse":  # one reward, at each episode's last decision
        alive = stack["alive"]
        last = alive.sum(0) - 1
        scale = torch.tensor([s.scale for s in scenarios], dtype=torch.float32, device=device)
        final = torch.from_numpy(env.makespan()).float().to(device)
        stack["rewards"] = torch.zeros_like(stack["rewards"])
        columns = torch.arange(len(scenarios), device=device)
        ran = last >= 0
        stack["rewards"][last[ran], columns[ran]] = -(final / scale)[ran]
    return Rollout(
        obs={k: stack[k] for k in OBS_KEYS}, actions=stack["actions"], logp=stack["logp"],
        values=stack["values"], rewards=stack["rewards"], alive=stack["alive"],
        makespan=env.makespan(), transitions=int(stack["alive"].sum()),
    )


def gae(rewards: torch.Tensor, values: torch.Tensor, alive: torch.Tensor, gamma: float,
        lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantages and returns for complete episodes (value after the last step is 0)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        next_alive = alive[t + 1].float() if t + 1 < T else torch.zeros_like(last)
        next_value = values[t + 1] * next_alive if t + 1 < T else torch.zeros_like(last)
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * next_alive * last
        adv[t] = last * alive[t].float()
    return adv, adv + values


def update(policy: nn.Module, optimizer: torch.optim.Optimizer, ro: Rollout, cfg: PPOConfig,
           generator: torch.Generator | None = None) -> dict[str, float]:
    adv, returns = gae(ro.rewards, ro.values, ro.alive, cfg.gamma, cfg.gae_lambda)
    keep = ro.alive.reshape(-1)
    flat = {k: v.reshape(-1, *v.shape[2:])[keep] for k, v in ro.obs.items()}
    actions = ro.actions.reshape(-1)[keep]
    old_logp = ro.logp.reshape(-1)[keep]
    adv, returns = adv.reshape(-1)[keep], returns.reshape(-1)[keep]
    n = actions.shape[0]

    policy.train()
    stats: dict[str, list[float]] = {k: [] for k in
                                     ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
    for _ in range(cfg.epochs):
        order = torch.randperm(n, generator=generator).to(actions.device)
        for i in range(0, n, cfg.minibatch_size):
            idx = order[i : i + cfg.minibatch_size]
            obs = {k: v[idx] for k, v in flat.items()}
            logits, value = policy(obs)
            logp_all = torch.log_softmax(logits, -1)
            logp = logp_all.gather(1, actions[idx, None]).squeeze(1)
            a = adv[idx]
            if cfg.normalize_adv and a.numel() > 1:
                a = (a - a.mean()) / (a.std() + 1e-8)
            ratio = torch.exp(logp - old_logp[idx])
            pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
            v_loss = 0.5 * (value - returns[idx]).pow(2).mean()
            ent = entropy(logits, obs["mask"]).mean()
            loss = pg + cfg.vf_coef * v_loss - cfg.ent_coef * ent

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                log_ratio = logp - old_logp[idx]
                stats["approx_kl"].append(float(((ratio - 1) - log_ratio).mean()))
                stats["clip_frac"].append(float(((ratio - 1).abs() > cfg.clip).float().mean()))
            stats["policy_loss"].append(float(pg.detach()))
            stats["value_loss"].append(float(v_loss.detach()))
            stats["entropy"].append(float(ent.detach()))
    return {k: float(np.mean(v)) for k, v in stats.items()}


def lr_lambda(cfg: PPOConfig, total_iterations: int):
    if cfg.lr_schedule == "constant":
        return lambda it: 1.0
    if cfg.lr_schedule == "linear":
        return lambda it: 1.0 - (1.0 - cfg.lr_final_frac) * min(it / max(total_iterations, 1), 1.0)
    raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")


@torch.no_grad()
def run_policy(policy: nn.Module, scenarios: Sequence[Scenario], device: torch.device,
               greedy: bool = True, generator: torch.Generator | None = None) -> VecEnv:
    """Dispatch a batch to completion with the policy; returns the finished env."""
    policy.eval()
    env = VecEnv()
    obs = env.reset(scenarios)
    done = env.done.copy()
    while not done.all():
        o = obs_to_torch(obs, device)
        logits, _ = policy(o)
        action = select_actions(logits, o["mask"], greedy, generator)
        obs, _, done = env.step(action.cpu().numpy())
    return env
