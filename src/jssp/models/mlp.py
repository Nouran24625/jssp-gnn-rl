"""MLP-PPO baseline: a per-candidate MLP with no message passing (PLAN.md section 5).

Each operation o is scored by an MLP over [x_o || g], where x_o are its own node features (which
already hold job and machine aggregates: features 4-14) and g are *fixed* global statistics of the
observation: the mean and the max of the present nodes' raw features, log(1 + number of candidates)
and t/S. Nothing is learned over the graph structure: no message passing and no learned pooling, so
any difference to GNN-PPO is the value of the graph encoder. The critic is an MLP over g.

The weights do not depend on the number of nodes, so the model runs at any instance size. Padding
nodes (not present) are excluded from the statistics, so a padded batch gives the same outputs.
Same interface as GraphActorCritic: obs dict -> (masked logits (B, N), values (B,)).
"""
from __future__ import annotations

import torch
from torch import nn

from ..env import N_FEATURES
from .gnn import MASKED_LOGIT, mlp

N_GLOBAL = 2 * N_FEATURES + 2


def global_stats(obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """(B, 2F + 2): mean and max of present nodes' features, log1p(#candidates), t/S."""
    x = obs["x"]
    present = obs["present"]
    p = present[..., None].to(x.dtype)
    count = p.sum(1).clamp(min=1)
    mean = (x * p).sum(1) / count
    big_negative = torch.finfo(x.dtype).min
    mx = x.masked_fill(~present[..., None], big_negative).amax(1)
    mx = torch.where(present.any(1, keepdim=True), mx, torch.zeros_like(mx))
    n_cand = obs["mask"].sum(1, keepdim=True).to(x.dtype)
    return torch.cat([mean, mx, torch.log1p(n_cand), obs["time"][:, None].to(x.dtype)], dim=1)


class CandidateMLPActorCritic(nn.Module):
    def __init__(self, hidden: int = 64, in_features: int = N_FEATURES):
        super().__init__()
        self.actor = mlp([in_features + N_GLOBAL, hidden, hidden, 1])
        self.critic = mlp([N_GLOBAL, hidden, hidden, 1])

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        g = global_stats(obs)
        x = obs["x"]
        pair = torch.cat([x, g[:, None].expand(-1, x.shape[1], -1)], dim=2)
        logits = self.actor(pair).squeeze(-1).masked_fill(~obs["mask"], MASKED_LOGIT)
        return logits, self.critic(g).squeeze(-1)
