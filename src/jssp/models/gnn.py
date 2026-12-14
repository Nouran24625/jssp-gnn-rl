"""GNN actor-critic on the disjunctive graph (PLAN.md sections 1 and 5).

The graph of an observation has, per node, at most four neighbours: its job predecessor and
successor (conjunctive edges) and its machine predecessor and successor (disjunctive edges, present
only once the operations are ordered). Message passing therefore works on a dense neighbour index
of shape (B, N, 4) built from `jpred` and `mpred`; no sparse library is needed, and a batch of padded
graphs is processed with plain tensor ops on any device.

Encoder: a 2-layer node MLP, then K message-passing layers (K = 0 allowed: node MLP + mean pool).
  * GIN:  h' = MLP((1 + eps) h + sum_r W_r * h_{nbr_r}), one weight per relation (job pred/succ,
          machine pred/succ), so conjunctive and disjunctive edges, and their directions, have
          separate weights. Neighbours that do not exist contribute zero.
  * GATv2 (ablation): attention over {self} + the existing neighbours, with a learned embedding of
          the relation type, `heads` heads, followed by a feed-forward layer.
The graph embedding h_G is the mean of the present nodes' embeddings.
Actor: MLP([h_o || h_G]) -> one logit per node; non-candidates get MASKED_LOGIT. Critic: MLP(h_G).
"""
from __future__ import annotations

import torch
from torch import nn

from ..env import N_FEATURES

MASKED_LOGIT = -1e9  # finite, so log-softmax and entropy stay NaN-free
N_REL = 4  # job pred, job succ, machine pred, machine succ


def neighbours(jpred: torch.Tensor, mpred: torch.Tensor) -> torch.Tensor:
    """(B, N, 4) neighbour ids; N (one past the last node) where there is none."""
    B, N = jpred.shape
    ids = torch.arange(N, device=jpred.device).expand(B, N)

    def pred_and_succ(pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.where(pred >= 0, pred, N)
        succ = torch.full((B, N + 1), N, dtype=torch.long, device=pred.device)
        succ.scatter_(1, p, ids)  # chains: each node has at most one successor
        return p, succ[:, :N]

    jp, js = pred_and_succ(jpred)
    mp, ms = pred_and_succ(mpred)
    return torch.stack([jp, js, mp, ms], dim=2)


def gather_nodes(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """h (B, N, H), idx (B, N, R) with N meaning 'none' -> (B, N, R, H), zeros for 'none'."""
    B, N, H = h.shape
    padded = torch.cat([h, h.new_zeros(B, 1, H)], dim=1)
    flat = idx.reshape(B, -1, 1).expand(-1, -1, H)
    return padded.gather(1, flat).reshape(B, N, idx.shape[2], H)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GINLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.rel = nn.Linear(N_REL * hidden, hidden, bias=False)
        self.mlp = mlp([hidden, hidden, hidden])

    def forward(self, h: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        msg = gather_nodes(h, nbr).flatten(2)  # (B, N, 4H), relation-major
        return torch.relu(self.mlp((1 + self.eps) * h + self.rel(msg)))


class GATv2Layer(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads, self.dim = heads, hidden // heads
        self.w_src = nn.Linear(hidden, hidden)
        self.w_dst = nn.Linear(hidden, hidden, bias=False)
        self.rel = nn.Embedding(N_REL + 1, hidden)  # + self-loop
        self.att = nn.Parameter(torch.randn(heads, self.dim) / self.dim**0.5)
        self.ff = mlp([hidden, hidden, hidden])

    def forward(self, h: torch.Tensor, nbr: torch.Tensor) -> torch.Tensor:
        B, N, H = h.shape
        src = self.w_src(h)
        nb = torch.cat([src[:, :, None], gather_nodes(src, nbr)], dim=2)  # (B, N, 5, H)
        valid = torch.cat([torch.ones_like(nbr[..., :1], dtype=torch.bool), nbr < N], dim=2)
        e = nb + self.w_dst(h)[:, :, None] + self.rel.weight
        e = nn.functional.leaky_relu(e, 0.2).view(B, N, N_REL + 1, self.heads, self.dim)
        score = (e * self.att).sum(-1).masked_fill(~valid[..., None], float("-inf"))
        alpha = torch.softmax(score, dim=2)  # self is always valid: no NaN
        out = (alpha[..., None] * nb.view(B, N, N_REL + 1, self.heads, self.dim)).sum(2)
        out = torch.relu(out.reshape(B, N, H))
        return torch.relu(self.ff(out)) + out


class GraphActorCritic(nn.Module):
    """Input: a dict of tensors x (B,N,F), present, mask (B,N) bool, jpred, mpred (B,N) long."""

    def __init__(self, layers: int = 2, hidden: int = 64, conv: str = "gin", heads: int = 4,
                 in_features: int = N_FEATURES):
        super().__init__()
        self.encoder_in = mlp([in_features, hidden, hidden])
        if conv == "gin":
            convs = [GINLayer(hidden) for _ in range(layers)]
        elif conv == "gat":
            convs = [GATv2Layer(hidden, heads) for _ in range(layers)]
        else:
            raise ValueError(f"unknown conv {conv!r}")
        self.convs = nn.ModuleList(convs)
        self.actor = mlp([2 * hidden, hidden, hidden, 1])
        self.critic = mlp([hidden, hidden, hidden, 1])

    def encode(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        present = obs["present"][..., None].to(obs["x"].dtype)
        h = torch.relu(self.encoder_in(obs["x"])) * present
        if self.convs:
            nbr = neighbours(obs["jpred"], obs["mpred"])
            for conv in self.convs:
                h = conv(h, nbr) * present
        h_graph = h.sum(1) / present.sum(1).clamp(min=1)
        return h, h_graph

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked logits (B, N) and state values (B,)."""
        h, h_graph = self.encode(obs)
        pair = torch.cat([h, h_graph[:, None].expand_as(h)], dim=2)
        logits = self.actor(pair).squeeze(-1)
        logits = logits.masked_fill(~obs["mask"], MASKED_LOGIT)
        return logits, self.critic(h_graph).squeeze(-1)


def build_model(cfg: dict) -> GraphActorCritic:
    return GraphActorCritic(
        layers=cfg.get("layers", 2), hidden=cfg.get("hidden", 64), conv=cfg.get("conv", "gin"),
        heads=cfg.get("heads", 4),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
