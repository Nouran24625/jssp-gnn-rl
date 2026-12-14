"""Policy networks. `build_model(cfg)` picks one from `cfg["type"]`: gnn (default) or mlp."""
from __future__ import annotations


def build_model(cfg: dict):
    kind = cfg.get("type", "gnn")
    if kind == "gnn":
        from .gnn import GraphActorCritic

        return GraphActorCritic(layers=cfg.get("layers", 2), hidden=cfg.get("hidden", 64),
                                conv=cfg.get("conv", "gin"), heads=cfg.get("heads", 4))
    if kind == "mlp":
        from .mlp import CandidateMLPActorCritic

        return CandidateMLPActorCritic(hidden=cfg.get("hidden", 64))
    raise ValueError(f"unknown model type {kind!r}")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
