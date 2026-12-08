"""Continual-learning baseline utilities: Empirical Fisher EWC and Reservoir Replay Buffer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EWCRegularizer:
    """
    Standard Elastic Weight Consolidation (Kirkpatrick et al., 2017) with empirical
    diagonal Fisher Information Matrix accumulated across all mastered tasks.
    Requires zero replay data.
    """

    def __init__(self, lam: float = 400.0):
        self.lam = lam
        self.anchors: list[dict[str, torch.Tensor]] = []
        self.fishers: list[dict[str, torch.Tensor]] = []

    def consolidate(self, model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 128):
        was_training = model.training
        model.eval()
        fisher: dict[str, torch.Tensor] = {
            name: torch.zeros_like(p) for name, p in model.named_parameters() if p.requires_grad
        }
        n_total = X.size(0)
        for start in range(0, n_total, batch_size):
            bx = X[start : start + batch_size]
            by = y[start : start + batch_size]
            model.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            weight = bx.size(0) / n_total
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += weight * (p.grad.detach() ** 2)

        anchor = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }
        self.anchors.append(anchor)
        self.fishers.append(fisher)
        model.zero_grad()
        if was_training:
            model.train()

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.anchors:
            p0 = next(model.parameters())
            return torch.zeros((), device=p0.device, dtype=p0.dtype)
        total = None
        for anchor, fisher in zip(self.anchors, self.fishers):
            for name, p in model.named_parameters():
                if name in anchor and p.requires_grad:
                    term = (fisher[name] * (p - anchor[name]).pow(2)).sum()
                    total = term if total is None else total + term
        assert total is not None
        return 0.5 * self.lam * total


class ReplayBuffer:
    """Fixed per-task episodic replay buffer storing a small random subset of past samples."""

    def __init__(self, samples_per_task: int = 20):
        self.samples_per_task = samples_per_task
        self.xs: list[torch.Tensor] = []
        self.ys: list[torch.Tensor] = []

    def add_task(self, X: torch.Tensor, y: torch.Tensor, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        k = min(self.samples_per_task, X.size(0))
        idx = torch.randperm(X.size(0), generator=gen)[:k]
        self.xs.append(X[idx].detach().clone())
        self.ys.append(y[idx].detach().clone())

    def has_data(self) -> bool:
        return len(self.xs) > 0

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        all_x = torch.cat(self.xs, dim=0)
        all_y = torch.cat(self.ys, dim=0)
        if all_x.size(0) <= batch_size:
            return all_x, all_y
        idx = torch.randint(0, all_x.size(0), (batch_size,))
        return all_x[idx], all_y[idx]
