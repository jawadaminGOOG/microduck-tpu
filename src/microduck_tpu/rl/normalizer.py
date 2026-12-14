"""Unclipped observation normalizer (rsl_rl formula) with Chan's parallel Welford DDP combine."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn


def chan_parallel_combine(
    count_a: torch.Tensor,
    mean_a: torch.Tensor,
    m2_a: torch.Tensor,
    count_b: torch.Tensor,
    mean_b: torch.Tensor,
    m2_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine two sets of (count, mean, M2) statistics exactly via Chan's parallel Welford formula."""
    total_count = count_a + count_b
    safe_total = torch.clamp(total_count, min=1.0)
    delta = mean_b - mean_a
    new_mean = torch.where(
        total_count > 0,
        mean_a + delta * (count_b / safe_total),
        mean_a,
    )
    new_m2 = m2_a + m2_b + (delta * delta) * (count_a * count_b / safe_total)
    return total_count, new_mean, new_m2


class RunningNormalizer(nn.Module):
    """Tracks running (mean, M2, count) and normalizes via (x - mean) / (std + eps)."""

    def __init__(self, dim: int, *, eps: float = 1e-2) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.dim = int(dim)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("m2", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("count", torch.zeros((), dtype=torch.float32))

    @property
    def std(self) -> torch.Tensor:
        var = torch.where(
            self.count > 0,
            self.m2 / torch.clamp(self.count, min=1.0),
            torch.ones_like(self.m2),
        )
        return torch.sqrt(torch.clamp(var, min=0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)

    def frozen_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached (mean, std) copies to freeze across a rollout + PPO epoch cycle."""
        return self.mean.detach().clone(), self.std.detach().clone()

    @torch.no_grad()
    def update(self, batch: torch.Tensor, *, ddp_group: dist.ProcessGroup | None = None) -> None:
        """Update running stats from a batch (..., dim), syncing across DDP ranks via Chan's formula."""
        flat = batch.reshape(-1, self.dim).to(torch.float32)
        local_count = torch.tensor(float(flat.shape[0]), dtype=torch.float32, device=flat.device)
        if flat.shape[0] > 0:
            local_mean = flat.mean(dim=0)
            diff = flat - local_mean
            local_m2 = (diff * diff).sum(dim=0)
        else:
            local_mean = torch.zeros(self.dim, dtype=torch.float32, device=flat.device)
            local_m2 = torch.zeros(self.dim, dtype=torch.float32, device=flat.device)

        if ddp_group is not None or (dist.is_available() and dist.is_initialized()):
            # Exact Chan parallel Welford across ranks:
            #   1. All-reduce total count and weighted sum -> exact global batch mean.
            #   2. All-reduce local_m2 + local_count * (local_mean - global_mean)^2 -> exact global M2.
            total_count = local_count.clone()
            weighted_sum = local_mean * local_count
            dist.all_reduce(total_count, op=dist.ReduceOp.SUM, group=ddp_group)
            dist.all_reduce(weighted_sum, op=dist.ReduceOp.SUM, group=ddp_group)
            safe_total = torch.clamp(total_count, min=1.0)
            global_mean = torch.where(total_count > 0, weighted_sum / safe_total, local_mean)
            mean_diff = local_mean - global_mean
            centered_m2 = local_m2 + local_count * (mean_diff * mean_diff)
            dist.all_reduce(centered_m2, op=dist.ReduceOp.SUM, group=ddp_group)
            batch_count, batch_mean, batch_m2 = total_count, global_mean, centered_m2
        else:
            batch_count, batch_mean, batch_m2 = local_count, local_mean, local_m2

        new_count, new_mean, new_m2 = chan_parallel_combine(
            self.count, self.mean, self.m2, batch_count, batch_mean, batch_m2
        )
        self.count.copy_(new_count)
        self.mean.copy_(new_mean)
        self.m2.copy_(new_m2)
