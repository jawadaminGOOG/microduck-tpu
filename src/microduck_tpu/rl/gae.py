"""Exact GAE with pre-reset truncation bootstrapping and adaptive-KL learning-rate control."""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    truncations: torch.Tensor,
    terminal_values: torch.Tensor,
    final_value: torch.Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns with exact time-limit truncation bootstrapping.

    Args:
        rewards: (T, N) float32 step rewards.
        values: (T, N) float32 critic values V(s_t) before stepping.
        dones: (T, N) float32 episode-end flags (1.0 if terminated OR truncated, else 0.0).
        truncations: (T, N) float32 true timeout flags (1.0 iff timed out AND NOT terminated).
        terminal_values: (T, N) float32 critic values V(s_{t+1}^raw) evaluated on pre-reset
            terminal_privileged_obs (used for exact V(s_T) bootstrapping when truncations == 1).
        final_value: (N,) float32 critic value V(s_T) for the state after step T-1.
        gamma: discount factor.
        gae_lambda: GAE lambda parameter.

    Returns:
        (advantages, returns), each of shape (T, N) float32.
    """
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(final_value)

    for t in reversed(range(num_steps)):
        next_non_terminal = 1.0 - dones[t]
        next_step_value = final_value if t == num_steps - 1 else values[t + 1]
        # Non-done steps use V(s_{t+1}); true truncations bootstrap from pre-reset V(s_T);
        # true terminations (falls/NaNs) bootstrap from 0.
        bootstrap_value = torch.where(
            dones[t] > 0.0,
            truncations[t] * terminal_values[t],
            next_step_value,
        )
        delta = rewards[t] + gamma * bootstrap_value - values[t]
        # Never leak GAE advantage across episode boundaries (neither fall nor timeout).
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


def update_adaptive_kl_lr(
    current_lr: float,
    approx_kl: float,
    *,
    desired_kl: float = 0.01,
    min_lr: float = 1e-5,
    max_lr: float = 1e-2,
    factor: float = 1.5,
) -> float:
    """Standard rsl_rl / Brax adaptive-KL learning rate rule."""
    if approx_kl > desired_kl * 2.0:
        return max(min_lr, current_lr / factor)
    if approx_kl < desired_kl / 2.0 and approx_kl > 0.0:
        return min(max_lr, current_lr * factor)
    return current_lr
