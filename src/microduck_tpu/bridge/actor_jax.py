"""Pure-JAX mirror of the PyTorch asymmetric PPO actor for fused 24-step jax_op rollouts."""

from __future__ import annotations

import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp

LOG_2PI = math.log(2.0 * math.pi)


def validate_actor_param_shapes(
    actor_params: Sequence[Any],
    *,
    obs_dim: int,
    action_dim: int,
    hidden_sizes: tuple[int, ...] = (512, 256, 128),
) -> None:
    """Fail-fast check ensuring flat PyTorch/JAX actor tensors match expected MLP + std shapes."""
    expected_layers = list(zip((obs_dim, *hidden_sizes), (*hidden_sizes, action_dim), strict=True))
    expected_count = 2 * len(expected_layers) + 1  # (W_i, b_i) per linear layer + linear std vector
    if len(actor_params) != expected_count:
        raise ValueError(
            f"Expected {expected_count} flat actor tensors for hidden_sizes={hidden_sizes}, "
            f"got {len(actor_params)}."
        )
    for idx, (in_dim, out_dim) in enumerate(expected_layers):
        w = actor_params[2 * idx]
        b = actor_params[2 * idx + 1]
        # PyTorch nn.Linear weights have shape (out_dim, in_dim).
        if tuple(w.shape) != (out_dim, in_dim):
            raise ValueError(
                f"Actor layer {idx} weight shape mismatch: expected {(out_dim, in_dim)}, "
                f"got {tuple(w.shape)}."
            )
        if tuple(b.shape) != (out_dim,):
            raise ValueError(
                f"Actor layer {idx} bias shape mismatch: expected {(out_dim,)}, "
                f"got {tuple(b.shape)}."
            )
    std = actor_params[-1]
    if tuple(std.shape) != (action_dim,):
        raise ValueError(
            f"Actor std vector shape mismatch: expected {(action_dim,)}, got {tuple(std.shape)}."
        )


def normalize_obs_jax(
    obs: jax.Array,
    mean: jax.Array,
    std: jax.Array,
    *,
    eps: float = 1e-2,
) -> jax.Array:
    """Unclipped rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)."""
    return (obs - mean) / (std + eps)


def actor_mean_jax(
    obs: jax.Array,
    actor_params: Sequence[jax.Array],
    obs_mean: jax.Array,
    obs_std: jax.Array,
    *,
    obs_norm_eps: float = 1e-2,
) -> jax.Array:
    """Forward pass matching PyTorch Actor (ELU MLP on normalized obs, linear weights (out, in))."""
    x = normalize_obs_jax(obs, obs_mean, obs_std, eps=obs_norm_eps)
    num_layers = (len(actor_params) - 1) // 2
    for idx in range(num_layers):
        w = actor_params[2 * idx]
        b = actor_params[2 * idx + 1]
        x = x @ w.T + b
        if idx < num_layers - 1:
            x = jax.nn.elu(x)
    return x


def gaussian_log_prob_jax(
    actions: jax.Array,
    mean: jax.Array,
    std: jax.Array,
) -> jax.Array:
    """Exact diagonal Gaussian log-probability summed over action_dim."""
    var_term = ((actions - mean) / std) ** 2
    return -0.5 * jnp.sum(var_term + 2.0 * jnp.log(std) + LOG_2PI, axis=-1)


def sample_action_and_log_prob_jax(
    obs: jax.Array,
    actor_params: Sequence[jax.Array],
    obs_mean: jax.Array,
    obs_std: jax.Array,
    rngs: jax.Array,
    *,
    obs_norm_eps: float = 1e-2,
    std_min: float = 1e-4,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample diagonal Gaussian actions using legacy uint32 (N, 2) PRNGKeys."""
    mean = actor_mean_jax(obs, actor_params, obs_mean, obs_std, obs_norm_eps=obs_norm_eps)
    std = jnp.maximum(actor_params[-1], std_min)

    split = jax.vmap(jax.random.split)(rngs)
    next_rngs = split[:, 0]
    sample_keys = split[:, 1]

    action_dim = mean.shape[-1]
    noise = jax.vmap(lambda k: jax.random.normal(k, (action_dim,), dtype=mean.dtype))(sample_keys)
    actions = mean + noise * std
    log_probs = gaussian_log_prob_jax(actions, mean, std)
    return actions, log_probs, next_rngs
