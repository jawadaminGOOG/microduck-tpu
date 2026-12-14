"""End-to-end CPU smoke test against real pinned microdux@c486b89 + fused rollout scan."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import torch

from microduck_tpu.bridge.fused_rollout import (
    build_bridge_spec,
    create_microdux_env,
    make_jax_reset_fn,
    make_jax_rollout_fn,
)
from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig, assert_jax_cpu_backend
from microduck_tpu.rl.networks import Actor

jax.config.update("jax_default_matmul_precision", "highest")


def test_real_microdux_fused_rollout_smoke_cpu():
    assert_jax_cpu_backend()
    env_cfg = EnvConfig(num_envs=2, episode_length=100, impl="jax")
    bridge_cfg = BridgeConfig(unroll_length=2)
    ppo_cfg = PPOConfig()

    env = create_microdux_env(env_cfg)
    wrapper = RolloutResetWrapper(
        env, num_envs=env_cfg.num_envs, episode_length=env_cfg.episode_length
    )
    spec = build_bridge_spec(wrapper, bridge_cfg=bridge_cfg, ppo_cfg=ppo_cfg)

    assert spec.obs_dim == 61
    assert spec.priv_dim == 76
    assert spec.action_dim == 14
    assert spec.codec.num_donated > 0

    reset_fn = make_jax_reset_fn(wrapper, spec)
    rollout_fn = make_jax_rollout_fn(wrapper, spec)

    torch.manual_seed(0)
    actor = Actor(spec.obs_dim, spec.action_dim, hidden_sizes=ppo_cfg.hidden_sizes)
    actor_params_jax = [jnp.asarray(t.numpy()) for t in actor.flat_params()]
    obs_mean = jnp.zeros((spec.obs_dim,), dtype=jnp.float32)
    obs_std = jnp.ones((spec.obs_dim,), dtype=jnp.float32)

    env_rngs = make_legacy_rngs(0, env_cfg.num_envs)
    actor_rngs = make_legacy_rngs(100, env_cfg.num_envs)

    leaves = reset_fn(env_rngs, jnp.asarray(0, dtype=jnp.int32))
    assert len(leaves) == spec.codec.num_donated
    assert all(leaf.size > 0 for leaf in leaves)

    out = rollout_fn(leaves, actor_params_jax, obs_mean, obs_std, actor_rngs)
    next_leaves, next_rngs, obs_b, priv_b, term_priv_b, act_b, logp_b, rew_b, done_b, trunc_b, final_priv = out

    assert len(next_leaves) == spec.codec.num_donated
    assert next_rngs.shape == (2, 2) and next_rngs.dtype == jnp.uint32
    assert obs_b.shape == (2, 2, 61)
    assert priv_b.shape == (2, 2, 76)
    assert term_priv_b.shape == (2, 2, 76)
    assert act_b.shape == (2, 2, 14)
    assert logp_b.shape == (2, 2)
    assert rew_b.shape == (2, 2)
    assert done_b.shape == (2, 2)
    assert trunc_b.shape == (2, 2)
    assert final_priv.shape == (2, 76)

    for name, arr in [
        ("obs", obs_b),
        ("priv", priv_b),
        ("term_priv", term_priv_b),
        ("act", act_b),
        ("logp", logp_b),
        ("rew", rew_b),
        ("final_priv", final_priv),
    ]:
        assert np.isfinite(np.asarray(arr)).all(), f"Non-finite values in {name}"
