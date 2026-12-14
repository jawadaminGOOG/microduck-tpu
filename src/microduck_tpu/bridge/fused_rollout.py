"""Fused 24-step MJX rollout builder for pure-JAX reference and TorchTPU jax_op."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from microduck_tpu.bridge.actor_jax import (
    sample_action_and_log_prob_jax,
    validate_actor_param_shapes,
)
from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, validate_legacy_rng
from microduck_tpu.bridge.state_codec import StateCodec
from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig


class RolloutBatch(NamedTuple):
    """Stacked trajectory batch returned by one fused unroll_length-step scan."""

    obs: Any  # (T, N, obs_dim)
    priv_obs: Any  # (T, N, priv_dim)
    terminal_priv_obs: Any  # (T, N, priv_dim)
    actions: Any  # (T, N, action_dim)
    log_probs: Any  # (T, N)
    rewards: Any  # (T, N)
    dones: Any  # (T, N)
    truncations: Any  # (T, N)
    final_priv_obs: Any  # (N, priv_dim)


@dataclass(frozen=True)
class BridgeSpec:
    """Static dimensions and StateCodec describing a bound MJX environment."""

    num_envs: int
    unroll_length: int
    obs_dim: int
    priv_dim: int
    action_dim: int
    hidden_sizes: tuple[int, ...]
    obs_norm_eps: float
    std_min: float
    codec: StateCodec


def build_bridge_spec(
    wrapper: RolloutResetWrapper,
    *,
    bridge_cfg: BridgeConfig,
    ppo_cfg: PPOConfig,
) -> BridgeSpec:
    """Inspect a sample reset state (on CPU in Hybrid mode) to freeze static shapes & StateCodec."""
    sample_rngs = jnp.zeros((wrapper.num_envs, 2), dtype=jnp.uint32)
    sample_state = jax.eval_shape(wrapper.reset, sample_rngs)
    codec = StateCodec.from_sample(sample_state)
    obs_dim = int(sample_state.obs["state"].shape[-1])
    priv_dim = int(sample_state.obs["privileged_state"].shape[-1])
    action_dim = int(wrapper.env.action_size)
    return BridgeSpec(
        num_envs=wrapper.num_envs,
        unroll_length=bridge_cfg.unroll_length,
        obs_dim=obs_dim,
        priv_dim=priv_dim,
        action_dim=action_dim,
        hidden_sizes=ppo_cfg.hidden_sizes,
        obs_norm_eps=ppo_cfg.obs_norm_eps,
        std_min=ppo_cfg.std_min,
        codec=codec,
    )


def make_jax_reset_fn(
    wrapper: RolloutResetWrapper,
    spec: BridgeSpec,
) -> Callable[[jax.Array, jax.Array], list[jax.Array]]:
    """Pure-JAX reset function returning non-empty donated state leaves."""

    def reset_fn(env_rngs: jax.Array, initial_elapsed: jax.Array) -> list[jax.Array]:
        validate_legacy_rng(env_rngs, spec.num_envs)
        state = wrapper.reset(env_rngs, initial_elapsed=initial_elapsed)
        return spec.codec.flatten_jax(state)

    return reset_fn


def make_jax_rollout_fn(
    wrapper: RolloutResetWrapper,
    spec: BridgeSpec,
) -> Callable[
    [list[jax.Array], list[jax.Array], jax.Array, jax.Array, jax.Array],
    tuple[
        list[jax.Array],
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ],
]:
    """Pure-JAX fused unroll_length-step scan matching the exact TorchTPU jax_op signature."""

    def rollout_fn(
        state_leaves: list[jax.Array],
        actor_params: list[jax.Array],
        obs_mean: jax.Array,
        obs_std: jax.Array,
        actor_rngs: jax.Array,
    ) -> tuple[
        list[jax.Array],
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        validate_legacy_rng(actor_rngs, spec.num_envs)
        validate_actor_param_shapes(
            actor_params,
            obs_dim=spec.obs_dim,
            action_dim=spec.action_dim,
            hidden_sizes=spec.hidden_sizes,
        )
        init_state = spec.codec.unflatten_jax(state_leaves)

        def scan_step(carry: tuple[Any, jax.Array], _unused: None):
            state, rngs = carry
            obs = state.obs["state"]
            actions, log_probs, next_rngs = sample_action_and_log_prob_jax(
                obs,
                actor_params,
                obs_mean,
                obs_std,
                rngs,
                obs_norm_eps=spec.obs_norm_eps,
                std_min=spec.std_min,
            )
            next_state, tr = wrapper.step(state, actions)
            out = (
                tr.obs,
                tr.privileged_obs,
                tr.terminal_privileged_obs,
                actions,
                log_probs,
                tr.reward,
                tr.done,
                tr.truncation,
            )
            return (next_state, next_rngs), out

        (final_state, final_rngs), stacked = jax.lax.scan(
            scan_step,
            (init_state, actor_rngs),
            xs=None,
            length=spec.unroll_length,
        )
        (
            obs_b,
            priv_b,
            term_priv_b,
            act_b,
            logp_b,
            rew_b,
            done_b,
            trunc_b,
        ) = stacked
        next_leaves = spec.codec.flatten_jax(final_state)
        final_priv = final_state.obs["privileged_state"]
        return (
            next_leaves,
            final_rngs,
            obs_b,
            priv_b,
            term_priv_b,
            act_b,
            logp_b,
            rew_b,
            done_b,
            trunc_b,
            final_priv,
        )

    return rollout_fn


def _np_dtype_to_torch(dtype: np.dtype):
    import torch

    mapping = {
        np.dtype(np.float32): torch.float32,
        np.dtype(np.float64): torch.float64,
        np.dtype(np.float16): torch.float16,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.int16): torch.int16,
        np.dtype(np.int8): torch.int8,
        np.dtype(np.uint8): torch.uint8,
        np.dtype(np.uint16): torch.uint16,
        np.dtype(np.uint32): torch.uint32,
        np.dtype(np.uint64): torch.uint64,
        np.dtype(np.bool_): torch.bool,
    }
    if dtype not in mapping:
        raise NotImplementedError(f"Unsupported NumPy dtype for TorchTPU bridge: {dtype}")
    return mapping[dtype]


def _check_no_symint(*args: Any) -> Any:
    """Preserve pallas.py:1760-1765 RuntimeError on torch.SymInt while inferring target device."""
    import torch

    dev: Any = "meta"
    for arg in args:
        elems = arg if isinstance(arg, (list, tuple)) else (arg,)
        for t in elems:
            if isinstance(t, torch.Tensor):
                dev = t.device
                if any(isinstance(d, torch.SymInt) for d in t.shape):
                    raise RuntimeError(
                        "Symbolic dimensions (torch.SymInt) are not supported in "
                        "microduck TorchTPU bridge ops; use static num_envs."
                    )
    return dev


def register_torch_tpu_ops(
    wrapper: RolloutResetWrapper,
    spec: BridgeSpec,
    bridge_cfg: BridgeConfig,
) -> tuple[Any, Any]:
    """Register reset_op and donated fused rollout_op with torch.tpu.pallas.jax_op.

    Caller MUST have set `jax.config.update("jax_default_matmul_precision", ...)`
    and `torch.set_float32_matmul_precision(...)` to matching modes beforehand.
    """
    import torch

    # Fail-fast precision consistency check against live JAX & PyTorch global configs.
    current_jax_prec = str(jax.config.jax_default_matmul_precision or "default")
    current_torch_prec = torch.get_float32_matmul_precision()
    from microduck_tpu.config import TORCH_TO_JAX_PRECISION

    expected_jax = TORCH_TO_JAX_PRECISION.get(current_torch_prec)
    if current_jax_prec != bridge_cfg.jax_matmul_precision:
        raise ValueError(
            f"jax_default_matmul_precision ({current_jax_prec!r}) does not match "
            f"BridgeConfig.jax_matmul_precision ({bridge_cfg.jax_matmul_precision!r})."
        )
    if expected_jax != current_jax_prec:
        raise ValueError(
            f"PyTorch float32 matmul precision ({current_torch_prec!r} -> JAX {expected_jax!r}) "
            f"does not match active JAX matmul precision ({current_jax_prec!r})."
        )

    reset_fn = make_jax_reset_fn(wrapper, spec)
    rollout_fn = make_jax_rollout_fn(wrapper, spec)

    reset_name = bridge_cfg.op_name("reset")
    rollout_name = bridge_cfg.op_name("rollout")

    reset_op = torch.tpu.pallas.jax_op(reset_name, reset_fn)
    rollout_op = torch.tpu.pallas.jax_op(
        rollout_name,
        rollout_fn,
        donate_argnums=(0,),
    )

    leaf_torch_specs = [
        (shape, _np_dtype_to_torch(dtype))
        for shape, dtype in zip(spec.codec.donated_shapes, spec.codec.donated_dtypes, strict=True)
    ]

    def fake_reset(env_rngs: torch.Tensor, initial_elapsed: torch.Tensor) -> list[torch.Tensor]:
        dev = _check_no_symint(env_rngs, initial_elapsed)
        return [torch.empty(shape, dtype=dt, device=dev) for shape, dt in leaf_torch_specs]

    def fake_rollout(
        state_leaves: list[torch.Tensor],
        actor_params: list[torch.Tensor],
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        actor_rngs: torch.Tensor,
    ):
        dev = _check_no_symint(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
        T, N = spec.unroll_length, spec.num_envs
        next_leaves = [
            torch.empty(shape, dtype=dt, device=dev) for shape, dt in leaf_torch_specs
        ]
        return (
            next_leaves,
            torch.empty((N, 2), dtype=torch.uint32, device=dev),
            torch.empty((T, N, spec.obs_dim), dtype=torch.float32, device=dev),
            torch.empty((T, N, spec.priv_dim), dtype=torch.float32, device=dev),
            torch.empty((T, N, spec.priv_dim), dtype=torch.float32, device=dev),
            torch.empty((T, N, spec.action_dim), dtype=torch.float32, device=dev),
            torch.empty((T, N), dtype=torch.float32, device=dev),
            torch.empty((T, N), dtype=torch.float32, device=dev),
            torch.empty((T, N), dtype=torch.float32, device=dev),
            torch.empty((T, N), dtype=torch.float32, device=dev),
            torch.empty((N, spec.priv_dim), dtype=torch.float32, device=dev),
        )

    reset_op.register_fake(fake_reset)
    rollout_op.register_fake(fake_rollout)
    return reset_op, rollout_op


def create_microdux_env(env_cfg: EnvConfig) -> Any:
    """Construct a stock microdux@c486b89 task without importing microdux.train.

    Explicitly configures MJX's Jacobian mode (default 'sparse') so CPU-traced
    TorchTPU exports match TPU-native MJX instead of tripping MJX's
    `jax.default_backend() == 'tpu'` AUTO heuristic (which silently picks dense
    on CPU and blows up TPU compile-time HLO temporaries at >=4096 envs).
    """
    import mujoco
    from mujoco import mjx
    from mujoco_playground._src import mjx_env
    from microdux import Velocity
    from microdux.delay import Noise
    from microdux.randomize import Spec

    if env_cfg.task != "velocity":
        raise ValueError(
            f"Slice 0-2 stock microdux loader currently supports task='velocity', got {env_cfg.task!r}."
        )
    env = Velocity(
        variant=env_cfg.variant,
        envs=env_cfg.num_envs,
        episode_length=env_cfg.episode_length,
        impl=env_cfg.impl,
        spec=None if env_cfg.nominal else Spec(),
        noise=None if env_cfg.nominal else Noise(),
    )
    if env_cfg.mjx_jacobian != "auto":
        jtype = (
            mujoco.mjtJacobian.mjJAC_DENSE
            if env_cfg.mjx_jacobian == "dense"
            else mujoco.mjtJacobian.mjJAC_SPARSE
        )
        env._mj_model.opt.jacobian = int(jtype)
        env._mjx_model = mjx.put_model(env._mj_model, impl=env._impl)
        env._template = mjx_env.make_data(
            env._mj_model,
            impl=env._impl,
            naconmax=env._nconmax * env._envs,
            njmax=env._njmax,
        )
    return env
