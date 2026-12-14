"""Pure-JAX rollout reset wrapper fixing truncation bootstrapping, PRNG keys, and DDP curricula."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

PRESERVE = "AutoResetWrapper_preserve_info"
RESET_RNG_KEY = "RolloutReset_rng"
STEPS_KEY = "RolloutReset_steps"
DONE_COUNT_KEY = "RolloutReset_done_count"

# Guard against int32 overflow in microdux's `experience = elapsed * self._envs`.
MAX_SAFE_EXPERIENCE = 2_000_000_000


class StepTransition(NamedTuple):
    """Per-step outputs emitted before auto-reset overwrites terminal observations."""

    obs: jax.Array
    privileged_obs: jax.Array
    terminal_privileged_obs: jax.Array
    reward: jax.Array
    done: jax.Array
    truncation: jax.Array


def validate_legacy_rng(rng: jax.Array, num_envs: int) -> None:
    """Enforce legacy uint32 (num_envs, 2) PRNGKey arrays (reject typed JAX keys)."""
    try:
        is_typed = bool(jax.dtypes.issubdtype(rng.dtype, jax.dtypes.prng_key))
    except TypeError:
        is_typed = False
    if is_typed:
        raise TypeError(
            f"Typed JAX PRNG key ({rng.dtype}) is unsupported across TorchTPU jax_op "
            "and microdux wrappers; pass legacy uint32 (num_envs, 2) PRNGKey arrays."
        )
    if rng.dtype != jnp.uint32:
        raise TypeError(f"Expected uint32 PRNGKey array, got dtype={rng.dtype}.")
    if rng.shape != (num_envs, 2):
        raise ValueError(f"Expected PRNGKey shape ({num_envs}, 2), got {rng.shape}.")


def make_legacy_rngs(seed: int, num_envs: int) -> jax.Array:
    """Create legacy uint32 (num_envs, 2) PRNGKeys deterministically via threefry2x32."""
    root = jax.random.PRNGKey(seed)
    return jax.random.split(root, num_envs).astype(jnp.uint32)


def _split_batch_legacy(rngs: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Split a (num_envs, 2) uint32 key batch into two (num_envs, 2) uint32 batches."""
    split = jax.vmap(jax.random.split)(rngs)  # (num_envs, 2, 2)
    return split[:, 0], split[:, 1]


def _set_preserve_experience(preserved: Any, elapsed: jax.Array) -> Any:
    if hasattr(preserved, "experience") and hasattr(preserved, "replace"):
        return preserved.replace(experience=elapsed)
    return elapsed


def _get_preserve_experience(preserved: Any) -> jax.Array:
    if hasattr(preserved, "experience"):
        return preserved.experience
    return preserved


class RolloutResetWrapper:
    """Batched MJX wrapper preserving terminal privileged_obs, true truncation, and DDP curricula."""

    def __init__(
        self,
        env: Any,
        *,
        num_envs: int,
        episode_length: int,
        global_num_envs: int | None = None,
    ) -> None:
        self.env = env
        self.num_envs = int(num_envs)
        self.episode_length = int(episode_length)
        self.global_num_envs = int(num_envs if global_num_envs is None else global_num_envs)
        if self.global_num_envs < self.num_envs or self.global_num_envs % self.num_envs != 0:
            raise ValueError(
                f"global_num_envs ({self.global_num_envs}) must be a multiple of num_envs ({self.num_envs})."
            )
        self.world_size = self.global_num_envs // self.num_envs
        # Clamp elapsed so `elapsed * self.num_envs` in microdux never wraps int32.
        self.max_elapsed = MAX_SAFE_EXPERIENCE // max(self.num_envs, 1)
        self._respawn = getattr(env, "respawn", None)

    def _reset_inner(self, keys: jax.Array, preserved: Any | None = None) -> Any:
        reset_state = jax.vmap(self.env.reset)(keys)
        if self._respawn is not None and preserved is not None:
            fresh = jax.vmap(self._respawn)(reset_state, preserved, keys)
            info = dict(reset_state.info)
            info.update(fresh.info)
            reset_state = reset_state.replace(data=fresh.data, obs=fresh.obs, info=info)
        return reset_state

    def reset(
        self,
        rngs: jax.Array,
        *,
        initial_elapsed: int | jax.Array = 0,
    ) -> Any:
        validate_legacy_rng(rngs, self.num_envs)
        next_rngs, init_keys = _split_batch_legacy(rngs)
        state = self._reset_inner(init_keys)
        info = dict(state.info)
        elapsed_clamped = jnp.minimum(
            jnp.asarray(initial_elapsed, dtype=jnp.int32),
            jnp.asarray(self.max_elapsed, dtype=jnp.int32),
        )
        elapsed_vec = jnp.broadcast_to(elapsed_clamped, (self.num_envs,))
        if PRESERVE in info:
            info[PRESERVE] = _set_preserve_experience(info[PRESERVE], elapsed_vec)
        info[RESET_RNG_KEY] = next_rngs
        info[STEPS_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        info[DONE_COUNT_KEY] = jnp.zeros((self.num_envs,), dtype=jnp.int32)
        return state.replace(info=info)

    def step(self, state: Any, actions: jax.Array) -> tuple[Any, StepTransition]:
        prev_obs = state.obs["state"]
        prev_priv = state.obs["privileged_state"]

        prev_info = state.info
        reset_rngs, reset_keys = _split_batch_legacy(prev_info[RESET_RNG_KEY])
        prev_steps = prev_info[STEPS_KEY]
        prev_done_count = prev_info[DONE_COUNT_KEY]

        # Strip wrapper-owned keys only if needed? microdux ignores extra info keys,
        # and keeping exact keys avoids pytree churn across step().
        stepped = jax.vmap(self.env.step)(state.replace(done=jnp.zeros_like(state.done)), actions)

        # Advance curriculum counter by world_size (env.step already added +1), clamped below int32 overflow.
        stepped_info = dict(stepped.info)
        if PRESERVE in stepped_info:
            cur_elapsed = _get_preserve_experience(stepped_info[PRESERVE])
            extra = jnp.asarray(self.world_size - 1, dtype=jnp.int32)
            clamped = jnp.minimum(
                cur_elapsed + extra,
                jnp.asarray(self.max_elapsed, dtype=jnp.int32),
            )
            stepped_info[PRESERVE] = _set_preserve_experience(stepped_info[PRESERVE], clamped)

        steps = prev_steps + 1
        terminated = stepped.done > 0
        timed_out = steps >= self.episode_length
        # True truncation: reached episode_length WITHOUT failing on that step.
        truncation = (timed_out & (~terminated)).astype(jnp.float32)
        done = (terminated | timed_out).astype(jnp.float32)

        # Capture pre-reset terminal privileged observation for exact V(s_T) bootstrapping.
        terminal_priv = stepped.obs["privileged_state"]

        # Prepare replacement reset state (passing updated PRESERVE for respawn curricula).
        reset_state = self._reset_inner(reset_keys, stepped_info.get(PRESERVE))

        def where_done(reset_leaf: Any, step_leaf: Any) -> Any:
            if not hasattr(reset_leaf, "shape") or not reset_leaf.shape:
                return step_leaf
            if reset_leaf.shape[0] != self.num_envs:
                return step_leaf
            mask = jnp.reshape(done > 0, (self.num_envs,) + (1,) * (reset_leaf.ndim - 1))
            return jnp.where(mask, reset_leaf, step_leaf)

        next_data = jax.tree_util.tree_map(where_done, reset_state.data, stepped.data)
        next_obs = jax.tree_util.tree_map(where_done, reset_state.obs, stepped.obs)

        # Merge info: inner keys reset on done; wrapper keys & PRESERVE carry forward.
        merged_info: dict[str, Any] = {}
        for k, step_val in stepped_info.items():
            if k in (PRESERVE, RESET_RNG_KEY, STEPS_KEY, DONE_COUNT_KEY):
                continue
            if k in reset_state.info:
                merged_info[k] = jax.tree_util.tree_map(where_done, reset_state.info[k], step_val)
            else:
                merged_info[k] = step_val

        if PRESERVE in stepped_info:
            merged_info[PRESERVE] = stepped_info[PRESERVE]
        merged_info[RESET_RNG_KEY] = reset_rngs
        merged_info[STEPS_KEY] = jnp.where(done > 0, jnp.zeros_like(steps), steps)
        merged_info[DONE_COUNT_KEY] = prev_done_count + (done > 0).astype(jnp.int32)

        next_state = stepped.replace(
            data=next_data,
            obs=next_obs,
            done=done,
            info=merged_info,
        )
        transition = StepTransition(
            obs=prev_obs,
            privileged_obs=prev_priv,
            terminal_privileged_obs=terminal_priv,
            reward=stepped.reward,
            done=done,
            truncation=truncation,
        )
        return next_state, transition
