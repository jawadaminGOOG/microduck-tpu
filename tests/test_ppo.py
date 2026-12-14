"""Tests for GAE truncation bootstrapping, adaptive KL, Chan Welford normalizer, and RolloutResetWrapper."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from microduck_tpu.bridge.reset_wrapper import (
    DONE_COUNT_KEY,
    MAX_SAFE_EXPERIENCE,
    PRESERVE,
    RolloutResetWrapper,
    STEPS_KEY,
    make_legacy_rngs,
)
from microduck_tpu.rl.gae import compute_gae, update_adaptive_kl_lr
from microduck_tpu.rl.normalizer import RunningNormalizer, chan_parallel_combine


def test_gae_truncation_vs_termination_bootstrapping():
    # T=3, N=3:
    #   env 0: continues throughout
    #   env 1: true truncation at t=1 (must bootstrap V(s_T)=10.0, zero GAE leak from t=2)
    #   env 2: true termination (fall) at t=1 (must bootstrap 0.0, zero GAE leak from t=2)
    rewards = torch.ones((3, 3), dtype=torch.float32)
    values = torch.full((3, 3), 2.0, dtype=torch.float32)
    dones = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ]
    )
    truncations = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    terminal_values = torch.full((3, 3), 10.0, dtype=torch.float32)
    final_value = torch.full((3,), 2.0, dtype=torch.float32)

    adv, ret = compute_gae(
        rewards, values, dones, truncations, terminal_values, final_value, gamma=0.9, gae_lambda=0.5
    )

    # At t=1:
    #   env 1 (truncated): delta = 1 + 0.9 * 10 - 2 = 8.0, no leak from t=2 -> adv == 8.0
    #   env 2 (terminated): delta = 1 + 0.9 * 0 - 2 = -1.0, no leak from t=2 -> adv == -1.0
    assert torch.isclose(adv[1, 1], torch.tensor(8.0))
    assert torch.isclose(adv[1, 2], torch.tensor(-1.0))
    # Returns == advantages + values.
    assert torch.allclose(ret, adv + values)


def test_adaptive_kl_lr_schedule():
    assert update_adaptive_kl_lr(1e-3, 0.025, desired_kl=0.01) == pytest.approx(1e-3 / 1.5)
    assert update_adaptive_kl_lr(1e-3, 0.002, desired_kl=0.01) == pytest.approx(1e-3 * 1.5)
    assert update_adaptive_kl_lr(1e-3, 0.010, desired_kl=0.01) == pytest.approx(1e-3)
    # Zero KL (e.g. identical epoch-0) must not explode LR.
    assert update_adaptive_kl_lr(1e-3, 0.0, desired_kl=0.01) == pytest.approx(1e-3)


def test_chan_parallel_welford_matches_global_stats_across_shifted_splits():
    torch.manual_seed(0)
    # Two shards with wildly different sizes and shifted means!
    shard_a = torch.randn((37, 8)) * 2.0 - 5.0
    shard_b = torch.randn((113, 8)) * 0.5 + 7.5
    combined = torch.cat([shard_a, shard_b], dim=0)

    count_a = torch.tensor(float(shard_a.shape[0]))
    mean_a = shard_a.mean(dim=0)
    m2_a = ((shard_a - mean_a) ** 2).sum(dim=0)

    count_b = torch.tensor(float(shard_b.shape[0]))
    mean_b = shard_b.mean(dim=0)
    m2_b = ((shard_b - mean_b) ** 2).sum(dim=0)

    c_tot, m_tot, m2_tot = chan_parallel_combine(count_a, mean_a, m2_a, count_b, mean_b, m2_b)
    expected_mean = combined.mean(dim=0)
    expected_var = ((combined - expected_mean) ** 2).mean(dim=0)

    assert float(c_tot) == 150.0
    assert torch.allclose(m_tot, expected_mean, atol=1e-5)
    assert torch.allclose(m2_tot / c_tot, expected_var, atol=1e-4)

    # Sequential RunningNormalizer updates match combined batch too.
    norm = RunningNormalizer(8, eps=1e-2)
    norm.update(shard_a)
    norm.update(shard_b)
    assert torch.allclose(norm.mean, expected_mean, atol=1e-5)
    assert torch.allclose(norm.std, torch.sqrt(expected_var), atol=1e-4)


@dataclass
class _FakeState:
    data: dict[str, jax.Array]
    obs: dict[str, jax.Array]
    reward: jax.Array
    done: jax.Array
    metrics: dict[str, jax.Array]
    info: dict[str, Any]

    def replace(self, **kwargs):
        fields = {
            "data": self.data,
            "obs": self.obs,
            "reward": self.reward,
            "done": self.done,
            "metrics": self.metrics,
            "info": self.info,
        }
        fields.update(kwargs)
        return _FakeState(**fields)


jax.tree_util.register_pytree_node(
    _FakeState,
    lambda s: ((s.data, s.obs, s.reward, s.done, s.metrics, s.info), None),
    lambda _aux, children: _FakeState(*children),
)


class _FakeEnv:
    """Deterministic env: action[0] > 5 triggers fall (done=1); obs tracks step counter."""

    action_size = 2

    def reset(self, rng: jax.Array) -> _FakeState:
        step = jnp.zeros((), dtype=jnp.float32)
        return _FakeState(
            data={"step": step},
            obs={"state": jnp.array([0.0, 0.0]), "privileged_state": jnp.array([0.0, 0.0, 0.0])},
            reward=jnp.zeros(()),
            done=jnp.zeros(()),
            metrics={"r": jnp.zeros(())},
            info={"rng": rng, PRESERVE: jnp.zeros((), dtype=jnp.int32), "draw": None},
        )

    def step(self, state: _FakeState, action: jax.Array) -> _FakeState:
        step = state.data["step"] + 1.0
        fell = (action[0] > 5.0).astype(jnp.float32)
        info = dict(state.info)
        info[PRESERVE] = info[PRESERVE] + 1
        return state.replace(
            data={"step": step},
            obs={
                "state": jnp.array([step, action[0]]),
                "privileged_state": jnp.array([step, step * 10.0, fell]),
            },
            reward=jnp.ones(()),
            done=fell,
            info=info,
        )


def test_rollout_reset_wrapper_truncation_terminal_obs_and_ddp_curriculum():
    env = _FakeEnv()
    wrapper = RolloutResetWrapper(env, num_envs=3, episode_length=2, global_num_envs=24)
    assert wrapper.world_size == 8

    # Rejects typed PRNG key immediately.
    with pytest.raises(TypeError, match="Typed JAX PRNG key"):
        wrapper.reset(jax.random.split(jax.random.key(0), 3))

    rngs = make_legacy_rngs(0, 3)
    state = wrapper.reset(rngs, initial_elapsed=10)
    assert state.info[DONE_COUNT_KEY].shape == (3,)
    np.testing.assert_array_equal(np.asarray(state.info[PRESERVE]), np.array([10, 10, 10]))

    # Step 1: env 0 continues; env 1 falls immediately; env 2 continues.
    actions_1 = jnp.array([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    state, tr1 = wrapper.step(state, actions_1)
    assert np.allclose(np.asarray(tr1.done), [0.0, 1.0, 0.0])
    assert np.allclose(np.asarray(tr1.truncation), [0.0, 0.0, 0.0])
    # Curriculum incremented by world_size=8 -> 18.
    np.testing.assert_array_equal(np.asarray(state.info[PRESERVE]), np.array([18, 18, 18]))
    # Env 1 reset back to step 0.
    np.testing.assert_array_equal(np.asarray(state.info[STEPS_KEY]), np.array([1, 0, 1]))

    # Step 2 (episode_length == 2):
    #   env 0: times out cleanly -> done=1, truncation=1, terminal_priv has step=2.0 while next_obs reset to 0.0!
    #   env 1: was reset at step 1, now at step 1 -> done=0, truncation=0
    #   env 2: falls ON step 2 (simultaneous fall + timeout) -> done=1, truncation=0!
    actions_2 = jnp.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0]], dtype=jnp.float32)
    state, tr2 = wrapper.step(state, actions_2)
    assert np.allclose(np.asarray(tr2.done), [1.0, 0.0, 1.0])
    assert np.allclose(np.asarray(tr2.truncation), [1.0, 0.0, 0.0])
    # Pre-reset terminal privileged obs preserved for env 0 (step=2, 20.0), while post-reset obs is 0!
    assert float(tr2.terminal_privileged_obs[0, 0]) == 2.0
    assert float(tr2.terminal_privileged_obs[0, 1]) == 20.0
    assert float(state.obs["privileged_state"][0, 0]) == 0.0

    # Clamp prevents int32 wrap above MAX_SAFE_EXPERIENCE.
    near_max = wrapper.max_elapsed
    clamped_state = wrapper.reset(rngs, initial_elapsed=near_max + 500)
    assert int(clamped_state.info[PRESERVE][0]) == near_max
    clamped_state, _ = wrapper.step(clamped_state, jnp.zeros((3, 2), dtype=jnp.float32))
    assert int(clamped_state.info[PRESERVE][0]) == near_max
    assert int(clamped_state.info[PRESERVE][0]) * wrapper.num_envs <= MAX_SAFE_EXPERIENCE


def _make_synthetic_batch(
    model,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    *,
    num_steps: int = 8,
    num_envs: int = 16,
    obs_dim: int = 12,
    priv_dim: int = 16,
    action_dim: int = 4,
    seed: int = 0,
    obs_shift: float = 0.0,
):
    from microduck_tpu.bridge.fused_rollout import RolloutBatch

    gen = torch.Generator().manual_seed(seed)
    obs = torch.randn((num_steps, num_envs, obs_dim), generator=gen) + obs_shift
    priv = torch.randn((num_steps, num_envs, priv_dim), generator=gen) + obs_shift
    term_priv = torch.randn((num_steps, num_envs, priv_dim), generator=gen)
    final_priv = torch.randn((num_envs, priv_dim), generator=gen)
    with torch.no_grad():
        mu = model.actor.mean(obs, obs_mean, obs_std)
        std = model.actor.clamped_std()
        actions = mu + std * torch.randn((num_steps, num_envs, action_dim), generator=gen)
        log_probs, _, _ = model.actor.evaluate_actions(obs, actions, obs_mean, obs_std)
    rewards = torch.randn((num_steps, num_envs), generator=gen)
    dones = (torch.rand((num_steps, num_envs), generator=gen) > 0.85).to(torch.float32)
    truncs = (dones * (torch.rand((num_steps, num_envs), generator=gen) > 0.5).to(torch.float32))
    return RolloutBatch(
        obs=obs,
        priv_obs=priv,
        terminal_priv_obs=term_priv,
        actions=actions,
        log_probs=log_probs,
        rewards=rewards,
        dones=dones,
        truncations=truncs,
        final_priv_obs=final_priv,
    )


def test_ppo_trainer_epoch0_kl_zero_and_post_epoch_norm_update():
    from microduck_tpu.config import PPOConfig
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.ppo import PPOTrainer

    torch.manual_seed(42)
    cfg = PPOConfig(hidden_sizes=(32, 16), num_minibatches=4, updates_per_batch=3)
    model = ActorCritic(12, 16, 4, hidden_sizes=cfg.hidden_sizes)
    obs_norm = RunningNormalizer(12, eps=cfg.obs_norm_eps)
    priv_norm = RunningNormalizer(16, eps=cfg.obs_norm_eps)
    trainer = PPOTrainer(
        model, obs_norm, priv_norm, cfg, device=torch.device("cpu"), compile_ppo=False, seed=7
    )

    before_w = model.actor.layers[0].weight.detach().clone()
    obs_mean, obs_std = obs_norm.frozen_stats()
    batch = _make_synthetic_batch(model, obs_mean, obs_std, seed=11, obs_shift=2.5)
    assert float(obs_norm.count) == 0.0

    metrics = trainer.update(batch, obs_mean, obs_std)
    # Epoch-0 minibatch-0 uses identical frozen stats & pre-step weights -> exact 0 KL.
    assert abs(metrics.epoch0_kl) < 1e-6
    assert np.isfinite(metrics.loss) and np.isfinite(metrics.grad_norm)
    # Weights updated and normalizer stats updated AFTER PPO epochs.
    assert not torch.allclose(before_w, model.actor.layers[0].weight)
    assert float(obs_norm.count) == float(8 * 16)
    assert torch.allclose(obs_norm.mean, batch.obs.reshape(-1, 12).mean(dim=0), atol=1e-5)


def _ddp_gloo_worker(rank: int, world_size: int, init_file: str, out_dir: str) -> None:
    import torch.distributed as dist
    from microduck_tpu.config import PPOConfig
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.ppo import PPOTrainer

    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        # Deliberately seed ranks differently before sync_initial_state!
        torch.manual_seed(100 + rank)
        cfg = PPOConfig(hidden_sizes=(16, 16), num_minibatches=2, updates_per_batch=2)
        model = ActorCritic(8, 10, 4, hidden_sizes=cfg.hidden_sizes)
        obs_norm = RunningNormalizer(8, eps=cfg.obs_norm_eps)
        priv_norm = RunningNormalizer(10, eps=cfg.obs_norm_eps)
        trainer = PPOTrainer(
            model, obs_norm, priv_norm, cfg, device=torch.device("cpu"), compile_ppo=False, seed=rank
        )
        trainer.sync_initial_state(src_rank=0)

        for step_i in range(2):
            obs_mean, obs_std = obs_norm.frozen_stats()
            # Different shifted distributions per rank to test Chan parallel Welford + grad averaging.
            batch = _make_synthetic_batch(
                model,
                obs_mean,
                obs_std,
                num_steps=4,
                num_envs=8,
                obs_dim=8,
                priv_dim=10,
                action_dim=4,
                seed=50 * step_i + rank,
                obs_shift=float(rank * 4.0 - 2.0),
            )
            trainer.update(batch, obs_mean, obs_std)

        torch.save(
            {
                "params": [p.detach().cpu() for p in model.parameters()],
                "obs_mean": obs_norm.mean.cpu(),
                "obs_m2": obs_norm.m2.cpu(),
                "obs_count": obs_norm.count.cpu(),
                "lr": trainer.current_lr,
            },
            f"{out_dir}/rank_{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def test_ppo_trainer_ddp_gloo_matches_weights_and_chan_normalizer(tmp_path):
    import torch.multiprocessing as mp

    init_file = str(tmp_path / "dist_init")
    mp.spawn(_ddp_gloo_worker, args=(2, init_file, str(tmp_path)), nprocs=2, join=True)

    r0 = torch.load(tmp_path / "rank_0.pt", weights_only=False)
    r1 = torch.load(tmp_path / "rank_1.pt", weights_only=False)
    for p0, p1 in zip(r0["params"], r1["params"], strict=True):
        assert torch.allclose(p0, p1, atol=1e-6, rtol=1e-6)
    assert torch.allclose(r0["obs_mean"], r1["obs_mean"], atol=1e-6)
    assert torch.allclose(r0["obs_m2"], r1["obs_m2"], atol=1e-5)
    assert float(r0["obs_count"]) == float(r1["obs_count"]) == float(2 * 2 * 4 * 8)
    assert r0["lr"] == r1["lr"]
