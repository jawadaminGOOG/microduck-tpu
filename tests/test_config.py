"""Unit and negative-control tests for fail-fast configuration validation."""

from __future__ import annotations

import pytest

from microduck_tpu.config import (
    BridgeConfig,
    EnvConfig,
    ExportConfig,
    PPOConfig,
    assert_jax_cpu_backend,
)
from microduck_tpu.envs.layout import MANIFEST_SLOTS


def test_env_config_rejects_warp_and_bad_shapes():
    with pytest.raises(ValueError, match="CUDA-only"):
        EnvConfig(impl="warp")
    with pytest.raises(ValueError, match="num_envs"):
        EnvConfig(num_envs=0)
    with pytest.raises(ValueError, match="episode_length"):
        EnvConfig(episode_length=0)
    with pytest.raises(ValueError, match="multiple"):
        EnvConfig(num_envs=4096, global_num_envs=5000)
    with pytest.raises(ValueError, match="multiple"):
        EnvConfig(num_envs=4096, global_num_envs=2048)
    cfg = EnvConfig(num_envs=4096, global_num_envs=32768)
    assert cfg.world_size == 8
    assert cfg.mjx_jacobian == "sparse"
    with pytest.raises(ValueError, match="mjx_jacobian"):
        EnvConfig(mjx_jacobian="invalid")
    with pytest.raises(ValueError, match="collision_mode"):
        EnvConfig(collision_mode="sdf")
    with pytest.raises(ValueError, match="trick_spec_path"):
        EnvConfig(task="declarative_trick")


def test_bridge_config_precision_mapping_and_op_names():
    # PyTorch "medium" <-> JAX "default" must be accepted.
    cfg = BridgeConfig(jax_matmul_precision="default", torch_matmul_precision="medium")
    assert cfg.op_name("rollout") == "microduck::rollout_default_u24"
    assert BridgeConfig(jax_matmul_precision="high", torch_matmul_precision="high").op_name("reset") == (
        "microduck::reset_high_u24"
    )
    assert BridgeConfig().op_name("rollout") == "microduck::rollout_highest_u24"

    with pytest.raises(ValueError, match="unroll_length"):
        BridgeConfig(unroll_length=0)
    with pytest.raises(ValueError, match="jax_matmul_precision"):
        BridgeConfig(jax_matmul_precision="bogus")
    with pytest.raises(ValueError, match="torch_matmul_precision"):
        BridgeConfig(torch_matmul_precision="bogus")
    with pytest.raises(ValueError, match="Mismatched matmul precision"):
        BridgeConfig(jax_matmul_precision="highest", torch_matmul_precision="medium")
    with pytest.raises(ValueError, match="op_namespace"):
        BridgeConfig(op_namespace="bad::ns")
    with pytest.raises(ValueError, match="op_namespace"):
        BridgeConfig(op_namespace="")
    with pytest.raises(ValueError, match="base op name"):
        BridgeConfig().op_name("bad::op")


def test_export_config_contract_guards():
    legacy = ExportConfig(obs_dim=61, action_dim=14, layout=None, mouth="robot")
    assert legacy.model_api == 1
    assert legacy.slot == "walk"

    prod = ExportConfig(
        obs_dim=65,
        action_dim=15,
        layout="mouth-v1",
        mouth="robot",
        kind="perpetual",
        slot=None,
        unwind_s=1.5,
    )
    assert prod.model_api == 3
    assert prod.slot is None

    # Omitting slot on perpetual held-pose (with unwind_s) or episodic must NOT default to "walk".
    held = ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", kind="perpetual", unwind_s=1.2)
    assert held.slot is None
    episodic = ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", kind="episodic", duration_s=2.0)
    assert episodic.slot is None
    episodic_slot = ExportConfig(
        obs_dim=65, action_dim=15, layout="mouth-v1", kind="episodic", duration_s=2.0, slot="kick_left"
    )
    assert episodic_slot.slot == "kick_left"

    for valid_slot in MANIFEST_SLOTS:
        assert ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", slot=valid_slot).slot == valid_slot

    with pytest.raises(ValueError, match="slot must be one of"):
        ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", slot="not_a_slot")
    with pytest.raises(ValueError, match="episodic policies must not use slot='walk'"):
        ExportConfig(
            obs_dim=65, action_dim=15, layout="mouth-v1", kind="episodic", duration_s=2.0, slot="walk"
        )
    with pytest.raises(ValueError, match="Unsupported policy contract"):
        ExportConfig(obs_dim=51, action_dim=14)
    with pytest.raises(ValueError, match="mouth must be"):
        ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", mouth="other")
    for bad_name in ("", "a/b", " walk", "walk "):
        with pytest.raises(ValueError, match="bare word"):
            ExportConfig(obs_dim=61, action_dim=14, name=bad_name)
    with pytest.raises(ValueError, match="idle_twist"):
        ExportConfig(obs_dim=61, action_dim=14, idle_twist=(0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind must be"):
        ExportConfig(obs_dim=61, action_dim=14, kind="scripted")
    with pytest.raises(ValueError, match="forbidden on legacy 61 -> 14"):
        ExportConfig(obs_dim=61, action_dim=14, layout="mouth-v1")
    with pytest.raises(ValueError, match="mouth='policy' is forbidden"):
        ExportConfig(obs_dim=61, action_dim=14, mouth="policy")
    with pytest.raises(ValueError, match="require layout='mouth-v1'"):
        ExportConfig(obs_dim=65, action_dim=15, layout=None)
    with pytest.raises(ValueError, match="duration_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="episodic", duration_s=None)
    for bad_dur in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration_s"):
            ExportConfig(obs_dim=61, action_dim=14, kind="episodic", duration_s=bad_dur)
    with pytest.raises(ValueError, match="duration_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="perpetual", duration_s=1.0)
    with pytest.raises(ValueError, match="unwind_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="perpetual", slot=None, unwind_s=None)
    with pytest.raises(ValueError, match="unwind_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="episodic", duration_s=1.0, unwind_s=0.5)
    for bad_unwind in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="unwind_s"):
            ExportConfig(obs_dim=61, action_dim=14, kind="perpetual", slot="walk", unwind_s=bad_unwind)


def test_ppo_config_guards():
    PPOConfig()
    with pytest.raises(ValueError):
        PPOConfig(obs_norm_eps=0.0)
    with pytest.raises(ValueError):
        PPOConfig(hidden_sizes=())
    with pytest.raises(ValueError):
        PPOConfig(hidden_sizes=(64, -1))
    with pytest.raises(ValueError):
        PPOConfig(init_noise_std=0.0)
    with pytest.raises(ValueError):
        PPOConfig(std_min=-1e-4)
    with pytest.raises(ValueError):
        PPOConfig(num_minibatches=0)
    with pytest.raises(ValueError):
        PPOConfig(updates_per_batch=0)
    with pytest.raises(ValueError):
        PPOConfig(weight_decay=-0.01)


def test_assert_jax_cpu_backend_rejects_non_cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "tpu")
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS must be set to 'cpu'"):
        assert_jax_cpu_backend(check_env_only=True)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert_jax_cpu_backend(check_env_only=True)


def test_vla_config_guards():
    from microduck_tpu.config import VlaConfig

    cfg = VlaConfig()
    assert cfg.max_steps == 2000 and cfg.warmup_steps == 100
    with pytest.raises(ValueError, match="schema_version"):
        VlaConfig(schema_version="bad")
    for field in ("fps", "chunk_size", "n_action_steps", "image_height", "image_width", "max_text_tokens", "confirm_chunks", "batch_size", "max_steps"):
        with pytest.raises(ValueError, match=field):
            VlaConfig(**{field: 0})
        with pytest.raises(ValueError, match=field):
            VlaConfig(**{field: True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot exceed chunk_size"):
        VlaConfig(chunk_size=4, n_action_steps=5)
    for field in ("warmup_steps", "seed"):
        with pytest.raises(ValueError, match=field):
            VlaConfig(**{field: -1})
    with pytest.raises(ValueError, match="camera_fovy_deg"):
        VlaConfig(camera_fovy_deg=5.0)
    with pytest.raises(ValueError, match="camera_fovy_deg"):
        VlaConfig(camera_fovy_deg=True)  # type: ignore[arg-type]
    for bad in (0.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError, match="max_ttl_s"):
            VlaConfig(max_ttl_s=bad)  # type: ignore[arg-type]
    for field in ("skill_threshold", "done_threshold"):
        for bad in (0.0, 1.2, float("nan"), True):
            with pytest.raises(ValueError, match=field):
                VlaConfig(**{field: bad})  # type: ignore[arg-type]
    for field in ("learning_rate", "max_grad_norm"):
        for bad in (0.0, -1.0, float("inf"), True):
            with pytest.raises(ValueError, match=field):
                VlaConfig(**{field: bad})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight_decay"):
        VlaConfig(weight_decay=-0.1)
