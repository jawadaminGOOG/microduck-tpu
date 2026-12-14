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


def test_env_config_rejects_warp_and_bad_shapes():
    with pytest.raises(ValueError, match="CUDA-only"):
        EnvConfig(impl="warp")
    with pytest.raises(ValueError, match="num_envs"):
        EnvConfig(num_envs=0)
    with pytest.raises(ValueError, match="multiple"):
        EnvConfig(num_envs=4096, global_num_envs=5000)
    cfg = EnvConfig(num_envs=4096, global_num_envs=32768)
    assert cfg.world_size == 8
    assert cfg.mjx_jacobian == "sparse"
    with pytest.raises(ValueError, match="mjx_jacobian"):
        EnvConfig(mjx_jacobian="invalid")


def test_bridge_config_precision_mapping_and_op_names():
    # PyTorch "medium" <-> JAX "default" must be accepted.
    cfg = BridgeConfig(jax_matmul_precision="default", torch_matmul_precision="medium")
    assert cfg.op_name("rollout") == "microduck::rollout_default_u24"
    assert BridgeConfig(jax_matmul_precision="high", torch_matmul_precision="high").op_name("reset") == (
        "microduck::reset_high_u24"
    )
    assert BridgeConfig().op_name("rollout") == "microduck::rollout_highest_u24"

    with pytest.raises(ValueError, match="Mismatched matmul precision"):
        BridgeConfig(jax_matmul_precision="highest", torch_matmul_precision="medium")
    with pytest.raises(ValueError, match="op_namespace"):
        BridgeConfig(op_namespace="bad::ns")


def test_export_config_contract_guards():
    legacy = ExportConfig(obs_dim=61, action_dim=14, layout=None, mouth="robot")
    assert legacy.model_api == 1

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

    with pytest.raises(ValueError, match="Unsupported policy contract"):
        ExportConfig(obs_dim=51, action_dim=14)
    with pytest.raises(ValueError, match="forbidden on legacy 61 -> 14"):
        ExportConfig(obs_dim=61, action_dim=14, layout="mouth-v1")
    with pytest.raises(ValueError, match="mouth='policy' is forbidden"):
        ExportConfig(obs_dim=61, action_dim=14, mouth="policy")
    with pytest.raises(ValueError, match="require layout='mouth-v1'"):
        ExportConfig(obs_dim=65, action_dim=15, layout=None)
    with pytest.raises(ValueError, match="duration_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="episodic", duration_s=None)
    with pytest.raises(ValueError, match="unwind_s"):
        ExportConfig(obs_dim=61, action_dim=14, kind="perpetual", slot=None, unwind_s=None)


def test_ppo_config_guards():
    PPOConfig()
    with pytest.raises(ValueError):
        PPOConfig(obs_norm_eps=0.0)
    with pytest.raises(ValueError):
        PPOConfig(hidden_sizes=())


def test_assert_jax_cpu_backend_rejects_non_cpu(monkeypatch):
    monkeypatch.setenv("JAX_PLATFORMS", "tpu")
    with pytest.raises(RuntimeError, match="JAX_PLATFORMS must be set to 'cpu'"):
        assert_jax_cpu_backend(check_env_only=True)
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    assert_jax_cpu_backend(check_env_only=True)
