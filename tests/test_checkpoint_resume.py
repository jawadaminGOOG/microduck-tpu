"""Tests for atomic checkpoint/resume continuity, SIGTERM stop, Tier-3 probe, and export CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from microduck_tpu.bridge.fused_rollout import RolloutBatch
from microduck_tpu.config import BridgeConfig, EnvConfig, ExportConfig, PPOConfig
from microduck_tpu.export.onnx_bundle import validate_onnx_policy
from microduck_tpu.rl.checkpoint import (
    GracefulStopSignal,
    load_checkpoint,
    probe_tier3_cache_writable,
    resolve_latest_checkpoint,
    save_checkpoint,
)
from microduck_tpu.rl.networks import ActorCritic
from microduck_tpu.rl.normalizer import RunningNormalizer
from microduck_tpu.rl.ppo import PPOTrainer


def _random_batch(model: ActorCritic, obs_mean: torch.Tensor, obs_std: torch.Tensor, seed: int) -> RolloutBatch:
    gen = torch.Generator().manual_seed(seed)
    T, N, obs_dim, priv_dim, act_dim = 4, 8, model.actor.obs_dim, model.critic.priv_dim, model.actor.action_dim
    obs = torch.randn((T, N, obs_dim), generator=gen)
    priv = torch.randn((T, N, priv_dim), generator=gen)
    term_priv = torch.randn((T, N, priv_dim), generator=gen)
    final_priv = torch.randn((N, priv_dim), generator=gen)
    with torch.no_grad():
        actions = model.actor.mean(obs, obs_mean, obs_std) + 0.1 * torch.randn((T, N, act_dim), generator=gen)
        logp, _, _ = model.actor.evaluate_actions(obs, actions, obs_mean, obs_std)
    return RolloutBatch(
        obs=obs,
        priv_obs=priv,
        terminal_priv_obs=term_priv,
        actions=actions,
        log_probs=logp,
        rewards=torch.randn((T, N), generator=gen),
        dones=torch.zeros((T, N)),
        truncations=torch.zeros((T, N)),
        final_priv_obs=final_priv,
    )


def test_atomic_checkpoint_save_resume_and_export_roundtrip(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpts"
    export_dir = tmp_path / "bundle"
    torch.manual_seed(0)

    env_cfg = EnvConfig(num_envs=8, global_num_envs=64)
    bridge_cfg = BridgeConfig(unroll_length=4)
    ppo_cfg = PPOConfig(hidden_sizes=(32, 16), num_minibatches=2, updates_per_batch=2)

    model = ActorCritic(61, 76, 14, hidden_sizes=ppo_cfg.hidden_sizes)
    obs_norm = RunningNormalizer(61, eps=ppo_cfg.obs_norm_eps)
    priv_norm = RunningNormalizer(76, eps=ppo_cfg.obs_norm_eps)
    trainer = PPOTrainer(model, obs_norm, priv_norm, ppo_cfg, device=torch.device("cpu"), compile_ppo=False)

    # Run 2 updates and adjust LR so optimizer state & normalizer buffers are non-trivial.
    for i in range(2):
        om, os_ = obs_norm.frozen_stats()
        trainer.update(_random_batch(model, om, os_, seed=i), om, os_)
    trainer.set_learning_rate(3.75e-4)

    probe_obs = torch.randn((1, 61))
    with torch.no_grad():
        expected_action = model.actor.mean(probe_obs, obs_norm.mean, obs_norm.std).clone()

    saved_uri = save_checkpoint(
        ckpt_dir,
        trainer_state=trainer.state_dict(),
        global_step=12288,
        iteration=48,
        curriculum_elapsed=192,
        env_cfg=env_cfg,
        bridge_cfg=bridge_cfg,
        ppo_cfg=ppo_cfg,
        obs_dim=61,
        priv_dim=76,
        action_dim=14,
    )
    assert Path(saved_uri).exists()
    assert resolve_latest_checkpoint(ckpt_dir) == saved_uri
    # Ensure atomic write left zero .tmp files behind.
    assert not list(ckpt_dir.glob("*.tmp"))

    # Restore into a completely fresh PPOTrainer instance.
    payload, sha256 = load_checkpoint(ckpt_dir)
    assert len(sha256) == 64
    assert payload["global_step"] == 12288
    assert payload["iteration"] == 48
    assert payload["curriculum_elapsed"] == 192

    model2 = ActorCritic(61, 76, 14, hidden_sizes=ppo_cfg.hidden_sizes)
    obs_norm2 = RunningNormalizer(61, eps=ppo_cfg.obs_norm_eps)
    priv_norm2 = RunningNormalizer(76, eps=ppo_cfg.obs_norm_eps)
    trainer2 = PPOTrainer(model2, obs_norm2, priv_norm2, ppo_cfg, device=torch.device("cpu"), compile_ppo=False)
    trainer2.load_state_dict(payload["trainer"])

    assert trainer2.current_lr == 3.75e-4
    assert torch.equal(obs_norm2.mean, obs_norm.mean)
    assert torch.equal(obs_norm2.m2, obs_norm.m2)
    assert torch.equal(obs_norm2.count, obs_norm.count)
    assert len(trainer2.optimizer.state) == len(trainer.optimizer.state)
    with torch.no_grad():
        restored_action = model2.actor.mean(probe_obs, obs_norm2.mean, obs_norm2.std)
    assert torch.allclose(restored_action, expected_action, atol=1e-7)

    # Verify scripts/export.py exports a valid static ONNX + manifest v2 bundle (zero .pt files).
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "export.py"),
            "--checkpoint",
            str(ckpt_dir),
            "--out-dir",
            str(export_dir),
            "--description",
            "Checkpoint export unit test",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "EXPORT_RESULT_JSON=" in proc.stdout
    assert not list(export_dir.glob("*.pt"))

    onnx_path = export_dir / "policy.onnx"
    manifest_path = export_dir / "manifest.json"
    validate_onnx_policy(onnx_path, ExportConfig(obs_dim=61, action_dim=14))
    manifest = json.loads(manifest_path.read_text())
    assert manifest["schema_version"] == 2
    assert manifest["model_api"] == 1
    assert manifest["policy"]["input_name"] == "obs"
    assert manifest["policy"]["output_name"] == "actions"


def test_graceful_stop_signal_and_tier3_probe(tmp_path: Path):
    sig = GracefulStopSignal()
    sig.install()
    try:
        assert not sig.should_stop(torch.device("cpu"))
        sig.request_stop()
        assert sig.should_stop(torch.device("cpu"))
    finally:
        sig.uninstall()

    writable_dir = tmp_path / "cache"
    writable_dir.mkdir()
    assert probe_tier3_cache_writable(str(writable_dir)) is True
    assert not list(writable_dir.glob(".write_probe_*"))

    # Empty string returns False without raising.
    assert probe_tier3_cache_writable("") is False
    # Unwritable path returns False gracefully (never crashes).
    ro_file = tmp_path / "not_a_dir"
    ro_file.write_text("x")
    assert probe_tier3_cache_writable(str(ro_file / "sub")) is False
