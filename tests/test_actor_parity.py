"""3-way actor parity tests: JAX rollout MLP == PyTorch Actor == exported ONNX."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import onnxruntime as ort
import pytest
import torch

from microduck_tpu.bridge.actor_jax import (
    actor_mean_jax,
    gaussian_log_prob_jax,
    validate_actor_param_shapes,
)
from microduck_tpu.config import ExportConfig
from microduck_tpu.export.onnx_bundle import export_policy_bundle
from microduck_tpu.rl.networks import Actor

jax.config.update("jax_default_matmul_precision", "highest")


@pytest.mark.parametrize(
    "obs_dim,action_dim,layout",
    [
        (61, 14, None),
        (65, 15, "mouth-v1"),
    ],
)
def test_three_way_actor_parity(tmp_path, obs_dim: int, action_dim: int, layout: str | None):
    torch.manual_seed(42)
    actor = Actor(obs_dim, action_dim, hidden_sizes=(512, 256, 128), obs_norm_eps=1e-2)
    with torch.no_grad():
        actor.std.copy_(torch.linspace(0.25, 1.25, action_dim))

    # Deliberately include constant-zero command columns (std == 0) to verify eps=1e-2 safety.
    rng = np.random.default_rng(7)
    mean_np = rng.normal(0.0, 0.3, size=(obs_dim,)).astype(np.float32)
    std_np = rng.uniform(0.1, 2.0, size=(obs_dim,)).astype(np.float32)
    mean_np[-13:] = 0.0
    std_np[-13:] = 0.0

    obs_mean_pt = torch.from_numpy(mean_np)
    obs_std_pt = torch.from_numpy(std_np)

    obs_np = rng.normal(0.0, 1.0, size=(1000, obs_dim)).astype(np.float32)
    # Zero-padded command slots are 0 in normal rollouts; keep a few non-zero OOD probes too.
    obs_np[:-16, -13:] = 0.0
    obs_np[0, :] = 0.0  # all-zero probe
    actions_np = rng.normal(0.0, 0.5, size=(1000, action_dim)).astype(np.float32)

    # 1. PyTorch forward + log_prob.
    with torch.no_grad():
        logp_pt, _, mu_pt = actor.evaluate_actions(
            torch.from_numpy(obs_np),
            torch.from_numpy(actions_np),
            obs_mean_pt,
            obs_std_pt,
        )
    mu_pt_np = mu_pt.numpy()
    logp_pt_np = logp_pt.numpy()

    # 2. Pure-JAX mirror forward + log_prob.
    flat_pt = actor.flat_params()
    flat_jax = [jnp.asarray(t.numpy()) for t in flat_pt]
    validate_actor_param_shapes(flat_jax, obs_dim=obs_dim, action_dim=action_dim)

    mu_jax_np = np.asarray(
        actor_mean_jax(
            jnp.asarray(obs_np),
            flat_jax,
            jnp.asarray(mean_np),
            jnp.asarray(std_np),
            obs_norm_eps=1e-2,
        )
    )
    logp_jax_np = np.asarray(
        gaussian_log_prob_jax(
            jnp.asarray(actions_np),
            jnp.asarray(mu_jax_np),
            jnp.maximum(flat_jax[-1], actor.std_min),
        )
    )

    assert np.max(np.abs(mu_pt_np - mu_jax_np)) < 1e-5
    # Normal probes: strict abs diff < 1e-5; OOD high-magnitude probes: float32 rtol=1e-5.
    assert np.max(np.abs(logp_pt_np[:-16] - logp_jax_np[:-16])) < 1e-5
    np.testing.assert_allclose(logp_pt_np, logp_jax_np, rtol=1e-5, atol=1e-5)

    # 3. Exported static [1, obs_dim] -> [1, action_dim] ONNX forward.
    cfg = ExportConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        layout=layout,
        mouth="robot",
        kind="perpetual",
        slot="walk",
    )
    onnx_file, manifest_file = export_policy_bundle(
        actor, obs_mean_pt, obs_std_pt, cfg, tmp_path / f"bundle_{obs_dim}"
    )
    assert manifest_file.exists()

    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    onnx_outs = []
    for i in range(64):
        (y,) = sess.run(["actions"], {"obs": obs_np[i : i + 1]})
        onnx_outs.append(y)
    mu_onnx_np = np.concatenate(onnx_outs, axis=0)

    assert np.max(np.abs(mu_pt_np[:64] - mu_onnx_np)) < 1e-5
    assert np.max(np.abs(mu_jax_np[:64] - mu_onnx_np)) < 1e-5


def test_validate_actor_param_shapes_rejects_mismatch():
    actor = Actor(61, 14)
    flat = actor.flat_params()
    with pytest.raises(ValueError, match="weight shape mismatch"):
        validate_actor_param_shapes(flat, obs_dim=65, action_dim=14)
    with pytest.raises(ValueError, match="Expected 9 flat actor tensors"):
        validate_actor_param_shapes(flat[:-1], obs_dim=61, action_dim=14)
