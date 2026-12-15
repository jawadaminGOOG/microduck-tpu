"""Tests for Dec-2026 production 65->15 model, primitive collisions, ProdVelocity, and GreetingBow."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
import torch
from microdux import contact, delay

from microduck_tpu.bridge.fused_rollout import (
    build_bridge_spec,
    make_jax_reset_fn,
    make_jax_rollout_fn,
)
from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig
from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_model import build_prod_model, resolve_assets_dir
from microduck_tpu.envs.prod_velocity import (
    PRESERVE,
    PROD_HEAD_POSE_RANGES,
    ProdVelocity,
    staircase_f32,
    touching_partner,
    trunk_roll_pitch_from_gravity,
)
from microduck_tpu.envs.registry import create_env, default_export_metadata
from microduck_tpu.envs.tricks.greeting_bow import (
    BOW_DELTAS_BY_NAME,
    BOW_TRUNK_PITCH_RAD,
)
from microduck_tpu.rl.networks import Actor

try:
    _ASSETS = resolve_assets_dir()
except FileNotFoundError:
    _ASSETS = None

requires_assets = pytest.mark.skipif(_ASSETS is None, reason="Run scripts/fetch_assets.py first")


@requires_assets
def test_primitive_collisions_preserve_inertia_and_sole_zmin():
    m_prim, lay_prim, bam, _ = build_prod_model("walk", collision_mode="primitive")
    m_mesh, lay_mesh, _, _ = build_prod_model("walk", collision_mode="mesh", maxhullvert=None)

    assert tuple(lay_prim.actuators) == L.JOINT_NAMES
    assert lay_prim.head_bodies.size == len(L.HEAD_BODY_NAMES)
    assert lay_prim.friction_dofs.size == 15
    assert np.allclose(m_prim.body_mass, m_mesh.body_mass, atol=1e-9)
    assert np.allclose(m_prim.body_inertia, m_mesh.body_inertia, atol=1e-9)
    assert np.allclose(m_prim.body_ipos, m_mesh.body_ipos, atol=1e-9)

    # Zero colliding mesh geoms remain in primitive mode.
    colliding_types = [
        mujoco.mjtGeom(m_prim.geom_type[g]).name
        for g in range(m_prim.ngeom)
        if m_prim.geom_contype[g] or m_prim.geom_conaffinity[g]
    ]
    assert "mjGEOM_MESH" not in colliding_types
    assert sorted(colliding_types) == [
        "mjGEOM_BOX",
        "mjGEOM_BOX",
        "mjGEOM_BOX",
        "mjGEOM_CAPSULE",
        "mjGEOM_CAPSULE",
        "mjGEOM_PLANE",
    ]

    # Per-joint armature matches mixed 5 MG + 10 PG BAM.
    assert np.allclose(m_prim.dof_armature[lay_prim.actuated_qvel_adr], bam.armature, atol=1e-7)

    # At STAND, primitive sole boxes are perfectly horizontal and match exact mesh zmin.
    dp = mujoco.MjData(m_prim)
    dm = mujoco.MjData(m_mesh)
    dp.qpos[:] = m_prim.key_qpos[lay_prim.keyframes["STAND"]]
    dm.qpos[:] = m_mesh.key_qpos[lay_mesh.keyframes["STAND"]]
    mujoco.mj_forward(m_prim, dp)
    mujoco.mj_forward(m_mesh, dm)
    assert dp.ncon == 0  # zero spurious self-collisions at STAND

    for gp, gm in zip(lay_prim.foot_geoms, lay_mesh.foot_geoms, strict=True):
        r_box = dp.geom_xmat[gp].reshape(3, 3)
        assert np.allclose(r_box, np.eye(3), atol=1e-5)
        box_zmin = float(dp.geom_xpos[gp, 2] - m_prim.geom_size[gp, 2])
        mid = int(m_mesh.geom_dataid[gm])
        v0, vn = int(m_mesh.mesh_vertadr[mid]), int(m_mesh.mesh_vertnum[mid])
        wv = m_mesh.mesh_vert[v0 : v0 + vn] @ dm.geom_xmat[gm].reshape(3, 3).T + dm.geom_xpos[gm]
        assert abs(box_zmin - float(wv[:, 2].min())) < 1e-5

    # Verify BOW_POSE also has zero self-collisions in primitive mode.
    dp.qpos[2] = 0.25
    dp.qpos[3:7] = [np.cos(BOW_TRUNK_PITCH_RAD / 2), 0.0, np.sin(BOW_TRUNK_PITCH_RAD / 2), 0.0]
    for jn, dv in BOW_DELTAS_BY_NAME.items():
        idx = L.JOINT_INDEX[jn]
        dp.qpos[lay_prim.actuated_qpos_adr[idx]] += dv
    mujoco.mj_forward(m_prim, dp)
    assert dp.ncon == 0


@requires_assets
def test_allcollisions_names_servo_geoms():
    _, lay, _, _ = build_prod_model("allcollisions", collision_mode="mesh", maxhullvert=None)
    assert lay.servo_collision_geoms.size >= 14


@requires_assets
def test_backlash_variant():
    m_bl, lay_bl, _, _ = build_prod_model("walk_backlash", collision_mode="primitive")
    assert m_bl.nu == 15
    assert int(lay_bl.backlash_mask.sum()) == 15


def test_head_yaw_curriculum_and_roll_pitch():
    # Final head_yaw cap reaches +-2.96 rad (170 deg) without int32 wrap even at 5B steps.
    final_ranges = np.asarray(staircase_f32(jnp.asarray(5e9, dtype=jnp.float32), PROD_HEAD_POSE_RANGES))
    assert np.allclose(final_ranges[2], [-2.96, 2.96], atol=1e-5)

    # Trunk roll/pitch sign check.
    r, p = trunk_roll_pitch_from_gravity(jnp.array([np.sin(0.35), 0.0, -np.cos(0.35)]))
    assert np.isclose(float(r), 0.0, atol=1e-6)
    assert np.isclose(float(p), 0.35, atol=1e-6)


@requires_assets
@pytest.mark.parametrize("task", ["prod_velocity", "greeting_bow"])
def test_prod_env_fused_rollout_and_65_to_15_contract(task: str):
    env_cfg = EnvConfig(
        task=task,
        variant="walk",
        num_envs=2,
        global_num_envs=16,
        episode_length=50,
        collision_mode="primitive",
        nominal=False,
    )
    bridge_cfg = BridgeConfig(unroll_length=4)
    ppo_cfg = PPOConfig(hidden_sizes=(32, 16))

    env = create_env(env_cfg)
    wrapper = RolloutResetWrapper(
        env, num_envs=2, episode_length=50, global_num_envs=16
    )
    spec = build_bridge_spec(wrapper, bridge_cfg=bridge_cfg, ppo_cfg=ppo_cfg)
    assert (spec.obs_dim, spec.priv_dim, spec.action_dim) == (65, 80, 15)

    reset_fn = jax.jit(make_jax_reset_fn(wrapper, spec))
    rollout_fn = jax.jit(make_jax_rollout_fn(wrapper, spec))

    torch.manual_seed(0)
    actor = Actor(65, 15, hidden_sizes=(32, 16))
    params = [jnp.asarray(p.detach().numpy()) for p in actor.flat_params()]
    obs_mean = jnp.zeros(65, dtype=jnp.float32)
    obs_std = jnp.ones(65, dtype=jnp.float32)

    leaves = reset_fn(make_legacy_rngs(0, 2), jnp.asarray(0, dtype=jnp.int32))
    out = rollout_fn(leaves, params, obs_mean, obs_std, make_legacy_rngs(1, 2))
    next_leaves, _, obs_b, priv_b, term_priv_b, act_b, logp_b, rew_b, done_b, trunc_b, final_priv = out
    assert len(next_leaves) == len(leaves)
    assert obs_b.shape == (4, 2, 65)
    assert priv_b.shape == (4, 2, 80)
    assert term_priv_b.shape == (4, 2, 80)
    assert act_b.shape == (4, 2, 15)
    assert final_priv.shape == (2, 80)
    for arr in (obs_b, priv_b, term_priv_b, act_b, logp_b, rew_b, done_b, trunc_b, final_priv):
        assert bool(jnp.isfinite(arr).all())

    # Verify head_yaw is excluded from soft-limit penalty in ProdVelocity.
    if isinstance(env, ProdVelocity):
        assert L.HEAD_YAW not in set(env._soft_limit_slots.tolist())
        assert L.MOUTH not in set(env._leg_slots.tolist())

    meta = default_export_metadata(env_cfg)
    assert meta.kind == "perpetual"
    if task == "greeting_bow":
        assert meta.slot is None and meta.unwind_s == 1.5
        assert meta.head_help is None
    else:
        assert meta.slot == "walk" and meta.head_help is not None
        assert "head_yaw" in meta.head_help


@requires_assets
def test_build_prod_model_spec_hook():
    def _add_obstacle(spec: mujoco.MjSpec) -> None:
        g = spec.worldbody.add_geom()
        g.name = "sim_obstacle"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = [0.05, 0.05, 0.05]
        g.pos = [1.0, 0.0, 0.05]

    model, _, _, _ = build_prod_model("walk", collision_mode="primitive", spec_hook=_add_obstacle)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sim_obstacle") >= 0


def test_build_prod_model_negative_guards(tmp_path: Path):
    with pytest.raises(ValueError, match="collision_mode='primitive'"):
        build_prod_model("allcollisions", collision_mode="primitive")
    with pytest.raises(ValueError, match="Unknown variant"):
        build_prod_model("does_not_exist")
    with pytest.raises(ValueError, match="collision_mode"):
        build_prod_model("walk", collision_mode="sdf")
    with pytest.raises(ValueError, match="mjx_jacobian"):
        build_prod_model("walk", mjx_jacobian="bad")
    with pytest.raises(FileNotFoundError):
        resolve_assets_dir(tmp_path / "no_assets_here")
    with pytest.raises(ValueError, match="Unknown task"):
        default_export_metadata(EnvConfig(task="unknown_task"))
    with pytest.raises(ValueError, match="Unknown task"):
        create_env(EnvConfig(task="unknown_task"))


def test_touching_partner_filters_non_floor_contacts(monkeypatch):
    fake = SimpleNamespace(
        geom1=jnp.array([10, 10, 0], dtype=jnp.int32),
        geom2=jnp.array([11, 0, 11], dtype=jnp.int32),
        # (10, 11) is foot-to-foot penetrating; (10, 0) is separated; (0, 11) is active floor hit.
        dist=jnp.array([-0.01, 0.002, -0.003], dtype=jnp.float32),
    )
    monkeypatch.setattr(contact, "pairs", lambda _d: (fake.geom1, fake.geom2, fake.dist))
    res = np.asarray(touching_partner(None, (10, 11), partner=0))  # type: ignore[arg-type]
    assert res.tolist() == [False, True]


@requires_assets
def test_obs_step_unit_stride_and_inverted_fall_and_qacc_clip(monkeypatch):
    from microduck_tpu.envs.tricks.greeting_bow import GreetingBow

    env = create_env(EnvConfig(task="prod_velocity", num_envs=1, nominal=False))
    st = env.reset(jax.random.PRNGKey(0))
    assert int(st.info["obs_step"]) == 0

    # Simulate DDP-scaled PRESERVE jumping by 8 while phase=1 (never divisible by 64 if using elapsed).
    info = dict(st.info)
    info[PRESERVE] = jnp.asarray(800, dtype=jnp.int32)
    info["obs_step"] = jnp.asarray(63, dtype=jnp.int32)
    info["imu"] = delay.Buffer(
        history=info["imu"].history,
        lag=jnp.asarray(0, dtype=jnp.int32),
        phase=jnp.asarray(1, dtype=jnp.int32),
    )
    # key=None must NOT increment obs_step.
    info, *_ = env._lag(info, jnp.zeros(3), jnp.zeros(3), jnp.zeros(15), None)
    assert int(info["obs_step"]) == 63

    # With obs_step=63 and phase=1, (63 + 1) % 64 == 0 so IMU lag redraws across seeds.
    seen_lags = set()
    for seed in range(16):
        probe = dict(info)
        probe, *_ = env._lag(
            probe, jnp.zeros(3), jnp.zeros(3), jnp.zeros(15), jax.random.PRNGKey(seed)
        )
        assert int(probe["obs_step"]) == 64
        seen_lags.add(int(probe["imu"].lag))
    assert seen_lags == {0, 1}

    # Upside-down (180 deg roll: sin^2(tilt) == 0, cos_tilt == -1) MUST trigger done=1.0.
    # Stub _step_physics to return the exact target post-step state without redundant MJX compiles.
    bow = GreetingBow(variant="walk", collision_mode="primitive", envs=1)
    for e in (env, bow):
        s0 = e.reset(jax.random.PRNGKey(1))
        o0, o1 = e._sensors.orientation
        inv_quat = jnp.array([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
        inv_data = s0.data.replace(
            qpos=s0.data.qpos.at[2].set(0.6).at[3:7].set(inv_quat),
            sensordata=s0.data.sensordata.at[o0:o1].set(inv_quat),
        )
        monkeypatch.setattr(
            e, "_step_physics", lambda _d, inf, _a, _ret=inv_data, **_kw: (_ret, inf, jnp.zeros(15))
        )
        s1 = e.step(s0, jnp.zeros(15, dtype=jnp.float32))
        assert float(s1.done) == 1.0
        assert int(s1.info["obs_step"]) == 1

    # GreetingBow vertical_accel penalty is clipped to [-200, 200] m/s^2 before squaring.
    sb = bow.reset(jax.random.PRNGKey(2))
    expected_clipped = bow._weights.vertical_accel * (200.0**2)
    for spike in (500.0, -500.0):
        spike_data = sb.data.replace(qacc=sb.data.qacc.at[2].set(spike))
        monkeypatch.setattr(
            bow, "_step_physics", lambda _d, inf, _a, _ret=spike_data, **_kw: (_ret, inf, jnp.zeros(15))
        )
        sb1 = bow.step(sb, jnp.zeros(15, dtype=jnp.float32))
        assert np.isclose(float(sb1.metrics["reward/vertical_accel"]), expected_clipped, rtol=1e-5)


def test_tier3_probe_does_not_import_torch():
    code = (
        "import sys; "
        "from microduck_tpu.rl.checkpoint import probe_tier3_cache_writable; "
        "assert 'torch' not in sys.modules, 'torch imported prematurely!'; "
        "assert probe_tier3_cache_writable('') is False; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "OK" in proc.stdout
