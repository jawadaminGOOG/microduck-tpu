"""Post-training parity gate: MJX ``jax_op`` approximation vs. real CPU MuJoCo.

Checks every layer between the TPU training custom op and full-mesh CPU MuJoCo:
  1. Model parity: ``primitive`` vs ``mesh`` mass, inertia, CoM, armature, and
     foot contact parameters (must match identically).
  2. 3-way actor parity (with ``--checkpoint``): PyTorch ``Actor`` vs. JAX
     ``actor_mean_jax`` vs. exported ``policy.onnx`` on in-distribution
     observations, plus on-policy ``log_prob`` parity.
  3. Closed-loop physics parity (fixed deterministic lag, default 4 substeps):
     exact MJX f32 ``prod_plant.advance`` (``sparse``, ``highest``, ``10/20``
     iters, ``quadratic_sign_gate=False``) vs. CPU MuJoCo f64 across:
       - ``cpu_prim_f64_10_qsgF`` (isolates MJX f32 vs. CPU MuJoCo f64)
       - ``cpu_prim_f64_50_qsgT`` (isolates solver iterations + BAM sign gate)
       - ``cpu_mesh_gc_50_qsgT`` (isolates primitive vs. full-mesh ``groundcontact``)
       - ``cpu_mesh_allcol_50_qsgT`` (70-geom ``allcollisions``)
  4. Multi-seed stochastic 200 Hz delay (3-6 steps) CPU ``sim2sim`` comparison
     (``primitive`` vs. ``groundcontact`` vs. ``allcollisions`` vs.
     ``walk_backlash``, plus optional upstream ``Rhoban/bam``).
  5. Optional full-DR fused ``rollout_op`` reward check (``--checkpoint`` +
     ``--metrics-json``): compares CPU-JAX ``make_jax_rollout_fn`` reward
     against the on-TPU logged ``final_mean_reward``.

Pass ``--skip-mjx`` to run checks 1 and 4 inside the isolated ``.venv-eval``
environment (no JAX or PyTorch required).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

# Pin JAX to CPU before any transitive JAX import.
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def check_model_parity(assets_dir: str | None = None) -> dict[str, Any]:
    """Compare mass, inertia, CoM, armature, and foot contact params (primitive vs mesh)."""
    from microduck_tpu.envs.prod_model import build_prod_model

    mp, lp, _, _ = build_prod_model("walk", collision_mode="primitive", assets_dir=assets_dir)
    mm, lm, _, _ = build_prod_model("walk", collision_mode="mesh", assets_dir=assets_dir)
    return {
        "total_mass_kg": float(mp.body_mass.sum()),
        "max_abs_body_mass": float(np.max(np.abs(mp.body_mass - mm.body_mass))),
        "max_abs_body_inertia": float(np.max(np.abs(mp.body_inertia - mm.body_inertia))),
        "max_abs_body_ipos": float(np.max(np.abs(mp.body_ipos - mm.body_ipos))),
        "max_abs_body_iquat": float(np.max(np.abs(mp.body_iquat - mm.body_iquat))),
        "max_abs_dof_armature": float(np.max(np.abs(mp.dof_armature - mm.dof_armature))),
        "max_abs_foot_friction": float(
            np.max(np.abs(mp.geom_friction[lp.foot_geoms] - mm.geom_friction[lm.foot_geoms]))
        ),
        "max_abs_foot_solref": float(
            np.max(np.abs(mp.geom_solref[lp.foot_geoms] - mm.geom_solref[lm.foot_geoms]))
        ),
        "max_abs_foot_solimp": float(
            np.max(np.abs(mp.geom_solimp[lp.foot_geoms] - mm.geom_solimp[lm.foot_geoms]))
        ),
        "foot_condim_match": bool(
            np.array_equal(mp.geom_condim[lp.foot_geoms], mm.geom_condim[lm.foot_geoms])
        ),
    }


def check_actor_parity(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    *,
    num_samples: int = 1000,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify 3-way PyTorch / JAX / ONNX parity on in-distribution observations."""
    import jax
    import jax.numpy as jnp
    import onnxruntime as ort
    import torch

    from microduck_tpu.bridge.actor_jax import actor_mean_jax, gaussian_log_prob_jax
    from microduck_tpu.rl.checkpoint import load_checkpoint
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.normalizer import RunningNormalizer

    jax.config.update("jax_default_matmul_precision", "highest")
    torch.set_float32_matmul_precision("highest")

    ck, _ = load_checkpoint(checkpoint_path)
    tr = ck["trainer"]
    ppo_raw = ck.get("ppo_config") or {}
    obs_dim = int(ck["obs_dim"])
    act_dim = int(ck["action_dim"])
    ac = ActorCritic(
        obs_dim=obs_dim,
        priv_dim=int(ck["priv_dim"]),
        action_dim=act_dim,
        hidden_sizes=tuple(ppo_raw.get("hidden_sizes", (512, 256, 128))),
        std_min=float(ppo_raw.get("std_min", 1e-4)),
        obs_norm_eps=float(ppo_raw.get("obs_norm_eps", 1e-2)),
    )
    ac.load_state_dict(tr["model"])
    ac.eval()
    norm = RunningNormalizer(obs_dim)
    norm.load_state_dict(tr["obs_norm"])
    mt, st = norm.frozen_stats()

    rng = np.random.default_rng(seed)
    obs = (mt.numpy() + st.numpy() * rng.standard_normal((num_samples, obs_dim))).astype(np.float32)
    with torch.no_grad():
        obs_t = torch.from_numpy(obs)
        t_mean_t = ac.actor.mean(obs_t, mt, st)
        sig = ac.actor.clamped_std()
        acts_t = t_mean_t + sig * torch.from_numpy(
            rng.standard_normal((num_samples, act_dim)).astype(np.float32)
        )
        t_lp_t, _, _ = ac.actor.evaluate_actions(obs_t, acts_t, mt, st)
        t_mean = t_mean_t.numpy()
        t_lp = t_lp_t.numpy()

    j_params = [jnp.asarray(p.detach().numpy()) for p in ac.actor.flat_params()]
    j_mean_arr = actor_mean_jax(
        jnp.asarray(obs),
        j_params,
        jnp.asarray(mt.numpy()),
        jnp.asarray(st.numpy()),
        obs_norm_eps=ac.actor.obs_norm_eps,
    )
    j_mean = np.asarray(j_mean_arr)
    j_lp = np.asarray(
        gaussian_log_prob_jax(
            jnp.asarray(acts_t.numpy()),
            j_mean_arr,
            jnp.maximum(j_params[-1], ac.actor.std_min),
        )
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    o_mean = np.concatenate(
        [sess.run(["actions"], {"obs": obs[i : i + 1]})[0] for i in range(num_samples)],
        axis=0,
    )
    return {
        "num_samples": num_samples,
        "max_abs_torch_vs_jax": float(np.max(np.abs(t_mean - j_mean))),
        "max_abs_torch_vs_onnx": float(np.max(np.abs(t_mean - o_mean))),
        "max_abs_jax_vs_onnx": float(np.max(np.abs(j_mean - o_mean))),
        "max_abs_logprob_torch_vs_jax": float(np.max(np.abs(t_lp - j_lp))),
        "mean_on_policy_logprob": float(np.mean(t_lp)),
    }


def _expand_script(segments: Sequence[Any], ctrl_dt: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    import math

    from microduck_tpu.envs import layout as L

    twists, heads, mouths, labels = [], [], [], []
    for seg in segments:
        n = max(1, round(seg.duration_s / ctrl_dt))
        for k in range(n):
            ph = 2.0 * math.pi * k / max(n, 1)
            hd = np.array(
                [
                    seg.head_pose[0],
                    seg.head_pose[1] + seg.head_pitch_amp * math.sin(2.0 * ph),
                    seg.head_pose[2] + seg.head_yaw_amp * math.sin(ph),
                    seg.head_pose[3] + seg.head_roll_amp * math.sin(ph),
                ],
                dtype=np.float32,
            )
            mouth = float(seg.mouth_cmd)
            if seg.mouth_talk_amp > 0.0:
                mouth = float(
                    np.clip(
                        mouth + seg.mouth_talk_amp * abs(math.sin(6.0 * ph)),
                        L.MOUTH_CLOSED,
                        L.MOUTH_OPEN,
                    )
                )
            twists.append(np.asarray(seg.twist, dtype=np.float32))
            heads.append(hd)
            mouths.append(mouth)
            labels.append(seg.label)
    return np.stack(twists), np.stack(heads), np.asarray(mouths, dtype=np.float32), labels


def _run_mjx_fixed_lag(
    onnx_path: str | Path,
    segments: Sequence[Any],
    *,
    lag: int,
    vin: float,
    vin_drop_gain: float,
    assets_dir: str | None,
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    from microduck_tpu.envs import layout as L
    from microduck_tpu.envs import prod_plant
    from microduck_tpu.envs.prod_actuator import DEFAULT_VIN_MIN, load_mixed_bam
    from microduck_tpu.envs.prod_model import build_prod_model
    from microduck_tpu.eval.sim2sim import OnnxPolicySession

    jax.config.update("jax_default_matmul_precision", "highest")
    bam = load_mixed_bam(quadratic_sign_gate=False, dtype=np.float32)
    mj_model, layout, _, _ = build_prod_model(
        "walk",
        collision_mode="primitive",
        assets_dir=assets_dir,
        bam=bam,
        iterations=10,
        ls_iterations=20,
        mjx_jacobian="sparse",
        keep_positive_frictionloss=True,
    )
    mjx_model = mjx.put_model(mj_model, impl="jax")
    wiring = prod_plant.wire(mj_model, layout, vin_min=DEFAULT_VIN_MIN)

    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = mj_model.key_qpos[layout.keyframes["STAND"]]
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)
    data = mjx.put_data(mj_model, mj_data, impl="jax", naconmax=64, njmax=1500)
    servos = prod_plant.rest(L.N_JOINTS, vin=vin, vin_drop_gain=vin_drop_gain)

    home = np.asarray(L.HOME_POSE, dtype=np.float32)
    history = jnp.tile(jnp.asarray(home), (max(7, lag + 1), 1))
    lags = jnp.full((4,), lag, dtype=jnp.int32)
    imu_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    if imu_id < 0:
        raise ValueError("Missing required sensor 'imu_ang_vel'.")
    imu_adr = int(mj_model.sensor_adr[imu_id])
    mouth_site = int(layout.mouth_tip_site)

    @jax.jit
    def step_fn(d, sv, hist, target):
        d2, sv2, hist2, _ = prod_plant.advance(
            mjx_model, d, sv, bam, target, wiring, 4, history=hist, substep_lags=lags
        )
        return d2, sv2, hist2, d2.qpos, d2.qvel, d2.sensordata, d2.site_xpos[mouth_site]

    sess = OnnxPolicySession(onnx_path)
    twists, heads, mouths, labels = _expand_script(segments)
    last_act = np.zeros(L.N_JOINTS, dtype=np.float32)
    prev_vel = np.zeros(L.N_JOINTS, dtype=np.float32)
    qpos_np = np.asarray(mj_data.qpos, dtype=np.float64)
    qvel_np = np.asarray(mj_data.qvel, dtype=np.float64)
    sdata_np = np.asarray(mj_data.sensordata, dtype=np.float64)
    rot = np.zeros(9, dtype=np.float64)

    qpos_h, vx_h, wz_h, pitch_h, mouth_h, hroll_h = [], [], [], [], [], []
    for i in range(len(labels)):
        gyro = sdata_np[imu_adr : imu_adr + 3].astype(np.float32)
        mujoco.mju_quat2Mat(rot, np.ascontiguousarray(qpos_np[3:7], dtype=np.float64))
        rm = rot.reshape(3, 3)
        grav = (-rm.T[:, 2]).astype(np.float32)
        pos = qpos_np[layout.actuated_qpos_adr].astype(np.float32)
        vel = qvel_np[layout.actuated_qvel_adr].astype(np.float32)
        obs_vel = prev_vel.copy()
        prev_vel = vel.copy()
        obs = np.concatenate([
            gyro, grav, pos - home, obs_vel, last_act,
            twists[i], heads[i], np.zeros(6, dtype=np.float32),
            np.array([mouths[i]], dtype=np.float32),
        ])
        act = sess.act(obs, mouth_cmd=float(mouths[i]), action_scale=1.0)
        last_act = act.copy()
        data, servos, history, qp, qv, sd, ms = step_fn(
            data, servos, history, jnp.asarray(home + act, dtype=jnp.float32)
        )
        qpos_np = np.asarray(qp, dtype=np.float64)
        qvel_np = np.asarray(qv, dtype=np.float64)
        sdata_np = np.asarray(sd, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, np.ascontiguousarray(qpos_np[3:7], dtype=np.float64))
        rm = rot.reshape(3, 3)
        v_body = rm.T @ qvel_np[0:3]
        g_b = -rm.T[:, 2]
        qpos_h.append(qpos_np.copy())
        vx_h.append(float(v_body[0]))
        wz_h.append(float(qvel_np[5]))
        pitch_h.append(math.atan2(float(g_b[0]), math.hypot(float(g_b[1]), float(g_b[2]))))
        mouth_h.append(float(np.asarray(ms)[2]))
        hroll_h.append(float(qpos_np[layout.actuated_qpos_adr[L.JOINT_INDEX["head_roll"]]]))
    return {
        "qpos": np.stack(qpos_h),
        "vx": np.asarray(vx_h),
        "wz": np.asarray(wz_h),
        "pitch": np.asarray(pitch_h),
        "mouth_z": np.asarray(mouth_h),
        "hroll": np.asarray(hroll_h),
        "labels": labels,
    }


def _run_cpu_fixed_lag(
    onnx_path: str | Path,
    segments: Sequence[Any],
    *,
    variant: str,
    collision_mode: str,
    lag: int,
    vin: float,
    vin_drop_gain: float,
    iterations: int,
    ls_iterations: int,
    quadratic_sign_gate: bool,
    assets_dir: str | None,
) -> dict[str, Any]:
    import mujoco

    from microduck_tpu.envs import layout as L
    from microduck_tpu.envs.prod_actuator import drive_numpy, load_mixed_bam
    from microduck_tpu.envs.prod_model import build_prod_model
    from microduck_tpu.eval.sim2sim import OnnxPolicySession, _dof_friction_force_cpu

    bam = load_mixed_bam(quadratic_sign_gate=quadratic_sign_gate, dtype=np.float64)
    model, layout, _, _ = build_prod_model(
        variant,
        collision_mode=collision_mode,
        assets_dir=assets_dir,
        bam=bam,
        iterations=iterations,
        ls_iterations=ls_iterations,
        mjx_jacobian="auto",
        maxhullvert=None,
        keep_positive_frictionloss=False,
    )
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[layout.keyframes["STAND"]]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    home = np.asarray(L.HOME_POSE, dtype=np.float32)
    history = np.tile(home.astype(np.float64), (max(7, lag + 1), 1))
    prev_tau = np.zeros(L.N_JOINTS, dtype=np.float64)
    dofs = layout.actuated_qvel_adr
    imu_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    if imu_id < 0:
        raise ValueError("Missing required sensor 'imu_ang_vel'.")
    imu_adr = int(model.sensor_adr[imu_id])
    mouth_site = int(layout.mouth_tip_site)

    sess = OnnxPolicySession(onnx_path)
    twists, heads, mouths, labels = _expand_script(segments)
    last_act = np.zeros(L.N_JOINTS, dtype=np.float32)
    prev_vel = np.zeros(L.N_JOINTS, dtype=np.float32)
    rot = np.zeros(9, dtype=np.float64)

    qpos_h, vx_h, wz_h, pitch_h, mouth_h, hroll_h = [], [], [], [], [], []
    for i in range(len(labels)):
        gyro = data.sensordata[imu_adr : imu_adr + 3].astype(np.float32)
        mujoco.mju_quat2Mat(rot, data.qpos[3:7].copy())
        rm = rot.reshape(3, 3)
        grav = (-rm.T[:, 2]).astype(np.float32)
        pos = data.qpos[layout.actuated_qpos_adr].astype(np.float32)
        vel = data.qvel[dofs].astype(np.float32)
        obs_vel = prev_vel.copy()
        prev_vel = vel.copy()
        obs = np.concatenate([
            gyro, grav, pos - home, obs_vel, last_act,
            twists[i], heads[i], np.zeros(6, dtype=np.float32),
            np.array([mouths[i]], dtype=np.float32),
        ])
        act = sess.act(obs, mouth_cmd=float(mouths[i]), action_scale=1.0)
        last_act = act.copy()
        target = (home + act).astype(np.float64)
        for _ in range(4):
            history = np.roll(history, 1, axis=0)
            history[0] = target
            held = history[lag]
            qfrc_f = _dof_friction_force_cpu(model, data)
            ext = -data.qfrc_bias[dofs] + data.qfrc_constraint[dofs] - qfrc_f[dofs]
            tau, fl, damp, _ = drive_numpy(
                bam, held, data.qpos[layout.actuated_qpos_adr], data.qvel[dofs],
                ext, data.qfrc_actuator[dofs], prev_tau, vin, vin_drop_gain=vin_drop_gain,
            )
            model.dof_frictionloss[dofs] = fl
            model.dof_damping[dofs] = damp
            data.ctrl[: L.N_JOINTS] = tau
            prev_tau = tau.copy()
            mujoco.mj_step(model, data)
        mujoco.mju_quat2Mat(rot, data.qpos[3:7].copy())
        rm = rot.reshape(3, 3)
        v_body = rm.T @ data.qvel[0:3]
        g_b = -rm.T[:, 2]
        qpos_h.append(data.qpos.copy())
        vx_h.append(float(v_body[0]))
        wz_h.append(float(data.qvel[5]))
        pitch_h.append(math.atan2(float(g_b[0]), math.hypot(float(g_b[1]), float(g_b[2]))))
        mouth_h.append(float(data.site_xpos[mouth_site, 2]))
        hroll_h.append(float(data.qpos[layout.actuated_qpos_adr[L.JOINT_INDEX["head_roll"]]]))
    return {
        "qpos": np.stack(qpos_h),
        "vx": np.asarray(vx_h),
        "wz": np.asarray(wz_h),
        "pitch": np.asarray(pitch_h),
        "mouth_z": np.asarray(mouth_h),
        "hroll": np.asarray(hroll_h),
        "labels": labels,
    }


def _seg_mean(arr: np.ndarray, labels: list[str], target: str) -> float:
    idx = [i for i, lb in enumerate(labels) if lb == target]
    return float(np.mean(arr[idx])) if idx else float("nan")


def _summarize_trace(mode: str, trace: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    n = len(trace["labels"])
    idx24 = min(23, n - 1)
    row: dict[str, Any] = {
        "dq_step1": float(np.max(np.abs(trace["qpos"][0] - ref["qpos"][0]))),
        "dq_step24": float(np.max(np.abs(trace["qpos"][idx24] - ref["qpos"][idx24]))),
        "joint_mae_rad": float(np.mean(np.abs(trace["qpos"][:, 7:] - ref["qpos"][:, 7:]))),
        "final_trunk_z": float(trace["qpos"][-1, 2]),
        "has_nan": bool(
            not all(
                np.isfinite(trace[k]).all()
                for k in ("qpos", "vx", "wz", "pitch", "mouth_z", "hroll")
            )
        ),
    }
    lb = trace["labels"]
    if mode == "walk":
        row.update({
            "fwd_vx": _seg_mean(trace["vx"], lb, "Walk +0.20 m/s"),
            "back_vx": _seg_mean(trace["vx"], lb, "Walk Back"),
            "turn_left_wz": _seg_mean(trace["wz"], lb, "Turn Left"),
            "turn_right_wz": _seg_mean(trace["wz"], lb, "Turn Right"),
        })
    else:
        hold_label = "Greeting Bow" if "Greeting Bow" in lb else "Hold"
        row.update({
            "pitch_max_rad": float(np.max(trace["pitch"])),
            "mouth_min_m": float(np.min(trace["mouth_z"])),
            "hold_head_roll_rad": _seg_mean(trace["hroll"], lb, hold_label),
        })
    return row


def check_multiseed_cpu(
    mode: str,
    onnx_path: str | Path,
    segments: Sequence[Any],
    *,
    seeds: int,
    vin: float,
    vin_drop_gain: float,
    use_upstream_bam: bool,
    assets_dir: str | None,
) -> dict[str, Any]:
    """Compare stochastic 200 Hz (3-6 step) delay across CPU MuJoCo variants."""
    from microduck_tpu.eval.sim2sim import run_sim2sim

    configs: list[tuple[str, dict[str, Any]]] = [
        ("cpu_prim_10_20", {"variant": "walk", "collision_mode": "primitive", "solver_iterations": 10, "solver_ls_iterations": 20}),
        ("cpu_prim_50_50", {"variant": "walk", "collision_mode": "primitive", "solver_iterations": 50, "solver_ls_iterations": 50}),
        ("cpu_gc_mesh", {"variant": "groundcontact", "collision_mode": "mesh", "solver_iterations": 50, "solver_ls_iterations": 50}),
        ("cpu_allcol", {"variant": "allcollisions", "collision_mode": "mesh", "solver_iterations": 50, "solver_ls_iterations": 50}),
        ("cpu_backlash", {"variant": "walk_backlash", "collision_mode": "mesh", "solver_iterations": 50, "solver_ls_iterations": 50}),
    ]
    if use_upstream_bam:
        configs.append((
            "cpu_gc_upstream_bam",
            {"variant": "groundcontact", "collision_mode": "mesh", "use_upstream_bam": True},
        ))

    out: dict[str, Any] = {}
    for name, kw in configs:
        tels = [
            run_sim2sim(
                onnx_path, segments, seed=s, vin=vin, vin_drop_gain=vin_drop_gain,
                assets_dir=assets_dir, **kw,
            )[0]
            for s in range(seeds)
        ]
        entry: dict[str, Any] = {
            "survived": sum(1 for t in tels if t.survived),
            "seeds": seeds,
            "has_nan": any(t.has_nan for t in tels),
            "mean_max_tilt_deg": float(np.mean([t.max_tilt_deg for t in tels])),
            "max_servo_floor_contacts": max(t.servo_floor_contacts for t in tels),
            "max_mg_supply_current_a": float(max(t.peak_mg_supply_current_a for t in tels)),
        }
        if mode == "walk":
            fwds = [next((s.mean_vx for s in t.segments if s.label == "Walk +0.20 m/s"), float("nan")) for t in tels]
            backs = [next((s.mean_vx for s in t.segments if s.label == "Walk Back"), float("nan")) for t in tels]
            tls = [next((s.mean_wz for s in t.segments if s.label == "Turn Left"), float("nan")) for t in tels]
            trs = [next((s.mean_wz for s in t.segments if s.label == "Turn Right"), float("nan")) for t in tels]
            entry.update({
                "fwd_vx_mean": float(np.mean(fwds)),
                "fwd_vx_std": float(np.std(fwds)),
                "back_vx_mean": float(np.mean(backs)),
                "turn_left_wz_mean": float(np.mean(tls)),
                "turn_right_wz_mean": float(np.mean(trs)),
                "vx_rmse_mean": float(np.mean([t.vx_rmse for t in tels])),
                "wz_rmse_mean": float(np.mean([t.wz_rmse for t in tels])),
            })
        else:
            entry.update({
                "pitch_max_rad_mean": float(np.mean([t.max_trunk_pitch_rad for t in tels])),
                "mouth_min_m_mean": float(np.mean([t.min_mouth_z for t in tels])),
                "disp_mm_mean": float(np.mean([t.displacement_xy_m * 1000.0 for t in tels])),
            })
        out[name] = entry
    return out


def check_fused_rollout_reward(
    checkpoint_path: str | Path,
    metrics_json_path: str | Path,
    *,
    num_envs: int = 16,
    scans: int = 6,
    warmup_scans: int = 2,
    assets_dir: str | None = None,
    seed: int = 999,
) -> dict[str, Any]:
    """Compare CPU-JAX fused 24-step full-DR rollout reward to TPU-logged final reward."""
    import jax
    import jax.numpy as jnp

    from microduck_tpu.bridge.fused_rollout import (
        build_bridge_spec,
        make_jax_reset_fn,
        make_jax_rollout_fn,
    )
    from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
    from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig
    from microduck_tpu.envs.registry import create_env
    from microduck_tpu.rl.checkpoint import load_checkpoint
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.normalizer import RunningNormalizer

    jax.config.update("jax_default_matmul_precision", "highest")
    ck, _ = load_checkpoint(checkpoint_path)
    metrics = json.loads(Path(metrics_json_path).read_text(encoding="utf-8"))
    tpu_rew = float(metrics["summary"]["final_mean_reward"])

    tr = ck["trainer"]
    bcfg = BridgeConfig(**ck["bridge_config"])
    pcfg = PPOConfig(**ck["ppo_config"])
    ac = ActorCritic(
        obs_dim=int(ck["obs_dim"]),
        priv_dim=int(ck["priv_dim"]),
        action_dim=int(ck["action_dim"]),
        hidden_sizes=tuple(pcfg.hidden_sizes),
        std_min=float(pcfg.std_min),
        obs_norm_eps=float(pcfg.obs_norm_eps),
    )
    ac.load_state_dict(tr["model"])
    norm = RunningNormalizer(int(ck["obs_dim"]))
    norm.load_state_dict(tr["obs_norm"])
    mt, st = norm.frozen_stats()
    jp = [jnp.asarray(p.detach().numpy()) for p in ac.actor.flat_params()]

    ec_raw = dict(ck["env_config"])
    ep_len = int(ec_raw["episode_length"])
    ecfg = EnvConfig(
        task=ec_raw["task"],
        variant=ec_raw.get("variant", "walk"),
        collision_mode=ec_raw.get("collision_mode", "primitive"),
        num_envs=num_envs,
        global_num_envs=num_envs,
        episode_length=ep_len,
        mjx_jacobian=ec_raw.get("mjx_jacobian", "sparse"),
        assets_dir=assets_dir,
        trick_spec_path=ec_raw.get("trick_spec_path"),
    )
    env = create_env(ecfg)
    wrapper = RolloutResetWrapper(env, num_envs=num_envs, episode_length=ep_len, global_num_envs=num_envs)
    spec = build_bridge_spec(wrapper, bridge_cfg=bcfg, ppo_cfg=pcfg)
    reset_fn = jax.jit(make_jax_reset_fn(wrapper, spec))
    roll_fn = jax.jit(make_jax_rollout_fn(wrapper, spec))

    # Evaluate at the start of the final logged iteration so curriculum stage matches TPU.
    raw_global_envs = ec_raw.get("global_num_envs")
    orig_global_envs = (
        int(raw_global_envs)
        if raw_global_envs is not None
        else int(ec_raw.get("num_envs") or 4096)
    )
    orig_step_batch = orig_global_envs * int(bcfg.unroll_length)
    exp_step = max(0, int(ck["global_step"]) - orig_step_batch)
    init_el = jnp.asarray(min(exp_step // num_envs, wrapper.max_elapsed), dtype=jnp.int32)
    leaves = reset_fn(make_legacy_rngs(seed, num_envs), init_el)
    act_rngs = make_legacy_rngs(seed + 2, num_envs)

    rews, dones = [], []
    for s in range(scans):
        out = roll_fn(leaves, jp, jnp.asarray(mt.numpy()), jnp.asarray(st.numpy()), act_rngs)
        leaves, act_rngs = out[0], out[1]
        if s >= warmup_scans:
            rews.append(float(np.mean(np.asarray(out[7]))))
            dones.append(float(np.mean(np.asarray(out[8]))))
    cpu_mean = float(np.mean(rews))
    return {
        "num_envs": num_envs,
        "evaluated_steps": num_envs * int(bcfg.unroll_length) * len(rews),
        "cpu_jax_mean_reward": cpu_mean,
        "cpu_jax_std_reward": float(np.std(rews)),
        "tpu_logged_mean_reward": tpu_rew,
        "diff": cpu_mean - tpu_rew,
        "cpu_jax_done_fraction": float(np.mean(dones)),
    }


def _is_finite_num(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        return False
    return math.isfinite(float(val))


def _within_limit(val: Any, limit: Any) -> bool:
    if not _is_finite_num(val) or not _is_finite_num(limit):
        return False
    fv = float(val)
    fl = float(limit)
    return fl >= 0.0 and fv <= fl


def sanitize_for_json(obj: Any) -> Any:
    """Replace non-finite floats with ``None`` so failing reports serialize as strict JSON."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    return obj


def evaluate_gates(
    report: dict[str, Any],
    *,
    max_actor_diff: float,
    max_logprob_diff: float = 1e-4,
    max_mjx_dq24: float,
    max_mesh_vx_gap: float,
    max_mesh_wz_gap: float,
    max_mesh_pitch_gap: float,
    max_reward_diff: float | None = None,
) -> list[str]:
    """Return human-readable failure reasons (empty list = all gates passed)."""
    failures: list[str] = []
    mp = report["model_parity"]
    for k in (
        "max_abs_body_mass",
        "max_abs_body_inertia",
        "max_abs_body_ipos",
        "max_abs_body_iquat",
        "max_abs_dof_armature",
        "max_abs_foot_friction",
        "max_abs_foot_solref",
        "max_abs_foot_solimp",
    ):
        val = mp.get(k)
        if not _within_limit(val, 1e-12):
            failures.append(f"model_parity.{k}={val!r} exceeds or is invalid for limit 1e-12")
    if mp.get("foot_condim_match") is not True:
        failures.append("model_parity.foot_condim_match=False")

    ap = report.get("actor_parity")
    if ap is not None:
        for k in ("max_abs_torch_vs_jax", "max_abs_torch_vs_onnx", "max_abs_jax_vs_onnx"):
            val = ap.get(k)
            if not _within_limit(val, max_actor_diff):
                failures.append(f"actor_parity.{k}={val!r} > {max_actor_diff!r}")
        lp_val = ap.get("max_abs_logprob_torch_vs_jax")
        if not _within_limit(lp_val, max_logprob_diff):
            failures.append(
                f"actor_parity.max_abs_logprob_torch_vs_jax={lp_val!r} > {max_logprob_diff!r}"
            )

    fl = report.get("fixed_lag_parity")
    if fl is not None:
        if "mjx_prim_f32_10_qsgF" in fl and "cpu_prim_f64_10_qsgF" in fl:
            dq24 = fl["cpu_prim_f64_10_qsgF"].get("dq_step24")
            if not _within_limit(dq24, max_mjx_dq24):
                failures.append(f"mjx_vs_cpu_prim dq_step24={dq24!r} > {max_mjx_dq24!r}")
        for name, row in fl.items():
            if row["has_nan"]:
                failures.append(f"fixed_lag_parity.{name} produced NaN")

    ms = report.get("multiseed_cpu", {})
    for name, row in ms.items():
        if row["has_nan"] or row["survived"] < row["seeds"]:
            failures.append(f"multiseed.{name}: survived={row['survived']}/{row['seeds']} nan={row['has_nan']}")
        if row["max_servo_floor_contacts"] > 0:
            failures.append(f"multiseed.{name}: servo_floor_contacts={row['max_servo_floor_contacts']}")
    if "cpu_prim_10_20" in ms and "cpu_gc_mesh" in ms:
        p, m = ms["cpu_prim_10_20"], ms["cpu_gc_mesh"]
        if report["mode"] == "walk":
            dvx = abs(float(p["fwd_vx_mean"]) - float(m["fwd_vx_mean"]))
            dwz_l = abs(float(p["turn_left_wz_mean"]) - float(m["turn_left_wz_mean"]))
            dwz_r = abs(float(p["turn_right_wz_mean"]) - float(m["turn_right_wz_mean"]))
            if not _within_limit(dvx, max_mesh_vx_gap):
                failures.append(f"prim_vs_mesh |Δfwd_vx|={dvx!r} > {max_mesh_vx_gap!r} m/s")
            # Check left and right independently so a NaN on one side cannot be masked by max().
            if not _within_limit(dwz_l, max_mesh_wz_gap):
                failures.append(f"prim_vs_mesh |Δturn_left_wz|={dwz_l!r} > {max_mesh_wz_gap!r} rad/s")
            if not _within_limit(dwz_r, max_mesh_wz_gap):
                failures.append(f"prim_vs_mesh |Δturn_right_wz|={dwz_r!r} > {max_mesh_wz_gap!r} rad/s")
        else:
            dp = abs(float(p["pitch_max_rad_mean"]) - float(m["pitch_max_rad_mean"]))
            if not _within_limit(dp, max_mesh_pitch_gap):
                failures.append(f"prim_vs_mesh |Δpitch_max|={dp!r} > {max_mesh_pitch_gap!r} rad")

    fr = report.get("fused_rollout_reward")
    if fr is not None:
        for k in (
            "cpu_jax_mean_reward",
            "tpu_logged_mean_reward",
            "mean_reward",
            "tpu_final_mean_reward",
        ):
            if k in fr and not _is_finite_num(fr[k]):
                failures.append(f"fused_rollout_reward.{k}={fr[k]!r} is non-finite")
        diff = fr.get("diff")
        if not _is_finite_num(diff):
            failures.append(f"fused_rollout_reward.diff={diff!r} is non-finite")
        elif max_reward_diff is not None and not _within_limit(abs(float(diff)), max_reward_diff):
            failures.append(f"fused_rollout_reward.|diff|={abs(float(diff))!r} > {max_reward_diff!r}")
    return failures


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(
        description="Verify post-training parity between MJX jax_op approximation and CPU MuJoCo."
    )
    p.add_argument("--mode", choices=["walk", "bow", "trick"], required=True)
    p.add_argument("--onnx", required=True, help="Exported 65->15 policy.onnx.")
    p.add_argument("--checkpoint", default="", help="Optional .pt checkpoint for 3-way actor & reward parity.")
    p.add_argument("--metrics-json", default="", help="Optional TPU metrics.json for full-DR reward comparison.")
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--lag", type=int, default=4, help="Fixed 200 Hz substep lag for deterministic trace parity.")
    p.add_argument("--seeds", type=int, default=3, help="Seeds for stochastic-delay CPU ablation (0 to skip).")
    p.add_argument("--vin", type=float, default=7.5)
    p.add_argument("--vin-drop-gain", type=float, default=0.08)
    p.add_argument("--skip-mjx", action="store_true", help="Skip JAX/MJX & PyTorch checks (runs in .venv-eval).")
    p.add_argument("--use-upstream-bam", action="store_true", help="Include Rhoban/bam MujocoController row.")
    p.add_argument("--max-actor-diff", type=float, default=1e-5)
    p.add_argument("--max-logprob-diff", type=float, default=1e-4)
    p.add_argument("--max-mjx-dq24", type=float, default=1e-3)
    p.add_argument("--max-mesh-vx-gap", type=float, default=0.05)
    p.add_argument("--max-mesh-wz-gap", type=float, default=0.15)
    p.add_argument("--max-mesh-pitch-gap", type=float, default=0.05)
    p.add_argument(
        "--max-reward-diff",
        type=float,
        default=None,
        help="Optional |diff| gate for fused_rollout_reward (finiteness-checked only when omitted).",
    )
    p.add_argument("--fail-on-mismatch", action="store_true", help="Exit 1 if any parity gate fails.")
    p.add_argument("--out-json", default="")
    args = p.parse_args(argv)

    if args.lag < 0:
        raise ValueError(f"--lag must be >= 0, got {args.lag}.")
    if args.seeds < 0:
        raise ValueError(f"--seeds must be >= 0, got {args.seeds}.")
    for flag, val in (
        ("--max-actor-diff", args.max_actor_diff),
        ("--max-logprob-diff", args.max_logprob_diff),
        ("--max-mjx-dq24", args.max_mjx_dq24),
        ("--max-mesh-vx-gap", args.max_mesh_vx_gap),
        ("--max-mesh-wz-gap", args.max_mesh_wz_gap),
        ("--max-mesh-pitch-gap", args.max_mesh_pitch_gap),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{flag} must be finite and >= 0, got {val!r}.")
    if args.max_reward_diff is not None and (
        not math.isfinite(args.max_reward_diff) or args.max_reward_diff < 0.0
    ):
        raise ValueError(f"--max-reward-diff must be finite and >= 0, got {args.max_reward_diff!r}.")
    if args.skip_mjx and (args.checkpoint or args.metrics_json):
        raise ValueError("--skip-mjx cannot be combined with --checkpoint or --metrics-json.")
    if args.metrics_json and not args.checkpoint:
        raise ValueError("--metrics-json requires --checkpoint.")

    from microduck_tpu.eval.sim2sim import (
        CommandSegment,
        default_bow_script,
        default_walk_script,
    )

    if args.mode == "walk":
        segments = default_walk_script()
    elif args.mode == "bow":
        segments = default_bow_script()
    else:
        segments = [
            CommandSegment(label="Stand", duration_s=0.8, twist=(0.0, 0.0, 0.0)),
            CommandSegment(label="Hold", duration_s=2.4, twist=(1.0, 0.0, 0.0)),
            CommandSegment(label="Unwind", duration_s=1.5, twist=(0.0, 0.0, 0.0)),
        ]

    report: dict[str, Any] = {
        "mode": args.mode,
        "onnx": str(args.onnx),
        "model_parity": check_model_parity(args.assets_dir),
    }
    if args.checkpoint:
        report["actor_parity"] = check_actor_parity(args.checkpoint, args.onnx)

    if not args.skip_mjx:
        mjx_tr = _run_mjx_fixed_lag(
            args.onnx, segments, lag=args.lag, vin=args.vin,
            vin_drop_gain=args.vin_drop_gain, assets_dir=args.assets_dir,
        )
        cpu_specs = [
            ("cpu_prim_f64_10_qsgF", "walk", "primitive", 10, 20, False),
            ("cpu_prim_f64_50_qsgT", "walk", "primitive", 50, 50, True),
            ("cpu_mesh_gc_50_qsgT", "groundcontact", "mesh", 50, 50, True),
            ("cpu_mesh_allcol_50_qsgT", "allcollisions", "mesh", 50, 50, True),
        ]
        fl: dict[str, Any] = {"mjx_prim_f32_10_qsgF": _summarize_trace(args.mode, mjx_tr, mjx_tr)}
        for name, var, col, it, ls, qsg in cpu_specs:
            tr = _run_cpu_fixed_lag(
                args.onnx, segments, variant=var, collision_mode=col, lag=args.lag,
                vin=args.vin, vin_drop_gain=args.vin_drop_gain,
                iterations=it, ls_iterations=ls, quadratic_sign_gate=qsg,
                assets_dir=args.assets_dir,
            )
            fl[name] = _summarize_trace(args.mode, tr, mjx_tr)
        report["fixed_lag_parity"] = fl

    if args.seeds > 0:
        report["multiseed_cpu"] = check_multiseed_cpu(
            args.mode, args.onnx, segments, seeds=args.seeds,
            vin=args.vin, vin_drop_gain=args.vin_drop_gain,
            use_upstream_bam=args.use_upstream_bam, assets_dir=args.assets_dir,
        )

    if args.metrics_json:
        report["fused_rollout_reward"] = check_fused_rollout_reward(
            args.checkpoint, args.metrics_json, assets_dir=args.assets_dir,
        )

    failures = evaluate_gates(
        report,
        max_actor_diff=args.max_actor_diff,
        max_logprob_diff=args.max_logprob_diff,
        max_mjx_dq24=args.max_mjx_dq24,
        max_mesh_vx_gap=args.max_mesh_vx_gap,
        max_mesh_wz_gap=args.max_mesh_wz_gap,
        max_mesh_pitch_gap=args.max_mesh_pitch_gap,
        max_reward_diff=args.max_reward_diff,
    )
    report["passed"] = len(failures) == 0
    report["failures"] = failures
    safe_report = sanitize_for_json(report)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(safe_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PARITY_RESULT_JSON=" + json.dumps(safe_report, allow_nan=False), flush=True)
    if args.fail_on_mismatch and failures:
        sys.exit(1)
    return report


if __name__ == "__main__":
    main()
