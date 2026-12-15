"""Headless full-mesh CPU MuJoCo sim-to-sim rehearsal & safety telemetry gate.

Evaluates exported static ``[1, 65] -> [1, 15]`` (``mouth-v1``) ONNX policies on
the **unmodified full-mesh** Dec-2026 Microduck scenes (``groundcontact``,
``walk``, ``walk_backlash``, ``allcollisions``) with:
  - Mixed 5 MG + 10 PG quadratic 1 A supply-current-limit BAM M6 (single battery,
    ``quadratic_sign_gate=True`` matching ``bam.mujoco.MujocoController`` to 1e-12,
    or optionally delegating to ``bam.mujoco.MujocoController`` directly).
  - 200 Hz (per-substep) command-delay ring buffer (``lag in [3, 6]``).
  - Exact ``mouth="robot"`` runtime semantics (mirrors ``infer_policy.py:963-966``).
  - Scripted multi-segment rollouts with **multi-policy hot-swap** (e.g.
    ``walk -> greeting_bow (hold) -> unwind (idle) -> walk``) and optional
    velocity push perturbations.
  - Full safety telemetry (``|a_z|``, ``*_servo_collision`` floor contacts,
    ``action_rate``, peak motor torque, peak supply current, fall detection).
  - Optional direct validation against upstream ``mjlab_microduck.publish.manifest``
    (``check_onnx``, ``smoke_run_onnx``, ``validate_manifest``) and ``PolicyInference``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort

from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_actuator import (
    DEFAULT_DELAY_MAX_LAG,
    DEFAULT_DELAY_MIN_LAG,
    DEFAULT_KP_FW,
    DEFAULT_VIN,
    DEFAULT_VIN_MIN,
    NO_CURRENT_LIMIT,
    MixedBam,
    drive_numpy,
    load_mixed_bam,
)
from microduck_tpu.envs.prod_model import ProdLayout, build_prod_model

_FRICTION_DOF = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)


@dataclass(frozen=True)
class CommandSegment:
    """One scripted command segment in a sim-to-sim rehearsal."""

    duration_s: float
    policy: str = "default"
    twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    body_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mouth_cmd: float = L.MOUTH_CLOSED
    # Optional sinusoidal head sweep amplitudes (for showcase clips).
    head_yaw_amp: float = 0.0
    head_pitch_amp: float = 0.0
    head_roll_amp: float = 0.0
    # Optional sinusoidal mouth lip-sync (simulating robot-owned speech).
    mouth_talk_amp: float = 0.0
    # Optional one-shot XY velocity push [m/s] applied at push_at_s within this segment.
    push_xy: tuple[float, float] | None = None
    push_at_s: float = 0.5
    label: str = ""


@dataclass(frozen=True)
class CameraSpec:
    """Tracking studio camera configuration for headless EGL rendering."""

    width: int = 640
    height: int = 480
    distance: float = 0.62
    elevation: float = -16.0
    azimuth_offset_deg: float = 135.0  # front-left 3/4 view when facing +X
    lookat_z: float = 0.14
    orbit_deg_per_s: float = 0.0
    track_xy: bool = True
    fps: int = 25
    shadowsize: int = 1024
    offsamples: int = 0

    def __post_init__(self) -> None:
        if self.fps <= 0:
            raise ValueError(f"CameraSpec.fps must be positive, got {self.fps}.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"CameraSpec dimensions must be positive, got {self.width}x{self.height}."
            )
        if self.shadowsize <= 0:
            raise ValueError(f"CameraSpec.shadowsize must be positive, got {self.shadowsize}.")
        if self.offsamples < 0:
            raise ValueError(f"CameraSpec.offsamples must be non-negative, got {self.offsamples}.")

    def render_stride(self, ctrl_dt: float = 0.02) -> int:
        if ctrl_dt <= 0.0:
            raise ValueError(f"ctrl_dt must be positive, got {ctrl_dt}.")
        return max(1, round((1.0 / self.fps) / ctrl_dt))

    def actual_fps(self, ctrl_dt: float = 0.02) -> float:
        return 1.0 / (self.render_stride(ctrl_dt) * ctrl_dt)


@dataclass
class SegmentSummary:
    label: str
    policy: str
    duration_s: float
    steps: int
    mean_vx: float
    mean_vy: float
    mean_wz: float
    target_twist: tuple[float, float, float]
    mean_trunk_pitch_rad: float
    max_trunk_pitch_rad: float
    mean_trunk_roll_rad: float
    mean_trunk_z: float
    min_mouth_z: float
    mean_head_roll_rad: float
    mean_head_yaw_rad: float
    mean_neck_pitch_rad: float
    mean_head_pitch_rad: float
    both_feet_contact_frac: float
    mean_left_foot_z: float
    mean_right_foot_z: float
    max_foot_z: float


@dataclass
class RolloutTelemetry:
    """Complete physics, tracking, and safety telemetry from one CPU MuJoCo rollout."""

    variant: str
    collision_mode: str
    bam_backend: str
    survived: bool
    fell_at_s: float | None
    has_nan: bool
    steps: int
    duration_s: float
    max_tilt_deg: float
    peak_abs_az_mps2: float
    rms_abs_az_mps2: float
    servo_floor_contacts: int
    servo_contact_geoms: list[str]
    self_collision_steps: int
    mean_action_rate_l2: float
    max_action_rate_l2: float
    peak_torque_nm: float
    peak_supply_current_a: float
    peak_mg_supply_current_a: float
    mean_vx: float
    mean_vy: float
    mean_wz: float
    vx_rmse: float
    wz_rmse: float
    displacement_xy_m: float
    final_trunk_z: float
    min_mouth_z: float
    max_trunk_pitch_rad: float
    min_trunk_pitch_rad: float
    max_abs_trunk_roll_rad: float
    mean_head_roll_rad: float
    max_abs_head_yaw_rad: float
    both_feet_contact_frac: float
    policy_switches: int
    segments: list[SegmentSummary] = field(default_factory=list)
    frame_labels: list[str] = field(default_factory=list)
    actual_fps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("frame_labels", None)
        return d


class SubstepCommandDelay:
    """200 Hz physics-step delay buffer matching ``infer_policy.py:BamCommandDelay``."""

    def __init__(
        self,
        min_lag: int = DEFAULT_DELAY_MIN_LAG,
        max_lag: int = DEFAULT_DELAY_MAX_LAG,
        seed: int = 0,
    ) -> None:
        self.min_lag = int(min_lag)
        self.max_lag = int(max_lag)
        self.rng = np.random.default_rng(seed)
        self.history: list[np.ndarray] = []

    def reset(self, target: np.ndarray) -> None:
        arr = np.asarray(target, dtype=np.float64).copy()
        self.history = [arr.copy() for _ in range(self.max_lag + 1)]

    def push_and_sample(self, target: np.ndarray) -> np.ndarray:
        self.history = self.history[1:] + [np.asarray(target, dtype=np.float64).copy()]
        if self.max_lag <= 0:
            return self.history[-1]
        lag = int(self.rng.integers(self.min_lag, self.max_lag + 1))
        return self.history[-1 - lag]


class OnnxPolicySession:
    """Validated single-policy ONNX wrapper enforcing ``obs``/``actions`` and ``mouth`` owner."""

    def __init__(self, path: str | Path, *, mouth_owner_override: str | None = None) -> None:
        self.path = Path(path)
        self.session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError(f"{self.path}: expected 1 input and 1 output tensor.")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        if (self.input_name, self.output_name) != ("obs", "actions"):
            raise ValueError(
                f"{self.path}: expected tensor names ('obs', 'actions'), "
                f"got ({self.input_name!r}, {self.output_name!r})."
            )
        in_shape = list(inputs[0].shape)
        out_shape = list(outputs[0].shape)
        if in_shape != [1, L.OBS_LEN] or out_shape != [1, L.ACTION_LEN]:
            raise ValueError(
                f"{self.path}: expected static shape [1, {L.OBS_LEN}] -> [1, {L.ACTION_LEN}], "
                f"got {in_shape} -> {out_shape}."
            )
        self.obs_dim = L.OBS_LEN
        self.action_dim = L.ACTION_LEN
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw_mouth = meta.get("mouth") or L.DEFAULT_MOUTH_OWNER
        self.mouth_owner = mouth_owner_override if mouth_owner_override is not None else raw_mouth
        if self.mouth_owner not in L.MOUTH_OWNERS:
            raise ValueError(f"{self.path}: invalid mouth owner {self.mouth_owner!r}.")

    def act(self, obs: np.ndarray, *, mouth_cmd: float, action_scale: float = 1.0) -> np.ndarray:
        (raw,) = self.session.run(
            [self.output_name],
            {self.input_name: np.asarray(obs, dtype=np.float32).reshape(1, L.OBS_LEN)},
        )
        action = np.asarray(raw, dtype=np.float32).reshape(L.ACTION_LEN).copy()
        if self.mouth_owner == "robot":
            action[L.MOUTH] = np.float32((mouth_cmd - L.MOUTH_HOME) / action_scale)
        return action


def _quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    rot = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=np.float64))
    return rot.reshape(3, 3).T @ np.asarray(vec, dtype=np.float64)


def _dof_friction_force_cpu(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    qfrc = np.zeros(model.nv, dtype=np.float64)
    nefc = int(data.nefc)
    if nefc <= 0:
        return qfrc
    efc_type = data.efc_type[:nefc]
    mask = efc_type == _FRICTION_DOF
    if np.any(mask):
        np.add.at(qfrc, data.efc_id[:nefc][mask], data.efc_force[:nefc][mask])
    return qfrc


def _make_upstream_bam_controller(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    layout: ProdLayout,
    *,
    vin: float,
    vin_drop_gain: float,
    vin_min: float,
    kp_fw: float,
):
    from bam.model import load_model
    from bam.mujoco import MujocoController

    mg = load_model(motor_name=L.METAL_GEAR_MOTOR, model="m6")
    pg = load_model(motor_name=L.PLASTIC_GEAR_MOTOR, model="m6")
    mg_set = set(L.METAL_GEAR_JOINTS)
    joint_models = [mg if j in mg_set else pg for j in layout.actuators]
    carrier = load_model(motor_name=L.METAL_GEAR_MOTOR, model="m6")
    carrier.actuator.kp = kp_fw
    carrier.actuator.vin = vin
    carrier.actuator.max_current = None
    for key, param in carrier.get_parameters().items():
        vals = []
        for jname, jm in zip(layout.actuators, joint_models, strict=True):
            p = jm.get_parameters().get(key)
            if p is not None:
                vals.append(float(p.value))
            elif key == "current_limit":
                vals.append(NO_CURRENT_LIMIT)
            else:
                raise ValueError(
                    f"Upstream BAM parameter {key!r} missing for joint {jname!r}."
                )
        param.value = np.asarray(vals, dtype=np.float64)
    return MujocoController(
        carrier, list(layout.actuators), model, data,
        vin_drop_gain=vin_drop_gain, vin_min=vin_min,
    )


def _apply_studio_lighting(
    model: mujoco.MjModel,
    *,
    shadowsize: int = 1024,
    offsamples: int = 0,
) -> None:
    """Brighten scene lighting and tune shadow/MSAA quality for fast, crisp EGL renders."""
    model.vis.headlight.ambient[:] = [0.42, 0.44, 0.48]
    model.vis.headlight.diffuse[:] = [0.68, 0.68, 0.66]
    model.vis.headlight.specular[:] = [0.18, 0.18, 0.18]
    model.vis.quality.shadowsize = int(shadowsize)
    model.vis.quality.offsamples = int(offsamples)


def run_sim2sim(
    policies: str | Path | Mapping[str, str | Path],
    segments: Sequence[CommandSegment],
    *,
    variant: str = "groundcontact",
    collision_mode: str = "mesh",
    assets_dir: str | Path | None = None,
    vin: float = DEFAULT_VIN,
    vin_drop_gain: float = 0.08,
    vin_min: float = DEFAULT_VIN_MIN,
    kp_fw: float = DEFAULT_KP_FW,
    delay_min_lag: int = DEFAULT_DELAY_MIN_LAG,
    delay_max_lag: int = DEFAULT_DELAY_MAX_LAG,
    joint_vel_lag: int = 1,
    action_scale: float = 1.0,
    ctrl_dt: float = 0.02,
    sim_dt: float = 0.005,
    solver_iterations: int = 50,
    solver_ls_iterations: int = 50,
    tilt_limit_deg: float = 70.0,
    stop_on_fall: bool = False,
    seed: int = 0,
    mouth_owner_override: str | None = None,
    use_upstream_bam: bool = False,
    camera: CameraSpec | None = None,
    init_trunk_z: float | None = None,
    on_step: Callable[[int, mujoco.MjModel, mujoco.MjData, str], None] | None = None,
) -> tuple[RolloutTelemetry, list[np.ndarray]]:
    """Run a deterministic headless CPU MuJoCo rehearsal and return ``(telemetry, frames)``."""
    if isinstance(policies, (str, Path)):
        policy_map = {"default": OnnxPolicySession(policies, mouth_owner_override=mouth_owner_override)}
    else:
        policy_map = {
            k: OnnxPolicySession(v, mouth_owner_override=mouth_owner_override)
            for k, v in policies.items()
        }
    if not policy_map:
        raise ValueError("At least one ONNX policy must be provided.")
    if ctrl_dt <= 0.0 or sim_dt <= 0.0:
        raise ValueError(f"ctrl_dt and sim_dt must be positive, got {ctrl_dt}, {sim_dt}.")

    bam: MixedBam = load_mixed_bam(kp=kp_fw, quadratic_sign_gate=True, dtype=np.float64)
    offscreen = (camera.width, camera.height) if camera is not None else None
    model, layout, _, _ = build_prod_model(
        variant=variant,
        collision_mode=collision_mode,
        assets_dir=assets_dir,
        bam=bam,
        vin_max=max(vin, 8.2),
        timestep=sim_dt,
        iterations=solver_iterations,
        ls_iterations=solver_ls_iterations,
        mjx_jacobian="auto",
        maxhullvert=None,
        keep_positive_frictionloss=False,
        offscreen_size=offscreen,
    )
    if camera is not None:
        _apply_studio_lighting(model, shadowsize=camera.shadowsize, offsamples=camera.offsamples)

    data = mujoco.MjData(model)
    upstream_ctrl = None
    bam_backend = "mixed_bam_numpy_m6"
    if use_upstream_bam:
        if layout.backlash_mask.any():
            raise ValueError(
                f"use_upstream_bam=True is unsupported on backlash variant {variant!r}; "
                "upstream MujocoController does not read output-side backlash joints."
            )
        # Construct BEFORE setting STAND qpos: MujocoController.__init__ calls mj_setConst.
        upstream_ctrl = _make_upstream_bam_controller(
            model, data, layout,
            vin=vin, vin_drop_gain=vin_drop_gain, vin_min=vin_min, kp_fw=kp_fw,
        )
        bam_backend = "rhoban_bam_mujoco_controller"

    data.qpos[:] = model.key_qpos[layout.keyframes["STAND"]]
    if init_trunk_z is not None:
        data.qpos[2] = float(init_trunk_z)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if upstream_ctrl is not None:
        upstream_ctrl.reset(data.qpos.copy())

    imu_gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    if imu_gyro_id < 0:
        raise ValueError("Model is missing required sensor 'imu_ang_vel'.")
    imu_ori_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "orientation")
    if imu_ori_id < 0:
        raise ValueError("Model is missing required sensor 'orientation'.")
    gyro_adr = int(model.sensor_adr[imu_gyro_id])
    ori_adr = int(model.sensor_adr[imu_ori_id])

    home = np.asarray(L.HOME_POSE, dtype=np.float64)
    mg_mask = np.array([m == L.METAL_GEAR_MOTOR for m in bam.motor_names], dtype=bool)
    servo_set = {int(g) for g in layout.servo_collision_geoms}
    left_foot_g, right_foot_g = int(layout.foot_geoms[0]), int(layout.foot_geoms[1])
    floor_g = int(layout.floor_geom)

    delay_buf = SubstepCommandDelay(delay_min_lag, delay_max_lag, seed=seed)
    delay_buf.reset(home)
    vel_hist = [np.zeros(L.N_JOINTS, dtype=np.float32) for _ in range(max(joint_vel_lag, 0) + 1)]
    last_action = np.zeros(L.N_JOINTS, dtype=np.float32)
    prev_motor_torque = np.zeros(L.N_JOINTS, dtype=np.float64)

    n_substeps = max(1, round(ctrl_dt / sim_dt))
    renderer: mujoco.Renderer | None = None
    mj_cam: mujoco.MjvCamera | None = None
    scene_opt: mujoco.MjvOption | None = None
    frames: list[np.ndarray] = []
    frame_labels: list[str] = []
    render_stride = 1
    actual_fps: float | None = None
    if camera is not None:
        # Callers must set MUJOCO_GL (e.g. "egl" on Linux) before importing mujoco.
        renderer = mujoco.Renderer(model, height=camera.height, width=camera.width)
        mj_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(mj_cam)
        mj_cam.distance = camera.distance
        mj_cam.elevation = camera.elevation
        mj_cam.azimuth = camera.azimuth_offset_deg
        mj_cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), camera.lookat_z]
        scene_opt = mujoco.MjvOption()
        # Show visual groups (0, 1, 2); hide collision-only groups (3, 4, 5).
        scene_opt.geomgroup[3] = 0
        scene_opt.geomgroup[4] = 0
        scene_opt.geomgroup[5] = 0
        render_stride = camera.render_stride(ctrl_dt)
        actual_fps = 1.0 / (render_stride * ctrl_dt)

    start_xy = data.qpos[:2].copy()
    survived = True
    fell_at_s: float | None = None
    has_nan = False
    max_tilt_deg = 0.0
    az_list: list[float] = []
    servo_floor_contacts = 0
    servo_hit_names: set[str] = set()
    self_col_steps = 0
    act_rates: list[float] = []
    peak_torque = 0.0
    peak_i_sup = 0.0
    peak_mg_i_sup = 0.0
    all_vx: list[float] = []
    all_vy: list[float] = []
    all_wz: list[float] = []
    vx_err_sq: list[float] = []
    wz_err_sq: list[float] = []
    min_mouth_z = float("inf")
    max_pitch = -float("inf")
    min_pitch = float("inf")
    max_abs_roll = 0.0
    all_head_roll: list[float] = []
    max_abs_head_yaw = 0.0
    all_both_feet: list[float] = []
    policy_switches = 0
    prev_policy_name: str | None = None
    seg_summaries: list[SegmentSummary] = []
    global_step = 0
    aborted = False

    def _read_output_joints() -> tuple[np.ndarray, np.ndarray]:
        qp = data.qpos[layout.actuated_qpos_adr] + (
            data.qpos[layout.backlash_qpos_adr] * layout.backlash_mask
        )
        qv = data.qvel[layout.actuated_qvel_adr] + (
            data.qvel[layout.backlash_qvel_adr] * layout.backlash_mask
        )
        return qp, qv

    try:
        for seg in segments:
            if aborted:
                break
            if seg.policy not in policy_map:
                raise KeyError(f"Segment references unknown policy {seg.policy!r}.")
            if prev_policy_name is not None and seg.policy != prev_policy_name:
                policy_switches += 1
            prev_policy_name = seg.policy
            sess = policy_map[seg.policy]

            n_seg = max(1, round(seg.duration_s / ctrl_dt))
            push_step = round(seg.push_at_s / ctrl_dt) if seg.push_xy is not None else -1
            s_vx, s_vy, s_wz = [], [], []
            s_pitch, s_roll, s_tz, s_mz = [], [], [], []
            s_hr, s_hy, s_np, s_hp = [], [], [], []
            s_bf, s_lfz, s_rfz = [], [], []

            for k in range(n_seg):
                ph = 2.0 * math.pi * k / max(n_seg, 1)
                head_cmd = np.array(
                    [
                        seg.head_pose[0],
                        seg.head_pose[1] + seg.head_pitch_amp * math.sin(2.0 * ph),
                        seg.head_pose[2] + seg.head_yaw_amp * math.sin(ph),
                        seg.head_pose[3] + seg.head_roll_amp * math.sin(ph),
                    ],
                    dtype=np.float32,
                )
                mouth_cmd = float(seg.mouth_cmd)
                if seg.mouth_talk_amp > 0.0:
                    mouth_cmd = float(
                        np.clip(
                            mouth_cmd + seg.mouth_talk_amp * abs(math.sin(6.0 * ph)),
                            L.MOUTH_CLOSED,
                            L.MOUTH_OPEN,
                        )
                    )
                twist_cmd = np.asarray(seg.twist, dtype=np.float32)
                body_cmd = np.asarray(seg.body_pose, dtype=np.float32)

                gyro = data.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
                ori = data.sensordata[ori_adr : ori_adr + 4]
                grav = _quat_rotate_inverse(ori, np.array([0.0, 0.0, -1.0])).astype(np.float32)
                out_pos, out_vel = _read_output_joints()
                vel_hist = vel_hist[1:] + [out_vel.astype(np.float32)]
                obs_vel = vel_hist[0] if joint_vel_lag > 0 else out_vel.astype(np.float32)

                obs = np.concatenate(
                    [
                        gyro,
                        grav,
                        (out_pos - home).astype(np.float32),
                        obs_vel,
                        last_action,
                        twist_cmd,
                        head_cmd,
                        body_cmd,
                        np.array([mouth_cmd], dtype=np.float32),
                    ]
                )
                action = sess.act(obs, mouth_cmd=mouth_cmd, action_scale=action_scale)
                if not np.isfinite(action).all():
                    has_nan = True
                    survived = False
                    fell_at_s = fell_at_s if fell_at_s is not None else global_step * ctrl_dt
                    aborted = True
                    break

                act_rate = float(np.sum((action - last_action) ** 2))
                act_rates.append(act_rate)
                last_action = action.copy()
                target = home + action.astype(np.float64) * action_scale

                if k == push_step and seg.push_xy is not None:
                    data.qvel[0] += float(seg.push_xy[0])
                    data.qvel[1] += float(seg.push_xy[1])

                step_self_hit = False
                for _ in range(n_substeps):
                    held = delay_buf.push_and_sample(target)
                    if upstream_ctrl is not None:
                        load = float(np.sum(np.abs(prev_motor_torque)))
                        eff_vin = max(vin - vin_drop_gain * load, vin_min)
                        upstream_ctrl.q_target[:] = held
                        upstream_ctrl.update()
                        tau = np.asarray(data.ctrl[: L.N_JOINTS], dtype=np.float64).copy()
                        prev_motor_torque = tau.copy()
                        dq = data.qvel[layout.actuated_qvel_adr]
                        duty = np.asarray(upstream_ctrl.model.actuator.duty_cycle, dtype=np.float64)
                        i_phase = (eff_vin * duty - bam.kt * dq) / bam.resistance
                        i_sup = np.abs(duty * i_phase)
                    else:
                        qfrc_fric = _dof_friction_force_cpu(model, data)
                        dofs = layout.actuated_qvel_adr
                        ext = -data.qfrc_bias[dofs] + data.qfrc_constraint[dofs] - qfrc_fric[dofs]
                        prev_act = data.qfrc_actuator[dofs]
                        fb_pos = data.qpos[layout.actuated_qpos_adr] + (
                            data.qpos[layout.backlash_qpos_adr] * layout.backlash_mask
                        )
                        fb_vel = data.qvel[dofs]
                        tau, fl, damp, i_sup = drive_numpy(
                            bam,
                            held,
                            fb_pos,
                            fb_vel,
                            ext,
                            prev_act,
                            prev_motor_torque,
                            vin,
                            vin_drop_gain=vin_drop_gain,
                            vin_min=vin_min,
                        )
                        model.dof_frictionloss[dofs] = fl
                        model.dof_damping[dofs] = damp
                        data.ctrl[: L.N_JOINTS] = tau
                        prev_motor_torque = tau.copy()

                    peak_torque = max(peak_torque, float(np.max(np.abs(tau))))
                    peak_i_sup = max(peak_i_sup, float(np.max(i_sup)))
                    peak_mg_i_sup = max(peak_mg_i_sup, float(np.max(i_sup[mg_mask])))

                    mujoco.mj_step(model, data)
                    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                        has_nan = True
                        break
                    az_list.append(abs(float(data.qacc[2])))

                    for c in range(int(data.ncon)):
                        con = data.contact[c]
                        if con.dist >= 0.0:
                            continue
                        g1, g2 = int(con.geom1), int(con.geom2)
                        if g1 != floor_g and g2 != floor_g:
                            step_self_hit = True
                        if servo_set and (g1 == floor_g or g2 == floor_g):
                            other = g2 if g1 == floor_g else g1
                            if other in servo_set:
                                servo_floor_contacts += 1
                                servo_hit_names.add(
                                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or str(other)
                                )

                if has_nan:
                    survived = False
                    fell_at_s = fell_at_s if fell_at_s is not None else (global_step + 1) * ctrl_dt
                    aborted = True
                    break

                if step_self_hit:
                    self_col_steps += 1

                # Post-step telemetry.
                ori_post = data.sensordata[ori_adr : ori_adr + 4]
                g_post = _quat_rotate_inverse(ori_post, np.array([0.0, 0.0, -1.0]))
                cos_t = float(np.clip(-g_post[2], -1.0, 1.0))
                tilt_deg = math.degrees(math.acos(cos_t))
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                pitch = math.atan2(float(g_post[0]), math.sqrt(float(g_post[1] ** 2 + g_post[2] ** 2) + 1e-12))
                roll = math.atan2(float(-g_post[1]), float(-g_post[2]) + 1e-12)
                max_pitch = max(max_pitch, pitch)
                min_pitch = min(min_pitch, pitch)
                max_abs_roll = max(max_abs_roll, abs(roll))

                v_body = _quat_rotate_inverse(data.qpos[3:7], data.qvel[0:3])
                vx, vy, wz = float(v_body[0]), float(v_body[1]), float(data.qvel[5])
                all_vx.append(vx)
                all_vy.append(vy)
                all_wz.append(wz)
                vx_err_sq.append((vx - float(seg.twist[0])) ** 2)
                wz_err_sq.append((wz - float(seg.twist[2])) ** 2)

                mz = float(data.site_xpos[layout.mouth_tip_site, 2])
                min_mouth_z = min(min_mouth_z, mz)
                lfz = float(data.site_xpos[layout.foot_sites[0], 2])
                rfz = float(data.site_xpos[layout.foot_sites[1], 2])

                lf_hit = rf_hit = False
                for c in range(int(data.ncon)):
                    con = data.contact[c]
                    if con.dist >= 0.0:
                        continue
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 == floor_g and g2 == left_foot_g) or (g2 == floor_g and g1 == left_foot_g):
                        lf_hit = True
                    if (g1 == floor_g and g2 == right_foot_g) or (g2 == floor_g and g1 == right_foot_g):
                        rf_hit = True
                bf = 1.0 if (lf_hit and rf_hit) else 0.0
                all_both_feet.append(bf)

                op, _ = _read_output_joints()
                hr = float(op[L.JOINT_INDEX["head_roll"]])
                hy = float(op[L.JOINT_INDEX["head_yaw"]])
                np_ang = float(op[L.JOINT_INDEX["neck_pitch"]])
                hp_ang = float(op[L.JOINT_INDEX["head_pitch"]])
                all_head_roll.append(hr)
                max_abs_head_yaw = max(max_abs_head_yaw, abs(hy))

                s_vx.append(vx)
                s_vy.append(vy)
                s_wz.append(wz)
                s_pitch.append(pitch)
                s_roll.append(roll)
                s_tz.append(float(data.qpos[2]))
                s_mz.append(mz)
                s_hr.append(hr)
                s_hy.append(hy)
                s_np.append(np_ang)
                s_hp.append(hp_ang)
                s_bf.append(bf)
                s_lfz.append(lfz)
                s_rfz.append(rfz)

                if on_step is not None:
                    on_step(global_step, model, data, seg.label or seg.policy)

                if renderer is not None and mj_cam is not None and (global_step % render_stride == 0):
                    if camera.track_xy:
                        # Smoothly track robot XY so gait stays centered without jitter.
                        alpha = 0.2
                        mj_cam.lookat[0] += alpha * (float(data.qpos[0]) - mj_cam.lookat[0])
                        mj_cam.lookat[1] += alpha * (float(data.qpos[1]) - mj_cam.lookat[1])
                        mj_cam.lookat[2] = camera.lookat_z
                    if camera.orbit_deg_per_s != 0.0:
                        mj_cam.azimuth = camera.azimuth_offset_deg + camera.orbit_deg_per_s * (global_step * ctrl_dt)
                    renderer.update_scene(data, camera=mj_cam, scene_option=scene_opt)
                    frames.append(renderer.render().copy())
                    frame_labels.append(seg.label or seg.policy)

                global_step += 1

                if tilt_deg > tilt_limit_deg and survived:
                    survived = False
                    fell_at_s = global_step * ctrl_dt
                    if stop_on_fall:
                        aborted = True
                        break

            if s_vx:
                seg_summaries.append(
                    SegmentSummary(
                        label=seg.label or seg.policy,
                        policy=seg.policy,
                        duration_s=len(s_vx) * ctrl_dt,
                        steps=len(s_vx),
                        mean_vx=float(np.mean(s_vx)),
                        mean_vy=float(np.mean(s_vy)),
                        mean_wz=float(np.mean(s_wz)),
                        target_twist=tuple(float(v) for v in seg.twist),  # type: ignore[arg-type]
                        mean_trunk_pitch_rad=float(np.mean(s_pitch)),
                        max_trunk_pitch_rad=float(np.max(s_pitch)),
                        mean_trunk_roll_rad=float(np.mean(s_roll)),
                        mean_trunk_z=float(np.mean(s_tz)),
                        min_mouth_z=float(np.min(s_mz)),
                        mean_head_roll_rad=float(np.mean(s_hr)),
                        mean_head_yaw_rad=float(np.mean(s_hy)),
                        mean_neck_pitch_rad=float(np.mean(s_np)),
                        mean_head_pitch_rad=float(np.mean(s_hp)),
                        both_feet_contact_frac=float(np.mean(s_bf)),
                        mean_left_foot_z=float(np.mean(s_lfz)),
                        mean_right_foot_z=float(np.mean(s_rfz)),
                        max_foot_z=float(max(max(s_lfz), max(s_rfz))),
                    )
                )
    finally:
        if renderer is not None:
            renderer.close()

    az_arr = np.asarray(az_list, dtype=np.float64) if az_list else np.zeros(1)
    disp = float(np.linalg.norm(data.qpos[:2] - start_xy)) if not has_nan else 0.0
    telemetry = RolloutTelemetry(
        variant=variant,
        collision_mode=collision_mode,
        bam_backend=bam_backend,
        survived=survived,
        fell_at_s=fell_at_s,
        has_nan=has_nan,
        steps=global_step,
        duration_s=round(global_step * ctrl_dt, 4),
        max_tilt_deg=round(max_tilt_deg, 3),
        peak_abs_az_mps2=float(np.max(az_arr)),
        rms_abs_az_mps2=float(np.sqrt(np.mean(az_arr**2))),
        servo_floor_contacts=servo_floor_contacts,
        servo_contact_geoms=sorted(servo_hit_names),
        self_collision_steps=self_col_steps,
        mean_action_rate_l2=float(np.mean(act_rates)) if act_rates else 0.0,
        max_action_rate_l2=float(np.max(act_rates)) if act_rates else 0.0,
        peak_torque_nm=peak_torque,
        peak_supply_current_a=peak_i_sup,
        peak_mg_supply_current_a=peak_mg_i_sup,
        mean_vx=float(np.mean(all_vx)) if all_vx else 0.0,
        mean_vy=float(np.mean(all_vy)) if all_vy else 0.0,
        mean_wz=float(np.mean(all_wz)) if all_wz else 0.0,
        vx_rmse=float(math.sqrt(np.mean(vx_err_sq))) if vx_err_sq else 0.0,
        wz_rmse=float(math.sqrt(np.mean(wz_err_sq))) if wz_err_sq else 0.0,
        displacement_xy_m=disp,
        final_trunk_z=float(data.qpos[2]) if not has_nan else 0.0,
        min_mouth_z=min_mouth_z if math.isfinite(min_mouth_z) else 0.0,
        max_trunk_pitch_rad=max_pitch if math.isfinite(max_pitch) else 0.0,
        min_trunk_pitch_rad=min_pitch if math.isfinite(min_pitch) else 0.0,
        max_abs_trunk_roll_rad=max_abs_roll,
        mean_head_roll_rad=float(np.mean(all_head_roll)) if all_head_roll else 0.0,
        max_abs_head_yaw_rad=max_abs_head_yaw,
        both_feet_contact_frac=float(np.mean(all_both_feet)) if all_both_feet else 0.0,
        policy_switches=policy_switches,
        segments=seg_summaries,
        frame_labels=frame_labels,
        actual_fps=actual_fps,
    )
    return telemetry, frames


def default_walk_script() -> list[CommandSegment]:
    """Standardized locomotion showcase & validation script (stand, walk, turn, back, look)."""
    return [
        CommandSegment(1.5, twist=(0.0, 0.0, 0.0), label="Stand"),
        CommandSegment(3.5, twist=(0.20, 0.0, 0.0), label="Walk +0.20 m/s"),
        CommandSegment(2.5, twist=(0.0, 0.0, 0.8), label="Turn Left"),
        CommandSegment(2.5, twist=(0.0, 0.0, -0.8), label="Turn Right"),
        CommandSegment(2.5, twist=(-0.12, 0.0, 0.0), label="Walk Back"),
        CommandSegment(3.0, twist=(0.0, 0.0, 0.0), head_yaw_amp=1.0, head_pitch_amp=0.25, label="Look Around"),
        CommandSegment(1.5, twist=(0.0, 0.0, 0.0), label="Stand"),
    ]


def default_bow_script(policy: str = "default", *, hold_s: float = 2.5, unwind_s: float = 1.5) -> list[CommandSegment]:
    """Standardized perpetual held-pose greeting bow script (stand -> bow+hold -> unwind)."""
    return [
        CommandSegment(1.0, policy=policy, twist=(0.0, 0.0, 0.0), label="Stand"),
        CommandSegment(hold_s, policy=policy, twist=(1.0, 0.0, 0.0), mouth_talk_amp=0.25, label="Greeting Bow"),
        CommandSegment(unwind_s, policy=policy, twist=(0.0, 0.0, 0.0), label="Unwind -> Stand"),
    ]


def default_hotswap_script() -> list[CommandSegment]:
    """Multi-policy hot-swap rehearsal: walk -> greeting-bow (hold) -> unwind -> walk."""
    return [
        CommandSegment(1.0, policy="walk", twist=(0.0, 0.0, 0.0), label="walk: stand"),
        CommandSegment(2.5, policy="walk", twist=(0.18, 0.0, 0.0), label="walk: approach"),
        CommandSegment(1.0, policy="walk", twist=(0.0, 0.0, 0.0), label="walk: stop"),
        CommandSegment(2.5, policy="greeting_bow", twist=(1.0, 0.0, 0.0), mouth_talk_amp=0.25, label="bow: hold"),
        CommandSegment(1.5, policy="greeting_bow", twist=(0.0, 0.0, 0.0), label="bow: unwind"),
        CommandSegment(2.0, policy="walk", twist=(0.15, 0.0, 0.0), label="walk: resume"),
    ]


def validate_against_upstream_manifest(
    onnx_path: str | Path,
    manifest_path: str | Path,
    *,
    microduck_rl_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run upstream ``mjlab_microduck.publish.manifest`` checks and cross-check against ONNX."""
    if microduck_rl_dir is not None:
        src_dir = Path(microduck_rl_dir) / "src"
        if not src_dir.is_dir():
            raise FileNotFoundError(
                f"Expected upstream microduck_rl 'src' directory at {src_dir}."
            )
        src = str(src_dir)
        if src not in sys.path:
            sys.path.insert(0, src)
    try:
        from mjlab_microduck.publish import manifest as up_manifest
    except ImportError as exc:
        raise ImportError(
            "Cannot validate manifest: 'mjlab_microduck' could not be imported. "
            "Pass --microduck-rl-dir /path/to/microduck_rl or install mjlab_microduck."
        ) from exc

    onnx_p = Path(onnx_path)
    man_p = Path(manifest_path)
    shape = up_manifest.check_onnx(onnx_p)
    up_manifest.smoke_run_onnx(onnx_p)
    data = json.loads(man_p.read_text())
    up_manifest.validate_manifest(data)

    if data.get("obs_len") is not None and data["obs_len"] != shape.obs_len:
        raise ValueError(
            f"Manifest obs_len ({data['obs_len']!r}) does not match ONNX ({shape.obs_len!r})."
        )
    if data.get("action_len") is not None and data["action_len"] != shape.action_len:
        raise ValueError(
            f"Manifest action_len ({data['action_len']!r}) does not match ONNX ({shape.action_len!r})."
        )
    if data.get("mouth") is not None and data["mouth"] != shape.mouth:
        raise ValueError(
            f"Manifest mouth ({data['mouth']!r}) does not match ONNX ({shape.mouth!r})."
        )
    policy_block = data.get("policy")
    if isinstance(policy_block, dict) and policy_block.get("sha256") is not None:
        actual_sha = hashlib.sha256(onnx_p.read_bytes()).hexdigest()
        if policy_block["sha256"] != actual_sha:
            raise ValueError(
                f"Manifest policy.sha256 ({policy_block['sha256']!r}) does not match "
                f"{onnx_p.name} ({actual_sha!r})."
            )

    install_cmd = up_manifest.install_commands(data, f"local/{data['name']}")
    return {
        "valid": True,
        "obs_len": shape.obs_len,
        "action_len": shape.action_len,
        "mouth": shape.mouth,
        "model_api": data.get("model_api"),
        "install_commands": install_cmd,
    }


def run_upstream_policy_inference_smoke(
    onnx_path: str | Path,
    *,
    microduck_rl_dir: str | Path,
    steps: int = 100,
    twist: tuple[float, float, float] = (0.15, 0.0, 0.0),
    scene_name: str = "scene.xml",
    seed: int = 0,
) -> dict[str, Any]:
    """Headless rehearsal using upstream ``scripts/infer_policy.py:PolicyInference`` directly."""
    root = Path(microduck_rl_dir)
    for sub in ("src", "scripts"):
        sub_dir = root / sub
        if not sub_dir.is_dir():
            raise FileNotFoundError(f"Expected upstream microduck_rl '{sub}' directory at {sub_dir}.")
        extra = str(sub_dir)
        if extra not in sys.path:
            sys.path.insert(0, extra)
    import infer_policy as ip

    xml_path = str(root / "src" / "mjlab_microduck" / "robot" / "microduck" / scene_name)
    bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.5, ip.BAM_MAX_CURRENT)
    model, data, bam_ctrl, _ = ip.load_mujoco_with_bam(
        xml_path, bam_model, 0.005, vin_drop_gain=0.08, vin_min=ip.BAM_VIN_MIN
    )
    stand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if stand_id < 0:
        raise ValueError(f"Scene {xml_path} is missing required 'STAND' keyframe.")
    data.qpos[:] = model.key_qpos[stand_id]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    runner = ip.PolicyInference(
        model,
        data,
        walking_onnx_path=str(onnx_path),
        bam_ctrl=bam_ctrl,
        use_projected_gravity=True,
        new_cmd_obs=True,
    )
    delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=seed)
    delay.reset(runner.default_pose)
    runner.bam_delay = delay
    runner.vel_cmd[:] = np.asarray(twist, dtype=np.float32)
    runner.command = np.zeros(13, dtype=np.float32)
    runner.command[:3] = runner.vel_cmd
    runner.mouth_cmd = float(L.MOUTH_CLOSED)

    start_xy = data.qpos[:2].copy()
    max_tilt_deg = 0.0
    has_nan = False
    completed_steps = 0
    for _ in range(steps):
        action = runner.infer()
        if not np.isfinite(action).all():
            has_nan = True
            break
        delay.command = (runner.default_pose + action * runner.action_scale).astype(float)
        for _ in range(4):
            delay.apply(bam_ctrl)
            bam_ctrl.update()
            mujoco.mj_step(model, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                has_nan = True
                break
        if has_nan:
            break
        completed_steps += 1
        g = _quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2], -1.0, 1.0))))
        max_tilt_deg = max(max_tilt_deg, tilt)

    return {
        "steps": completed_steps,
        "has_nan": has_nan,
        "survived": bool(not has_nan and max_tilt_deg < 70.0),
        "max_tilt_deg": round(max_tilt_deg, 3),
        "displacement_m": float(np.linalg.norm(data.qpos[:2] - start_xy)) if not has_nan else 0.0,
        "final_trunk_z": float(data.qpos[2]) if not has_nan else 0.0,
    }
