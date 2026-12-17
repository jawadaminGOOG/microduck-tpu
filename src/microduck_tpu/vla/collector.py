"""Privileged-teacher rollout collector for Microduck VLA datasets.

Runs the exact ``SimRobotDaemon`` + ``SafetySupervisor`` + ``BamDuckBodyServer``
stack in-process (bypassing TCP JSON framing while preserving 100% of BAM M6
actuator physics, 200 Hz 3-6 step delay, ToF raycasting, and watchdog logic).
Stores compact physics-only ``qpos`` + ``state`` + ``action`` archives so a
decoupled MuJoCo Warp GPU pool (or CPU fallback) can replay-render RGB, depth,
and segmentation frames without re-running physics.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from microduck_tpu.envs import layout as L
from microduck_tpu.relay.protocol import SensorFrame, TofFrame
from microduck_tpu.relay.safety import SafetyLimits, SkillSpec, classify_posture
from microduck_tpu.vla.contract import (
    ACTION_DIM,
    DEFAULT_APPROACH_HEAD_PITCH_RAD,
    DEFAULT_MAX_TOF_M,
    SCHEMA_VERSION,
    STATE_DIM,
    VlaCommand,
    VlaState,
    encode_command,
    encode_state,
    skill_slot_for_policy,
)
from microduck_tpu.vla.scene import PropSpec, SceneSpec, apply_scene_spec

if TYPE_CHECKING:
    from microduck_tpu.relay.sim_daemon import BamDuckBodyServer


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def _yaw_from_quat(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class _InProcessBodyClient:
    """Zero-socket adapter forwarding ``DuckBodyClient`` calls to ``BamDuckBodyServer``."""

    def __init__(self, server: BamDuckBodyServer) -> None:
        self._srv = server

    def read(self) -> SensorFrame:
        r = self._srv._dispatch({"op": "read"})
        imu = r["imu"]
        trunk_raw = r.get("trunk")
        trunk = (
            (float(trunk_raw[0]), float(trunk_raw[1]), float(trunk_raw[2]))
            if trunk_raw is not None
            else None
        )
        return SensorFrame(
            positions=np.asarray(r["positions"], dtype=np.float32),
            velocities=np.asarray(r["velocities"], dtype=np.float32),
            currents_ma=np.asarray(r["currents_ma"], dtype=np.float32),
            gyro=np.asarray(imu["gyro"], dtype=np.float32),
            gravity=np.asarray(imu["gravity"], dtype=np.float32),
            quat=np.asarray(imu["quat"], dtype=np.float32),
            sim_time=float(r.get("sim_time", 0.0)),
            trunk_z=float(r["trunk_z"]) if r.get("trunk_z") is not None else None,
            trunk=trunk,
        )

    def write(self, targets: Sequence[float] | np.ndarray) -> None:
        self._srv._dispatch({"op": "write", "targets": [float(v) for v in targets]})

    def set_gain(self, kp: int) -> None:
        self._srv._dispatch({"op": "gain", "kp": int(kp)})

    def set_torque(self, on: bool) -> None:
        self._srv._dispatch({"op": "torque", "on": bool(on)})

    def tof(self) -> TofFrame:
        return TofFrame.from_dict(self._srv._dispatch({"op": "tof"}))


class PrivilegedBallController:
    """Deterministic privileged controller for Phase 1 ball-approach (+ optional bow)."""

    def __init__(
        self,
        target_xy: tuple[float, float],
        *,
        follow_up_skill: str | None = None,
        stop_radius_m: float = 0.26,
        walk_vx: float = 0.28,
        turn_in_place_rad: float = 0.55,
        max_wz: float = 0.85,
        head_pitch_rad: float = DEFAULT_APPROACH_HEAD_PITCH_RAD,
        settle_steps: int = 25,
        bow_hold_steps: int = 110,
    ) -> None:
        self.tx, self.ty = float(target_xy[0]), float(target_xy[1])
        self.follow_up_skill = follow_up_skill
        self.stop_radius_m = float(stop_radius_m)
        self.walk_vx = float(walk_vx)
        self.turn_in_place_rad = float(turn_in_place_rad)
        self.max_wz = float(max_wz)
        self.head_pitch_rad = float(head_pitch_rad)
        self.settle_steps = int(settle_steps)
        self.bow_hold_steps = int(bow_hold_steps)
        self._arrived = False
        self._post_steps = 0

    @property
    def finished(self) -> bool:
        if not self._arrived:
            return False
        limit = self.bow_hold_steps if self.follow_up_skill else self.settle_steps
        return self._post_steps >= limit

    def compute(self, robot_xy: tuple[float, float], robot_yaw: float) -> tuple[VlaCommand, float]:
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        dx, dy = self.tx - rx, self.ty - ry
        dist = math.hypot(dx, dy)
        err = _wrap_angle(math.atan2(dy, dx) - float(robot_yaw))

        # Hold a fixed downward head pitch so all floor balls (0.30-1.30 m, +/-28 deg)
        # remain inside the 70 deg FOV without leaking target distance via proprioception.
        head_pose = (0.0, self.head_pitch_rad, 0.0, 0.0)

        if self._arrived or dist <= self.stop_radius_m:
            self._arrived = True
            self._post_steps += 1
            if self.follow_up_skill:
                is_done = self._post_steps >= (self.bow_hold_steps - 15)
                if is_done:
                    return VlaCommand.for_skill("walk", twist=(0.0, 0.0, 0.0), head_pose=head_pose, done=1.0), dist
                return VlaCommand.for_skill(self.follow_up_skill, twist=(0.0, 0.0, 0.0), head_pose=head_pose, done=0.0), dist
            return VlaCommand.for_skill("walk", twist=(0.0, 0.0, 0.0), head_pose=head_pose, done=1.0), dist

        if abs(err) > self.turn_in_place_rad:
            wz = float(np.clip(1.8 * err, -self.max_wz, self.max_wz))
            vx = 0.0
        else:
            wz = float(np.clip(1.8 * err, -0.75, 0.75))
            vx = self.walk_vx
        return VlaCommand.for_skill("walk", twist=(vx, 0.0, wz), head_pose=head_pose, done=0.0), dist


@dataclass(frozen=True)
class EpisodeMetrics:
    seed: int
    task: str
    prompt: str
    target_color: str
    success: bool
    fallen: bool
    final_dist_m: float
    min_dist_m: float
    max_tilt_deg: float
    n_steps: int
    duration_s: float
    triggered_skill: str | None


@dataclass
class EpisodeArchive:
    """Compact 50 Hz physics-only rollout archive for kinematic replay rendering."""

    scene: SceneSpec
    qpos: np.ndarray  # (T, nq) float32
    states: np.ndarray  # (T, STATE_DIM) float32
    actions: np.ndarray  # (T, ACTION_DIM) float32
    timestamps: np.ndarray  # (T,) float32
    metrics: EpisodeMetrics
    sim_fps: int = 50
    schema_version: str = SCHEMA_VERSION

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if out.suffix != ".npz":
            out = out.with_suffix(out.suffix + ".npz") if out.suffix else out.with_suffix(".npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        m_dict = asdict(self.metrics)
        for k, v in list(m_dict.items()):
            if isinstance(v, float) and not math.isfinite(v):
                m_dict[k] = None
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp.npz", dir=str(out.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with open(tmp_path, "wb") as fh:
                np.savez_compressed(
                    fh,
                    qpos=np.asarray(self.qpos, dtype=np.float32),
                    states=np.asarray(self.states, dtype=np.float32),
                    actions=np.asarray(self.actions, dtype=np.float32),
                    timestamps=np.asarray(self.timestamps, dtype=np.float32),
                    scene_json=np.array(scene_to_json(self.scene)),
                    metrics_json=np.array(json.dumps(m_dict, allow_nan=False)),
                    sim_fps=np.array(int(self.sim_fps), dtype=np.int32),
                    schema_version=np.array(self.schema_version),
                )
            os.replace(tmp_path, out)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out

    @classmethod
    def load(cls, path: str | Path) -> EpisodeArchive:
        with np.load(Path(path), allow_pickle=False) as data:
            schema_version = str(data["schema_version"].item())
            if schema_version != SCHEMA_VERSION:
                raise ValueError(
                    f"Archive schema_version={schema_version!r} != expected {SCHEMA_VERSION!r}."
                )
            scene = scene_from_json(str(data["scene_json"].item()))
            m = json.loads(str(data["metrics_json"].item()))
            for k in ("final_dist_m", "min_dist_m", "max_tilt_deg"):
                if m.get(k) is None:
                    m[k] = float("inf") if k != "max_tilt_deg" else 0.0
            return cls(
                scene=scene,
                qpos=np.asarray(data["qpos"], dtype=np.float32),
                states=np.asarray(data["states"], dtype=np.float32),
                actions=np.asarray(data["actions"], dtype=np.float32),
                timestamps=np.asarray(data["timestamps"], dtype=np.float32),
                metrics=EpisodeMetrics(**m),
                sim_fps=int(data["sim_fps"].item()),
                schema_version=schema_version,
            )


def scene_to_json(scene: SceneSpec) -> str:
    return json.dumps(asdict(scene))


def scene_from_json(raw: str) -> SceneSpec:
    d = json.loads(raw)
    props = tuple(
        PropSpec(
            name=p["name"],
            shape=p["shape"],
            size=tuple(float(v) for v in p["size"]),
            pos=tuple(float(v) for v in p["pos"]),
            rgba=tuple(float(v) for v in p["rgba"]),
            color_name=str(p.get("color_name", "")),
            collides=bool(p.get("collides", False)),
            is_target=bool(p.get("is_target", False)),
        )
        for p in d.get("props", ())
    )
    return SceneSpec(
        task=str(d["task"]),
        prompt=str(d["prompt"]),
        seed=int(d["seed"]),
        props=props,
        target_prop_name=d.get("target_prop_name"),
        camera_fovy_deg=float(d["camera_fovy_deg"]),
        camera_forward_offset_m=float(d["camera_forward_offset_m"]),
        floor_rgb1=tuple(float(v) for v in d["floor_rgb1"]),
        floor_rgb2=tuple(float(v) for v in d["floor_rgb2"]),
        floor_reflectance=float(d.get("floor_reflectance", 0.0)),
        headlight_diffuse=tuple(float(v) for v in d["headlight_diffuse"]),
        headlight_ambient=tuple(float(v) for v in d["headlight_ambient"]),
        follow_up_skill=d.get("follow_up_skill"),
        metadata=dict(d.get("metadata", {})),
    )


class _StepClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def collect_ball_episode(
    scene: SceneSpec,
    *,
    walk_onnx: str | Path,
    bow_onnx: str | Path | None = None,
    max_steps: int = 700,  # 14 s @ 50 Hz (covers ~1.3 m at ~0.13 m/s + optional bow)
    stop_radius_m: float = 0.26,
    success_radius_m: float = 0.30,
    assets_dir: str | Path | None = None,
    seed_offset: int = 0,
    reusable_body: BamDuckBodyServer | None = None,
) -> EpisodeArchive:
    """Roll out one privileged-teacher episode using the exact 50 Hz daemon stack."""
    from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, SimRobotDaemon

    target = scene.target_prop()
    if target is None:
        raise ValueError("SceneSpec must define target_prop_name for ball collection.")

    follow_up: str | None = scene.follow_up_skill
    if follow_up is not None and not (follow_up == "greeting-bow" and bow_onnx is not None):
        raise ValueError(
            f"SceneSpec.follow_up_skill={follow_up!r} requires a matching ONNX policy (bow_onnx)."
        )
    policies: dict[str, str | Path] = {"walk": walk_onnx}
    skills: dict[str, SkillSpec] = {}
    if bow_onnx is not None:
        policies["greeting-bow"] = bow_onnx
        skills["greeting-bow"] = SkillSpec(
            name="greeting-bow",
            kind="perpetual",
            entry_pose="standing",
            default_hold_s=1.2,
            unwind_s=1.0,
        )

    owns_body = reusable_body is None
    if reusable_body is not None:
        import mujoco

        body = reusable_body
        with body.lock:
            for prop in scene.props:
                gid = int(mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_GEOM, prop.name))
                if gid < 0:
                    if prop.collides:
                        raise ValueError(
                            f"reusable_body lacks colliding prop geom {prop.name!r}; "
                            "pre-allocate it via spec_hook or omit reusable_body."
                        )
                    continue
                body.model.geom_pos[gid] = prop.pos
                body.model.geom_size[gid] = prop.size
                body.model.geom_rgba[gid] = prop.rgba
                body.model.geom_contype[gid] = 1 if prop.collides else 0
                body.model.geom_conaffinity[gid] = 1 if prop.collides else 0
        body.reset()
        body.rng = np.random.default_rng(scene.seed + seed_offset)
        body.delay.rng = np.random.default_rng(scene.seed + seed_offset)
    else:
        body = BamDuckBodyServer(
            variant="groundcontact",
            assets_dir=assets_dir,
            seed=scene.seed + seed_offset,
            spec_hook=lambda sp: apply_scene_spec(sp, scene),
        )

    try:
        clk = _StepClock()
        client = _InProcessBodyClient(body)
        limits = SafetyLimits(watchdog_timeout_s=0.35)
        daemon = SimRobotDaemon(
            client,  # type: ignore[arg-type]
            policies,
            base_policy="walk",
            skills=skills,
            limits=limits,
            ctrl_dt=0.02,
            clock=clk,
            tof_fail_closed=False,
        )
        daemon.enable(kp=200)
        daemon.reset_state()
        ctrl = PrivilegedBallController(
            (target.pos[0], target.pos[1]),
            follow_up_skill=follow_up,
            stop_radius_m=stop_radius_m,
        )

        # Warmup 10 ticks standing still so actuators/delay settle cleanly.
        for _ in range(10):
            daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
            daemon.supervisor.submit_head_pose(0.0, DEFAULT_APPROACH_HEAD_PITCH_RAD, 0.0, 0.0)
            daemon.tick()
            clk.advance(0.02)

        qpos_list: list[np.ndarray] = []
        state_list: list[np.ndarray] = []
        action_list: list[np.ndarray] = []
        ts_list: list[float] = []

        home = np.asarray(L.HOME_POSE, dtype=np.float32)
        prev_twist = (0.0, 0.0, 0.0)
        prev_head = (0.0, DEFAULT_APPROACH_HEAD_PITCH_RAD, 0.0, 0.0)
        prev_mouth = float(L.MOUTH_CLOSED)
        active_skill = "walk"
        skill_busy = False
        tof_min_m = DEFAULT_MAX_TOF_M
        max_tilt = 0.0
        min_dist = float("inf")
        final_dist = float("inf")
        fallen = False
        triggered_skill: str | None = None
        skill_started = False

        for step in range(max_steps):
            snap = body.snapshot_state()
            qpos_cur = np.asarray(snap["qpos"], dtype=np.float32).copy()
            rx, ry = float(qpos_cur[0]), float(qpos_cur[1])
            yaw = _yaw_from_quat(qpos_cur[3:7])

            cmd, dist = ctrl.compute((rx, ry), yaw)
            min_dist = min(min_dist, dist)
            final_dist = dist

            # Read current sensor snapshot for state before stepping.
            sensor = client.read()
            g = sensor.gravity
            gnorm = float(np.linalg.norm(g))
            if gnorm > 0.5:
                tilt = math.degrees(math.acos(float(np.clip(-g[2] / gnorm, -1.0, 1.0))))
                max_tilt = max(max_tilt, tilt)
            posture = classify_posture(g, trunk_z=sensor.trunk_z)
            if posture == "fallen":
                fallen = True
                break

            vla_state = VlaState(
                gyro=sensor.gyro,
                gravity=sensor.gravity,
                joint_pos_rel=sensor.positions - home,
                prev_twist=prev_twist,
                prev_head_pose=prev_head,
                prev_mouth=prev_mouth,
                active_skill=skill_slot_for_policy(active_skill),
                tof_min_m=tof_min_m,
                skill_busy=skill_busy,
            )
            qpos_list.append(qpos_cur)
            state_list.append(encode_state(vla_state))
            action_list.append(encode_command(cmd))
            ts_list.append(step * 0.02)

            top_skill, top_prob = cmd.top_skill
            if top_skill == "greeting-bow" and top_prob >= 0.7 and not skill_started and follow_up:
                ok, _ = daemon.supervisor.request_skill("greeting-bow", posture=posture, hold_s=1.2)
                if ok:
                    skill_started = True
                    triggered_skill = "greeting-bow"
            elif not daemon.supervisor.skills.is_busy:
                daemon.supervisor.submit_velocity(*cmd.twist, mode="vla_approach")
                daemon.supervisor.submit_head_pose(*cmd.head_pose)
                daemon.supervisor.submit_body_pose(*cmd.body_pose)

            tick = daemon.tick()
            clk.advance(0.02)

            prev_twist = tick.command.twist
            prev_head = tick.command.head_pose
            prev_mouth = tick.command.mouth_cmd
            active_skill = tick.command.policy
            skill_busy = daemon.supervisor.skills.is_busy
            tof_min_m = (
                float(tick.command.tof_min_mm) / 1000.0
                if tick.command.tof_min_mm is not None
                else DEFAULT_MAX_TOF_M
            )

            if ctrl.finished and not skill_busy:
                break

        skill_ok = follow_up is None or (triggered_skill == follow_up and not skill_busy)
        success = (not fallen) and (final_dist <= success_radius_m) and skill_ok
        metrics = EpisodeMetrics(
            seed=scene.seed,
            task=scene.task,
            prompt=scene.prompt,
            target_color=str(scene.metadata.get("target_color", "")),
            success=success,
            fallen=fallen,
            final_dist_m=float(final_dist),
            min_dist_m=float(min_dist),
            max_tilt_deg=float(max_tilt),
            n_steps=len(qpos_list),
            duration_s=len(qpos_list) * 0.02,
            triggered_skill=triggered_skill,
        )
        return EpisodeArchive(
            scene=scene,
            qpos=np.stack(qpos_list, axis=0) if qpos_list else np.zeros((0, body.model.nq), dtype=np.float32),
            states=np.stack(state_list, axis=0) if state_list else np.zeros((0, STATE_DIM), dtype=np.float32),
            actions=np.stack(action_list, axis=0) if action_list else np.zeros((0, ACTION_DIM), dtype=np.float32),
            timestamps=np.asarray(ts_list, dtype=np.float32),
            metrics=metrics,
            sim_fps=50,
            schema_version=SCHEMA_VERSION,
        )
    finally:
        if owns_body:
            body.close()
