"""50 Hz simulated ``robotd`` daemon speaking ``duck-body`` TCP protocol 1.

Runs our exported ``65 -> 15`` ONNX skill bank against either:
  - upstream ``mjlab_microduck.sim.body_server`` (``duck-body --headless``), OR
  - any protocol-1 TCP server (including ``BamDuckBodyServer`` below, which
    wraps full-mesh CPU MuJoCo with the exact mixed 5 MG + 10 PG BAM M6 +
    200 Hz 3-6 step command delay + 8x8 VL53L5CX ToF + optional obstacle box
    so BAM-trained ONNX policies rehearse with faithful actuator physics!).

Crucially, ``SimRobotDaemon`` owns its **own independent** onboard
``SafetySupervisor`` (velocity watchdog, 8x8 ToF guard, skill mutex, local
e-stop, and ``mouth="robot"`` injection), so a crashed/disconnected relay
immediately zeroes velocity on the robot side.
"""

from __future__ import annotations

import json
import math
import socket
import socketserver
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from microduck_tpu.envs import layout as L
from microduck_tpu.eval.sim2sim import (
    OnnxPolicySession,
    SubstepCommandDelay,
    _dof_friction_force_cpu,
)
from microduck_tpu.relay.protocol import (
    DUCK_BODY_PROTOCOL,
    MAX_LINE_BYTES,
    TOF_COLS,
    TOF_ROWS,
    TOF_STATUS_NO_TARGET,
    TOF_STATUS_VALID,
    DuckBodyClient,
    SensorFrame,
    TofFrame,
)
from microduck_tpu.relay.safety import (
    Posture,
    SafeCommand,
    SafetyLimits,
    SafetySupervisor,
    SkillSpec,
    classify_posture,
)


@dataclass(frozen=True)
class DaemonTick:
    step: int
    posture: Posture
    command: SafeCommand
    sensor: SensorFrame
    targets: np.ndarray


class SimRobotDaemon:
    """50 Hz ONNX policy runner + onboard safety supervisor over ``DuckBodyClient``."""

    def __init__(
        self,
        client: DuckBodyClient,
        policies: Mapping[str, str | Path],
        *,
        base_policy: str = "walk",
        skills: Mapping[str, SkillSpec] | None = None,
        limits: SafetyLimits | None = None,
        ctrl_dt: float = 0.02,
        tof_every_n_ticks: int = 3,  # ~16.7 Hz (matches 15 Hz VL53L5CX)
        action_scale: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        tof_fail_closed: bool = True,
    ) -> None:
        if base_policy not in policies:
            raise ValueError(f"base_policy {base_policy!r} not in policies {sorted(policies)}.")
        if skills:
            for key, spec in skills.items():
                if spec.name not in policies:
                    raise ValueError(
                        f"Skill {key!r} (spec.name={spec.name!r}) not in policies {sorted(policies)}."
                    )
        self.client = client
        self.sessions = {k: OnnxPolicySession(v) for k, v in policies.items()}
        self.supervisor = SafetySupervisor(
            limits=limits,
            base_policy=base_policy,
            skills=skills,
            clock=clock,
            tof_fail_closed=tof_fail_closed,
        )
        self.ctrl_dt = float(ctrl_dt)
        self.tof_every_n_ticks = max(1, int(tof_every_n_ticks))
        self.action_scale = float(action_scale)
        self._home = np.asarray(L.HOME_POSE, dtype=np.float32)
        self._last_action = np.zeros(L.N_JOINTS, dtype=np.float32)
        self._prev_vel = np.zeros(L.N_JOINTS, dtype=np.float32)
        self._step = 0
        self.last_posture: Posture = "unknown"
        self.last_tof: TofFrame | None = None

    def enable(self, *, kp: int = 200) -> None:
        self.client.set_gain(kp)
        self.client.set_torque(True)

    def disable(self) -> None:
        self.client.set_torque(False)

    def reset_state(self) -> None:
        """Reset daemon rollout buffers and active skill without clearing a latched E-STOP."""
        self._last_action[:] = 0.0
        self._prev_vel[:] = 0.0
        self._step = 0
        self.last_tof = None
        self.last_posture = "unknown"
        self.supervisor.reset_commands()

    def tick(self) -> DaemonTick:
        sensor = self.client.read()
        if self._step % self.tof_every_n_ticks == 0:
            tof = self.client.tof()
            self.last_tof = tof
            self.supervisor.tof_guard.update(tof)

        posture = classify_posture(
            sensor.gravity,
            trunk_z=sensor.trunk_z,
            fall_tilt_deg=self.supervisor.limits.fall_tilt_deg,
            sit_trunk_z_m=self.supervisor.limits.sit_trunk_z_m,
        )
        self.last_posture = posture
        cmd = self.supervisor.step(self.ctrl_dt, posture=posture)

        if cmd.estop:
            self._last_action[:] = 0.0
            self._prev_vel[:] = 0.0
            self.client.set_torque(False)
            targets = sensor.positions.copy()
            self._step += 1
            return DaemonTick(self._step, posture, cmd, sensor, targets)

        obs_vel = self._prev_vel.copy()
        self._prev_vel = sensor.velocities.astype(np.float32).copy()
        obs = np.concatenate(
            [
                sensor.gyro.astype(np.float32),
                sensor.gravity.astype(np.float32),
                (sensor.positions.astype(np.float32) - self._home),
                obs_vel,
                self._last_action,
                np.asarray(cmd.twist, dtype=np.float32),
                np.asarray(cmd.head_pose, dtype=np.float32),
                np.asarray(cmd.body_pose, dtype=np.float32),
                np.array([cmd.mouth_cmd], dtype=np.float32),
            ]
        )
        sess = self.sessions[cmd.policy]
        action = sess.act(obs, mouth_cmd=cmd.mouth_cmd, action_scale=self.action_scale)
        self._last_action = action.copy()
        targets = self._home + action * self.action_scale
        self.client.write(targets)
        self._step += 1
        return DaemonTick(self._step, posture, cmd, sensor, targets)


class BamDuckBodyServer:
    """Protocol-1 ``duck-body`` TCP server backed by full-mesh MuJoCo + mixed BAM M6.

    Upstream ``mjlab_microduck.sim.body_server`` uses XML position actuators;
    this server speaks the **exact same** NDJSON protocol 1 while applying the
    mixed 5 MG + 10 PG BAM M6 controller, 200 Hz 3-6 step command delay,
    8x8 VL53L5CX ToF raycast, and an optional movable obstacle wall/box for
    deterministic closed-loop safety rehearsals and showcase GIF rendering.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        variant: str = "groundcontact",
        assets_dir: str | Path | None = None,
        obstacle_x_m: float | None = None,
        enable_obstacle_geom: bool = False,
        obstacle_half_size: tuple[float, float, float] = (0.04, 0.25, 0.16),
        step_on_write: bool = True,
        seed: int = 0,
        offscreen_size: tuple[int, int] | None = None,
        spec_hook: Callable[[Any], None] | None = None,
    ) -> None:
        import mujoco

        from microduck_tpu.envs.prod_actuator import load_mixed_bam
        from microduck_tpu.envs.prod_model import build_prod_model

        self._mj = mujoco
        self.bam = load_mixed_bam(quadratic_sign_gate=True, dtype=np.float64)
        self.step_on_write = bool(step_on_write)
        self.rng = np.random.default_rng(seed)

        if len(obstacle_half_size) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0
            for v in obstacle_half_size
        ):
            raise ValueError(f"obstacle_half_size must be 3 positive finite numbers, got {obstacle_half_size!r}.")
        self._obstacle_half_size = tuple(float(v) for v in obstacle_half_size)
        self._obstacle_x_m: float | None = None
        self._obstacle_y_m: float = 0.0

        user_spec_hook = spec_hook
        combined_spec_hook: Callable[[Any], None] | None = user_spec_hook
        if obstacle_x_m is not None or enable_obstacle_geom:
            if obstacle_x_m is not None:
                obs_x = float(obstacle_x_m)
                if isinstance(obstacle_x_m, bool) or not math.isfinite(obs_x):
                    raise ValueError(f"obstacle_x_m must be finite, got {obstacle_x_m!r}.")
                self._obstacle_x_m = obs_x
            hx, hy, hz = self._obstacle_half_size
            init_x = self._obstacle_x_m

            def _add_obstacle(spec: Any) -> None:
                if user_spec_hook is not None:
                    user_spec_hook(spec)
                box = spec.worldbody.add_geom()
                box.name = "sim_obstacle"
                box.type = mujoco.mjtGeom.mjGEOM_BOX
                box.size = [hx, hy, hz]
                box.rgba = [0.88, 0.32, 0.24, 1.0]
                if init_x is not None:
                    box.pos = [init_x, 0.0, hz]
                    box.contype = 1
                    box.conaffinity = 1
                else:
                    box.pos = [0.0, 0.0, -5.0]
                    box.contype = 0
                    box.conaffinity = 0

            combined_spec_hook = _add_obstacle

        self.model, self.layout, _, _ = build_prod_model(
            variant=variant,
            collision_mode="mesh",
            assets_dir=assets_dir,
            bam=self.bam,
            iterations=50,
            ls_iterations=50,
            mjx_jacobian="auto",
            maxhullvert=None,
            keep_positive_frictionloss=False,
            offscreen_size=offscreen_size,
            spec_hook=combined_spec_hook,
        )

        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = self.model.key_qpos[self.layout.keyframes["STAND"]]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.tof_site = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, L.TOF_SITE))
        if self.tof_site < 0:
            raise ValueError(f"Required ToF site {L.TOF_SITE!r} missing from Microduck model.")
        self.obstacle_geom_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "sim_obstacle")
        )
        self._tof_dirs = self._build_tof_dirs()
        self._mg_mask = np.array([m == L.METAL_GEAR_MOTOR for m in self.bam.motor_names], dtype=bool)
        self._mg_peak_a = 0.0
        self.lock = threading.Lock()
        self.torque_on = False
        self.kp = 200.0
        self.targets = np.asarray(L.HOME_POSE, dtype=np.float64).copy()
        self.delay = SubstepCommandDelay(3, 6, seed=seed)
        self.delay.reset(self.targets)
        self.prev_motor_torque = np.zeros(L.N_JOINTS, dtype=np.float64)
        self.vin = 7.5
        self.vin_drop_gain = 0.08

        self._clients_lock = threading.Lock()
        self._clients: set[socket.socket] = set()
        self._started = False
        self._closed = False
        outer = self

        class _Handler(socketserver.StreamRequestHandler):
            def _send_json(self, payload: dict[str, Any]) -> bool:
                try:
                    self.wfile.write((json.dumps(payload) + "\n").encode("utf-8"))
                    self.wfile.flush()
                    return True
                except OSError:
                    return False

            def handle(self) -> None:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.connection.settimeout(30.0)
                with outer._clients_lock:
                    if outer._closed:
                        return
                    outer._clients.add(self.connection)
                try:
                    while True:
                        try:
                            raw = self.rfile.readline(MAX_LINE_BYTES + 1)
                        except (OSError, TimeoutError):
                            break
                        if not raw:
                            break
                        if len(raw) > MAX_LINE_BYTES:
                            self._send_json({"error": f"request line exceeded {MAX_LINE_BYTES} bytes"})
                            break
                        if not raw.endswith(b"\n"):
                            self._send_json({"error": "request line missing trailing newline"})
                            break
                        try:
                            req = json.loads(raw.decode("utf-8"))
                            if not isinstance(req, dict):
                                raise TypeError(f"expected JSON object, got {type(req).__name__}")
                            ans = outer._dispatch(req)
                        except Exception as exc:  # noqa: BLE001
                            ans = {"error": str(exc)}
                        if not self._send_json(ans):
                            break
                finally:
                    with outer._clients_lock:
                        outer._clients.discard(self.connection)

        class _Srv(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _Srv((host, port), _Handler)
        self.host, self.port = self._server.server_address[0], int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @staticmethod
    def _build_tof_dirs() -> np.ndarray:
        half = np.radians(45.0) / 2.0
        edges = np.linspace(-half, half, TOF_COLS + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        dirs = np.zeros((TOF_ROWS * TOF_COLS, 3), dtype=np.float64)
        for r in range(TOF_ROWS):
            el = -centres[r]
            for c in range(TOF_COLS):
                az = -centres[c]
                dirs[r * TOF_COLS + c] = [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        return dirs

    def start(self) -> Self:
        if self._closed:
            raise RuntimeError("BamDuckBodyServer is already closed.")
        if not self._started:
            self._thread.start()
            self._started = True
        return self

    def close(self) -> None:
        with self._clients_lock:
            if self._closed:
                return
            self._closed = True
        if self._started:
            self._server.shutdown()
        with self._clients_lock:
            clients = list(self._clients)
            self._clients.clear()
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self._server.server_close()
        if self._started:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def step_physics(self, substeps: int = 4) -> None:
        from microduck_tpu.envs.prod_actuator import drive_numpy

        mj = self._mj
        dofs = self.layout.actuated_qvel_adr
        with self.lock:
            tick_mg_peak = 0.0
            for _ in range(substeps):
                if self.torque_on:
                    held = self.delay.push_and_sample(self.targets)
                    qfrc_f = _dof_friction_force_cpu(self.model, self.data)
                    ext = -self.data.qfrc_bias[dofs] + self.data.qfrc_constraint[dofs] - qfrc_f[dofs]
                    prev_act = self.data.qfrc_actuator[dofs]
                    pos = self.data.qpos[self.layout.actuated_qpos_adr]
                    vel = self.data.qvel[dofs]
                    tau, fl, damp, i_supply = drive_numpy(
                        self.bam, held, pos, vel, ext, prev_act, self.prev_motor_torque,
                        self.vin, kp_scale=self.kp / 200.0, vin_drop_gain=self.vin_drop_gain,
                    )
                    self.model.dof_frictionloss[dofs] = fl
                    self.model.dof_damping[dofs] = damp
                    self.data.ctrl[: L.N_JOINTS] = tau
                    self.prev_motor_torque = tau.copy()
                    if np.any(self._mg_mask):
                        cur_mg = float(np.max(np.abs(i_supply[self._mg_mask])))
                        if math.isfinite(cur_mg):
                            tick_mg_peak = max(tick_mg_peak, cur_mg)
                else:
                    self.data.ctrl[: L.N_JOINTS] = 0.0
                    self.prev_motor_torque[:] = 0.0
                mj.mj_step(self.model, self.data)
            self._mg_peak_a = tick_mg_peak if self.torque_on else 0.0

    def reset(self) -> None:
        """Reset MuJoCo state, actuator delay buffer, and peak current to STAND."""
        mj = self._mj
        with self.lock:
            mj.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.model.key_qpos[self.layout.keyframes["STAND"]]
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            self.data.time = 0.0
            self.targets[:] = self.data.qpos[self.layout.actuated_qpos_adr]
            self.delay.reset(self.targets)
            self.prev_motor_torque[:] = 0.0
            self._mg_peak_a = 0.0
            mj.mj_forward(self.model, self.data)

    def set_obstacle(self, x_m: float | None, y_m: float = 0.0) -> None:
        """Move or hide the pre-compiled ``sim_obstacle`` geom without recompiling."""
        if self.obstacle_geom_id < 0:
            raise RuntimeError(
                "sim_obstacle geom was not compiled into this model; pass enable_obstacle_geom=True."
            )
        if x_m is not None:
            if isinstance(x_m, bool) or not isinstance(x_m, (int, float)) or not math.isfinite(float(x_m)):
                raise ValueError(f"obstacle x_m must be finite or None, got {x_m!r}.")
            if isinstance(y_m, bool) or not isinstance(y_m, (int, float)) or not math.isfinite(float(y_m)):
                raise ValueError(f"obstacle y_m must be finite, got {y_m!r}.")
            new_x: float | None = float(x_m)
            new_y = float(y_m)
        else:
            new_x = None
            new_y = 0.0
        mj = self._mj
        gid = self.obstacle_geom_id
        hz = self._obstacle_half_size[2]
        with self.lock:
            self._obstacle_x_m = new_x
            self._obstacle_y_m = new_y
            if new_x is None:
                self.model.geom_pos[gid] = [0.0, 0.0, -5.0]
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0
            else:
                self.model.geom_pos[gid] = [new_x, new_y, hz]
                self.model.geom_contype[gid] = 1
                self.model.geom_conaffinity[gid] = 1
            mj.mj_forward(self.model, self.data)

    def snapshot_state(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of body poses, velocities, obstacle, and MG peak."""
        mj = self._mj
        with self.lock:
            xpos = self.data.xpos.copy()
            xquat = self.data.xquat.copy()
            qpos = self.data.qpos.copy()
            quat = self.data.qpos[3:7].copy()
            lin_vel = self.data.qvel[0:3].copy()
            ang_vel_z = float(self.data.qvel[5])
            sim_t = float(self.data.time)
            tof_origin = self.data.site_xpos[self.tof_site].copy()
            obs_x = self._obstacle_x_m
            obs_y = self._obstacle_y_m
            mg_peak = self._mg_peak_a
        rot = np.zeros(9, dtype=np.float64)
        mj.mju_quat2Mat(rot, quat)
        body_vel = rot.reshape(3, 3).T @ lin_vel
        return {
            "xpos": xpos,
            "xquat": xquat,
            "qpos": qpos,
            "time": sim_t,
            "body_vx": float(body_vel[0]),
            "body_wz": ang_vel_z,
            "obstacle_x_m": obs_x,
            "obstacle_y_m": obs_y,
            "tof_origin": tof_origin,
            "mg_peak_a": float(mg_peak),
        }

    def _read_tof(self) -> dict[str, Any]:
        mj = self._mj
        with self.lock:
            origin = self.data.site_xpos[self.tof_site].copy()
            rot = self.data.site_xmat[self.tof_site].reshape(3, 3).copy()
            world = rot @ self._tof_dirs.T
            dist_mm = [0] * (TOF_ROWS * TOF_COLS)
            status = [TOF_STATUS_NO_TARGET] * (TOF_ROWS * TOF_COLS)
            if np.isfinite(world).all() and np.linalg.norm(world) > 1e-9:
                geom = np.zeros(1, dtype=np.int32)
                for z in range(TOF_ROWS * TOF_COLS):
                    hit = mj.mj_ray(self.model, self.data, origin, np.ascontiguousarray(world[:, z]), None, 1, -1, geom)
                    if 0.0 <= hit <= 4.0:
                        dist_mm[z] = int(max(0.0, hit) * 1000.0)
                        status[z] = TOF_STATUS_VALID
        return {"rows": TOF_ROWS, "cols": TOF_COLS, "distance_mm": dist_mm, "status": status}

    def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        mj = self._mj
        op = req.get("op")
        if op == "hello":
            proto = req.get("protocol")
            if isinstance(proto, bool) or not isinstance(proto, int) or proto != DUCK_BODY_PROTOCOL:
                raise ValueError(f"protocol mismatch: {proto!r}")
            return {"protocol": DUCK_BODY_PROTOCOL}
        if op == "read":
            with self.lock:
                pos = self.data.qpos[self.layout.actuated_qpos_adr].tolist()
                vel = self.data.qvel[self.layout.actuated_qvel_adr].tolist()
                cur = (np.abs(self.data.actuator_force[: L.N_JOINTS]) * 100.0).tolist()
                quat = self.data.qpos[3:7].copy()
                gyro = self.data.qvel[3:6].tolist()
                trunk = self.data.qpos[0:3].tolist()
                sim_t = float(self.data.time)
            rot = np.zeros(9, dtype=np.float64)
            mj.mju_quat2Mat(rot, quat)
            grav = (-rot.reshape(3, 3).T[:, 2]).tolist()
            return {
                "positions": pos,
                "velocities": vel,
                "currents_ma": cur,
                "trunk_z": trunk[2],
                "trunk": trunk,
                "sim_time": sim_t,
                "imu": {"gyro": gyro, "gravity": grav, "quat": quat.tolist()},
            }
        if op == "write":
            vals = req["targets"]
            if not isinstance(vals, list) or len(vals) != L.N_JOINTS:
                got = len(vals) if isinstance(vals, list) else type(vals).__name__
                raise ValueError(f"expected {L.N_JOINTS} targets, got {got}")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
                raise TypeError("targets must be finite numbers")
            arr = np.asarray(vals, dtype=np.float64)
            if arr.shape != (L.N_JOINTS,) or not np.isfinite(arr).all():
                raise ValueError(f"targets must be {L.N_JOINTS} finite numbers")
            with self.lock:
                self.targets[:] = arr
            if self.step_on_write:
                self.step_physics(4)
            return {}
        if op == "gain":
            raw_kp = req["kp"]
            if isinstance(raw_kp, bool) or not isinstance(raw_kp, (int, float)):
                raise TypeError("kp must be a finite non-negative number")
            kp = float(raw_kp)
            if not math.isfinite(kp) or kp < 0.0:
                raise ValueError(f"kp must be finite and >= 0, got {raw_kp!r}")
            with self.lock:
                self.kp = kp
            return {}
        if op == "torque":
            raw_on = req["on"]
            if not isinstance(raw_on, bool):
                raise ValueError("on must be a bool")
            with self.lock:
                self.torque_on = raw_on
                if self.torque_on:
                    self.targets[:] = self.data.qpos[self.layout.actuated_qpos_adr]
                    self.delay.reset(self.targets)
            return {}
        if op == "slow":
            return {"volts": self.vin, "temps_c": [32.0] * L.N_JOINTS}
        if op == "tof":
            return self._read_tof()
        raise ValueError(f"unknown op {op!r}")
