"""December 2026 production Microduck MJX base and velocity (walking) environments.

Composes ``microdux@c486b89``'s pure helpers (``commands``, ``contact``,
``curricula``, ``delay``, ``randomize``, ``rewards``, ``sense``) with zero
upstream edits or monkey-patching, and closes all six Dec-2026 drift items
against ``pollen-robotics/microduck_rl@5cb94ac``:

  1. 15-actuator ``65 -> 15`` ``mouth-v1`` contract (``mouth`` at index 9,
     ``mouth`` command at obs[64], ``mouth_tracking`` reward with fine std).
  2. Mixed 5 MG + 10 PG quadratic 1 A supply-current-limit BAM M6 (single battery).
  3. Dec-2026 XMLs, fail-fast ``HEAD_BODY_NAMES``, and optional primitive TPU
     collision shapes (``collision_mode="primitive"``).
  4. 200 Hz (per-substep) action-delay lag redraw in ``[3, 6]`` physics steps.
  5. ``head_yaw`` curriculum widened to ``+-2.96 rad`` (170 deg) and excluded
     from ``dof_pos_limits``; ``pose`` scoped strictly to the 10 leg joints.
  6. Output-side backlash readout for both actor and critic (matching
     ``tasks/backlash.py``) plus ``nan_to_num`` guards on observations and
     sensor-derived critic channels (computed *after* raw NaN termination check).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from microdux import commands, contact, curricula, delay, randomize, rewards, sense
from mujoco import mjx
from mujoco_playground._src import mjx_env

from microduck_tpu.envs import layout as L
from microduck_tpu.envs import prod_model, prod_plant
from microduck_tpu.envs.prod_actuator import (
    DEFAULT_DELAY_MAX_LAG,
    DEFAULT_DELAY_MIN_LAG,
    DEFAULT_VIN_MIN,
    MixedBam,
)

TILT_LIMIT_RAD = float(np.radians(70.0))
PRESERVE = "AutoResetWrapper_preserve_info"
DEFAULT_NCONMAX = 64
DEFAULT_NJMAX = 512

# Exact Dec-2026 head-pose curriculum (microduck_velocity_env_cfg.py:838-845).
PROD_HEAD_POSE_RANGES = (
    (0, ((-0.05, 0.05), (-0.05, 0.05), (-0.07, 0.07), (-0.015, 0.015))),
    (curricula.iterations(500), ((-0.17, 0.17), (-0.17, 0.17), (-0.21, 0.21), (-0.047, 0.047))),
    (curricula.iterations(1000), ((-0.39, 0.39), (-0.39, 0.39), (-0.49, 0.49), (-0.11, 0.11))),
    (curricula.iterations(1500), ((-0.72, 0.72), (-0.72, 0.72), (-0.91, 0.91), (-0.20, 0.20))),
    (
        curricula.iterations(2000),
        ((-1.10, 1.10), (-1.10, 1.10), (-L.HEAD_YAW_CMD_MAX, L.HEAD_YAW_CMD_MAX), (-0.31, 0.31)),
    ),
)

_LEG_STANDING_STD = np.array(
    [
        0.1, 0.05, 0.15, 0.15, 0.1,  # left leg
        0.1, 0.05, 0.15, 0.15, 0.1,  # right leg
    ],
    dtype=np.float32,
)
_LEG_WALKING_STD = np.array(
    [
        0.3, 0.05, 0.4, 0.4, 0.25,  # left leg
        0.3, 0.05, 0.4, 0.4, 0.25,  # right leg
    ],
    dtype=np.float32,
)


@struct.dataclass
class MouthCommand:
    """Mouth angle command [rad, delta from MOUTH_HOME=0] with syllable-rate resampling."""

    value: jax.Array  # shape (1,)
    timer: jax.Array  # scalar int32


def sample_mouth(key: jax.Array, *, frozen: bool = False) -> jax.Array:
    if frozen:
        return jnp.zeros((1,), dtype=jnp.float32)
    val_key, idle_key = jax.random.split(key)
    lo = L.MOUTH_CLOSED - L.MOUTH_HOME
    hi = L.MOUTH_OPEN - L.MOUTH_HOME
    raw = jax.random.uniform(val_key, (1,), minval=lo, maxval=hi, dtype=jnp.float32)
    is_idle = jax.random.uniform(idle_key, (), dtype=jnp.float32) < L.MOUTH_ZERO_PROB
    return jnp.where(is_idle, jnp.full((1,), lo, dtype=jnp.float32), raw)


def rest_mouth(key: jax.Array, dt: float, *, frozen: bool = False) -> MouthCommand:
    v_key, t_key = jax.random.split(key)
    return MouthCommand(
        value=sample_mouth(v_key, frozen=frozen),
        timer=commands.steps(t_key, L.MOUTH_CMD_RESAMPLE_S, dt),
    )


def refresh_mouth(
    cmd: MouthCommand, key: jax.Array, dt: float, *, frozen: bool = False
) -> MouthCommand:
    v_key, t_key = jax.random.split(key)
    due = cmd.timer <= 0
    return MouthCommand(
        value=jnp.where(due, sample_mouth(v_key, frozen=frozen), cmd.value),
        timer=jnp.where(due, commands.steps(t_key, L.MOUTH_CMD_RESAMPLE_S, dt), cmd.timer - 1),
    )


def mouth_tracking_reward(
    measured_mouth: jax.Array,
    home_mouth: jax.Array,
    mouth_cmd: jax.Array,
    *,
    std: float = L.MOUTH_STD,
    fine_std: float = L.MOUTH_FINE_STD,
    fine_weight: float = L.MOUTH_FINE_WEIGHT,
) -> jax.Array:
    """Dual-scale Gaussian mouth tracking reward (mirrors mdp.py:5726-5755)."""
    err = measured_mouth - home_mouth - mouth_cmd[0]
    coarse = jnp.exp(-jnp.square(err / std))
    fine = jnp.exp(-jnp.square(err / fine_std))
    return (1.0 - fine_weight) * coarse + fine_weight * fine


def staircase_f32(experience: jax.Array, stages: tuple[tuple[int, Any], ...]) -> jax.Array:
    """Overflow-free float32 curriculum staircase (safe past 2.147B steps on TPU)."""
    thresholds = jnp.asarray([float(s[0]) for s in stages], dtype=jnp.float32)
    values = jnp.asarray([s[1] for s in stages], dtype=jnp.float32)
    reached = jnp.clip(jnp.sum(experience >= thresholds) - 1, 0, len(stages) - 1)
    return values[reached]


def make_prod_slots(mj_model: Any, layout: prod_model.ProdLayout) -> randomize.Slots:
    """Build ``microdux.randomize.Slots`` with fail-fast validated Dec-2026 head bodies."""
    if layout.head_bodies.size != len(L.HEAD_BODY_NAMES):
        raise ValueError(
            f"Expected {len(L.HEAD_BODY_NAMES)} head bodies, got {layout.head_bodies.size}."
        )
    return randomize.Slots(
        trunk=np.array([layout.trunk_body], dtype=int),
        head=np.asarray(layout.head_bodies, dtype=int),
        dofs=np.asarray(layout.actuated_qvel_adr, dtype=int),
        feet=np.asarray(layout.foot_geoms, dtype=int),
        nu=int(mj_model.nu),
    )


def _finite(x: jax.Array) -> jax.Array:
    return jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def touching_partner(data: mjx.Data, geoms: tuple[int, ...], partner: int) -> jax.Array:
    """Return per-geom boolean mask for active (``dist < 0``) contacts with ``partner``."""
    geom1, geom2, dist = contact.pairs(data)
    live = dist < 0
    return jnp.array(
        [
            jnp.any(
                live
                & (
                    (contact.member(geom1, g) & contact.member(geom2, partner))
                    | (contact.member(geom2, g) & contact.member(geom1, partner))
                )
            )
            for g in geoms
        ]
    )


def trunk_roll_pitch_from_gravity(gravity_body: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute ``(roll, pitch)`` [rad] from projected gravity in trunk frame.

    When upright, ``gravity_body = [0, 0, -1]`` -> ``(0, 0)``.
    Positive trunk pitch (nose down, +Y rotation) gives ``gravity_body[0] = +sin(pitch)``.
    Positive trunk roll (right side down, +X rotation) gives ``gravity_body[1] = -sin(roll)``.
    """
    gx, gy, gz = gravity_body[0], gravity_body[1], gravity_body[2]
    pitch = jnp.arctan2(gx, jnp.sqrt(gy * gy + gz * gz + 1e-12))
    roll = jnp.arctan2(-gy, -gz + 1e-12)
    return roll, pitch


class ProdBaseEnv(mjx_env.MjxEnv):
    """Shared Dec-2026 ``65 -> 15`` MJX environment base (plant, DR, delays, obs)."""

    def __init__(
        self,
        *,
        variant: str = "walk",
        collision_mode: str = "primitive",
        assets_dir: str | Path | None = None,
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.005,
        episode_length: int = 1000,
        action_scale: float = 1.0,
        spec: randomize.Spec | None = None,
        noise: delay.Noise | None = None,
        envs: int = curricula.UPSTREAM_ENVS,
        impl: str = "jax",
        mjx_jacobian: str = "sparse",
        nconmax: int = DEFAULT_NCONMAX,
        njmax: int = DEFAULT_NJMAX,
        iterations: int = 10,
        ls_iterations: int = 20,
        stiff: bool = True,
        mouth_frozen: bool = False,
        soft_limit_factor: float = 0.9,
        bam: MixedBam | None = None,
    ) -> None:
        if impl != "jax":
            raise ValueError(f"ProdBaseEnv only supports impl='jax' on TPU, got {impl!r}.")
        self._envs = int(envs)
        self._nconmax = int(nconmax)
        self._njmax = int(njmax)
        self._ctrl_dt = float(ctrl_dt)
        self._sim_dt = float(sim_dt)
        self._episode_length = int(episode_length)
        self._action_scale = float(action_scale)
        self._spec = spec
        self._noise = noise
        self._impl = impl
        self._collision_mode = collision_mode
        self._mouth_frozen = bool(mouth_frozen)

        self._mj_model, self._layout, self._bam, self._scene_path = prod_model.build_prod_model(
            variant=variant,
            collision_mode=collision_mode,
            assets_dir=assets_dir,
            bam=bam,
            timestep=sim_dt,
            iterations=iterations,
            ls_iterations=ls_iterations,
            mjx_jacobian=mjx_jacobian,
            stiff=stiff,
        )
        self._mjx_model = mjx.put_model(self._mj_model, impl=impl)
        self._template = mjx_env.make_data(
            self._mj_model,
            impl=impl,
            naconmax=self._nconmax * self._envs,
            njmax=self._njmax,
        )
        self._wiring = prod_plant.wire(self._mj_model, self._layout, vin_min=DEFAULT_VIN_MIN)
        self._sensors = sense.sensors(self._mj_model)
        self._slots = make_prod_slots(self._mj_model, self._layout)

        # Static NumPy / JAX constants (15-DoF).
        self._home = jnp.asarray(self._layout.home, dtype=jnp.float32)
        self._stand = jnp.asarray(
            self._mj_model.key_qpos[self._layout.keyframes["STAND"]], dtype=jnp.float32
        )
        self._limits = jnp.asarray(
            sense.soft_limits(self._mj_model, self._layout, soft_limit_factor),
            dtype=jnp.float32,
        )
        self._feet = tuple(int(g) for g in self._layout.foot_geoms)
        self._floor = int(self._layout.floor_geom)
        self._foot_sites = np.asarray(self._layout.foot_sites, dtype=int)
        self._mouth_tip_site = int(self._layout.mouth_tip_site)
        self._self_collision = tuple(int(g) for g in self._layout.self_collision_geoms)

        self._leg_slots = np.asarray(L.LEGS, dtype=int)
        self._head_slots = np.asarray(L.NECK, dtype=int)
        self._mouth_slot = int(L.MOUTH)
        self._soft_limit_slots = np.asarray(L.SOFT_LIMIT_JOINTS, dtype=int)

        self._delay_min_lag = DEFAULT_DELAY_MIN_LAG
        self._delay_max_lag = DEFAULT_DELAY_MAX_LAG
        self._joint_vel_line = delay.Line(
            min_lag=delay.JOINT_VEL.min_lag,
            max_lag=delay.JOINT_VEL.max_lag,
            update_period=0,
            width=L.N_JOINTS,
        )

    @property
    def xml_path(self) -> str:
        return str(self._scene_path)

    @property
    def action_size(self) -> int:
        return L.ACTION_LEN

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self):
        return self._mjx_model

    @property
    def prod_layout(self) -> prod_model.ProdLayout:
        return self._layout

    @property
    def bam(self) -> MixedBam:
        return self._bam

    def _experience(self, elapsed: jax.Array) -> jax.Array:
        return elapsed.astype(jnp.float32) * float(self._envs)

    def _plant_model(self, info: dict[str, Any], experience: jax.Array) -> mjx.Model:
        if info["draw"] is None:
            return self._mjx_model
        return randomize.apply(
            self._mjx_model,
            info["draw"],
            self._slots,
            staircase_f32(experience, curricula.COM_RANGE),
            staircase_f32(experience, curricula.HEAD_COM_RANGE),
        )

    def _init_physics_and_info(
        self, rng: jax.Array
    ) -> tuple[mjx.Data, dict[str, Any], jax.Array]:
        rng, draw_key, servo_key, pose_key, mouth_key, imu_key, grav_key = jax.random.split(rng, 7)

        qpos = self._stand
        if self._spec is not None:
            quat, height = randomize.tilted(pose_key, self._spec, self._spec.base_height)
            qpos = qpos.at[2].set(height).at[3:7].set(quat)

        data = self._template.replace(
            qpos=qpos, qvel=jnp.zeros(self._mj_model.nv, dtype=jnp.float32)
        )
        data = mjx.forward(self._mjx_model, data)

        if self._spec is None:
            servos = prod_plant.rest(L.N_JOINTS)
            drawn = None
        else:
            servos = randomize.servos(servo_key, self._spec, L.N_JOINTS)
            drawn = randomize.draw(
                draw_key, self._mjx_model, self._spec, self._slots, self._ctrl_dt
            )

        zeros = jnp.zeros(L.N_JOINTS, dtype=jnp.float32)
        info: dict[str, Any] = {
            "rng": rng,
            PRESERVE: jnp.zeros((), dtype=jnp.int32),
            "obs_step": jnp.zeros((), dtype=jnp.int32),
            "servos": servos,
            "gait": contact.rest(len(self._feet)),
            "mouth_cmd": rest_mouth(mouth_key, self._ctrl_dt, frozen=self._mouth_frozen),
            "last_action": zeros,
            "previous_action": zeros,
            "head_bias": jnp.zeros(len(L.NECK), dtype=jnp.float32),
            "targets": jnp.tile(self._home, (self._delay_max_lag + 1, 1)),
            "draw": drawn,
        }
        rates, gravity, _, speeds = self._measure(data, info, None)
        info["joint_vel"] = delay.rest(self._joint_vel_line, speeds)
        if self._spec is not None:
            info["imu"] = delay.start(delay.IMU, rates, imu_key)
            info["gravity"] = delay.start(delay.GRAVITY, gravity, grav_key)
        return data, info, rng

    def _shove(self, data: mjx.Data, drawn: randomize.Draw, key: jax.Array):
        kick_key, timer_key = jax.random.split(key)
        due = drawn.push_timer <= 0
        kick = randomize.shove(kick_key, self._spec)
        qvel = data.qvel.at[:2].add(jnp.where(due, kick, jnp.zeros(2, dtype=jnp.float32)))
        timer = jnp.where(
            due,
            randomize.interval(timer_key, self._spec.push_interval, self._ctrl_dt),
            drawn.push_timer - 1,
        )
        return data.replace(qvel=qvel), drawn.replace(push_timer=timer)

    def _step_physics(
        self,
        data: mjx.Data,
        info: dict[str, Any],
        action: jax.Array,
        *,
        experience: jax.Array,
        lag_key: jax.Array,
        push_key: jax.Array,
    ) -> tuple[mjx.Data, dict[str, Any], jax.Array]:
        # 200 Hz (per-substep) lag redraw matching mjlab & infer_policy.py:BamCommandDelay.
        substep_lags = jax.random.randint(
            lag_key,
            (self.n_substeps,),
            self._delay_min_lag,
            self._delay_max_lag + 1,
        )
        target = self._home + action * self._action_scale
        if info["draw"] is not None:
            target = target - info["draw"].encoder_bias
            data, info["draw"] = self._shove(data, info["draw"], push_key)

        data, servos, history, peak_current = prod_plant.advance(
            self._plant_model(info, experience),
            data,
            info["servos"],
            self._bam,
            target,
            self._wiring,
            self.n_substeps,
            history=info["targets"],
            substep_lags=substep_lags,
        )
        info["servos"] = servos
        info["targets"] = history
        return data, info, peak_current

    def _output_joints(self, data: mjx.Data) -> tuple[jax.Array, jax.Array]:
        """Output-side (encoder-through-backlash) joint positions and velocities."""
        pos = prod_plant.readout(
            data.qpos,
            self._wiring.qpos_adr,
            self._wiring.backlash_qpos_adr,
            self._wiring.backlash_mask,
        )
        vel = prod_plant.readout(
            data.qvel,
            self._wiring.qvel_adr,
            self._wiring.backlash_qvel_adr,
            self._wiring.backlash_mask,
        )
        return pos, vel

    def _measure(self, data: mjx.Data, info: dict[str, Any], key: jax.Array | None):
        spans = self._sensors
        rates = sense.read(data, spans.ang_vel)
        gravity = sense.gravity(data, spans)
        measured, speeds = self._output_joints(data)

        if info["draw"] is not None:
            measured = measured + info["draw"].encoder_bias
            rates = sense.rotate(info["draw"].imu_quat, rates)
            gravity = sense.rotate(info["draw"].imu_quat, gravity)

        if key is not None and self._noise is not None:
            noise = self._noise
            rk, gk, pk, vk = jax.random.split(key, 4)
            rates = delay.jitter(rk, rates, noise.ang_vel)
            gravity = delay.jitter(gk, gravity, noise.gravity)
            measured = delay.jitter(pk, measured, noise.joint_pos)
            speeds = delay.jitter(vk, speeds, noise.joint_vel)

        return rates, gravity, measured, speeds

    def _lag(
        self,
        info: dict[str, Any],
        rates: jax.Array,
        gravity: jax.Array,
        speeds: jax.Array,
        key: jax.Array | None,
    ):
        if key is None:
            return info, rates, gravity, speeds
        # Use per-episode unit-stride obs_step (not DDP-scaled PRESERVE elapsed) so
        # delay.push's periodic lag redraw (e.g. update_period=64) hits every phase.
        step = info["obs_step"]
        rk, gk, vk = jax.random.split(key, 3)
        info["joint_vel"], speeds = delay.push(
            info["joint_vel"], self._joint_vel_line, speeds, vk, step
        )
        if "imu" in info:
            info["imu"], rates = delay.push(info["imu"], delay.IMU, rates, rk, step)
            info["gravity"], gravity = delay.push(info["gravity"], delay.GRAVITY, gravity, gk, step)
        info["obs_step"] = step + jnp.asarray(1, dtype=jnp.int32)
        return info, rates, gravity, speeds

    def _command_vector_14(self, info: dict[str, Any]) -> jax.Array:
        """Return 14-D ``[twist(3), head_pose(4), body_pose(6), mouth(1)]`` command block."""
        raise NotImplementedError

    def _observe(
        self,
        data: mjx.Data,
        info: dict[str, Any],
        noise_key: jax.Array | None = None,
        lag_key: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        spans = self._sensors
        rates, gravity, measured, speeds = self._measure(data, info, noise_key)
        info, rates, gravity, speeds = self._lag(info, rates, gravity, speeds, lag_key)
        cmd14 = self._command_vector_14(info)

        state = jnp.concatenate(
            [
                rates,
                gravity,
                measured - self._home,
                speeds,
                info["last_action"],
                cmd14,
            ]
        )

        # Critic receives unbiased, undelayed, output-side (backlash-aligned) truth + safe sensors.
        true_pos, true_vel = self._output_joints(data)
        truth = jnp.concatenate(
            [
                sense.read(data, spans.ang_vel),
                sense.gravity(data, spans),
                true_pos - self._home,
                true_vel,
                info["last_action"],
                cmd14,
            ]
        )
        foot_h = _finite(data.site_xpos[self._foot_sites][:, 2])
        air_t = _finite(info["gait"].air_time)
        foot_f = _finite(
            contact.forces(self._mjx_model, data, self._feet, condim=3, partner=self._floor).reshape(-1)
        )
        privileged = jnp.concatenate(
            [
                truth,
                sense.root_linear_velocity(data),
                foot_h,
                air_t,
                info["gait"].last_contact.astype(jnp.float32),
                foot_f,
            ]
        )
        # Sanitize AFTER caller has computed `broken` from raw qpos/qvel so 0.0 * NaN
        # cannot poison GAE terminal bootstrapping or RunningNormalizer on a NaN step.
        return {"state": _finite(state), "privileged_state": _finite(privileged)}


@dataclass(frozen=True)
class ProdVelocityWeights:
    track_linear_velocity: float = 2.0
    track_angular_velocity: float = 2.0
    upright: float = 2.0
    pose: float = 1.0
    body_ang_vel: float = -0.05
    angular_momentum: float = -0.02
    dof_pos_limits: float = -1.0
    action_rate_l2: float = -0.1
    air_time: float = 3.0
    foot_clearance: float = -2.0
    foot_swing_height: float = -0.25
    foot_slip: float = -0.1
    self_collisions: float = -1.0
    head_pose_tracking: float = 2.0
    head_pose_bias: float = 0.0
    mouth_tracking: float = 1.0


class ProdVelocity(ProdBaseEnv):
    """Production Dec-2026 ``65 -> 15`` flat-ground velocity + head-pose + mouth task."""

    def __init__(
        self,
        *,
        variant: str = "walk",
        collision_mode: str = "primitive",
        assets_dir: str | Path | None = None,
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.005,
        episode_length: int = 1000,
        action_scale: float = 1.0,
        weights: ProdVelocityWeights | None = None,
        tuning: rewards.Tuning | None = None,
        ranges: commands.Ranges | None = None,
        spec: randomize.Spec | None = None,
        noise: delay.Noise | None = None,
        envs: int = curricula.UPSTREAM_ENVS,
        impl: str = "jax",
        mjx_jacobian: str = "sparse",
        nconmax: int = DEFAULT_NCONMAX,
        njmax: int = DEFAULT_NJMAX,
        stiff: bool = True,
        mouth_frozen: bool = False,
    ) -> None:
        self._weights = weights or ProdVelocityWeights()
        self._tuning = tuning or rewards.Tuning()
        self._ranges = ranges or commands.Ranges()
        super().__init__(
            variant=variant,
            collision_mode=collision_mode,
            assets_dir=assets_dir,
            ctrl_dt=ctrl_dt,
            sim_dt=sim_dt,
            episode_length=episode_length,
            action_scale=action_scale,
            spec=spec,
            noise=noise,
            envs=envs,
            impl=impl,
            mjx_jacobian=mjx_jacobian,
            nconmax=nconmax,
            njmax=njmax,
            stiff=stiff,
            mouth_frozen=mouth_frozen,
            soft_limit_factor=self._tuning.soft_limit_factor,
        )
        self._standing_std = jnp.asarray(_LEG_STANDING_STD, dtype=jnp.float32)
        self._walking_std = jnp.asarray(_LEG_WALKING_STD, dtype=jnp.float32)

    def _command_vector_14(self, info: dict[str, Any]) -> jax.Array:
        return jnp.concatenate([commands.vector(info["commands"]), info["mouth_cmd"].value])

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, cmd_key = jax.random.split(rng)
        data, info, _ = self._init_physics_and_info(rng)
        info["commands"] = commands.rest(cmd_key, self._ranges, self._ctrl_dt)
        metrics = {f"reward/{name}": jnp.zeros((), dtype=jnp.float32) for name in vars(self._weights)}
        obs = self._observe(data, info)
        return mjx_env.State(
            data,
            obs,
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.float32),
            metrics,
            info,
        )

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        info["rng"], lag_key, push_key, cmd_key, mouth_key, noise_key, sense_key = jax.random.split(
            info["rng"], 7
        )
        elapsed = info[PRESERVE]
        experience = self._experience(elapsed)

        data, info, _ = self._step_physics(
            state.data, info, action, experience=experience, lag_key=lag_key, push_key=push_key
        )

        # Check raw physics finiteness before any nan_to_num sanitization.
        broken = ~jnp.isfinite(data.qpos).all() | ~jnp.isfinite(data.qvel).all()
        # Use cos_tilt (-gravity_z) rather than sin^2(tilt) so inversions past 90 deg still fall.
        fell = sense.cos_tilt(data, self._sensors) < float(np.cos(TILT_LIMIT_RAD))

        touching = touching_partner(data, self._feet, self._floor)
        heights = data.site_xpos[self._foot_sites][:, 2]
        peak = info["gait"].swing_peak
        gait, _, landed, air = contact.tally(info["gait"], touching, heights, self._ctrl_dt)

        out_pos, _ = self._output_joints(data)
        head_err = out_pos[self._head_slots] - (self._home[self._head_slots] + info["commands"].head)
        info["head_bias"] = rewards.blend(
            info["head_bias"], head_err, self._ctrl_dt, self._tuning.head_tau
        )

        terms = self._rewards(data, info, action, out_pos, touching, air, landed, peak, heights)
        weights = dict(vars(self._weights))
        weights["head_pose_bias"] = staircase_f32(experience, curricula.HEAD_POSE_BIAS_WEIGHT)
        weights["action_rate_l2"] = staircase_f32(experience, curricula.ACTION_RATE_WEIGHT)

        total = sum(_finite(terms[name]) * weights[name] for name in terms)
        reward = _finite(total * self._ctrl_dt)

        info["gait"] = gait
        info["previous_action"] = info["last_action"]
        info["last_action"] = action
        info["commands"] = commands.refresh(
            info["commands"],
            cmd_key,
            self._ranges,
            self._ctrl_dt,
            head_ranges=staircase_f32(experience, PROD_HEAD_POSE_RANGES),
            standing_fraction=staircase_f32(experience, curricula.STANDING_FRACTION),
        )
        info["mouth_cmd"] = refresh_mouth(
            info["mouth_cmd"], mouth_key, self._ctrl_dt, frozen=self._mouth_frozen
        )
        info[PRESERVE] = elapsed + 1

        done = (fell | broken).astype(jnp.float32)
        metrics = {f"reward/{name}": _finite(terms[name]) * weights[name] for name in terms}
        obs = self._observe(data, info, noise_key, sense_key)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def _rewards(
        self,
        data: mjx.Data,
        info: dict[str, Any],
        action: jax.Array,
        out_pos: jax.Array,
        touching: jax.Array,
        air: jax.Array,
        landed: jax.Array,
        peak: jax.Array,
        heights: jax.Array,
    ) -> dict[str, jax.Array]:
        spans = self._sensors
        twist = info["commands"].twist
        motor_joints = data.qpos[self._wiring.qpos_adr]
        foot_vel = sense.foot_velocity(data, spans)
        tune = self._tuning

        self_hit = (
            rewards.self_collision(contact.touching(data, self._self_collision))
            if self._self_collision
            else jnp.zeros((), dtype=jnp.float32)
        )
        return {
            "track_linear_velocity": rewards.track_linear_velocity(
                sense.root_linear_velocity(data), twist, tune.linear_std
            ),
            "track_angular_velocity": rewards.track_angular_velocity(
                sense.root_angular_velocity(data), twist, tune.angular_std
            ),
            "upright": rewards.upright(sense.tilt(data, spans), tune.upright_std),
            "pose": rewards.variable_posture(
                motor_joints[self._leg_slots],
                self._home[self._leg_slots],
                twist,
                self._standing_std,
                self._walking_std,
                self._walking_std,
                tune.walking_threshold,
                tune.running_threshold,
            ),
            "body_ang_vel": rewards.body_angular_velocity(sense.world_angular_velocity(data)),
            "angular_momentum": rewards.angular_momentum(sense.read(data, spans.angmom)),
            "dof_pos_limits": rewards.joint_pos_limits(
                motor_joints[self._soft_limit_slots], self._limits[self._soft_limit_slots]
            ),
            "action_rate_l2": rewards.action_rate(action, info["last_action"]),
            "air_time": rewards.feet_air_time(
                air, twist, tune.air_time_min, tune.air_time_max, tune.command_threshold
            ),
            "foot_clearance": rewards.feet_clearance(
                heights, foot_vel, twist, tune.target_height, tune.command_threshold
            ),
            "foot_swing_height": rewards.feet_swing_height(
                peak, landed, twist, tune.target_height, tune.command_threshold
            ),
            "foot_slip": rewards.feet_slip(foot_vel, touching, twist, tune.command_threshold),
            "self_collisions": self_hit,
            "head_pose_tracking": rewards.head_pose_tracking(
                out_pos[self._head_slots],
                info["commands"].head,
                self._home[self._head_slots],
                tune.head_std,
            ),
            "head_pose_bias": rewards.head_pose_bias(info["head_bias"]),
            "mouth_tracking": mouth_tracking_reward(
                out_pos[self._mouth_slot],
                self._home[self._mouth_slot],
                info["mouth_cmd"].value,
            ),
        }
