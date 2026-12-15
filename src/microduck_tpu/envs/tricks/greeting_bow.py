"""Greeting bow + playful head tilt (``kind="perpetual"``, ``unwind_s=1.5``).

Command contract (``encoding="constant"``):
  - ``twist = [bow_flag, 0, 0]`` where ``0.0`` = upright STAND (``command.idle``)
    and ``1.0`` = held polite forward bow + head tilt.
  - ``head_pose = [0, 0, 0, 0]``, ``body_pose = [0, 0, 0, 0, 0, 0]``.
  - ``mouth = [mouth_cmd]`` (kept live for ``mouth="robot"`` speech lip-sync).

The target bow pose was solved and verified on the Dec-2026 ``scene_walk.xml``:
  - Trunk pitches forward ``+0.35 rad`` (20.1 deg); hips shift slightly back so
    ``subtree_com - foot_midpoint = (+6.8, +0.2) mm`` (centered inside the
    ``[-16.0, +29.9] mm`` sole support polygon).
  - Both soles remain flat (``0.0 deg`` pitch), zero self-collisions, and every
    joint stays inside 90% of its mechanical range.
  - ``mouth_tip`` drops from ``22.2 cm`` to ``14.5 cm`` with a ``+0.24 rad``
    (13.8 deg) playful head-roll tilt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from microdux import commands, contact, curricula, delay, randomize, rewards, sense
from mujoco_playground._src import mjx_env

from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_velocity import (
    DEFAULT_NCONMAX,
    DEFAULT_NJMAX,
    PRESERVE,
    ProdBaseEnv,
    _finite,
    mouth_tracking_reward,
    refresh_mouth,
    staircase_f32,
    touching_partner,
    trunk_roll_pitch_from_gravity,
)

BOW_TRUNK_PITCH_RAD = 0.35  # +20.1 deg nose-down
BOW_TRUNK_Z_STAND = 0.1172
BOW_TRUNK_Z_BOW = 0.1111
BOW_TILT_LIMIT_RAD = float(np.radians(65.0))
BOW_DWELL_S = (2.0, 4.0)
BOW_RAMP_S = 0.6
BOW_PROB = 0.55

# Joint-angle deltas from HOME_POSE_BY_NAME at full bow (blend = 1.0).
BOW_DELTAS_BY_NAME: dict[str, float] = {
    "left_hip_pitch": -0.65,
    "right_hip_pitch": 0.65,
    "left_knee": 0.15,
    "right_knee": -0.15,
    "left_ankle": 0.45,
    "right_ankle": -0.45,
    "neck_pitch": -0.40,
    "head_pitch": 0.20,
    "head_yaw": 0.0,
    "head_roll": 0.24,
}

BOW_ACTION_RATE_STAGES = (
    (0, -0.05),
    (curricula.iterations(150), -0.15),
    (curricula.iterations(350), -0.35),
    (curricula.iterations(600), -0.60),
)


def default_bow_dr_spec() -> randomize.Spec:
    """Domain randomization for held-pose tricks (gentler pushes to keep a calm bow)."""
    return randomize.Spec(
        push_interval=(4.0, 7.0),
        push=(-0.12, 0.12),
    )


@dataclass(frozen=True)
class GreetingBowWeights:
    # Positive task rewards
    leg_pose: float = 2.5
    head_pose: float = 2.5
    trunk_pitch: float = 2.0
    trunk_roll_level: float = 1.5
    both_feet_planted: float = 1.5
    stay_in_place: float = 1.0
    mouth_tracking: float = 0.75
    # Negative penalties (weighted contribution strictly <= 0)
    action_rate_l2: float = -0.05
    body_ang_vel: float = -0.05
    joint_vel_l2: float = -0.002
    joint_torques_l2: float = -0.02
    dof_pos_limits: float = -2.0
    foot_slip: float = -0.5
    self_collisions: float = -2.0
    vertical_accel: float = -0.001


class GreetingBow(ProdBaseEnv):
    """Perpetual held-pose greeting bow + head tilt (``65 -> 15``, ``mouth-v1``)."""

    def __init__(
        self,
        *,
        variant: str = "walk",
        collision_mode: str = "primitive",
        assets_dir: str | Path | None = None,
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.005,
        episode_length: int = 600,
        action_scale: float = 1.0,
        weights: GreetingBowWeights | None = None,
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
        self._weights = weights or GreetingBowWeights()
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
        )
        deltas = np.array(
            [BOW_DELTAS_BY_NAME.get(name, 0.0) for name in L.JOINT_NAMES], dtype=np.float32
        )
        self._bow_pose = self._home + jnp.asarray(deltas, dtype=jnp.float32)

    def _command_vector_14(self, info: dict[str, Any]) -> jax.Array:
        flag = info["posture"].flag
        twist = jnp.array([flag, 0.0, 0.0], dtype=jnp.float32)
        zeros_10 = jnp.zeros((10,), dtype=jnp.float32)
        return jnp.concatenate([twist, zeros_10, info["mouth_cmd"].value])

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, flag_key, timer_key = jax.random.split(rng, 3)
        data, info, _ = self._init_physics_and_info(rng)
        # Always spawn in STAND (blend=0) while commanding either 0 (hold stand) or 1 (bow down).
        flag = commands.sample_flag(flag_key, BOW_PROB).astype(jnp.float32)
        info["posture"] = commands.Posture(
            flag=flag,
            blend=jnp.zeros((), dtype=jnp.float32),
            timer=commands.steps(timer_key, BOW_DWELL_S, self._ctrl_dt),
        )
        info["origin_xy"] = data.qpos[:2]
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
        info["rng"], lag_key, push_key, post_key, mouth_key, noise_key, sense_key = jax.random.split(
            info["rng"], 7
        )
        elapsed = info[PRESERVE]
        experience = self._experience(elapsed)

        data, info, _ = self._step_physics(
            state.data, info, action, experience=experience, lag_key=lag_key, push_key=push_key
        )

        broken = ~jnp.isfinite(data.qpos).all() | ~jnp.isfinite(data.qvel).all()
        fell = sense.cos_tilt(data, self._sensors) < float(np.cos(BOW_TILT_LIMIT_RAD))

        touching = touching_partner(data, self._feet, self._floor)
        heights = data.site_xpos[self._foot_sites][:, 2]
        gait, _, _, _ = contact.tally(info["gait"], touching, heights, self._ctrl_dt)

        blend = info["posture"].blend
        target_pose = (1.0 - blend) * self._home + blend * self._bow_pose
        target_pitch = blend * BOW_TRUNK_PITCH_RAD

        out_pos, out_vel = self._output_joints(data)
        motor_pos = data.qpos[self._wiring.qpos_adr]
        grav = sense.gravity(data, self._sensors)
        roll, pitch = trunk_roll_pitch_from_gravity(grav)
        foot_vel = sense.foot_velocity(data, self._sensors)
        foot_speed_sq = jnp.sum(jnp.square(foot_vel[:, :2]), axis=-1)
        xy_drift_sq = jnp.sum(jnp.square(data.qpos[:2] - info["origin_xy"]))
        lin_vel_xy_sq = jnp.sum(jnp.square(data.qvel[:2]))
        yaw_rate_sq = jnp.square(sense.root_angular_velocity(data)[2])

        leg_err_sq = jnp.mean(jnp.square((out_pos[self._leg_slots] - target_pose[self._leg_slots]) / 0.16))
        head_err = out_pos[self._head_slots] - target_pose[self._head_slots]
        head_coarse = jnp.mean(jnp.exp(-jnp.square(head_err / 0.22)))
        head_fine = jnp.mean(jnp.exp(-jnp.square(head_err / 0.06)))

        self_hit = (
            rewards.self_collision(contact.touching(data, self._self_collision))
            if self._self_collision
            else jnp.zeros((), dtype=jnp.float32)
        )

        terms = {
            "leg_pose": jnp.exp(-leg_err_sq),
            "head_pose": 0.6 * head_coarse + 0.4 * head_fine,
            "trunk_pitch": jnp.exp(-jnp.square((pitch - target_pitch) / 0.12)),
            "trunk_roll_level": jnp.exp(-jnp.square(roll / 0.10)),
            "both_feet_planted": jnp.mean(touching.astype(jnp.float32)),
            "stay_in_place": jnp.exp(-xy_drift_sq / (0.06**2)) * jnp.exp(-(lin_vel_xy_sq + 0.1 * yaw_rate_sq) / 0.08),
            "mouth_tracking": mouth_tracking_reward(
                out_pos[self._mouth_slot],
                self._home[self._mouth_slot],
                info["mouth_cmd"].value,
            ),
            "action_rate_l2": rewards.action_rate(action, info["last_action"]),
            "body_ang_vel": rewards.body_angular_velocity(sense.world_angular_velocity(data)),
            "joint_vel_l2": jnp.sum(jnp.square(out_vel)),
            "joint_torques_l2": jnp.sum(jnp.square(info["servos"].previous_motor_torque)),
            "dof_pos_limits": rewards.joint_pos_limits(
                motor_pos[self._soft_limit_slots], self._limits[self._soft_limit_slots]
            ),
            "foot_slip": jnp.sum(foot_speed_sq * touching.astype(jnp.float32)),
            "self_collisions": self_hit,
            "vertical_accel": jnp.square(jnp.clip(data.qacc[2], -200.0, 200.0)),
        }

        weights = dict(vars(self._weights))
        weights["action_rate_l2"] = staircase_f32(experience, BOW_ACTION_RATE_STAGES)

        total = sum(_finite(terms[name]) * weights[name] for name in terms)
        reward = _finite(total * self._ctrl_dt)

        info["gait"] = gait
        info["previous_action"] = info["last_action"]
        info["last_action"] = action
        info["posture"] = commands.refresh_posture(
            info["posture"], post_key, BOW_PROB, BOW_DWELL_S, self._ctrl_dt, BOW_RAMP_S
        )
        info["mouth_cmd"] = refresh_mouth(
            info["mouth_cmd"], mouth_key, self._ctrl_dt, frozen=self._mouth_frozen
        )
        info[PRESERVE] = elapsed + 1

        done = (fell | broken).astype(jnp.float32)
        metrics = {f"reward/{name}": _finite(terms[name]) * weights[name] for name in terms}
        obs = self._observe(data, info, noise_key, sense_key)
        return mjx_env.State(data, obs, reward, done, metrics, info)
