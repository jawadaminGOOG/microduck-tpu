"""JAX/MJX environment compiling any validated ``TrickSpec`` onto ``ProdBaseEnv`` (65 -> 15)."""

from __future__ import annotations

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
    trunk_roll_pitch_from_gravity,
)
from microduck_tpu.factory.schema import (
    TrickSpec,
    parse_trick_spec,
    verify_penalty_signs,
)

STAND_TRUNK_Z = 0.1172
STAND_MOUTH_Z = 0.2218

__all__ = ["STAND_MOUTH_Z", "STAND_TRUNK_Z", "DeclarativeTrickEnv", "verify_penalty_signs"]


class DeclarativeTrickEnv(ProdBaseEnv):
    """Sandboxed ``65 -> 15`` MJX trick environment driven purely by a ``TrickSpec``."""

    def __init__(
        self,
        *,
        trick_spec: TrickSpec,
        variant: str = "walk",
        collision_mode: str = "primitive",
        assets_dir: str | Path | None = None,
        ctrl_dt: float = 0.02,
        sim_dt: float = 0.005,
        episode_length: int = 500,
        envs: int = curricula.UPSTREAM_ENVS,
        impl: str = "jax",
        mjx_jacobian: str = "sparse",
        nominal: bool = False,
        nconmax: int = DEFAULT_NCONMAX,
        njmax: int = DEFAULT_NJMAX,
    ) -> None:
        # Always re-validate in case a caller constructed TrickSpec directly.
        self.trick_spec = parse_trick_spec(trick_spec.to_dict())
        dr = self.trick_spec.dr
        dr_spec = (
            None
            if nominal
            else randomize.Spec(
                push=(-dr.push_max_mps, dr.push_max_mps),
                push_interval=dr.push_interval_s,
                foot_friction=dr.foot_friction,
                joint_friction=dr.joint_friction,
                mass_inertia=dr.mass_inertia,
            )
        )
        super().__init__(
            variant=variant,
            collision_mode=collision_mode,
            assets_dir=assets_dir,
            ctrl_dt=ctrl_dt,
            sim_dt=sim_dt,
            episode_length=episode_length,
            spec=dr_spec,
            noise=None if nominal else delay.Noise(),
            envs=envs,
            impl=impl,
            mjx_jacobian=mjx_jacobian,
            nconmax=nconmax,
            njmax=njmax,
        )
        deltas = np.array(
            [self.trick_spec.targets.joint_deltas.get(n, 0.0) for n in L.JOINT_NAMES],
            dtype=np.float32,
        )
        self._active_pose = self._home + jnp.asarray(deltas, dtype=jnp.float32)
        self._tilt_sin_sq = float(np.sin(np.radians(self.trick_spec.tilt_limit_deg)) ** 2)

    def _command_vector_14(self, info: dict[str, Any]) -> jax.Array:
        flag = info["posture"].flag
        twist = jnp.array([flag, 0.0, 0.0], dtype=jnp.float32)
        return jnp.concatenate([twist, jnp.zeros((10,), dtype=jnp.float32), info["mouth_cmd"].value])

    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, fk, tk = jax.random.split(rng, 3)
        data, info, _ = self._init_physics_and_info(rng)
        flag = commands.sample_flag(fk, self.trick_spec.active_prob).astype(jnp.float32)
        info["posture"] = commands.Posture(
            flag=flag,
            blend=jnp.zeros((), dtype=jnp.float32),
            timer=commands.steps(tk, self.trick_spec.dwell_s, self._ctrl_dt),
        )
        info["origin_xy"] = data.qpos[:2]
        info["trick_time"] = jnp.zeros((), dtype=jnp.float32)

        metrics: dict[str, jax.Array] = {}
        for k in self.trick_spec.reward_weights:
            metrics[f"reward/{k}"] = jnp.zeros((), dtype=jnp.float32)
        for k in self.trick_spec.penalty_weights:
            metrics[f"penalty/{k}"] = jnp.zeros((), dtype=jnp.float32)
        obs = self._observe(data, info)
        return mjx_env.State(
            data, obs, jnp.zeros((), dtype=jnp.float32), jnp.zeros((), dtype=jnp.float32), metrics, info
        )

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        info = dict(state.info)
        info["rng"], lag_k, push_k, post_k, mouth_k, noise_k, sense_k = jax.random.split(info["rng"], 7)
        elapsed = info[PRESERVE]
        experience = self._experience(elapsed)

        data, info, _ = self._step_physics(
            state.data, info, action, experience=experience, lag_key=lag_k, push_key=push_k
        )
        broken = ~jnp.isfinite(data.qpos).all() | ~jnp.isfinite(data.qvel).all()
        fell = sense.tilt(data, self._sensors) > self._tilt_sin_sq

        touching = contact.touching(data, self._feet)
        heights = data.site_xpos[self._foot_sites][:, 2]
        gait, _, _, air = contact.tally(info["gait"], touching, heights, self._ctrl_dt)

        t_cfg = self.trick_spec.targets
        blend = info["posture"].blend
        trick_t = info["trick_time"] + self._ctrl_dt
        osc = jnp.sin(2.0 * jnp.pi * t_cfg.osc_freq_hz * trick_t)

        target_pose = (1.0 - blend) * self._home + blend * self._active_pose
        out_pos, out_vel = self._output_joints(data)
        motor_pos = data.qpos[self._wiring.qpos_adr]
        grav = sense.gravity(data, self._sensors)
        roll, pitch = trunk_roll_pitch_from_gravity(grav)
        foot_vel = sense.foot_velocity(data, self._sensors)
        foot_speed_sq = jnp.sum(jnp.square(foot_vel[:, :2]), axis=-1)
        xy_drift_sq = jnp.sum(jnp.square(data.qpos[:2] - info["origin_xy"]))
        lin_xy_sq = jnp.sum(jnp.square(data.qvel[:2]))
        lin_vel_b = sense.root_linear_velocity(data)
        ang_vel_b = sense.root_angular_velocity(data)
        mouth_z = data.site_xpos[self._mouth_tip_site, 2]

        # Build positive primitives (all in [0, 1]).
        leg_err_sq = jnp.mean(jnp.square((out_pos[self._leg_slots] - target_pose[self._leg_slots]) / t_cfg.leg_std))
        head_err = out_pos[self._head_slots] - target_pose[self._head_slots]
        head_r = 0.6 * jnp.mean(jnp.exp(-jnp.square(head_err / t_cfg.head_std))) + 0.4 * jnp.mean(
            jnp.exp(-jnp.square(head_err / jnp.maximum(0.05, t_cfg.head_std * 0.35)))
        )
        tgt_pitch = blend * t_cfg.trunk_pitch_rad
        tgt_roll = blend * t_cfg.trunk_roll_rad
        tgt_z = (1.0 - blend) * STAND_TRUNK_Z + blend * t_cfg.trunk_height_m
        tgt_mz = (1.0 - blend) * STAND_MOUTH_Z + blend * t_cfg.mouth_tip_height_m
        tgt_wz = blend * t_cfg.trunk_yaw_rate_rad_s
        tgt_lf = blend * t_cfg.left_foot_lift_m
        tgt_rf = blend * t_cfg.right_foot_lift_m
        tgt_vx = blend * t_cfg.target_vx_mps
        # Dual-scale coarse+fine Gaussians prevent vanishing gradients from standstill
        # on dynamic velocity and single-foot lift targets.
        vx_err = lin_vel_b[0] - tgt_vx
        vx_r = (
            0.5 * jnp.exp(-jnp.square(vx_err / 0.14))
            + 0.5 * jnp.exp(-jnp.square(vx_err / 0.35))
        ) * jnp.exp(-jnp.square(lin_vel_b[1] / 0.16))
        lf_err = heights[0] - tgt_lf
        lf_r = (
            0.5 * jnp.exp(-jnp.square(lf_err / 0.012))
            + 0.5 * jnp.exp(-jnp.square(lf_err / 0.035))
        ) * touching[1].astype(jnp.float32)
        rf_err = heights[1] - tgt_rf
        rf_r = (
            0.5 * jnp.exp(-jnp.square(rf_err / 0.012))
            + 0.5 * jnp.exp(-jnp.square(rf_err / 0.035))
        ) * touching[0].astype(jnp.float32)

        # Gate gait air-time reward strictly when active (blend > 0.4) and bounded in [0, 1].
        active_twist = jnp.array([blend, 0.0, 0.0], dtype=jnp.float32)
        raw_air = rewards.feet_air_time(air, active_twist, t_cfg.air_time_min_s, 0.35, 0.4)
        gait_air_r = jnp.clip(raw_air / 0.25, 0.0, 1.0)
        # Rhythmic two-foot hop: crouch-and-plant on downbeat, lift-and-unweight on upbeat.
        upbeat = (osc > 0.20).astype(jnp.float32)
        z_up = STAND_TRUNK_Z + blend * t_cfg.hop_height_m
        z_dn = STAND_TRUNK_Z - blend * 0.014
        air_both = 0.5 * (1.0 - touching[0].astype(jnp.float32)) + 0.5 * (1.0 - touching[1].astype(jnp.float32))
        plant_both = 0.5 * (touching[0].astype(jnp.float32) + touching[1].astype(jnp.float32))
        r_up = 0.55 * jnp.exp(-jnp.square((data.qpos[2] - z_up) / 0.018)) + 0.45 * air_both
        r_dn = 0.65 * jnp.exp(-jnp.square((data.qpos[2] - z_dn) / 0.015)) + 0.35 * plant_both
        stand_r = 0.65 * jnp.exp(-jnp.square((data.qpos[2] - STAND_TRUNK_Z) / 0.015)) + 0.35 * plant_both
        hop_r = (1.0 - blend) * stand_r + blend * (upbeat * r_up + (1.0 - upbeat) * r_dn)

        pos_bank: dict[str, jax.Array] = {
            "leg_pose_target": jnp.exp(-leg_err_sq),
            "head_pose_target": head_r,
            "trunk_pitch_target": jnp.exp(-jnp.square((pitch - tgt_pitch) / t_cfg.angle_std)),
            "trunk_roll_target": jnp.exp(-jnp.square((roll - tgt_roll) / t_cfg.angle_std)),
            "trunk_height_target": jnp.exp(-jnp.square((data.qpos[2] - tgt_z) / 0.015)),
            "trunk_yaw_rate_target": jnp.exp(-jnp.square((ang_vel_b[2] - tgt_wz) / 0.45)),
            "mouth_tip_height_target": jnp.exp(-jnp.square((mouth_z - tgt_mz) / 0.025)),
            "both_feet_planted": jnp.mean(touching.astype(jnp.float32)),
            "left_foot_lift_target": lf_r,
            "right_foot_lift_target": rf_r,
            "stay_in_place": jnp.exp(-xy_drift_sq / (0.07**2)) * jnp.exp(-lin_xy_sq / 0.08),
            "upright": rewards.upright(sense.tilt(data, self._sensors), 0.22),
            "mouth_tracking": mouth_tracking_reward(
                out_pos[self._mouth_slot], self._home[self._mouth_slot], info["mouth_cmd"].value
            ),
            "periodic_head_nod": jnp.exp(
                -jnp.square((out_pos[L.JOINT_INDEX["head_pitch"]] - (self._home[L.JOINT_INDEX["head_pitch"]] + blend * t_cfg.osc_amp * osc)) / 0.12)
            ),
            "periodic_roll_sway": jnp.exp(-jnp.square((roll - blend * t_cfg.osc_amp * osc) / 0.10)),
            "periodic_crouch_bounce": jnp.exp(
                -jnp.square((data.qpos[2] - (STAND_TRUNK_Z - blend * 0.015 * (0.5 + 0.5 * osc))) / 0.010)
            ),
            "linear_vx_target": vx_r,
            "gait_air_time": gait_air_r,
            "periodic_hop_height": hop_r,
        }

        self_hit = (
            rewards.self_collision(contact.touching(data, self._self_collision))
            if self._self_collision
            else jnp.zeros((), dtype=jnp.float32)
        )
        # Raw penalty primitives (expected >= 0). Do NOT clamp with jnp.maximum(0.0, ...)
        # so any buggy negative primitive surfaces in verify_penalty_signs; clip qacc[2]
        # before squaring so overflow cannot erase the vertical-acceleration penalty.
        qacc_z = jnp.clip(
            jnp.nan_to_num(data.qacc[2], nan=0.0, posinf=200.0, neginf=-200.0),
            -200.0,
            200.0,
        )
        pen_bank: dict[str, jax.Array] = {
            "action_rate_l2": rewards.action_rate(action, info["last_action"]),
            "body_ang_vel": rewards.body_angular_velocity(sense.world_angular_velocity(data)),
            "joint_vel_l2": jnp.sum(jnp.square(out_vel)),
            "joint_torques_l2": jnp.sum(jnp.square(info["servos"].previous_motor_torque)),
            "dof_pos_limits": rewards.joint_pos_limits(
                motor_pos[self._soft_limit_slots], self._limits[self._soft_limit_slots]
            ),
            "foot_slip": jnp.sum(foot_speed_sq * touching.astype(jnp.float32)),
            "self_collisions": self_hit,
            "vertical_accel": jnp.square(qacc_z),
            "xy_drift_l2": xy_drift_sq,
        }

        total = jnp.zeros((), dtype=jnp.float32)
        metrics: dict[str, jax.Array] = {}
        for name, w in self.trick_spec.reward_weights.items():
            val = _finite(pos_bank[name]) * float(w)
            metrics[f"reward/{name}"] = val
            total = total + val
        for name, w in self.trick_spec.penalty_weights.items():
            # w <= 0 enforced by schema; saturate infinities instead of zeroing them.
            raw_pen = jnp.nan_to_num(pen_bank[name], nan=0.0, posinf=1e6, neginf=-1e6)
            val = raw_pen * float(w)
            metrics[f"penalty/{name}"] = val
            total = total + val

        reward = _finite(total * self._ctrl_dt)

        info["gait"] = gait
        info["previous_action"] = info["last_action"]
        info["last_action"] = action
        info["trick_time"] = trick_t
        info["posture"] = commands.refresh_posture(
            info["posture"],
            post_k,
            self.trick_spec.active_prob,
            self.trick_spec.dwell_s,
            self._ctrl_dt,
            self.trick_spec.ramp_s,
        )
        info["mouth_cmd"] = refresh_mouth(
            info["mouth_cmd"], mouth_k, self._ctrl_dt, frozen=self._mouth_frozen
        )
        info[PRESERVE] = elapsed + 1

        done = (fell | broken).astype(jnp.float32)
        obs = self._observe(data, info, noise_k, sense_k)
        return mjx_env.State(data, obs, reward, done, metrics, info)
