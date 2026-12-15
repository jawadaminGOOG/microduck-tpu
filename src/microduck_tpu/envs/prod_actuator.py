"""Vectorized mixed 5 metal-gear + 10 plastic-gear BAM M6 actuator (single battery).

Exact port of ``Rhoban/bam@7aa9bb8c`` (Apache-2.0):
  - ``bam/dynamixel/actuator.py``: ``XL330SupplyCurrentLimitedActuator``
    (quadratic supply-current limit on duty cycle, including non-zero back-EMF;
    ``max_current=None`` so no linear phase-current clamp is applied).
  - ``bam/actuator.py``: ``VoltageControlledActuator.compute_torque``.
  - ``bam/mjlab.py``: ``BamActuator._compute_friction_budget`` (default,
    ``quadratic_sign_gate=False``) and ``bam/model.py``: ``Model.compute_frictions``
    (``quadratic_sign_gate=True``, used by CPU ``bam.mujoco.MujocoController``).
  - ``mjlab_microduck/bam_servos.py``: single shared battery group across all 15
    servos so load-dependent voltage sag ``V_drop = gain * sum(|tau|)`` sees the
    full robot load.

Parameter JSONs under ``envs/params/{xl330,xl330m288t-MG}/m6.json`` are copied
verbatim from ``Rhoban/bam@7aa9bb8c`` (Apache-2.0, Copyright Marc Duclusaud &
Gregoire Passault).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from microduck_tpu.envs.layout import (
    JOINT_NAMES,
    METAL_GEAR_JOINTS_EXPR,
    METAL_GEAR_MOTOR,
    PLASTIC_GEAR_MOTOR,
)

XL330_ENCODER_COUNTS_PER_REV = 4096
XL330_KP_DIVISOR = 256
XL330_PWM_LIMIT = 885
XL330_ERROR_GAIN = (XL330_ENCODER_COUNTS_PER_REV / (2.0 * math.pi)) / (
    XL330_KP_DIVISOR * XL330_PWM_LIMIT
)
XL330_MAX_PWM = 1.0
NO_CURRENT_LIMIT = 1.0e6

DEFAULT_KP_FW = 200.0
DEFAULT_VIN = 7.5
DEFAULT_VIN_RANGE = (6.5, 8.2)
DEFAULT_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
DEFAULT_VIN_MIN = 6.0
DEFAULT_DELAY_MIN_LAG = 3
DEFAULT_DELAY_MAX_LAG = 6

DEFAULT_PER_JOINT_MOTORS: tuple[tuple[str, str], ...] = (
    (METAL_GEAR_JOINTS_EXPR, METAL_GEAR_MOTOR),
)

PARAMS_ROOT = Path(__file__).resolve().parent / "params"


@dataclass(frozen=True)
class MixedBam:
    """Static per-joint BAM M6 parameters stored as host NumPy arrays.

    Keeping parameters as host NumPy arrays ensures ``jax.export`` inlines them
    cleanly as constants without introducing device-sharding conflicts.
    """

    joint_names: tuple[str, ...]
    motor_names: tuple[str, ...]
    kt: np.ndarray
    resistance: np.ndarray
    armature: np.ndarray
    current_limit: np.ndarray
    friction_base: np.ndarray
    friction_viscous: np.ndarray
    friction_stribeck: np.ndarray
    dtheta_stribeck: np.ndarray
    alpha: np.ndarray
    load_friction_motor: np.ndarray
    load_friction_external: np.ndarray
    load_friction_motor_stribeck: np.ndarray
    load_friction_external_stribeck: np.ndarray
    load_friction_motor_quad: np.ndarray
    load_friction_external_quad: np.ndarray
    kp: float = DEFAULT_KP_FW
    error_gain: float = XL330_ERROR_GAIN
    max_pwm: float = XL330_MAX_PWM
    quadratic_sign_gate: bool = False

    def max_force_limit(self, vin_max: float) -> float:
        """Torque ceiling covering every servo variant (mirrors FrictionDRBamActuator.edit_spec)."""
        return float(np.max(vin_max * self.kt / self.resistance))

    def describe(self) -> str:
        groups: dict[str, list[str]] = {}
        for j, m in zip(self.joint_names, self.motor_names, strict=True):
            groups.setdefault(m, []).append(j)
        return ", ".join(f"{m} x{len(js)} ({', '.join(js)})" for m, js in groups.items())


def resolve_motor_names(
    joint_names: Sequence[str],
    default_motor: str = PLASTIC_GEAR_MOTOR,
    per_joint_motors: Sequence[tuple[str, str]] = DEFAULT_PER_JOINT_MOTORS,
) -> tuple[str, ...]:
    names: list[str] = []
    for joint in joint_names:
        motor = default_motor
        for pattern, candidate in per_joint_motors:
            if re.fullmatch(pattern, joint):
                motor = candidate
        names.append(motor)
    return tuple(names)


def load_mixed_bam(
    joint_names: Sequence[str] = JOINT_NAMES,
    *,
    default_motor: str = PLASTIC_GEAR_MOTOR,
    per_joint_motors: Sequence[tuple[str, str]] = DEFAULT_PER_JOINT_MOTORS,
    model: str = "m6",
    kp: float = DEFAULT_KP_FW,
    quadratic_sign_gate: bool = False,
    dtype: Any = np.float32,
    params_root: Path | None = None,
) -> MixedBam:
    """Load per-joint BAM M6 parameters for a mixed-servo Microduck."""
    if model != "m6":
        raise ValueError(f"MixedBam supports model='m6' only, got {model!r}.")
    root = params_root or PARAMS_ROOT
    motor_names = resolve_motor_names(joint_names, default_motor, per_joint_motors)

    cache: dict[str, dict[str, Any]] = {}
    for motor in set(motor_names):
        path = root / motor / f"{model}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing BAM parameter file: {path}")
        cache[motor] = json.loads(path.read_text())

    def vec(key: str, default: float | None = None) -> np.ndarray:
        vals: list[float] = []
        for motor in motor_names:
            raw = cache[motor]
            if key in raw:
                vals.append(float(raw[key]))
            elif default is not None:
                vals.append(float(default))
            else:
                raise ValueError(f"BAM parameter {key!r} missing from motor {motor!r}")
        arr = np.asarray(vals, dtype=dtype)
        arr.setflags(write=False)
        return arr

    return MixedBam(
        joint_names=tuple(joint_names),
        motor_names=motor_names,
        kt=vec("kt"),
        resistance=vec("R"),
        armature=vec("armature"),
        current_limit=vec("current_limit", default=NO_CURRENT_LIMIT),
        friction_base=vec("friction_base"),
        friction_viscous=vec("friction_viscous"),
        friction_stribeck=vec("friction_stribeck"),
        dtheta_stribeck=vec("dtheta_stribeck"),
        alpha=vec("alpha"),
        load_friction_motor=vec("load_friction_motor"),
        load_friction_external=vec("load_friction_external"),
        load_friction_motor_stribeck=vec("load_friction_motor_stribeck"),
        load_friction_external_stribeck=vec("load_friction_external_stribeck"),
        load_friction_motor_quad=vec("load_friction_motor_quad"),
        load_friction_external_quad=vec("load_friction_external_quad"),
        kp=float(kp),
        error_gain=float(XL330_ERROR_GAIN),
        max_pwm=float(XL330_MAX_PWM),
        quadratic_sign_gate=bool(quadratic_sign_gate),
    )


def compute_control_volts(
    bam: MixedBam,
    target: Any,
    position: Any,
    velocity: Any,
    vin: Any,
    kp: Any,
    *,
    xp: Any,
) -> tuple[Any, Any]:
    """Quadratic supply-current-limited XL330 voltage law.

    Solves ``vin * duty^2 - kt * dq * duty - R * I_lim <= 0``:
        ``duty in [(back_emf - S) / (2 * vin), (back_emf + S) / (2 * vin)]``
    with ``S = sqrt(back_emf^2 + 4 * vin * R * I_lim)``, then clamps to
    ``[-max_pwm, max_pwm]``. Returns ``(volts, duty_cycle)``.
    """
    dtype = target.dtype
    kt = xp.asarray(bam.kt, dtype=dtype)
    resistance = xp.asarray(bam.resistance, dtype=dtype)
    current_limit = xp.asarray(bam.current_limit, dtype=dtype)

    duty = (target - position) * kp * bam.error_gain
    back_emf = kt * velocity
    span = xp.sqrt(back_emf * back_emf + 4.0 * vin * resistance * current_limit)
    inv_2vin = 1.0 / (2.0 * vin)
    duty = xp.clip(duty, (back_emf - span) * inv_2vin, (back_emf + span) * inv_2vin)
    duty = xp.clip(duty, -bam.max_pwm, bam.max_pwm)
    return vin * duty, duty


def compute_motor_torque(bam: MixedBam, volts: Any, velocity: Any, *, xp: Any) -> Any:
    """DC motor torque with back-EMF: ``kt * V / R - kt^2 * dq / R``."""
    dtype = volts.dtype
    kt = xp.asarray(bam.kt, dtype=dtype)
    resistance = xp.asarray(bam.resistance, dtype=dtype)
    return kt * volts / resistance - (kt * kt) * velocity / resistance


def compute_friction_budget(
    bam: MixedBam,
    motor_torque: Any,
    external_torque: Any,
    velocity: Any,
    *,
    xp: Any,
) -> tuple[Any, Any]:
    """Compute BAM M6 ``(frictionloss, damping)`` per joint."""
    dtype = motor_torque.dtype
    f_base = xp.asarray(bam.friction_base, dtype=dtype)
    f_strib = xp.asarray(bam.friction_stribeck, dtype=dtype)
    dtheta_s = xp.asarray(bam.dtheta_stribeck, dtype=dtype)
    alpha = xp.asarray(bam.alpha, dtype=dtype)
    lf_mot = xp.asarray(bam.load_friction_motor, dtype=dtype)
    lf_ext = xp.asarray(bam.load_friction_external, dtype=dtype)
    lf_mot_s = xp.asarray(bam.load_friction_motor_stribeck, dtype=dtype)
    lf_ext_s = xp.asarray(bam.load_friction_external_stribeck, dtype=dtype)
    lf_mot_q = xp.asarray(bam.load_friction_motor_quad, dtype=dtype)
    lf_ext_q = xp.asarray(bam.load_friction_external_quad, dtype=dtype)
    f_visc = xp.asarray(bam.friction_viscous, dtype=dtype)

    stribeck = xp.exp(-xp.power(xp.abs(velocity) / dtheta_s, alpha))
    gearbox = xp.abs(external_torque * lf_ext - motor_torque * lf_mot)
    gearbox_stribeck = xp.abs(external_torque * lf_ext_s - motor_torque * lf_mot_s)

    abs_ext = xp.abs(external_torque)
    abs_mot = xp.abs(motor_torque)
    if bam.quadratic_sign_gate:
        # Matches bam.model.Model.compute_frictions (CPU MujocoController).
        enable_q = (xp.sign(external_torque) != xp.sign(motor_torque)).astype(dtype)
        dir_mot = (abs_ext < abs_mot).astype(dtype)
        dir_ext = (abs_ext > abs_mot).astype(dtype)
        quad = (dir_mot * lf_ext_q * abs_ext**2 + dir_ext * lf_mot_q * abs_mot**2) * enable_q
    else:
        # Matches bam.mjlab.BamActuator._compute_friction_budget (training).
        dir_mot = (abs_mot > abs_ext).astype(dtype)
        quad = dir_mot * lf_ext_q * abs_ext**2 + (1.0 - dir_mot) * lf_mot_q * abs_mot**2

    frictionloss = f_base + stribeck * f_strib + gearbox + stribeck * gearbox_stribeck + stribeck * quad
    damping = xp.broadcast_to(f_visc, frictionloss.shape)
    return frictionloss, damping


def _drive_impl(
    bam: MixedBam,
    target: Any,
    position: Any,
    velocity: Any,
    external_torque: Any,
    previous_actuator_torque: Any,
    previous_motor_torque: Any,
    vin: Any,
    *,
    kp_scale: Any = 1.0,
    kd_scale: Any = 1.0,
    friction_scale: Any = 1.0,
    vin_drop_gain: Any = 0.0,
    vin_min: float = DEFAULT_VIN_MIN,
    xp: Any,
) -> tuple[Any, Any, Any, Any]:
    """Shared single-battery BAM M6 drive returning (torque, frictionloss, damping, supply_current)."""
    load = xp.sum(xp.abs(previous_motor_torque), axis=-1, keepdims=True)
    eff_vin = xp.maximum(vin - vin_drop_gain * load, vin_min)

    scaled_vel = velocity * kd_scale
    volts, duty = compute_control_volts(
        bam, target, position, scaled_vel, eff_vin, bam.kp * kp_scale, xp=xp
    )
    motor_torque = compute_motor_torque(bam, volts, scaled_vel, xp=xp)
    frictionloss, damping = compute_friction_budget(
        bam, previous_actuator_torque, external_torque, velocity, xp=xp
    )
    # Supply-side current estimate |duty| * I_phase = duty * (V - kt * dq) / R.
    kt = xp.asarray(bam.kt, dtype=motor_torque.dtype)
    resistance = xp.asarray(bam.resistance, dtype=motor_torque.dtype)
    i_phase = (volts - kt * scaled_vel) / resistance
    i_supply = xp.abs(duty * i_phase)
    return motor_torque, frictionloss * friction_scale, damping, i_supply


def drive_jax(
    bam: MixedBam,
    target: Any,
    position: Any,
    velocity: Any,
    external_torque: Any,
    previous_actuator_torque: Any,
    previous_motor_torque: Any,
    vin: Any,
    *,
    kp_scale: Any = 1.0,
    kd_scale: Any = 1.0,
    friction_scale: Any = 1.0,
    vin_drop_gain: Any = 0.0,
    vin_min: float = DEFAULT_VIN_MIN,
) -> tuple[Any, Any, Any, Any]:
    """JAX-traceable mixed BAM M6 drive (returns torque, frictionloss, damping, i_supply)."""
    import jax.numpy as jnp

    return _drive_impl(
        bam,
        target,
        position,
        velocity,
        external_torque,
        previous_actuator_torque,
        previous_motor_torque,
        vin,
        kp_scale=kp_scale,
        kd_scale=kd_scale,
        friction_scale=friction_scale,
        vin_drop_gain=vin_drop_gain,
        vin_min=vin_min,
        xp=jnp,
    )


def drive_numpy(
    bam: MixedBam,
    target: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    external_torque: np.ndarray,
    previous_actuator_torque: np.ndarray,
    previous_motor_torque: np.ndarray,
    vin: float | np.ndarray,
    *,
    kp_scale: float | np.ndarray = 1.0,
    kd_scale: float | np.ndarray = 1.0,
    friction_scale: float | np.ndarray = 1.0,
    vin_drop_gain: float | np.ndarray = 0.0,
    vin_min: float = DEFAULT_VIN_MIN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy mixed BAM M6 drive for CPU rehearsal and parity tests (no JAX import)."""
    return _drive_impl(
        bam,
        np.asarray(target),
        np.asarray(position),
        np.asarray(velocity),
        np.asarray(external_torque),
        np.asarray(previous_actuator_torque),
        np.asarray(previous_motor_torque),
        np.asarray(vin),
        kp_scale=kp_scale,
        kd_scale=kd_scale,
        friction_scale=friction_scale,
        vin_drop_gain=vin_drop_gain,
        vin_min=vin_min,
        xp=np,
    )
