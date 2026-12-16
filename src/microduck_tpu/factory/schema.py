"""Strict declarative ``TrickSpec`` schema (zero ``exec``/``eval``, fail-fast).

LLM-proposed (or mutated) tricks MUST parse into a bounded, finite, allowlisted
``TrickSpec`` JSON document. Arbitrary Python code, unknown keys, unknown reward
primitives, out-of-range targets, and positive penalty weights (double-negation
reward hacking) are all rejected before any JAX tracing or TPU launch begins.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from microduck_tpu.envs import layout as L

SCHEMA_VERSION = 1
NAME_RE = re.compile(r"[a-z][a-z0-9_-]{1,47}")

# Safe, bounded positive reward primitives (each returns a value in [0, 1]).
POSITIVE_PRIMITIVES: frozenset[str] = frozenset(
    {
        "leg_pose_target",
        "head_pose_target",
        "trunk_pitch_target",
        "trunk_roll_target",
        "trunk_height_target",
        "trunk_yaw_rate_target",
        "mouth_tip_height_target",
        "both_feet_planted",
        "left_foot_lift_target",
        "right_foot_lift_target",
        "stay_in_place",
        "upright",
        "mouth_tracking",
        "periodic_head_nod",
        "periodic_roll_sway",
        "periodic_crouch_bounce",
        "linear_vx_target",
        "gait_air_time",
        "periodic_hop_height",
    }
)

# Safe, non-negative raw penalty primitives (MUST carry weight <= 0 so term*weight <= 0).
PENALTY_PRIMITIVES: frozenset[str] = frozenset(
    {
        "action_rate_l2",
        "body_ang_vel",
        "joint_vel_l2",
        "joint_torques_l2",
        "dof_pos_limits",
        "foot_slip",
        "self_collisions",
        "vertical_accel",
        "xy_drift_l2",
    }
)

# Mandatory safety penalties that every trick MUST include with strictly negative weight.
MANDATORY_PENALTIES: dict[str, float] = {
    "action_rate_l2": -0.02,
    "dof_pos_limits": -0.5,
    "self_collisions": -0.5,
    "vertical_accel": -1e-4,
}

# Safe joint-delta bounds from HOME [rad] (strictly inside ~90% of Dec-2026 XML limits).
JOINT_DELTA_BOUNDS: dict[str, tuple[float, float]] = {
    "left_hip_yaw": (-0.38, 0.45),
    "left_hip_roll": (-0.25, 0.42),
    "left_hip_pitch": (-0.90, 1.50),
    "left_knee": (-1.20, 1.20),
    "left_ankle": (-1.50, 0.90),
    "neck_pitch": (-1.40, 0.55),
    "head_pitch": (-1.40, 1.00),
    "head_yaw": (-2.60, 2.60),
    "head_roll": (-0.35, 0.35),
    "right_hip_yaw": (-0.45, 0.38),
    "right_hip_roll": (-0.42, 0.25),
    "right_hip_pitch": (-1.50, 0.90),
    "right_knee": (-1.20, 1.20),
    "right_ankle": (-0.90, 1.50),
}

_ALLOWED_TOP_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "prompt",
        "description",
        "command_mode",
        "unwind_s",
        "dwell_s",
        "ramp_s",
        "active_prob",
        "tilt_limit_deg",
        "targets",
        "reward_weights",
        "penalty_weights",
        "dr",
        "twist_help",
    }
)
_ALLOWED_TARGET_KEYS = frozenset(
    {
        "joint_deltas",
        "trunk_pitch_rad",
        "trunk_roll_rad",
        "trunk_height_m",
        "trunk_yaw_rate_rad_s",
        "mouth_tip_height_m",
        "left_foot_lift_m",
        "right_foot_lift_m",
        "target_vx_mps",
        "air_time_min_s",
        "hop_height_m",
        "osc_freq_hz",
        "osc_amp",
        "leg_std",
        "head_std",
        "angle_std",
    }
)
_ALLOWED_DR_KEYS = frozenset(
    {
        "push_max_mps",
        "push_interval_s",
        "foot_friction",
        "joint_friction",
        "mass_inertia",
    }
)


class TrickSpecError(ValueError):
    """Raised when a candidate TrickSpec fails sandbox schema or safety validation."""


def _req_finite_float(val: Any, field_name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TrickSpecError(f"{field_name} must be a number, got {type(val).__name__}.")
    try:
        f = float(val)
    except OverflowError as exc:
        raise TrickSpecError(f"{field_name} overflows float.") from exc
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise TrickSpecError(f"{field_name}={f!r} outside allowed range [{lo}, {hi}].")
    return f


def _req_pair(val: Any, field_name: str, lo: float, hi: float) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise TrickSpecError(f"{field_name} must be a 2-element [min, max] list.")
    a = _req_finite_float(val[0], f"{field_name}[0]", lo, hi)
    b = _req_finite_float(val[1], f"{field_name}[1]", lo, hi)
    if a > b:
        raise TrickSpecError(f"{field_name} min ({a}) > max ({b}).")
    return (a, b)


@dataclass(frozen=True)
class TrickTargets:
    joint_deltas: dict[str, float] = field(default_factory=dict)
    trunk_pitch_rad: float = 0.0
    trunk_roll_rad: float = 0.0
    trunk_height_m: float = 0.117
    trunk_yaw_rate_rad_s: float = 0.0
    mouth_tip_height_m: float = 0.222
    left_foot_lift_m: float = 0.0
    right_foot_lift_m: float = 0.0
    target_vx_mps: float = 0.0
    air_time_min_s: float = 0.08
    hop_height_m: float = 0.025
    osc_freq_hz: float = 1.0
    osc_amp: float = 0.15
    leg_std: float = 0.18
    head_std: float = 0.20
    angle_std: float = 0.12


@dataclass(frozen=True)
class TrickDR:
    push_max_mps: float = 0.10
    push_interval_s: tuple[float, float] = (4.0, 7.0)
    foot_friction: tuple[float, float] = (0.7, 1.3)
    joint_friction: tuple[float, float] = (0.9, 1.1)
    mass_inertia: tuple[float, float] = (0.95, 1.05)


@dataclass(frozen=True)
class TrickSpec:
    name: str
    prompt: str
    description: str
    command_mode: str = "held_pose"  # "held_pose" (twist=[flag,0,0])
    unwind_s: float = 1.5
    dwell_s: tuple[float, float] = (2.0, 4.0)
    ramp_s: float = 0.55
    active_prob: float = 0.6
    tilt_limit_deg: float = 65.0
    targets: TrickTargets = field(default_factory=TrickTargets)
    reward_weights: dict[str, float] = field(default_factory=dict)
    penalty_weights: dict[str, float] = field(default_factory=dict)
    dr: TrickDR = field(default_factory=TrickDR)
    twist_help: str = "[active_flag, 0, 0] (1=perform trick, 0=return to stand)"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def parse_trick_spec(raw: Mapping[str, Any]) -> TrickSpec:
    """Strictly validate a raw JSON dict into an immutable ``TrickSpec`` (no code execution)."""
    if not isinstance(raw, Mapping):
        raise TrickSpecError(f"TrickSpec must be a JSON object, got {type(raw).__name__}.")

    unknown = set(raw.keys()) - _ALLOWED_TOP_KEYS
    if unknown:
        raise TrickSpecError(f"Forbidden/unknown top-level TrickSpec keys: {sorted(unknown)}")

    ver = raw.get("schema_version", SCHEMA_VERSION)
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise TrickSpecError(f"Unsupported schema_version={ver!r}; expected integer {SCHEMA_VERSION}.")

    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise TrickSpecError(f"Invalid trick name {name!r}; must match {NAME_RE.pattern}.")

    prompt = raw.get("prompt", "")
    description = raw.get("description", "")
    if not isinstance(prompt, str) or len(prompt) > 400:
        raise TrickSpecError("prompt must be a string <= 400 chars.")
    if not isinstance(description, str) or len(description) > 500:
        raise TrickSpecError("description must be a string <= 500 chars.")
    twist_help = raw.get("twist_help", "[active_flag, 0, 0] (1=perform trick, 0=return to stand)")
    if not isinstance(twist_help, str) or len(twist_help) > 200:
        raise TrickSpecError("twist_help must be a string <= 200 chars.")

    cmd_mode = raw.get("command_mode", "held_pose")
    if cmd_mode != "held_pose":
        raise TrickSpecError(f"Unsupported command_mode={cmd_mode!r}; expected 'held_pose'.")

    unwind_s = _req_finite_float(raw.get("unwind_s", 1.5), "unwind_s", 0.5, 5.0)
    dwell_s = _req_pair(raw.get("dwell_s", (2.0, 4.0)), "dwell_s", 0.8, 10.0)
    ramp_s = _req_finite_float(raw.get("ramp_s", 0.55), "ramp_s", 0.1, 3.0)
    active_prob = _req_finite_float(raw.get("active_prob", 0.6), "active_prob", 0.2, 0.9)
    tilt_limit_deg = _req_finite_float(raw.get("tilt_limit_deg", 65.0), "tilt_limit_deg", 25.0, 75.0)

    # Targets
    t_raw = raw.get("targets", {})
    if not isinstance(t_raw, Mapping):
        raise TrickSpecError("targets must be an object.")
    t_unknown = set(t_raw.keys()) - _ALLOWED_TARGET_KEYS
    if t_unknown:
        raise TrickSpecError(f"Unknown targets keys: {sorted(t_unknown)}")

    jd_raw = t_raw.get("joint_deltas", {})
    if not isinstance(jd_raw, Mapping):
        raise TrickSpecError("targets.joint_deltas must be an object.")
    joint_deltas: dict[str, float] = {}
    for jn, dv in jd_raw.items():
        if jn == L.MOUTH_NAME:
            raise TrickSpecError("mouth is robot-owned (mouth='robot'); omit 'mouth' from joint_deltas.")
        if jn not in JOINT_DELTA_BOUNDS:
            raise TrickSpecError(f"Unknown or non-actuated joint {jn!r} in joint_deltas.")
        lo, hi = JOINT_DELTA_BOUNDS[jn]
        joint_deltas[jn] = _req_finite_float(dv, f"joint_deltas.{jn}", lo, hi)

    targets = TrickTargets(
        joint_deltas=joint_deltas,
        trunk_pitch_rad=_req_finite_float(t_raw.get("trunk_pitch_rad", 0.0), "trunk_pitch_rad", -0.55, 0.60),
        trunk_roll_rad=_req_finite_float(t_raw.get("trunk_roll_rad", 0.0), "trunk_roll_rad", -0.35, 0.35),
        trunk_height_m=_req_finite_float(t_raw.get("trunk_height_m", 0.117), "trunk_height_m", 0.075, 0.145),
        trunk_yaw_rate_rad_s=_req_finite_float(t_raw.get("trunk_yaw_rate_rad_s", 0.0), "trunk_yaw_rate_rad_s", -2.5, 2.5),
        mouth_tip_height_m=_req_finite_float(t_raw.get("mouth_tip_height_m", 0.222), "mouth_tip_height_m", 0.05, 0.29),
        left_foot_lift_m=_req_finite_float(t_raw.get("left_foot_lift_m", 0.0), "left_foot_lift_m", 0.0, 0.045),
        right_foot_lift_m=_req_finite_float(t_raw.get("right_foot_lift_m", 0.0), "right_foot_lift_m", 0.0, 0.045),
        target_vx_mps=_req_finite_float(t_raw.get("target_vx_mps", 0.0), "target_vx_mps", -0.35, 0.45),
        air_time_min_s=_req_finite_float(t_raw.get("air_time_min_s", 0.08), "air_time_min_s", 0.04, 0.25),
        hop_height_m=_req_finite_float(t_raw.get("hop_height_m", 0.025), "hop_height_m", 0.0, 0.045),
        osc_freq_hz=_req_finite_float(t_raw.get("osc_freq_hz", 1.0), "osc_freq_hz", 0.2, 3.0),
        osc_amp=_req_finite_float(t_raw.get("osc_amp", 0.15), "osc_amp", 0.0, 0.45),
        leg_std=_req_finite_float(t_raw.get("leg_std", 0.18), "leg_std", 0.05, 0.8),
        head_std=_req_finite_float(t_raw.get("head_std", 0.20), "head_std", 0.05, 0.8),
        angle_std=_req_finite_float(t_raw.get("angle_std", 0.12), "angle_std", 0.04, 0.6),
    )

    # Positive reward weights (>= 0, at least one strictly positive).
    rw_raw = raw.get("reward_weights")
    if not isinstance(rw_raw, Mapping) or not rw_raw:
        raise TrickSpecError("reward_weights must be a non-empty object.")
    reward_weights: dict[str, float] = {}
    for k, v in rw_raw.items():
        if k not in POSITIVE_PRIMITIVES:
            raise TrickSpecError(f"Unknown reward primitive {k!r}; allowed: {sorted(POSITIVE_PRIMITIVES)}.")
        reward_weights[k] = _req_finite_float(v, f"reward_weights.{k}", 0.0, 10.0)
    if sum(reward_weights.values()) <= 0.0:
        raise TrickSpecError("At least one reward_weights entry must be > 0.")

    # Penalty weights (STRICTLY <= 0 — blocks double-negation reward hacking!).
    pw_raw = raw.get("penalty_weights")
    if not isinstance(pw_raw, Mapping):
        raise TrickSpecError("penalty_weights must be an object.")
    penalty_weights: dict[str, float] = {}
    for k, v in pw_raw.items():
        if k not in PENALTY_PRIMITIVES:
            raise TrickSpecError(f"Unknown penalty primitive {k!r}; allowed: {sorted(PENALTY_PRIMITIVES)}.")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TrickSpecError(f"penalty_weights.{k} must be a finite number.")
        try:
            fv = float(v)
        except OverflowError as exc:
            raise TrickSpecError(f"penalty_weights.{k} overflows float.") from exc
        if not math.isfinite(fv):
            raise TrickSpecError(f"penalty_weights.{k} must be a finite number.")
        if fv > 0.0:
            raise TrickSpecError(
                f"penalty_weights.{k}={fv} must be <= 0.0 (positive penalty weights are forbidden)."
            )
        if fv < -20.0:
            raise TrickSpecError(f"penalty_weights.{k}={fv} below minimum -20.0.")
        penalty_weights[k] = fv

    for mk, max_allowed in MANDATORY_PENALTIES.items():
        if mk not in penalty_weights or penalty_weights[mk] > max_allowed:
            raise TrickSpecError(
                f"Mandatory safety penalty {mk!r} must be present and <= {max_allowed} "
                f"(got {penalty_weights.get(mk)!r})."
            )

    # Bounded DR
    dr_raw = raw.get("dr", {})
    if not isinstance(dr_raw, Mapping):
        raise TrickSpecError("dr must be an object.")
    dr_unknown = set(dr_raw.keys()) - _ALLOWED_DR_KEYS
    if dr_unknown:
        raise TrickSpecError(f"Unknown dr keys: {sorted(dr_unknown)}")
    dr = TrickDR(
        push_max_mps=_req_finite_float(dr_raw.get("push_max_mps", 0.10), "dr.push_max_mps", 0.0, 0.35),
        push_interval_s=_req_pair(dr_raw.get("push_interval_s", (4.0, 7.0)), "dr.push_interval_s", 1.5, 15.0),
        foot_friction=_req_pair(dr_raw.get("foot_friction", (0.7, 1.3)), "dr.foot_friction", 0.4, 1.8),
        joint_friction=_req_pair(dr_raw.get("joint_friction", (0.9, 1.1)), "dr.joint_friction", 0.7, 1.4),
        mass_inertia=_req_pair(dr_raw.get("mass_inertia", (0.95, 1.05)), "dr.mass_inertia", 0.85, 1.15),
    )

    return TrickSpec(
        name=name,
        prompt=prompt,
        description=description or f"Declarative Microduck trick: {name}",
        command_mode=cmd_mode,
        unwind_s=unwind_s,
        dwell_s=dwell_s,
        ramp_s=ramp_s,
        active_prob=active_prob,
        tilt_limit_deg=tilt_limit_deg,
        targets=targets,
        reward_weights=reward_weights,
        penalty_weights=penalty_weights,
        dr=dr,
        twist_help=twist_help,
        schema_version=SCHEMA_VERSION,
    )


def load_trick_spec(path: str | Path) -> TrickSpec:
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrickSpecError(f"Invalid JSON in TrickSpec {p}: {exc}") from exc
    return parse_trick_spec(raw)


def verify_penalty_signs(metrics: Mapping[str, float], *, tol: float = 1e-7) -> list[str]:
    """Return any ``penalty/*`` metric whose weighted value is non-finite or positive (> tol)."""
    violations: list[str] = []
    for k, v in metrics.items():
        if k.startswith("penalty/"):
            if isinstance(v, bool):
                violations.append(f"{k}={v!r}")
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError, OverflowError):
                violations.append(f"{k}={v!r}")
                continue
            if not math.isfinite(fv) or fv > tol:
                violations.append(f"{k}={fv}")
    return violations


def save_trick_spec(spec: TrickSpec, path: str | Path) -> Path:
    # Re-validate on save so callers cannot bypass parse_trick_spec via direct construction.
    validated = parse_trick_spec(spec.to_dict())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(validated.to_dict(), indent=2) + "\n", encoding="utf-8")
    return p
