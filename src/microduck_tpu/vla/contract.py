"""Versioned, skill-agnostic VLA state and action contracts (pure NumPy).

Defines:
  - ``vla-cmd-v1`` (24 dims, padded to SmolVLA's 32-dim ceiling):
      [0:3]   twist (vx, vy, wz) in m/s, rad/s
      [3:7]   head_pose (neck_pitch, head_pitch, head_yaw, head_roll) rad delta from HOME
      [7:13]  body_pose (6-DoF reserved; zeros when unused)
      [13]    mouth angle [rad] in [MOUTH_CLOSED, MOUTH_OPEN]
      [14]    done flag in [0, 1]
      [15:24] skill_probs (9-slot distribution over ``SKILL_SLOTS``)
  - ``vla-state-v1`` (32 dims):
      [0:3]   gyro [rad/s]
      [3:6]   projected gravity (unit vector)
      [6:21]  joint positions relative to HOME_POSE (15) [rad]
      [21:24] previous applied twist (3)
      [24:28] previous applied head_pose (4)
      [28]    previous applied mouth angle (1)
      [29]    active skill slot index normalized to [0, 1]
      [30]    minimum valid central-corridor ToF distance [m], clipped to [0, 4.0]
      [31]    skill_busy flag in {0.0, 1.0}
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from microduck_tpu.envs.layout import MOUTH_CLOSED, MOUTH_OPEN, N_JOINTS

SCHEMA_VERSION: str = "microduck-vla-v1"
DEFAULT_VLA_FPS: int = 10
DEFAULT_CHUNK_SIZE: int = 15
DEFAULT_N_ACTION_STEPS: int = 3
DEFAULT_MAX_TOF_M: float = 4.0
DEFAULT_APPROACH_HEAD_PITCH_RAD: float = 0.28

# 9-slot skill enum aligned with layout.MANIFEST_SLOTS plus greeting-bow and custom.
SKILL_SLOTS: tuple[str, ...] = (
    "walk",
    "stand",
    "sitstand",
    "ground_pick",
    "kick_left",
    "kick_right",
    "roulade",
    "greeting-bow",
    "custom",
)
SKILL_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(SKILL_SLOTS)}
N_SKILL_SLOTS: int = len(SKILL_SLOTS)  # 9

ACTION_DIM: int = 3 + 4 + 6 + 1 + 1 + N_SKILL_SLOTS  # 24
STATE_DIM: int = 3 + 3 + N_JOINTS + 3 + 4 + 1 + 1 + 1 + 1  # 32

# Calibrated walk@1600 standstill deadband bounds (m/s).
DEFAULT_DEADBAND_VX_MPS: float = 0.17
DEFAULT_DEADBAND_VY_MPS: float = 0.16
DEFAULT_MIN_WALK_VX_MPS: float = 0.18
DEFAULT_MIN_WALK_VY_MPS: float = 0.17


def _check_finite_tuple(vals: tuple[float, ...], name: str, expected_len: int) -> None:
    if len(vals) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(vals)}.")
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} must contain finite numbers, got {vals!r}.")


@dataclass(frozen=True)
class VlaCommand:
    """One decoded mid-level System-2 command in ``vla-cmd-v1``."""

    twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    body_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mouth: float = MOUTH_CLOSED
    done: float = 0.0
    skill_probs: tuple[float, ...] = (1.0,) + (0.0,) * (N_SKILL_SLOTS - 1)

    def __post_init__(self) -> None:
        _check_finite_tuple(self.twist, "twist", 3)
        _check_finite_tuple(self.head_pose, "head_pose", 4)
        _check_finite_tuple(self.body_pose, "body_pose", 6)
        _check_finite_tuple(self.skill_probs, "skill_probs", N_SKILL_SLOTS)
        if isinstance(self.mouth, bool) or not math.isfinite(float(self.mouth)):
            raise ValueError(f"mouth must be finite, got {self.mouth!r}.")
        if isinstance(self.done, bool) or not math.isfinite(float(self.done)):
            raise ValueError(f"done must be finite, got {self.done!r}.")

    @classmethod
    def for_skill(
        cls,
        skill: str,
        *,
        twist: tuple[float, float, float] = (0.0, 0.0, 0.0),
        head_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        body_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        mouth: float = MOUTH_CLOSED,
        done: float = 0.0,
    ) -> VlaCommand:
        if skill not in SKILL_TO_INDEX:
            raise ValueError(f"Unknown skill slot {skill!r}; expected one of {SKILL_SLOTS}.")
        probs = [0.0] * N_SKILL_SLOTS
        probs[SKILL_TO_INDEX[skill]] = 1.0
        return cls(
            twist=twist,
            head_pose=head_pose,
            body_pose=body_pose,
            mouth=mouth,
            done=done,
            skill_probs=tuple(probs),
        )

    @property
    def top_skill(self) -> tuple[str, float]:
        idx = int(np.argmax(self.skill_probs))
        return SKILL_SLOTS[idx], float(self.skill_probs[idx])


@dataclass(frozen=True)
class VlaState:
    """One proprioceptive state snapshot in ``vla-state-v1``."""

    gyro: np.ndarray  # (3,)
    gravity: np.ndarray  # (3,)
    joint_pos_rel: np.ndarray  # (15,)
    prev_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
    prev_head_pose: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    prev_mouth: float = MOUTH_CLOSED
    active_skill: str = "walk"
    tof_min_m: float = DEFAULT_MAX_TOF_M
    skill_busy: bool = False


@dataclass(frozen=True)
class VlaActionChunk:
    """Timestamped action chunk emitted by a System-2 VLA server."""

    seq: int
    fps: float
    ttl_s: float
    actions: np.ndarray  # (H, ACTION_DIM) float32
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported VLA schema_version={self.schema_version!r}; expected {SCHEMA_VERSION!r}."
            )
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"seq must be a non-negative int, got {self.seq!r}.")
        if isinstance(self.fps, bool) or not math.isfinite(float(self.fps)) or float(self.fps) <= 0.0:
            raise ValueError(f"fps must be finite and positive, got {self.fps!r}.")
        if isinstance(self.ttl_s, bool) or not math.isfinite(float(self.ttl_s)) or float(self.ttl_s) <= 0.0:
            raise ValueError(f"ttl_s must be finite and positive, got {self.ttl_s!r}.")
        arr = np.asarray(self.actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != ACTION_DIM:
            raise ValueError(
                f"actions must have shape (H>=1, {ACTION_DIM}), got {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("actions contains NaN or Inf values.")
        copied = np.array(arr, dtype=np.float32, copy=True, order="C")
        copied.setflags(write=False)
        object.__setattr__(self, "actions", copied)


def encode_command(cmd: VlaCommand) -> np.ndarray:
    """Encode ``VlaCommand`` into a contiguous ``(24,)`` float32 vector."""
    out = np.empty(ACTION_DIM, dtype=np.float32)
    out[0:3] = cmd.twist
    out[3:7] = cmd.head_pose
    out[7:13] = cmd.body_pose
    out[13] = float(np.clip(cmd.mouth, MOUTH_CLOSED, MOUTH_OPEN))
    out[14] = float(np.clip(cmd.done, 0.0, 1.0))
    out[15:24] = np.clip(np.asarray(cmd.skill_probs, dtype=np.float32), 0.0, 1.0)
    return out


def decode_command(vec: np.ndarray) -> VlaCommand:
    """Decode a 1D ``(24,)`` (or padded ``>=24``) vector into ``VlaCommand``."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] < ACTION_DIM:
        raise ValueError(f"Expected 1D action vector of length >= {ACTION_DIM}, got shape {arr.shape}.")
    if not np.isfinite(arr[:ACTION_DIM]).all():
        raise ValueError("Action vector contains non-finite values.")
    return VlaCommand(
        twist=(float(arr[0]), float(arr[1]), float(arr[2])),
        head_pose=(float(arr[3]), float(arr[4]), float(arr[5]), float(arr[6])),
        body_pose=(
            float(arr[7]),
            float(arr[8]),
            float(arr[9]),
            float(arr[10]),
            float(arr[11]),
            float(arr[12]),
        ),
        mouth=float(np.clip(arr[13], MOUTH_CLOSED, MOUTH_OPEN)),
        done=float(np.clip(arr[14], 0.0, 1.0)),
        skill_probs=tuple(float(np.clip(v, 0.0, 1.0)) for v in arr[15:24]),
    )


def encode_state(state: VlaState) -> np.ndarray:
    """Encode ``VlaState`` into a contiguous ``(32,)`` float32 vector."""
    gyro = np.asarray(state.gyro, dtype=np.float32).reshape(3)
    grav = np.asarray(state.gravity, dtype=np.float32).reshape(3)
    qrel = np.asarray(state.joint_pos_rel, dtype=np.float32).reshape(N_JOINTS)
    if state.active_skill not in SKILL_TO_INDEX:
        raise ValueError(
            f"Unknown active_skill={state.active_skill!r}; expected one of {SKILL_SLOTS}."
        )
    skill_norm = float(SKILL_TO_INDEX[state.active_skill]) / float(N_SKILL_SLOTS - 1)
    tof_m = float(state.tof_min_m)
    if not math.isfinite(tof_m):
        tof_m = DEFAULT_MAX_TOF_M
    tof_m = float(np.clip(tof_m, 0.0, DEFAULT_MAX_TOF_M))

    out = np.empty(STATE_DIM, dtype=np.float32)
    out[0:3] = gyro
    out[3:6] = grav
    out[6:21] = qrel
    out[21:24] = state.prev_twist
    out[24:28] = state.prev_head_pose
    out[28] = float(np.clip(state.prev_mouth, MOUTH_CLOSED, MOUTH_OPEN))
    out[29] = skill_norm
    out[30] = tof_m
    out[31] = 1.0 if state.skill_busy else 0.0
    if not np.isfinite(out).all():
        raise ValueError("Encoded VlaState contains non-finite values.")
    return out


def snap_deadband(
    vx: float,
    vy: float,
    wz: float,
    *,
    deadband_vx: float = DEFAULT_DEADBAND_VX_MPS,
    deadband_vy: float = DEFAULT_DEADBAND_VY_MPS,
    min_walk_vx: float = DEFAULT_MIN_WALK_VX_MPS,
    min_walk_vy: float = DEFAULT_MIN_WALK_VY_MPS,
    done: bool = False,
) -> tuple[float, float, float]:
    """Snap interpolated linear velocities out of the walking policy's stall band.

    Values below half the deadband (or when ``done=True``) snap to ``0.0``;
    values between half and full deadband snap to the minimum stable gait speed.
    """
    for label, val in (("vx", vx), ("vy", vy), ("wz", wz)):
        if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)):
            raise ValueError(f"snap_deadband {label} must be finite, got {val!r}.")
    if done:
        return (0.0, 0.0, 0.0)

    def _snap_axis(val: float, db: float, floor_v: float) -> float:
        av = abs(val)
        if av >= db:
            return float(val)
        if av < 0.5 * db:
            return 0.0
        return math.copysign(floor_v, val)

    return (_snap_axis(vx, deadband_vx, min_walk_vx), _snap_axis(vy, deadband_vy, min_walk_vy), float(wz))


def skill_slot_for_policy(policy_name: str) -> str:
    """Map an active policy name to its ``SKILL_SLOTS`` key (or ``'custom'``)."""
    return policy_name if policy_name in SKILL_TO_INDEX else "custom"
