"""Deterministic onboard & relay-side safety supervisor for Microduck.

Cloud models NEVER issue motor torques or bypass this layer. Enforces:
  1. ``EmergencyStop``: local latching stop that bypasses the cloud immediately.
  2. ``VelocityWatchdog``: zeroes velocity if commands stop arriving (relay crash / Wi-Fi drop).
  3. Command limiting (``SafetySupervisor`` / ``SafetyLimits``): sanitizes NaN/Inf,
     clamps & rate-limits ``twist`` and ``head_pose``, and strictly forbids ``vx < 0``
     in ``follow_person`` mode (front 8x8 ToF has no rear view).
  4. ``TofObstacleGuard``: brakes/stops forward motion on valid 8x8 VL53L5CX detections
     (``status == 5``) while ignoring ``STATUS_NO_TARGET`` (255) and failed-measurement codes.
  5. ``SkillMutex``: prevents overlapping skills, blocks standing-entry skills while
     sitting or fallen, and drives ``perpetual`` ``hold -> unwind (idle) -> base`` transitions.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from microduck_tpu.envs.layout import HEAD_YAW_CMD_MAX, MOUTH_CLOSED, MOUTH_OPEN
from microduck_tpu.relay.protocol import TOF_COLS, TOF_ROWS, TOF_STATUS_VALID, TofFrame

Posture = Literal["standing", "sitting", "fallen", "unknown"]
MotionMode = Literal["manual", "follow_person", "vla_approach"]
SkillPhase = Literal["idle", "hold", "unwind"]


@dataclass(frozen=True)
class SafetyLimits:
    max_vx: float = 0.30
    min_vx: float = -0.25
    max_vy: float = 0.20
    max_wz: float = 0.90
    max_lin_accel: float = 0.80  # m/s^2 slew limit
    max_ang_accel: float = 2.50  # rad/s^2 slew limit
    head_limits: tuple[tuple[float, float], ...] = (
        (-0.85, 0.85),                    # neck_pitch delta from HOME
        (-0.85, 0.85),                    # head_pitch delta from HOME
        (-HEAD_YAW_CMD_MAX, HEAD_YAW_CMD_MAX),  # head_yaw (+-170 deg)
        (-0.30, 0.30),                    # head_roll
    )
    max_head_rate: float = 2.5  # rad/s
    body_limits: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    max_body_rate: float = 1.0  # rad/s or m/s slew limit for reserved 6-DoF body pose
    watchdog_timeout_s: float = 0.35
    tof_stop_mm: int = 220
    tof_slow_mm: int = 450
    tof_min_valid_mm: int = 50  # ignore self-hits on sensor bezel/beak (<5 cm)
    tof_row_slice: tuple[int, int] = (1, 6)  # exclude top ceiling & bottom close-floor rows
    tof_col_slice: tuple[int, int] = (1, 7)  # central forward corridor
    tof_stale_timeout_s: float = 0.50
    fall_tilt_deg: float = 55.0
    sit_trunk_z_m: float = 0.085

    def __post_init__(self) -> None:
        numeric_fields = (
            ("max_vx", self.max_vx),
            ("min_vx", self.min_vx),
            ("max_vy", self.max_vy),
            ("max_wz", self.max_wz),
            ("max_lin_accel", self.max_lin_accel),
            ("max_ang_accel", self.max_ang_accel),
            ("max_head_rate", self.max_head_rate),
            ("max_body_rate", self.max_body_rate),
            ("watchdog_timeout_s", self.watchdog_timeout_s),
            ("tof_stop_mm", self.tof_stop_mm),
            ("tof_slow_mm", self.tof_slow_mm),
            ("tof_min_valid_mm", self.tof_min_valid_mm),
            ("tof_stale_timeout_s", self.tof_stale_timeout_s),
            ("fall_tilt_deg", self.fall_tilt_deg),
            ("sit_trunk_z_m", self.sit_trunk_z_m),
        )
        for name, val in numeric_fields:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"SafetyLimits.{name} must be a finite number, got {val!r}.")
        if self.max_vx <= 0 or self.min_vx > 0 or self.max_vy <= 0 or self.max_wz <= 0:
            raise ValueError("Invalid velocity limits in SafetyLimits.")
        if self.max_lin_accel <= 0 or self.max_ang_accel <= 0 or self.max_head_rate <= 0 or self.max_body_rate <= 0:
            raise ValueError("Acceleration, head-rate, and body-rate limits must be positive.")
        if self.watchdog_timeout_s <= 0:
            raise ValueError("watchdog_timeout_s must be positive.")
        if self.tof_stale_timeout_s <= 0:
            raise ValueError("tof_stale_timeout_s must be positive.")
        if not (0 < self.fall_tilt_deg <= 180.0):
            raise ValueError("fall_tilt_deg must be in (0, 180].")
        if self.sit_trunk_z_m < 0:
            raise ValueError("sit_trunk_z_m must be non-negative.")
        if not (0 <= self.tof_min_valid_mm < self.tof_stop_mm < self.tof_slow_mm):
            raise ValueError("Expected 0 <= tof_min_valid_mm < tof_stop_mm < tof_slow_mm.")
        for label, sl, upper in (
            ("tof_row_slice", self.tof_row_slice, TOF_ROWS),
            ("tof_col_slice", self.tof_col_slice, TOF_COLS),
        ):
            if not isinstance(sl, (tuple, list)) or len(sl) != 2:
                raise ValueError(f"{label} must be a 2-tuple (start, stop), got {sl!r}.")
            s0, s1 = sl
            if (
                isinstance(s0, bool)
                or isinstance(s1, bool)
                or not isinstance(s0, int)
                or not isinstance(s1, int)
                or not (0 <= s0 < s1 <= upper)
            ):
                raise ValueError(f"{label} must satisfy 0 <= start < stop <= {upper}, got {sl!r}.")
        for field_name, pairs, expected_len in (
            ("head_limits", self.head_limits, 4),
            ("body_limits", self.body_limits, 6),
        ):
            if len(pairs) != expected_len:
                raise ValueError(f"{field_name} must have {expected_len} (lo, hi) pairs.")
            for i, pair in enumerate(pairs):
                if len(pair) != 2:
                    raise ValueError(f"{field_name}[{i}] must be a (lo, hi) pair.")
                lo, hi = pair
                if (
                    isinstance(lo, bool)
                    or isinstance(hi, bool)
                    or not isinstance(lo, (int, float))
                    or not isinstance(hi, (int, float))
                    or not math.isfinite(lo)
                    or not math.isfinite(hi)
                    or lo > hi
                ):
                    raise ValueError(f"{field_name}[{i}] must be finite with lo <= hi, got {pair!r}.")


def classify_posture(
    gravity_body: np.ndarray,
    *,
    trunk_z: float | None = None,
    fall_tilt_deg: float = 55.0,
    sit_trunk_z_m: float = 0.085,
) -> Posture:
    """Classify robot posture from IMU projected gravity (and optional trunk height)."""
    g = np.asarray(gravity_body, dtype=np.float64)
    if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < 0.5:
        return "unknown"
    cos_t = float(np.clip(-g[2] / np.linalg.norm(g), -1.0, 1.0))
    tilt_deg = math.degrees(math.acos(cos_t))
    if tilt_deg >= fall_tilt_deg:
        return "fallen"
    if trunk_z is not None:
        if isinstance(trunk_z, bool) or not math.isfinite(trunk_z):
            return "unknown"
        if trunk_z < sit_trunk_z_m:
            return "sitting"
    return "standing"


class EmergencyStop:
    """Local latching emergency stop that strictly bypasses cloud sessions."""

    def __init__(self) -> None:
        self._engaged = False
        self._reason = ""
        self._last_reset_by = ""

    @property
    def engaged(self) -> bool:
        return self._engaged

    @property
    def reason(self) -> str:
        return self._reason

    def trigger(self, reason: str = "local_estop") -> None:
        self._engaged = True
        self._reason = reason

    def reset_local(self, *, operator: str) -> None:
        if not operator or not operator.strip():
            raise ValueError("Local e-stop reset requires an explicit non-empty operator id.")
        self._engaged = False
        self._reason = ""
        self._last_reset_by = operator.strip()


class VelocityWatchdog:
    """Dead-man timer that trips when no fresh command arrives within ``timeout_s``."""

    def __init__(
        self,
        timeout_s: float = 0.35,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._last_feed: float | None = None
        self._forced_trip = False

    def feed(self) -> None:
        self._last_feed = self._clock()
        self._forced_trip = False

    def trip(self) -> None:
        self._forced_trip = True

    def is_expired(self) -> bool:
        if self._forced_trip or self._last_feed is None:
            return True
        return (self._clock() - self._last_feed) > self.timeout_s

    def age_s(self) -> float | None:
        if self._last_feed is None:
            return None
        return max(0.0, self._clock() - self._last_feed)


class TofObstacleGuard:
    """Forward obstacle-braking filter over 8x8 VL53L5CX ToF depth frames."""

    def __init__(
        self,
        limits: SafetyLimits,
        *,
        clock: Callable[[], float] = time.monotonic,
        fail_closed_when_stale: bool = False,
    ) -> None:
        self.limits = limits
        self._clock = clock
        self.fail_closed_when_stale = bool(fail_closed_when_stale)
        self._last_frame: TofFrame | None = None
        self._last_ts: float | None = None

    def update(self, frame: TofFrame) -> None:
        self._last_frame = frame
        self._last_ts = self._clock()

    def validate_overrides(
        self,
        stop_mm_override: int | None,
        slow_mm_override: int | None,
    ) -> tuple[int, int]:
        """Validate and resolve optional ToF stop/slow overrides against ``self.limits``."""
        for label, val in (("stop_mm_override", stop_mm_override), ("slow_mm_override", slow_mm_override)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                raise ValueError(f"{label} must be an int or None, got {val!r}.")
        stop_mm = self.limits.tof_stop_mm if stop_mm_override is None else int(stop_mm_override)
        slow_mm = self.limits.tof_slow_mm if slow_mm_override is None else int(slow_mm_override)
        if not (self.limits.tof_min_valid_mm < stop_mm < slow_mm):
            raise ValueError(
                f"Expected tof_min_valid_mm ({self.limits.tof_min_valid_mm}) < stop_mm < slow_mm, "
                f"got {stop_mm} and {slow_mm}."
            )
        return stop_mm, slow_mm

    def forward_scale(
        self,
        *,
        require_fresh: bool = False,
        stop_mm_override: int | None = None,
        slow_mm_override: int | None = None,
    ) -> tuple[float, int | None, str | None]:
        """Return ``(vx_scale_in_0_1, min_valid_mm, reason_or_none)``."""
        stop_mm, slow_mm = self.validate_overrides(stop_mm_override, slow_mm_override)
        fail_closed = self.fail_closed_when_stale or require_fresh
        if self._last_frame is None or self._last_ts is None:
            if fail_closed:
                return 0.0, None, "tof_missing"
            return 1.0, None, None
        if (self._clock() - self._last_ts) > self.limits.tof_stale_timeout_s:
            if fail_closed:
                return 0.0, None, "tof_stale"
            return 1.0, None, None

        r0, r1 = self.limits.tof_row_slice
        c0, c1 = self.limits.tof_col_slice
        if self._last_frame.distance_mm.ndim != 2 or self._last_frame.status.ndim != 2:
            return (0.0, None, "tof_invalid_shape") if fail_closed else (1.0, None, None)
        dist = self._last_frame.distance_mm[r0:r1, c0:c1]
        stat = self._last_frame.status[r0:r1, c0:c1]
        expected_shape = (r1 - r0, c1 - c0)
        if dist.shape != expected_shape or stat.shape != dist.shape:
            return (0.0, None, "tof_invalid_shape") if fail_closed else (1.0, None, None)
        valid = (stat == TOF_STATUS_VALID) & (dist >= self.limits.tof_min_valid_mm)
        if not np.any(valid):
            return 1.0, None, None

        min_mm = int(np.min(dist[valid]))
        if min_mm <= stop_mm:
            return 0.0, min_mm, f"tof_stop:{min_mm}mm"
        if min_mm < slow_mm:
            frac = (min_mm - stop_mm) / float(slow_mm - stop_mm)
            return float(np.clip(frac, 0.0, 1.0)), min_mm, f"tof_slow:{min_mm}mm"
        return 1.0, min_mm, None


@dataclass(frozen=True)
class SkillSpec:
    """Metadata for a registered hot-swappable ONNX skill."""

    name: str
    kind: Literal["perpetual", "episodic"] = "perpetual"
    entry_pose: Posture = "standing"
    active_twist: tuple[float, float, float] = (1.0, 0.0, 0.0)
    idle_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
    default_hold_s: float = 2.5
    max_hold_s: float = 10.0
    unwind_s: float = 1.5
    duration_s: float | None = None  # used when kind == "episodic"
    tof_forward_guard: bool = False
    tof_override_stop_mm: int | None = None
    tof_override_slow_mm: int | None = None

    def __post_init__(self) -> None:
        for label, val in (
            ("tof_override_stop_mm", self.tof_override_stop_mm),
            ("tof_override_slow_mm", self.tof_override_slow_mm),
        ):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                raise ValueError(f"SkillSpec.{label} must be a non-negative int or None, got {val!r}.")
        if (
            self.tof_override_stop_mm is not None
            and self.tof_override_slow_mm is not None
            and self.tof_override_stop_mm >= self.tof_override_slow_mm
        ):
            raise ValueError(
                f"SkillSpec.tof_override_stop_mm ({self.tof_override_stop_mm}) must be "
                f"< tof_override_slow_mm ({self.tof_override_slow_mm})."
            )


@dataclass(frozen=True)
class ActiveSkillState:
    name: str
    phase: SkillPhase
    twist: tuple[float, float, float]
    remaining_s: float


class SkillMutex:
    """Prevents overlapping skills, enforces entry posture, and manages unwind transitions."""

    def __init__(self, skills: Mapping[str, SkillSpec] | None = None) -> None:
        self._skills: dict[str, SkillSpec] = dict(skills or {})
        self._active: SkillSpec | None = None
        self._phase: SkillPhase = "idle"
        self._remaining_s: float = 0.0

    def register(self, spec: SkillSpec) -> None:
        self._skills[spec.name] = spec

    @property
    def registered_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._skills))

    @property
    def is_busy(self) -> bool:
        return self._active is not None and self._phase != "idle"

    @property
    def active_spec(self) -> SkillSpec | None:
        return self._active if self._phase != "idle" else None

    def start(
        self,
        name: str,
        *,
        posture: Posture,
        hold_s: float | None = None,
    ) -> tuple[bool, str]:
        if name not in self._skills:
            return False, f"unknown_skill:{name}"
        if self.is_busy:
            assert self._active is not None
            return False, f"skill_busy:{self._active.name}:{self._phase}"
        spec = self._skills[name]
        if posture in ("fallen", "unknown") or posture != spec.entry_pose:
            return False, f"bad_entry_pose:need={spec.entry_pose},got={posture}"
        if not all(math.isfinite(v) for v in (*spec.active_twist, *spec.idle_twist)):
            return False, f"invalid_twist:{name}"

        if spec.kind == "episodic":
            if spec.duration_s is None or isinstance(spec.duration_s, bool):
                return False, f"invalid_duration:{name}"
            dur = float(spec.duration_s)
            if not math.isfinite(dur) or dur <= 0.0:
                return False, f"invalid_duration:{name}"
            self._active = spec
            self._phase = "hold"
            self._remaining_s = dur
        else:
            if isinstance(hold_s, bool):
                return False, f"invalid_hold_s:{hold_s}"
            req = float(spec.default_hold_s) if hold_s is None else float(hold_s)
            if not math.isfinite(req) or req <= 0.0:
                return False, f"invalid_hold_s:{hold_s}"
            if not math.isfinite(spec.max_hold_s) or spec.max_hold_s <= 0.0:
                return False, f"invalid_max_hold_s:{name}"
            if not math.isfinite(spec.unwind_s) or spec.unwind_s < 0.0:
                return False, f"invalid_unwind_s:{name}"
            self._active = spec
            self._phase = "hold"
            self._remaining_s = min(req, spec.max_hold_s)
        return True, "ok"

    def request_unwind(self) -> None:
        if self._active is None or self._phase != "hold":
            return
        if self._active.kind == "perpetual" and self._active.unwind_s > 0.0:
            self._phase = "unwind"
            self._remaining_s = self._active.unwind_s
        else:
            self.abort()

    def abort(self) -> None:
        self._active = None
        self._phase = "idle"
        self._remaining_s = 0.0

    def tick(self, dt: float, *, posture: Posture) -> ActiveSkillState | None:
        if self._active is None or self._phase == "idle":
            return None
        if posture in ("fallen", "unknown"):
            self.abort()
            return None

        spec = self._active
        self._remaining_s -= max(0.0, float(dt))
        if self._remaining_s <= 0.0:
            if self._phase == "hold" and spec.kind == "perpetual" and spec.unwind_s > 0.0:
                self._phase = "unwind"
                self._remaining_s = spec.unwind_s
            else:
                self.abort()
                return None

        twist = spec.active_twist if self._phase == "hold" else spec.idle_twist
        return ActiveSkillState(
            name=spec.name,
            phase=self._phase,
            twist=twist,
            remaining_s=max(0.0, self._remaining_s),
        )


@dataclass(frozen=True)
class SafeCommand:
    policy: str
    twist: tuple[float, float, float]
    head_pose: tuple[float, float, float, float]
    mouth_cmd: float
    estop: bool
    watchdog_tripped: bool
    skill_phase: SkillPhase
    tof_min_mm: int | None
    reasons: tuple[str, ...] = field(default_factory=tuple)
    body_pose: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


class SafetySupervisor:
    """Composable deterministic safety gate sitting between any relay/LLM and the 50 Hz policy."""

    def __init__(
        self,
        limits: SafetyLimits | None = None,
        *,
        base_policy: str = "walk",
        skills: Mapping[str, SkillSpec] | None = None,
        clock: Callable[[], float] = time.monotonic,
        tof_fail_closed: bool = False,
    ) -> None:
        self.limits = limits or SafetyLimits()
        self.base_policy = base_policy
        self.estop = EmergencyStop()
        self.watchdog = VelocityWatchdog(self.limits.watchdog_timeout_s, clock=clock)
        self.tof_guard = TofObstacleGuard(
            self.limits, clock=clock, fail_closed_when_stale=tof_fail_closed
        )
        self.skills = SkillMutex(skills)
        if skills:
            for spec in skills.values():
                if spec.tof_forward_guard:
                    self.tof_guard.validate_overrides(
                        spec.tof_override_stop_mm, spec.tof_override_slow_mm
                    )

        self._req_twist = np.zeros(3, dtype=np.float64)
        self._req_head = np.zeros(4, dtype=np.float64)
        self._req_body = np.zeros(6, dtype=np.float64)
        self._req_mouth = float(MOUTH_CLOSED)
        self._mode: MotionMode = "manual"
        self._cur_twist = np.zeros(3, dtype=np.float64)
        self._cur_head = np.zeros(4, dtype=np.float64)
        self._cur_body = np.zeros(6, dtype=np.float64)

    def submit_velocity(
        self,
        vx: float,
        vy: float,
        wz: float,
        *,
        mode: MotionMode = "manual",
        feed_watchdog: bool = True,
    ) -> tuple[bool, str]:
        if self.estop.engaged:
            return False, f"estop:{self.estop.reason}"
        if mode not in ("manual", "follow_person", "vla_approach"):
            return False, f"invalid_mode:{mode}"
        arr = np.array([vx, vy, wz], dtype=np.float64)
        if not np.isfinite(arr).all():
            self._req_twist[:] = 0.0
            return False, "non_finite_twist"
        self._mode = mode
        self._req_twist = arr
        if feed_watchdog:
            self.watchdog.feed()
        return True, "ok"

    def submit_head_pose(self, neck_p: float, head_p: float, head_y: float, head_r: float) -> tuple[bool, str]:
        if self.estop.engaged:
            return False, f"estop:{self.estop.reason}"
        arr = np.array([neck_p, head_p, head_y, head_r], dtype=np.float64)
        if not np.isfinite(arr).all():
            return False, "non_finite_head_pose"
        self._req_head = arr
        return True, "ok"

    def submit_body_pose(self, *vals: float) -> tuple[bool, str]:
        """Submit optional 6-DoF body pose command (clamped/slew-limited in ``step``)."""
        if self.estop.engaged:
            return False, f"estop:{self.estop.reason}"
        if len(vals) != 6:
            return False, "invalid_body_pose_len"
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in vals):
            return False, "invalid_body_pose_type"
        arr = np.array(vals, dtype=np.float64)
        if not np.isfinite(arr).all():
            return False, "non_finite_body_pose"
        self._req_body = arr
        return True, "ok"

    def submit_mouth(self, angle_rad: float) -> None:
        if math.isfinite(angle_rad):
            self._req_mouth = float(np.clip(angle_rad, MOUTH_CLOSED, MOUTH_OPEN))

    def request_skill(self, name: str, *, posture: Posture, hold_s: float | None = None) -> tuple[bool, str]:
        if self.estop.engaged:
            return False, f"estop:{self.estop.reason}"
        spec = self.skills._skills.get(name)
        if spec is not None and spec.tof_forward_guard:
            self.tof_guard.validate_overrides(spec.tof_override_stop_mm, spec.tof_override_slow_mm)
        ok, msg = self.skills.start(name, posture=posture, hold_s=hold_s)
        if ok:
            self._req_twist[:] = 0.0
            self._req_body[:] = 0.0
            self.watchdog.feed()
        return ok, msg

    def stop_motion(self) -> None:
        self._req_twist[:] = 0.0
        self._req_body[:] = 0.0
        self._cur_body[:] = 0.0
        self._mode = "manual"
        self.skills.request_unwind()
        self.watchdog.feed()

    def reset_commands(self) -> None:
        """Zero active motion, head, body, mouth, and skill state without clearing a latched E-STOP."""
        self._req_twist[:] = 0.0
        self._cur_twist[:] = 0.0
        self._req_head[:] = 0.0
        self._cur_head[:] = 0.0
        self._req_body[:] = 0.0
        self._cur_body[:] = 0.0
        self._req_mouth = float(MOUTH_CLOSED)
        self._mode = "manual"
        self.skills.abort()

    def trigger_estop(self, reason: str = "local_estop") -> None:
        self.estop.trigger(reason)
        self._req_twist[:] = 0.0
        self._cur_twist[:] = 0.0
        self._req_head[:] = 0.0
        self._cur_head[:] = 0.0
        self._req_body[:] = 0.0
        self._cur_body[:] = 0.0
        self._req_mouth = float(MOUTH_CLOSED)
        self.skills.abort()

    def step(self, dt: float, *, posture: Posture) -> SafeCommand:
        """Compute one bounded, watchdog- and ToF-checked 50 Hz command."""
        dt = max(1e-4, float(dt))
        reasons: list[str] = []
        lim = self.limits

        if self.estop.engaged:
            self._req_twist[:] = 0.0
            self._cur_twist[:] = 0.0
            self._req_head[:] = 0.0
            self._cur_head[:] = 0.0
            self._req_body[:] = 0.0
            self._cur_body[:] = 0.0
            self._req_mouth = float(MOUTH_CLOSED)
            self.skills.abort()
            return SafeCommand(
                policy=self.base_policy,
                twist=(0.0, 0.0, 0.0),
                head_pose=(0.0, 0.0, 0.0, 0.0),
                mouth_cmd=MOUTH_CLOSED,
                estop=True,
                watchdog_tripped=False,
                skill_phase="idle",
                tof_min_mm=None,
                reasons=(f"estop:{self.estop.reason}",),
            )

        # Active skill owns policy + twist (with automatic abort on fall/unknown posture).
        active = self.skills.tick(dt, posture=posture)
        if active is not None:
            self._cur_twist[:] = 0.0
            self._cur_head[:] = 0.0
            self._cur_body[:] = 0.0
            skill_tof_mm: int | None = None
            extra_reasons: list[str] = []
            spec = self.skills.active_spec
            if active.phase == "hold" and spec is not None and spec.tof_forward_guard:
                tof_scale, skill_tof_mm, tof_reason = self.tof_guard.forward_scale(
                    stop_mm_override=spec.tof_override_stop_mm,
                    slow_mm_override=spec.tof_override_slow_mm,
                )
                if tof_scale == 0.0:
                    self.skills.request_unwind()
                    if tof_reason:
                        extra_reasons.append(tof_reason)
                    if self.skills.is_busy:
                        active = ActiveSkillState(
                            name=active.name,
                            phase="unwind",
                            twist=spec.idle_twist,
                            remaining_s=spec.unwind_s,
                        )
                    else:
                        return SafeCommand(
                            policy=self.base_policy,
                            twist=(0.0, 0.0, 0.0),
                            head_pose=(0.0, 0.0, 0.0, 0.0),
                            mouth_cmd=self._req_mouth,
                            estop=False,
                            watchdog_tripped=False,
                            skill_phase="idle",
                            tof_min_mm=skill_tof_mm,
                            reasons=(f"skill:{active.name}:abort", *extra_reasons),
                        )
            return SafeCommand(
                policy=active.name,
                twist=active.twist,
                head_pose=(0.0, 0.0, 0.0, 0.0),
                mouth_cmd=self._req_mouth,
                estop=False,
                watchdog_tripped=False,
                skill_phase=active.phase,
                tof_min_mm=skill_tof_mm,
                reasons=(f"skill:{active.name}:{active.phase}", *extra_reasons),
            )

        wd_expired = self.watchdog.is_expired()
        if wd_expired:
            self._req_twist[:] = 0.0
            self._req_body[:] = 0.0
            target_twist = np.zeros(3, dtype=np.float64)
            # Immediate zeroing on watchdog expiry (do not coast on a dead relay).
            self._cur_twist[:] = 0.0
            self._cur_body[:] = 0.0
            reasons.append("watchdog_expired")
        elif posture != "standing":
            self._req_body[:] = 0.0
            target_twist = np.zeros(3, dtype=np.float64)
            self._cur_twist[:] = 0.0
            self._cur_body[:] = 0.0
            reasons.append(f"posture_hold:{posture}")
        else:
            vx, vy, wz = float(self._req_twist[0]), float(self._req_twist[1]), float(self._req_twist[2])
            if self._mode in ("follow_person", "vla_approach") and vx < 0.0:
                vx = 0.0
                reasons.append(f"{self._mode}_no_reverse")
            cvx = float(np.clip(vx, lim.min_vx, lim.max_vx))
            cvy = float(np.clip(vy, -lim.max_vy, lim.max_vy))
            cwz = float(np.clip(wz, -lim.max_wz, lim.max_wz))
            if (cvx, cvy, cwz) != (vx, vy, wz):
                reasons.append("twist_clamped")
            target_twist = np.array([cvx, cvy, cwz], dtype=np.float64)

        tof_scale, tof_min_mm, tof_reason = self.tof_guard.forward_scale(
            require_fresh=(self._mode in ("follow_person", "vla_approach"))
        )
        if target_twist[0] > 0.0 and tof_scale < 1.0:
            target_twist[0] *= tof_scale
            if tof_reason and tof_reason not in reasons:
                reasons.append(tof_reason)
        if tof_scale == 0.0 and self._cur_twist[0] > 0.0:
            # Hard brake forward velocity immediately on close obstacle (or missing/stale ToF),
            # regardless of target_twist[0], so slew limiting cannot coast into an obstacle.
            self._cur_twist[0] = 0.0
            if tof_reason and tof_reason not in reasons:
                reasons.append(tof_reason)

        if not wd_expired and posture == "standing":
            max_dv = lim.max_lin_accel * dt
            max_dw = lim.max_ang_accel * dt
            self._cur_twist[0] += float(np.clip(target_twist[0] - self._cur_twist[0], -max_dv, max_dv))
            self._cur_twist[1] += float(np.clip(target_twist[1] - self._cur_twist[1], -max_dv, max_dv))
            self._cur_twist[2] += float(np.clip(target_twist[2] - self._cur_twist[2], -max_dw, max_dw))
            if self._mode in ("follow_person", "vla_approach") and self._cur_twist[0] < 0.0:
                self._cur_twist[0] = 0.0

        # Clamp and rate-limit head pose.
        max_dh = lim.max_head_rate * dt
        for i, (lo, hi) in enumerate(lim.head_limits):
            tgt = float(np.clip(self._req_head[i], lo, hi))
            if tgt != float(self._req_head[i]) and "head_clamped" not in reasons:
                reasons.append("head_clamped")
            self._cur_head[i] += float(np.clip(tgt - self._cur_head[i], -max_dh, max_dh))

        # Clamp and rate-limit reserved 6-DoF body pose.
        if not wd_expired and posture == "standing":
            max_db = lim.max_body_rate * dt
            for i, (lo, hi) in enumerate(lim.body_limits):
                tgt = float(np.clip(self._req_body[i], lo, hi))
                if tgt != float(self._req_body[i]) and "body_clamped" not in reasons:
                    reasons.append("body_clamped")
                self._cur_body[i] += float(np.clip(tgt - self._cur_body[i], -max_db, max_db))

        return SafeCommand(
            policy=self.base_policy,
            twist=(float(self._cur_twist[0]), float(self._cur_twist[1]), float(self._cur_twist[2])),
            head_pose=(
                float(self._cur_head[0]),
                float(self._cur_head[1]),
                float(self._cur_head[2]),
                float(self._cur_head[3]),
            ),
            mouth_cmd=self._req_mouth,
            estop=False,
            watchdog_tripped=wd_expired,
            skill_phase="idle",
            tof_min_mm=tof_min_mm,
            reasons=tuple(reasons),
            body_pose=tuple(float(v) for v in self._cur_body),
        )
