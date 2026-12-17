"""Pure-NumPy grounded 2D-pointing policy and ground-plane visual servo.

Implements the modular hierarchical VLA pattern (NaVILA / PaliGemma-pointing /
Gemini Robotics-ER style):
  1. A VLM ``Grounder`` parses an open-vocabulary prompt into a target object
     phrase and optional follow-up skill slot (cached once per unique prompt),
     then locates the target's normalized ``0–1000`` ``bbox_2d`` (or ``point_2d``).
  2. Exact 4-DOF head forward kinematics plus the IMU gravity vector in
     ``vla-state-v1`` cast a camera ray through the box's bottom center
     ``(u, y2)`` onto the floor plane ``z = 0``, recovering ``(distance, bearing)``
     with zero depth sensor and zero hardcoded object-size assumption.
  3. A deterministic servo emits standard 24-dim ``vla-cmd-v1`` action chunks
     into the unchanged ``ActionChunkBuffer`` -> ``SafetySupervisor`` ->
     ``SimRobotDaemon`` -> frozen RL ONNX skill stack.

Intentionally contains zero PyTorch, Transformers, PIL, or MuJoCo imports so
lightweight onboard/relay callers and unit tests stay dependency-free.
"""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from microduck_tpu.vla.contract import (
    DEFAULT_APPROACH_HEAD_PITCH_RAD,
    DEFAULT_CHUNK_SIZE,
    SKILL_SLOTS,
    STATE_DIM,
    VlaCommand,
    encode_command,
)
from microduck_tpu.vla.scene import DEFAULT_HEAD_CAMERA_FOVY_DEG

# vla-state-v1 slices (see contract.py).
_GRAVITY_SLICE = slice(3, 6)
_HEAD_QREL_SLICE = slice(11, 15)  # joints 5..8: neck_pitch, head_pitch, head_yaw, head_roll
_SKILL_BUSY_IDX = 31

# Verified trunk-frame joint axes at HOME_POSE (matches MuJoCo cam_xmat to ~1e-16).
HEAD_JOINT_AXES: tuple[tuple[float, float, float], ...] = (
    (0.0, -1.0, 0.0),  # neck_pitch
    (0.0, 1.0, 0.0),   # head_pitch
    (0.0, 0.0, 1.0),   # head_yaw
    (-1.0, 0.0, 0.0),  # head_roll
)

# Columns are camera (+X right, +Y up, +Z backward) in trunk frame at HOME_POSE
# after ``configure_head_camera`` sets quat=(0, 0, 0, 1).
_R_BODY_FROM_CAM_HOME = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Non-locomotion skill slots eligible for post-approach dispatch.
ALLOWED_FOLLOW_UP_SKILLS: tuple[str, ...] = tuple(
    s for s in SKILL_SLOTS if s not in ("walk", "stand", "custom")
)
_NORMALIZED_SKILL_MAP: dict[str, str] = {
    s.replace("-", "_").lower(): s for s in ALLOWED_FOLLOW_UP_SKILLS
}

_BBOX_RE = re.compile(
    r'"(?:bbox_2d|box_2d)"\s*:\s*\[\s*([0-9eE.+\-]+)\s*,\s*([0-9eE.+\-]+)'
    r'\s*,\s*([0-9eE.+\-]+)\s*,\s*([0-9eE.+\-]+)\s*\]'
)
_POINT_RE = re.compile(
    r'"point_2d"\s*:\s*\[\s*([0-9eE.+\-]+)\s*,\s*([0-9eE.+\-]+)\s*\]'
)
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _require_pos_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {val!r}.")
    return float(val)


def _require_pos_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an int >= 1, got {val!r}.")
    return int(val)


@dataclass(frozen=True)
class PointingDetection:
    """Normalized image-space detection of the target object's floor contact."""

    u_norm: float  # horizontal center in [0, 1] (0 = left, 1 = right)
    v_bot_norm: float  # bottom edge in [0, 1] (0 = top, 1 = bottom)
    bbox_1000: tuple[float, float, float, float] | None = None
    label: str = ""


@dataclass(frozen=True)
class ParsedInstruction:
    """Structured target phrase and optional follow-up skill slot."""

    target: str
    follow_up_skill: str | None = None


@dataclass(frozen=True)
class CameraExtrinsics:
    """Pinhole intrinsics and measured walking camera offset relative to trunk."""

    fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG
    cam_height_m: float = 0.2206  # measured mean walking head_camera z (std 0.0029 m)
    cam_forward_m: float = 0.0889  # measured trunk-to-camera +X offset
    min_ray_down: float = 0.02
    max_dist_m: float = 5.0

    def __post_init__(self) -> None:
        if isinstance(self.fovy_deg, bool) or not (10.0 < float(self.fovy_deg) < 170.0):
            raise ValueError(f"fovy_deg must be in (10, 170), got {self.fovy_deg!r}.")
        _require_pos_finite(self.cam_height_m, "cam_height_m")
        if isinstance(self.cam_forward_m, bool) or not math.isfinite(float(self.cam_forward_m)):
            raise ValueError(f"cam_forward_m must be finite, got {self.cam_forward_m!r}.")
        _require_pos_finite(self.min_ray_down, "min_ray_down")
        _require_pos_finite(self.max_dist_m, "max_dist_m")


@runtime_checkable
class Grounder(Protocol):
    """Minimal vision-language grounding backend consumed by ``PointingServoPolicy``."""

    def parse_instruction(self, prompt: str) -> ParsedInstruction:
        """Extract the target object phrase and optional follow-up skill slot."""
        ...

    def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
        """Return the normalized target detection in ``rgb``, or ``None`` if absent."""
        ...


def normalize_skill_slot(raw: str | None) -> str | None:
    """Map a model-emitted skill name to ``ALLOWED_FOLLOW_UP_SKILLS`` or ``None``."""
    if raw is None:
        return None
    key = str(raw).strip().replace("-", "_").replace(" ", "_").lower()
    if not key or key in ("none", "null", "walk", "stand"):
        return None
    return _NORMALIZED_SKILL_MAP.get(key)


def _strip_code_fence(text: str) -> str:
    m = _FENCE_RE.search(text)
    return m.group(1).strip() if m else text.strip()


def _valid_bbox(x1: float, y1: float, x2: float, y2: float, max_area_frac: float) -> bool:
    vals = (x1, y1, x2, y2)
    if not all(math.isfinite(v) for v in vals):
        return False
    if x1 < 0.0 or y1 < 0.0 or x2 > 1000.0 or y2 > 1000.0:
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    area_frac = ((x2 - x1) * (y2 - y1)) / 1_000_000.0
    return area_frac <= max_area_frac


def parse_bbox_or_point_json(
    text: str,
    *,
    max_area_frac: float = 0.92,
) -> PointingDetection | None:
    """Parse ``bbox_2d`` (preferred) or ``point_2d`` in ``[0, 1000]`` from VLM text.

    Rejects empty lists, NaN/Inf, out-of-range coordinates, inverted boxes, and
    degenerate full-frame boxes (``area_frac > max_area_frac``).
    """
    if isinstance(max_area_frac, bool) or not math.isfinite(float(max_area_frac)) or not (0.0 < float(max_area_frac) <= 1.0):
        raise ValueError(f"max_area_frac must be in (0, 1], got {max_area_frac!r}.")
    cleaned = _strip_code_fence(str(text))
    if not cleaned:
        return None

    best_box: tuple[float, PointingDetection] | None = None
    for m in _BBOX_RE.finditer(cleaned):
        try:
            x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        except ValueError:
            continue
        if not _valid_bbox(x1, y1, x2, y2, max_area_frac):
            continue
        area = (x2 - x1) * (y2 - y1)
        det = PointingDetection(
            u_norm=0.5 * (x1 + x2) / 1000.0,
            v_bot_norm=y2 / 1000.0,
            bbox_1000=(x1, y1, x2, y2),
        )
        if best_box is None or area > best_box[0]:
            best_box = (area, det)
    if best_box is not None:
        return best_box[1]

    for pm in _POINT_RE.finditer(cleaned):
        try:
            px, py = float(pm.group(1)), float(pm.group(2))
        except ValueError:
            continue
        if math.isfinite(px) and math.isfinite(py) and 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0:
            return PointingDetection(u_norm=px / 1000.0, v_bot_norm=py / 1000.0)
    return None


def format_parse_instruction_prompt(prompt: str, allowed_skills: Sequence[str] = ALLOWED_FOLLOW_UP_SKILLS) -> str:
    """Build the shared JSON-extraction prompt used by local and HTTP VLM grounders."""
    skills_json = json.dumps(["none", *allowed_skills])
    return (
        f"Extract the target object phrase to approach and optional follow-up skill from: "
        f"{json.dumps(str(prompt))}. Allowed skills: {skills_json}. "
        f'Reply with JSON only: {{"target": "...", "skill": "..."}}.'
    )


def format_locate_prompt(target: str) -> str:
    """Build the shared Qwen3-VL ``bbox_2d`` grounding prompt."""
    return (
        f"Locate the {json.dumps(str(target))} in the image. "
        f"Report bbox coordinates in JSON format. If not present, return []."
    )


def parse_instruction_json(text: str, *, fallback_prompt: str) -> ParsedInstruction:
    """Parse ``{"target": "...", "skill": "..."}`` JSON with safe prompt fallback."""
    cleaned = _strip_code_fence(str(text))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            raw_target = obj.get("target")
            target = (raw_target.strip() if isinstance(raw_target, str) else "") or fallback_prompt.strip()
            raw_skill = obj.get("skill")
            skill = normalize_skill_slot(str(raw_skill)) if isinstance(raw_skill, str) else None
            return ParsedInstruction(target=target, follow_up_skill=skill)
    return ParsedInstruction(target=fallback_prompt.strip(), follow_up_skill=None)


def _rot_axis(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    kx, ky, kz = axis
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    omc = 1.0 - ca
    return np.array(
        [
            [ca + kx * kx * omc, kx * ky * omc - kz * sa, kx * kz * omc + ky * sa],
            [ky * kx * omc + kz * sa, ca + ky * ky * omc, ky * kz * omc - kx * sa],
            [kz * kx * omc - ky * sa, kz * ky * omc + kx * sa, ca + kz * kz * omc],
        ],
        dtype=np.float64,
    )


def head_camera_rotation_body(head_qrel: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation ``R_body_from_cam`` for relative head joints ``(4,)``."""
    q = np.asarray(head_qrel, dtype=np.float64).reshape(4)
    rot = np.eye(3, dtype=np.float64)
    for axis, angle in zip(HEAD_JOINT_AXES, q, strict=True):
        rot = rot @ _rot_axis(axis, float(angle))
    return rot @ _R_BODY_FROM_CAM_HOME


def project_ground_contact(
    u_norm: float,
    v_bot_norm: float,
    *,
    image_hw: tuple[int, int],
    gravity: np.ndarray,
    head_qrel: np.ndarray,
    extrinsics: CameraExtrinsics | None = None,
) -> tuple[float, float] | None:
    """Intersect a normalized image ray with ``z = 0`` in the level trunk frame.

    Returns ``(distance_m, bearing_rad)`` where ``bearing_rad > 0`` means left
    (robot ``+yaw``), or ``None`` if the ray does not strike the floor safely.
    """
    ext = extrinsics if extrinsics is not None else CameraExtrinsics()
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"image_hw must be positive, got {image_hw!r}.")
    if not (math.isfinite(u_norm) and math.isfinite(v_bot_norm)):
        return None
    if not (0.0 <= u_norm <= 1.0 and 0.0 <= v_bot_norm <= 1.0):
        return None

    g = np.asarray(gravity, dtype=np.float64).reshape(3)
    if not np.isfinite(g).all():
        return None
    gnorm = float(np.linalg.norm(g))
    if gnorm < 0.5:
        return None
    up_b = -g / gnorm
    fwd_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    fwd_b = fwd_b - float(np.dot(fwd_b, up_b)) * up_b
    fnorm = float(np.linalg.norm(fwd_b))
    if fnorm < 1e-4:
        return None
    fwd_b /= fnorm
    left_b = np.cross(up_b, fwd_b)
    r_level_from_body = np.vstack([fwd_b, left_b, up_b])

    q = np.asarray(head_qrel, dtype=np.float64).reshape(4)
    if not np.isfinite(q).all():
        return None
    r_body_from_cam = head_camera_rotation_body(q)

    fy = (0.5 * float(h)) / math.tan(math.radians(0.5 * ext.fovy_deg))
    ray_c = np.array(
        [
            (float(u_norm) - 0.5) * float(w) / fy,
            -(float(v_bot_norm) - 0.5) * float(h) / fy,
            -1.0,
        ],
        dtype=np.float64,
    )
    ray_l = r_level_from_body @ r_body_from_cam @ ray_c
    if float(ray_l[2]) >= -ext.min_ray_down:
        return None

    t = ext.cam_height_m / (-float(ray_l[2]))
    ex = ext.cam_forward_m + t * float(ray_l[0])
    ey = t * float(ray_l[1])
    dist = math.hypot(ex, ey)
    if not math.isfinite(dist) or dist > ext.max_dist_m:
        return None
    return dist, math.atan2(ey, ex)


class PointingServoPolicy:
    """Stateful ``PolicyFn`` + ``ResettablePolicy`` backed by a 2D ``Grounder``."""

    def __init__(
        self,
        grounder: Grounder,
        *,
        extrinsics: CameraExtrinsics | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        stop_radius_m: float = 0.28,
        walk_vx: float = 0.28,
        kp_wz: float = 1.8,
        turn_in_place_rad: float = 0.55,
        max_wz: float = 0.85,
        walk_max_wz: float = 0.75,
        head_pitch_rad: float = DEFAULT_APPROACH_HEAD_PITCH_RAD,
        close_confirm_hits: int = 2,
        chin_slip_dist_m: float = 0.40,
        chin_slip_v_bot: float = 0.80,
        max_skill_wait_chunks: int = 10,
    ) -> None:
        self.grounder = grounder
        self.extrinsics = extrinsics if extrinsics is not None else CameraExtrinsics()
        self.chunk_size = _require_pos_int(chunk_size, "chunk_size")
        self.stop_radius_m = _require_pos_finite(stop_radius_m, "stop_radius_m")
        self.walk_vx = _require_pos_finite(walk_vx, "walk_vx")
        self.kp_wz = _require_pos_finite(kp_wz, "kp_wz")
        self.turn_in_place_rad = _require_pos_finite(turn_in_place_rad, "turn_in_place_rad")
        self.max_wz = _require_pos_finite(max_wz, "max_wz")
        self.walk_max_wz = _require_pos_finite(walk_max_wz, "walk_max_wz")
        if isinstance(head_pitch_rad, bool) or not math.isfinite(float(head_pitch_rad)):
            raise ValueError(f"head_pitch_rad must be finite, got {head_pitch_rad!r}.")
        self.head_pitch_rad = float(head_pitch_rad)
        self.close_confirm_hits = _require_pos_int(close_confirm_hits, "close_confirm_hits")
        self.chin_slip_dist_m = _require_pos_finite(chin_slip_dist_m, "chin_slip_dist_m")
        if isinstance(chin_slip_v_bot, bool) or not math.isfinite(float(chin_slip_v_bot)) or not (0.0 < float(chin_slip_v_bot) <= 1.0):
            raise ValueError(f"chin_slip_v_bot must be in (0, 1], got {chin_slip_v_bot!r}.")
        self.chin_slip_v_bot = float(chin_slip_v_bot)
        self.max_skill_wait_chunks = _require_pos_int(max_skill_wait_chunks, "max_skill_wait_chunks")

        self._parsed_cache: OrderedDict[str, ParsedInstruction] = OrderedDict()
        self._max_parsed_cache = 256
        self.reset()

    def reset(self) -> None:
        """Clear per-episode arrival and hysteresis state (keeps prompt parse cache)."""
        self._arrived = False
        self._close_streak = 0
        self._skill_started = False
        self._arrived_chunks = 0
        self._last_detection: PointingDetection | None = None
        self._last_dist_m: float | None = None
        self._last_bearing_rad: float | None = None
        self._last_v_bot: float | None = None
        self._last_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._active_prompt: str | None = None
        self._active_parsed: ParsedInstruction | None = None

    @property
    def last_detection(self) -> PointingDetection | None:
        return self._last_detection

    @property
    def last_dist_m(self) -> float | None:
        return self._last_dist_m

    @property
    def last_bearing_rad(self) -> float | None:
        return self._last_bearing_rad

    @property
    def last_parsed(self) -> ParsedInstruction | None:
        return self._active_parsed

    @property
    def is_arrived(self) -> bool:
        return self._arrived

    @property
    def skill_started(self) -> bool:
        return self._skill_started

    @property
    def close_streak(self) -> int:
        return self._close_streak

    @property
    def last_twist(self) -> tuple[float, float, float]:
        return self._last_twist

    def _chunk_for(self, cmd: VlaCommand) -> np.ndarray:
        vec = encode_command(cmd)
        return np.repeat(vec[None, :], self.chunk_size, axis=0).astype(np.float32, copy=False)

    def _get_parsed(self, prompt: str) -> ParsedInstruction:
        if prompt == self._active_prompt and self._active_parsed is not None:
            return self._active_parsed
        if self._active_prompt is not None and prompt != self._active_prompt:
            self.reset()
        parsed = self._parsed_cache.get(prompt)
        if parsed is None:
            parsed = self.grounder.parse_instruction(prompt)
            self._parsed_cache[prompt] = parsed
            while len(self._parsed_cache) > self._max_parsed_cache:
                self._parsed_cache.popitem(last=False)
        else:
            self._parsed_cache.move_to_end(prompt)
        self._active_prompt = prompt
        self._active_parsed = parsed
        return parsed

    def __call__(self, rgb: np.ndarray, state: np.ndarray, prompt: str) -> np.ndarray:
        parsed = self._get_parsed(prompt)
        return self._step_visual(rgb, state, target=parsed.target, follow_up_skill=parsed.follow_up_skill)

    def step_target(self, rgb: np.ndarray, state: np.ndarray, *, target: str) -> np.ndarray:
        """Run one visual-servo cycle for an already-parsed target phrase (e.g. from Gemini).

        Leaves follow-up skill dispatch to the caller so arbitrary skill-bank names
        outside the fixed 9-slot ``SKILL_SLOTS`` enum can be triggered on arrival.
        """
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a non-empty string.")
        clean = target.strip()
        if (
            self._active_prompt is not None
            or self._active_parsed is None
            or self._active_parsed.target != clean
            or self._active_parsed.follow_up_skill is not None
        ):
            self.reset()
            self._active_parsed = ParsedInstruction(target=clean, follow_up_skill=None)
        return self._step_visual(rgb, state, target=clean, follow_up_skill=None)

    def _step_visual(
        self,
        rgb: np.ndarray,
        state: np.ndarray,
        *,
        target: str,
        follow_up_skill: str | None,
    ) -> np.ndarray:
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        if st.shape[0] < STATE_DIM:
            raise ValueError(f"Expected state of length >= {STATE_DIM}, got {st.shape[0]}.")
        head_pose = (0.0, self.head_pitch_rad, 0.0, 0.0)
        skill_busy = bool(st[_SKILL_BUSY_IDX] > 0.5)

        if self._arrived:
            self._last_twist = (0.0, 0.0, 0.0)
            return self._chunk_for(self._step_arrived(follow_up_skill, skill_busy, head_pose))

        if skill_busy:
            self._last_twist = (0.0, 0.0, 0.0)
            return self._chunk_for(VlaCommand.for_skill("walk", head_pose=head_pose, done=0.0))

        img = np.asarray(rgb)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}.")
        det = self.grounder.locate(img, target)
        self._last_detection = det
        if det is None:
            if (
                self._last_dist_m is not None
                and self._last_v_bot is not None
                and self._last_dist_m <= self.chin_slip_dist_m
                and self._last_v_bot >= self.chin_slip_v_bot
            ):
                self._arrived = True
                self._last_dist_m = None
                self._last_bearing_rad = None
                self._last_v_bot = None
                self._last_twist = (0.0, 0.0, 0.0)
                return self._chunk_for(
                    self._step_arrived(follow_up_skill, skill_busy, head_pose)
                )
            self._close_streak = 0
            self._last_dist_m = None
            self._last_bearing_rad = None
            self._last_v_bot = None
            self._last_twist = (0.0, 0.0, 0.0)
            return self._chunk_for(VlaCommand.for_skill("walk", head_pose=head_pose, done=0.0))

        proj = project_ground_contact(
            det.u_norm,
            det.v_bot_norm,
            image_hw=(int(img.shape[0]), int(img.shape[1])),
            gravity=st[_GRAVITY_SLICE],
            head_qrel=st[_HEAD_QREL_SLICE],
            extrinsics=self.extrinsics,
        )
        if proj is None:
            self._close_streak = 0
            self._last_dist_m = None
            self._last_bearing_rad = None
            self._last_v_bot = None
            self._last_twist = (0.0, 0.0, 0.0)
            return self._chunk_for(VlaCommand.for_skill("walk", head_pose=head_pose, done=0.0))

        dist, bearing = proj
        self._last_dist_m = dist
        self._last_bearing_rad = bearing
        self._last_v_bot = det.v_bot_norm

        if dist <= self.stop_radius_m:
            self._close_streak += 1
            self._last_twist = (0.0, 0.0, 0.0)
            if self._close_streak >= self.close_confirm_hits:
                self._arrived = True
                return self._chunk_for(
                    self._step_arrived(follow_up_skill, skill_busy, head_pose)
                )
            # Pause while confirming arrival so the robot does not overshoot on the next chunk.
            return self._chunk_for(VlaCommand.for_skill("walk", head_pose=head_pose, done=0.0))

        self._close_streak = 0
        if abs(bearing) > self.turn_in_place_rad:
            wz = float(np.clip(self.kp_wz * bearing, -self.max_wz, self.max_wz))
            vx = 0.0
        else:
            wz = float(np.clip(self.kp_wz * bearing, -self.walk_max_wz, self.walk_max_wz))
            vx = self.walk_vx
        self._last_twist = (vx, 0.0, wz)
        return self._chunk_for(
            VlaCommand.for_skill("walk", twist=(vx, 0.0, wz), head_pose=head_pose, done=0.0)
        )

    def _step_arrived(
        self,
        follow_up_skill: str | None,
        skill_busy: bool,
        head_pose: tuple[float, float, float, float],
    ) -> VlaCommand:
        self._arrived_chunks += 1
        if follow_up_skill is None:
            return VlaCommand.for_skill("walk", head_pose=head_pose, done=1.0)
        if skill_busy:
            self._skill_started = True
            return VlaCommand.for_skill("walk", head_pose=head_pose, done=0.0)
        if self._skill_started or self._arrived_chunks > self.max_skill_wait_chunks:
            return VlaCommand.for_skill("walk", head_pose=head_pose, done=1.0)
        return VlaCommand.for_skill(follow_up_skill, head_pose=head_pose, done=0.0)
