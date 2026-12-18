"""Single-port ``aiohttp`` HTTP + WebSocket server for the Slice 4B live voice UI.

Wraps the existing ``BamDuckBodyServer`` (full-mesh CPU MuJoCo + mixed BAM M6 +
8x8 ToF over TCP protocol 1), ``SimRobotDaemon`` (50 Hz ONNX runner + independent
onboard ``SafetySupervisor``), and ``RelaySession`` (fail-closed REC LED,
bounded tool calls, idle & max-session caps) with:

  - ``VelocityLease``: bounded 10 Hz heartbeat (default 3 s, max 8 s) so voice
    commands like "walk forward" stride smoothly while keeping the onboard
    0.35 s ``VelocityWatchdog`` armed on stop/skill/e-stop/close/disconnect.
  - Non-blocking single-worker turn executor: backend calls (``local_intent`` or
    opt-in turn-based ``gemini_genai``) never hold the 50 Hz lock; late replies
    arriving after an e-stop, session close, reset, or backend switch are
    discarded via a monotonic epoch counter.
  - One-time binary mesh export (``GET /api/scene``, ``GET /api/mesh/{id}.bin``)
    indexed strictly by ``0 <= id < model.nmesh`` (zero filesystem path lookup,
    zero vendored CC BY-NC-SA 4.0 STL meshes in git).
  - Strict loopback-by-default security: ``Origin`` / ``Sec-Fetch-Site`` check
    on ``/ws`` (403 on mismatch), per-request CSP nonce for the importmap,
    bounded 2 MiB WS/audio payloads, and optional lazy ``/api/frame.mjpg``
    no-shadow EGL fallback.

Zero ``torch`` or ``jax`` imports (runs cleanly in ``.venv-eval``).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import concurrent.futures
import gzip
import hashlib
import io
import json
import logging
import math
import os
import secrets
import stat
import statistics
import struct
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import numpy as np
from aiohttp import WSMsgType, web

from microduck_tpu.envs import layout as L
from microduck_tpu.factory.schema import NAME_RE
from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.pipeline import PipelineTracker
from microduck_tpu.relay.protocol import DuckBodyClient, ProtocolError, TofFrame
from microduck_tpu.relay.safety import (
    MotionMode,
    Posture,
    SafetyLimits,
    SkillSpec,
)
from microduck_tpu.relay.session import (
    CloudLiveBackend,
    CloudTurn,
    DispatchRecord,
    RecLedError,
    RelaySession,
    SessionConfig,
    SimulatedRecLed,
    ToolCall,
)
from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, DaemonTick, SimRobotDaemon
from microduck_tpu.relay.telemetry import (
    TelemetryKind,
    UsageTracker,
    now_iso,
    parse_admin_emails,
    resolve_iap_user,
    summarize_events,
)
from microduck_tpu.vla.chunk_buffer import ActionChunkBuffer
from microduck_tpu.vla.contract import (
    DEFAULT_APPROACH_HEAD_PITCH_RAD,
    DEFAULT_DEADBAND_VX_MPS,
    DEFAULT_MAX_TOF_M,
    VlaActionChunk,
    VlaState,
    encode_state,
    skill_slot_for_policy,
)
from microduck_tpu.vla.pointing import Grounder, PointingServoPolicy
from microduck_tpu.vla.scenarios import (
    DEFAULT_VLA_SCENARIO_ID,
    apply_scenario_to_model,
    get_scenario,
    prop_pool_spec_hook,
    resolve_prop_pool_ids,
    scenarios_payload,
)
from microduck_tpu.vla.scene import PropShape

logger = logging.getLogger(__name__)

MAX_WS_MSG_BYTES = 3 * 1024 * 1024  # accommodates 2 MiB raw audio encoded as base64
MAX_AUDIO_BYTES = 2 * 1024 * 1024  # ~64 s of 16 kHz mono PCM16
MAX_SNAPSHOT_BYTES = 1024 * 1024  # 1 MiB JPEG snapshot
MAX_TEXT_CHARS = 1000
MAX_AUDIT_ENTRIES = 200
MESH_MAGIC = b"MDM1"
MESH_HEADER_STRUCT = struct.Struct("<4sIII")
DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"
THREEJS_VERSION = "0.170.0"
ALLOWED_VENDOR_FILES: dict[str, str] = {
    "three.module.min.js": "text/javascript; charset=utf-8",
    "OrbitControls.js": "text/javascript; charset=utf-8",
}
ALLOWED_STATIC_FILES: dict[str, str] = {
    "styles.css": "text/css; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
}
ALLOWED_FONT_SUFFIXES: dict[str, str] = {
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
}
PREVIEW_BADGE = "UNAPPROVED · SIM ONLY"
OBSTACLE_MIN_X_M = 0.25
OBSTACLE_MAX_X_M = 1.50
MAX_ACTION_QUEUE_STEPS = 8
QUEUE_SETTLE_S = 0.65
TOF_ADVANCE_HOLD_S = 0.35
_BLOCKING_TOOLS = frozenset({"set_velocity", "follow_person", "run_skill", "approach_object"})


@dataclass(frozen=True)
class _QueuedStep:
    """Single validated step waiting in ``LiveSimController``'s sequential action queue."""

    call: ToolCall
    duration_s: float | None
    label: str


def _format_tool_label(call: ToolCall) -> str:
    """Concise human-readable label for a tool call in UI captions and queue previews."""
    args = call.args if isinstance(call.args, dict) else {}
    if call.name == "run_skill":
        return str(args.get("name", "skill"))
    if call.name == "approach_object":
        tgt = str(args.get("target", "object")).strip() or "object"
        sk = args.get("follow_up_skill")
        if isinstance(sk, str) and sk.strip() and sk.strip().lower() not in ("none", "null"):
            return f"approach {tgt} + {sk.strip()}"
        return f"approach {tgt}"
    if call.name == "follow_person":
        try:
            vx = float(args.get("vx", 0.0) or 0.0)
        except (TypeError, ValueError):
            return "follow"
        return "follow (blocked)" if vx < 0.0 else "follow"
    if call.name == "set_velocity":
        try:
            vx = float(args.get("vx", 0.0) or 0.0)
            vy = float(args.get("vy", 0.0) or 0.0)
            wz = float(args.get("wz", 0.0) or 0.0)
        except (TypeError, ValueError):
            return "move"
        parts: list[str] = []
        if vx > 0.02:
            parts.append("walk forward")
        elif vx < -0.02:
            parts.append("walk back")
        if vy > 0.02:
            parts.append("strafe left")
        elif vy < -0.02:
            parts.append("strafe right")
        if wz > 0.05:
            parts.append("turn left")
        elif wz < -0.05:
            parts.append("turn right")
        return " + ".join(parts) if parts else "hold"
    if call.name == "set_head_pose":
        return "head pose"
    if call.name == "stop":
        return "stop"
    if call.name == "speak":
        return "speak"
    return call.name


def _extract_call_duration_s(call: ToolCall, fallback: float | None) -> float | None:
    """Read optional validated ``duration_s`` from a tool call, falling back to backend hint."""
    if isinstance(call.args, dict) and call.args.get("duration_s") is not None:
        raw = call.args["duration_s"]
        if not isinstance(raw, bool):
            try:
                val = float(raw)
                if math.isfinite(val) and val > 0.0:
                    return val
            except (TypeError, ValueError):
                pass
    return fallback


def default_threejs_dir(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[3]
    return root / "assets_cache" / f"threejs_{THREEJS_VERSION}"


def default_fonts_dir(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[3]
    return root / "assets_cache" / "fonts"


def is_loopback_host(host: str) -> bool:
    """Return True only for explicit IPv4/IPv6 loopback literals or ``localhost``."""
    h = host.strip().lower().strip("[]")
    return h in ("127.0.0.1", "::1", "localhost")


def _read_regular_no_symlink(path: Path, *, label: str) -> tuple[bytes, str]:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink for {label}: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"Cannot read {label} at {path}: {exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {path}")
        raw = fh.read()
    return raw, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class LoadedSkill:
    """Metadata for a skill registered in the live UI."""

    name: str
    onnx_path: Path
    spec: SkillSpec
    approved: bool
    preview_only: bool
    description: str
    source: str
    badge: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.spec.kind,
            "entry_pose": self.spec.entry_pose,
            "default_hold_s": self.spec.default_hold_s,
            "unwind_s": self.spec.unwind_s,
            "duration_s": self.spec.duration_s,
            "approved": self.approved,
            "preview_only": self.preview_only,
            "description": self.description,
            "source": self.source,
            "badge": self.badge,
        }


def _skill_spec_from_manifest(
    manifest: dict[str, Any],
    *,
    fallback_name: str,
    tof_forward_guard: bool = False,
) -> tuple[SkillSpec, str]:
    name = str(manifest.get("name") or fallback_name).strip()
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid skill name {name!r}; must match {NAME_RE.pattern}.")
    kind = str(manifest.get("kind", "perpetual"))
    if kind not in ("perpetual", "episodic"):
        raise ValueError(f"Unsupported skill kind {kind!r} for {name!r}.")
    entry_pose_raw = str(manifest.get("entry_pose", "standing"))
    if entry_pose_raw not in ("standing", "sitting"):
        raise ValueError(f"Unsupported entry_pose {entry_pose_raw!r} for {name!r}.")
    entry_pose: Posture = "standing" if entry_pose_raw == "standing" else "sitting"
    raw_unwind = manifest.get("unwind_s")
    unwind_s = 1.5 if raw_unwind is None else float(raw_unwind)
    if isinstance(raw_unwind, bool) or not math.isfinite(unwind_s) or unwind_s < 0.0:
        raise ValueError(f"Invalid unwind_s {raw_unwind!r} for {name!r}.")
    raw_dur = manifest.get("duration_s")
    duration_s: float | None = None
    if kind == "episodic":
        if raw_dur is None or isinstance(raw_dur, bool):
            raise ValueError(f"Episodic skill {name!r} requires finite positive duration_s.")
        duration_s = float(raw_dur)
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError(f"Invalid duration_s {raw_dur!r} for {name!r}.")
    desc = str(manifest.get("description") or "").strip()
    spec = SkillSpec(
        name=name,
        kind="episodic" if kind == "episodic" else "perpetual",
        entry_pose=entry_pose,
        default_hold_s=2.4,
        unwind_s=unwind_s,
        duration_s=duration_s,
        tof_forward_guard=bool(tof_forward_guard or manifest.get("tof_forward_guard") is True),
    )
    return spec, desc


def _detect_forward_skill(skill_dir: Path, *, expected_spec_sha256: str | None = None) -> bool:
    """Return True if ``trick_spec.json`` declares positive forward target velocity."""
    spec_path = skill_dir / "trick_spec.json"
    if not spec_path.exists() and not spec_path.is_symlink():
        return False
    if expected_spec_sha256 is not None:
        raw, _ = _read_regular_no_symlink(spec_path, label="trick_spec.json")
        from microduck_tpu.factory.schema import parse_trick_spec

        spec_obj = parse_trick_spec(json.loads(raw.decode("utf-8")))
        if spec_obj.sha256() != expected_spec_sha256:
            raise ValueError(f"Skill {skill_dir.name!r} trick_spec.json SHA-256 mismatch vs approval.json.")
        return spec_obj.targets.target_vx_mps > 0.05
    if spec_path.is_symlink() or not spec_path.is_file():
        return False
    try:
        raw, _ = _read_regular_no_symlink(spec_path, label="trick_spec.json")
        data = json.loads(raw.decode("utf-8"))
        targets = data.get("targets") if isinstance(data, dict) else None
        vx = targets.get("target_vx_mps", 0.0) if isinstance(targets, dict) else 0.0
        return (
            not isinstance(vx, bool)
            and isinstance(vx, (int, float))
            and math.isfinite(float(vx))
            and float(vx) > 0.05
        )
    except (OSError, TypeError, ValueError, UnicodeDecodeError):
        return False


def load_skill_bank(bank_dir: str | Path) -> list[LoadedSkill]:
    """Load strictly human-approved, SHA-256-verified skills from a promoted skill bank.

    Rejects any subdirectory lacking a valid ``approval.json`` matching
    ``factory.approval.promote_candidate`` (non-empty ``reviewer``,
    ``watched_video is True``, ``approved_utc``, and matching ``onnx_sha256`` /
    ``manifest_sha256``), or carrying an unapproved ``candidate_report.json``.
    """
    root = Path(bank_dir)
    if root.is_symlink():
        raise ValueError(f"Refusing symlink --skill-bank directory: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"--skill-bank directory does not exist: {root}")

    loaded: list[LoadedSkill] = []
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            raise ValueError(f"Refusing symlink entry in --skill-bank: {child}")
        if not child.is_dir():
            continue

        report_path = child / "candidate_report.json"
        if report_path.exists() or report_path.is_symlink():
            rep_raw, _ = _read_regular_no_symlink(report_path, label="candidate_report.json")
            rep = json.loads(rep_raw.decode("utf-8"))
            if not isinstance(rep, dict) or rep.get("status") != "approved":
                raise ValueError(
                    f"Unapproved candidate {child.name!r} in --skill-bank "
                    f"(status={rep.get('status') if isinstance(rep, dict) else None!r}). "
                    "Pass --preview-candidates to inspect unapproved skills in sim."
                )

        approval_path = child / "approval.json"
        if not approval_path.exists() or approval_path.is_symlink():
            raise ValueError(
                f"Skill {child.name!r} in --skill-bank is missing approval.json. "
                "Promote it with run_trick_factory.py approve, or pass --preview-candidates."
            )
        app_raw, _ = _read_regular_no_symlink(approval_path, label="approval.json")
        try:
            approval = json.loads(app_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed approval.json for {child.name!r}: {exc}") from exc
        if not isinstance(approval, dict):
            raise TypeError(f"approval.json for {child.name!r} must be a JSON object.")
        if "status" in approval and approval["status"] != "approved":
            raise ValueError(
                f"Skill {child.name!r} approval.status={approval['status']!r} is not 'approved'."
            )
        if "rejected_utc" in approval:
            raise ValueError(f"Skill {child.name!r} was rejected (rejected_utc present).")
        reviewer = approval.get("reviewer")
        approved_utc = approval.get("approved_utc")
        if (
            not isinstance(reviewer, str)
            or not reviewer.strip()
            or approval.get("watched_video") is not True
            or not isinstance(approved_utc, str)
            or not approved_utc.strip()
        ):
            raise ValueError(
                f"Skill {child.name!r} lacks a verified human approval record "
                "(requires non-empty reviewer, watched_video=true, approved_utc)."
            )

        onnx_path = child / "policy.onnx"
        man_path = child / "manifest.json"
        _, onnx_sha = _read_regular_no_symlink(onnx_path, label="policy.onnx")
        man_raw, man_sha = _read_regular_no_symlink(man_path, label="manifest.json")
        if approval.get("onnx_sha256") != onnx_sha:
            raise ValueError(f"Skill {child.name!r} policy.onnx SHA-256 mismatch vs approval.json.")
        if approval.get("manifest_sha256") != man_sha:
            raise ValueError(f"Skill {child.name!r} manifest.json SHA-256 mismatch vs approval.json.")

        manifest = json.loads(man_raw.decode("utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError(f"manifest.json for {child.name!r} must be a JSON object.")
        expected_spec_sha = approval.get("spec_sha256")
        spec, desc = _skill_spec_from_manifest(
            manifest,
            fallback_name=child.name,
            tof_forward_guard=_detect_forward_skill(
                child,
                expected_spec_sha256=expected_spec_sha if isinstance(expected_spec_sha, str) else None,
            ),
        )
        loaded.append(
            LoadedSkill(
                name=spec.name,
                onnx_path=onnx_path.resolve(),
                spec=spec,
                approved=True,
                preview_only=False,
                description=desc,
                source="skill_bank",
                badge="",
            )
        )
    return loaded


def load_preview_candidates(candidates_dir: str | Path) -> list[LoadedSkill]:
    """Load unapproved Trick Factory candidates for explicit sim-only preview.

    Incomplete candidate directories (missing ``policy.onnx`` or ``manifest.json``)
    are skipped with a warning. Every returned skill is marked
    ``approved=False, preview_only=True, badge="UNAPPROVED · SIM ONLY"``.
    """
    root = Path(candidates_dir)
    if root.is_symlink():
        raise ValueError(f"Refusing symlink --preview-candidates directory: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"--preview-candidates directory does not exist: {root}")

    loaded: list[LoadedSkill] = []
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_symlink():
            raise ValueError(f"Refusing symlink entry in --preview-candidates: {child}")
        if not child.is_dir():
            continue
        bundle = child / "export" if (child / "export").is_dir() else child
        if bundle.is_symlink():
            raise ValueError(f"Refusing symlink export dir in --preview-candidates: {bundle}")
        onnx_path = bundle / "policy.onnx"
        man_path = bundle / "manifest.json"
        if not onnx_path.exists() or not man_path.exists():
            logger.warning("Skipping incomplete preview candidate %r (missing policy.onnx or manifest.json).", child.name)
            continue
        _read_regular_no_symlink(onnx_path, label="policy.onnx")
        man_raw, _ = _read_regular_no_symlink(man_path, label="manifest.json")
        manifest = json.loads(man_raw.decode("utf-8"))
        if not isinstance(manifest, dict):
            raise TypeError(f"manifest.json for preview candidate {child.name!r} must be a JSON object.")
        spec, desc = _skill_spec_from_manifest(
            manifest,
            fallback_name=child.name,
            tof_forward_guard=_detect_forward_skill(child) or (
                bundle != child and _detect_forward_skill(bundle)
            ),
        )
        loaded.append(
            LoadedSkill(
                name=spec.name,
                onnx_path=onnx_path.resolve(),
                spec=spec,
                approved=False,
                preview_only=True,
                description=desc,
                source="preview_candidate",
                badge=PREVIEW_BADGE,
            )
        )
    return loaded


class VelocityLease:
    """Bounded 10 Hz velocity re-send lease that keeps the 0.35 s watchdog honest."""

    def __init__(
        self,
        *,
        default_duration_s: float = 3.0,
        max_duration_s: float = 8.0,
        heartbeat_interval_s: float = 0.1,
    ) -> None:
        if (
            not math.isfinite(default_duration_s)
            or not math.isfinite(max_duration_s)
            or not math.isfinite(heartbeat_interval_s)
            or default_duration_s <= 0.0
            or max_duration_s <= 0.0
            or heartbeat_interval_s <= 0.0
            or default_duration_s > max_duration_s
        ):
            raise ValueError("Invalid VelocityLease timing parameters.")
        self.default_duration_s = float(default_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self._active = False
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0
        self._mode: MotionMode = "manual"
        self._expires_at = 0.0
        self._last_sent = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def vx(self) -> float:
        return self._vx if self._active else 0.0

    def remaining_s(self, now: float) -> float:
        if not self._active:
            return 0.0
        return max(0.0, self._expires_at - now)

    def grant(
        self,
        vx: float,
        vy: float,
        wz: float,
        *,
        mode: Literal["manual", "follow_person"] = "manual",
        duration_s: float | None = None,
        now: float,
    ) -> bool:
        if any(isinstance(v, bool) for v in (vx, vy, wz)):
            self.clear()
            raise ValueError("VelocityLease components must be numbers, not bool.")
        fvx, fvy, fwz = float(vx), float(vy), float(wz)
        if not (math.isfinite(fvx) and math.isfinite(fvy) and math.isfinite(fwz)):
            self.clear()
            return False
        if mode not in ("manual", "follow_person"):
            self.clear()
            raise ValueError(f"Invalid motion mode: {mode!r}")
        if fvx == 0.0 and fvy == 0.0 and fwz == 0.0:
            self.clear()
            return False
        if duration_s is None:
            dur = self.default_duration_s
        elif isinstance(duration_s, bool) or not math.isfinite(float(duration_s)):
            self.clear()
            return False
        else:
            dur = float(duration_s)
        if dur <= 0.0:
            self.clear()
            return False
        dur = min(dur, self.max_duration_s)
        self._vx = fvx
        self._vy = fvy
        self._wz = fwz
        self._mode = mode
        self._expires_at = float(now) + dur
        self._last_sent = float(now)
        self._active = True
        return True

    def clear(self) -> bool:
        was = self._active
        self._active = False
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0
        self._mode = "manual"
        self._expires_at = 0.0
        self._last_sent = 0.0
        return was

    def due(self, now: float) -> tuple[float, float, float, MotionMode] | None:
        if not self._active:
            return None
        if now >= self._expires_at:
            self.clear()
            return None
        if (now - self._last_sent) + 1e-9 >= self.heartbeat_interval_s:
            self._last_sent = float(now)
            return (self._vx, self._vy, self._wz, self._mode)
        return None


def pack_mesh_binary(verts: np.ndarray, faces: np.ndarray) -> bytes:
    """Pack MuJoCo mesh vertices (float32) and triangle indices (uint32) with a 16-byte header."""
    v = np.ascontiguousarray(verts, dtype="<f4")
    f = np.ascontiguousarray(faces, dtype="<u4")
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"Expected verts shape (N, 3), got {v.shape}.")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"Expected faces shape (M, 3), got {f.shape}.")
    header = MESH_HEADER_STRUCT.pack(MESH_MAGIC, v.shape[0], f.shape[0], 0)
    return header + v.tobytes() + f.tobytes()


def build_scene_assets(model: Any) -> tuple[dict[str, Any], list[bytes], list[bytes]]:
    """Extract static visual scene metadata and packed (+ gzipped) binary meshes from ``MjModel``."""
    import mujoco

    bodies = [
        {
            "id": i,
            "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}",
            "parent": int(model.body_parentid[i]),
        }
        for i in range(int(model.nbody))
    ]

    meshes_meta: list[dict[str, Any]] = []
    raw_blobs: list[bytes] = []
    gz_blobs: list[bytes] = []
    for mid in range(int(model.nmesh)):
        va = int(model.mesh_vertadr[mid])
        vn = int(model.mesh_vertnum[mid])
        fa = int(model.mesh_faceadr[mid])
        fn = int(model.mesh_facenum[mid])
        blob = pack_mesh_binary(model.mesh_vert[va : va + vn], model.mesh_face[fa : fa + fn])
        raw_blobs.append(blob)
        gz_blobs.append(gzip.compress(blob, compresslevel=5))
        meshes_meta.append(
            {
                "id": mid,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh_{mid}",
                "nvert": vn,
                "nface": fn,
                "byte_length": len(blob),
            }
        )

    default_rgba = np.array([0.5, 0.5, 0.5, 1.0], dtype=np.float32)
    geoms: list[dict[str, Any]] = []
    obstacle_meta: dict[str, Any] | None = None
    for gid in range(int(model.ngeom)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name == "sim_obstacle":
            obstacle_meta = {
                "geom_id": gid,
                "half_size": [float(x) for x in model.geom_size[gid]],
                "rgba": [float(x) for x in model.geom_rgba[gid]],
            }
            continue
        if int(model.geom_group[gid]) not in (0, 1, 2):
            continue
        if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mesh_id = int(model.geom_dataid[gid])
        if not (0 <= mesh_id < int(model.nmesh)):
            continue
        mat_id = int(model.geom_matid[gid])
        g_rgba = np.asarray(model.geom_rgba[gid], dtype=np.float32)
        if mat_id >= 0 and np.allclose(g_rgba, default_rgba, atol=1e-4):
            rgba = [round(float(x), 4) for x in model.mat_rgba[mat_id]]
        else:
            rgba = [round(float(x), 4) for x in g_rgba]
        specular = float(model.mat_specular[mat_id]) if mat_id >= 0 else 0.35
        shininess = float(model.mat_shininess[mat_id]) if mat_id >= 0 else 0.4
        roughness = round(float(np.clip(0.82 - 0.52 * shininess, 0.22, 0.88)), 3)
        metalness = round(float(np.clip((specular - 0.65) * 0.6, 0.0, 0.35)), 3)
        geoms.append(
            {
                "id": gid,
                "name": name or f"geom_{gid}",
                "body": int(model.geom_bodyid[gid]),
                "mesh": mesh_id,
                "pos": [float(x) for x in model.geom_pos[gid]],
                "quat": [float(x) for x in model.geom_quat[gid]],  # MuJoCo (w, x, y, z)
                "rgba": rgba,
                "roughness": roughness,
                "metalness": metalness,
            }
        )

    tof_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, L.TOF_SITE))
    tof_site = None
    if tof_site_id >= 0:
        tof_site = {
            "body": int(model.site_bodyid[tof_site_id]),
            "pos": [float(x) for x in model.site_pos[tof_site_id]],
        }

    scene = {
        "nbody": int(model.nbody),
        "nmesh": int(model.nmesh),
        "bodies": bodies,
        "meshes": meshes_meta,
        "geoms": geoms,
        "obstacle_geom": obstacle_meta,
        "tof_site": tof_site,
        "up_axis": "Z",
    }
    return scene, raw_blobs, gz_blobs


def _tilt_deg_from_gravity(gravity: np.ndarray) -> float:
    g = np.asarray(gravity, dtype=np.float64)
    n = float(np.linalg.norm(g))
    if n < 1e-6 or not np.isfinite(n):
        return 0.0
    cos_t = float(np.clip(-g[2] / n, -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _format_tof(tof: TofFrame | None) -> dict[str, Any] | None:
    if tof is None:
        return None
    return {
        "rows": tof.rows,
        "cols": tof.cols,
        "distance_mm": tof.distance_mm.reshape(-1).tolist(),
        "status": tof.status.reshape(-1).tolist(),
    }


def _describe_backend(name: str) -> dict[str, Any]:
    if name == "local_intent":
        return {
            "id": "local_intent",
            "label": "Local Intent",
            "detail": "Deterministic local rule router (not a cloud LLM). Browser mic uses Web Speech API (vendor-hosted STT in Chrome, not offline).",
            "supports_audio_pcm": False,
            "supports_video": False,
            "is_cloud_llm": False,
        }
    if name == "gemini_genai":
        return {
            "id": "gemini_genai",
            "label": "Gemini",
            "detail": "Turn-based Gemini chat with tool calls (not full-duplex Live WebSocket). Supports text, WAV audio, and optional viewport snapshot.",
            "supports_audio_pcm": True,
            "supports_video": True,
            "is_cloud_llm": True,
        }
    if name == "gemini_vla":
        return {
            "id": "gemini_vla",
            "label": "Gemini + VLA",
            "detail": "Gemini chooses the goal and calls approach_object; a remote TPU v6e Vision-Language-Action model steers Microduck closed-loop from the head camera, then runs any follow-up skill.",
            "supports_audio_pcm": True,
            "supports_video": True,
            "is_cloud_llm": True,
            "uses_vla": True,
        }
    return {
        "id": name,
        "label": name,
        "detail": "Custom relay backend.",
        "supports_audio_pcm": True,
        "supports_video": True,
        "is_cloud_llm": False,
    }


class _LazyMjpegRenderer:
    """Single-thread lazy EGL renderer for the optional ``/api/frame.mjpg`` fallback."""

    def __init__(
        self,
        body: BamDuckBodyServer,
        *,
        width: int = 960,
        height: int = 600,
        min_interval_s: float | None = None,
    ) -> None:
        self._body = body
        self._width = width
        self._height = height
        if min_interval_s is None:
            is_osmesa = os.environ.get("MUJOCO_GL", "").strip().lower() == "osmesa"
            self._min_interval_s = 0.06 if is_osmesa else 0.02
        else:
            self._min_interval_s = max(0.0, float(min_interval_s))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mduck-egl")
        self._renderer: Any = None
        self._cam: Any = None
        self._opt: Any = None
        self._head_renderer: Any = None
        self._head_size: tuple[int, int] = (320, 256)
        self._cam_preset: str = "follow"
        self._has_props: bool = False
        self._state_lock = threading.Lock()
        self._last_jpeg: tuple[float, bytes] | None = None
        self._inflight_jpeg: concurrent.futures.Future[bytes] | None = None
        self._closed = False

    def set_camera_preset(self, mode: str) -> None:
        if mode in ("follow", "front", "side"):
            with self._state_lock:
                if self._cam_preset != mode:
                    self._cam_preset = mode
                    self._last_jpeg = None

    def set_has_props(self, has_props: bool) -> None:
        with self._state_lock:
            val = bool(has_props)
            if self._has_props != val:
                self._has_props = val
                self._last_jpeg = None

    def _render_once(self) -> bytes:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("MJPEG renderer is closed.")
        import mujoco
        from PIL import Image

        if self._renderer is None:
            with self._body.lock:
                self._body.model.vis.global_.offwidth = max(int(self._body.model.vis.global_.offwidth), self._width)
                self._body.model.vis.global_.offheight = max(int(self._body.model.vis.global_.offheight), self._height)
                self._body.model.vis.quality.offsamples = 0
                self._renderer = mujoco.Renderer(self._body.model, height=self._height, width=self._width)
                self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self._cam = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self._cam)
            self._cam.distance = 0.85
            self._cam.elevation = -20.0
            self._cam.azimuth = 128.0
            self._opt = mujoco.MjvOption()
            self._opt.geomgroup[3] = 0
            self._opt.geomgroup[4] = 0
            self._opt.geomgroup[5] = 0

        with self._state_lock:
            if self._closed:
                raise RuntimeError("MJPEG renderer is closed.")
            preset = self._cam_preset
            has_props = self._has_props
        with self._body.lock:
            tx = float(self._body.data.qpos[0])
            ty = float(self._body.data.qpos[1])
            if preset == "front":
                self._cam.distance = 0.78
                self._cam.elevation = -14.0
                self._cam.azimuth = 176.0
                self._cam.lookat[:] = [tx, ty, 0.13]
            elif preset == "side":
                self._cam.distance = 0.94
                self._cam.elevation = -12.0
                self._cam.azimuth = 90.0
                self._cam.lookat[:] = [tx + 0.18, ty, 0.13]
            elif has_props:
                self._cam.distance = 2.15
                self._cam.elevation = -24.0
                self._cam.azimuth = 122.0
                self._cam.lookat[:] = [tx + 0.60, ty, -0.04]
            else:
                self._cam.distance = 0.92
                self._cam.elevation = -22.0
                self._cam.azimuth = 128.0
                self._cam.lookat[:] = [tx + 0.14, ty, 0.13]
            self._renderer.update_scene(self._body.data, camera=self._cam, scene_option=self._opt)
        rgb = self._renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=80)
        return buf.getvalue()

    def _render_head_cam_once(self, width: int = 320, height: int = 256) -> tuple[np.ndarray, bytes]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("EGL renderer is closed.")
        import mujoco
        from PIL import Image

        if self._head_renderer is None or self._head_size != (width, height):
            if self._head_renderer is not None:
                try:
                    self._head_renderer.close()
                except Exception:
                    pass
                self._head_renderer = None
            with self._body.lock:
                self._body.model.vis.global_.offwidth = max(int(self._body.model.vis.global_.offwidth), width)
                self._body.model.vis.global_.offheight = max(int(self._body.model.vis.global_.offheight), height)
                self._body.model.vis.quality.offsamples = 0
                self._head_renderer = mujoco.Renderer(self._body.model, height=height, width=width)
                self._head_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                self._head_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self._head_size = (width, height)
            if self._opt is None:
                self._opt = mujoco.MjvOption()
                self._opt.geomgroup[3] = 0
                self._opt.geomgroup[4] = 0
                self._opt.geomgroup[5] = 0

        with self._body.lock:
            self._head_renderer.update_scene(
                self._body.data, camera="head_camera", scene_option=self._opt
            )
        rgb = np.asarray(self._head_renderer.render(), dtype=np.uint8).copy()
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=82)
        return rgb, buf.getvalue()

    def render_head_cam_sync(
        self, width: int = 320, height: int = 256, *, timeout_s: float = 5.0
    ) -> tuple[np.ndarray, bytes]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("EGL renderer is closed.")
            fut = self._executor.submit(self._render_head_cam_once, width, height)
        return fut.result(timeout=timeout_s)

    async def render_head_cam_jpeg(self, width: int = 320, height: int = 256) -> bytes:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("EGL renderer is closed.")
            fut = self._executor.submit(self._render_head_cam_once, width, height)
        _, jpg = await asyncio.wrap_future(fut)
        return jpg

    async def render_jpeg(self) -> bytes:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("MJPEG renderer is closed.")
            now = time.monotonic()
            if (
                self._min_interval_s > 0.0
                and self._last_jpeg is not None
                and (now - self._last_jpeg[0]) < self._min_interval_s
            ):
                return self._last_jpeg[1]
            fut = self._inflight_jpeg
            if fut is None or fut.done():
                fut = self._executor.submit(self._render_once)
                self._inflight_jpeg = fut
        data = await asyncio.wrap_future(fut)
        with self._state_lock:
            self._last_jpeg = (time.monotonic(), data)
            if self._inflight_jpeg is fut:
                self._inflight_jpeg = None
        return data

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True

            def _cleanup() -> None:
                for attr in ("_renderer", "_head_renderer"):
                    rnd = getattr(self, attr, None)
                    if rnd is not None:
                        try:
                            rnd.close()
                        except Exception:
                            logger.debug("Ignoring error closing EGL renderer.", exc_info=True)
                        setattr(self, attr, None)

            try:
                cleanup_fut = self._executor.submit(_cleanup)
            except RuntimeError:
                cleanup_fut = None
        if cleanup_fut is not None:
            try:
                cleanup_fut.result(timeout=5.0)
            except Exception:
                logger.debug("Ignoring error waiting on EGL renderer cleanup.", exc_info=True)
        self._executor.shutdown(wait=False)


class LiveSimController:
    """Real-time 50 Hz simulation controller coordinating physics, safety, and async voice turns."""

    def __init__(
        self,
        *,
        walk_onnx: str | Path,
        skills: list[LoadedSkill] | None = None,
        backends: Mapping[str, CloudLiveBackend] | None = None,
        active_backend: str = "local_intent",
        variant: str = "groundcontact",
        assets_dir: str | Path | None = None,
        obstacle_x_m: float | None = 0.58,
        obstacle_half_size: tuple[float, float, float] | None = (0.055, 0.065, 0.105),
        limits: SafetyLimits | None = None,
        session_config: SessionConfig | None = None,
        ctrl_dt: float = 0.02,
        stream_hz: float = 30.0,
        client_heartbeat_timeout_s: float = 1.0,
        seed: int = 0,
        enable_mjpeg: bool = True,
        robot_label: str = "Microduck-01",
        default_renderer: str = "webgl",
        clock: Callable[[], float] = time.monotonic,
        vla_grounder: Grounder | None = None,
        vla_model_label: str = "",
        vla_chunk_ttl_s: float = 0.35,
        vla_max_cycles: int = 80,
        initial_scenario: str | None = None,
    ) -> None:
        if (
            isinstance(vla_chunk_ttl_s, bool)
            or not math.isfinite(float(vla_chunk_ttl_s))
            or not (0.0 < float(vla_chunk_ttl_s) <= 0.35)
        ):
            raise ValueError(f"vla_chunk_ttl_s must be in (0, 0.35], got {vla_chunk_ttl_s!r}.")
        if isinstance(vla_max_cycles, bool) or not isinstance(vla_max_cycles, int) or vla_max_cycles < 1:
            raise ValueError(f"vla_max_cycles must be an int >= 1, got {vla_max_cycles!r}.")
        self._clock = clock
        self.ctrl_dt = float(ctrl_dt)
        self.stream_hz = max(1.0, min(50.0, float(stream_hz)))
        self.client_heartbeat_timeout_s = float(client_heartbeat_timeout_s)
        self.robot_label = robot_label
        self.default_renderer = default_renderer if default_renderer in ("webgl", "mjpeg") else "webgl"
        self.limits = limits or SafetyLimits()
        self.session_config = session_config or SessionConfig()
        self._initial_obstacle_x = obstacle_x_m
        self._mjpeg_enabled = bool(enable_mjpeg)
        self._vla_grounder = vla_grounder
        self._vla_model_label = str(vla_model_label or "").strip()
        self._vla_chunk_ttl_s = float(vla_chunk_ttl_s)
        self._vla_max_cycles = int(vla_max_cycles)

        self.loaded_skills: list[LoadedSkill] = list(skills or [])
        policies: dict[str, str | Path] = {"walk": Path(walk_onnx)}
        skill_specs: dict[str, SkillSpec] = {}
        for sk in self.loaded_skills:
            if sk.name == "walk":
                raise ValueError("Skill name 'walk' conflicts with the base walking policy.")
            if sk.name in policies:
                raise ValueError(f"Duplicate skill name: {sk.name!r}")
            policies[sk.name] = sk.onnx_path
            skill_specs[sk.name] = sk.spec

        if backends is None:
            self._backends: dict[str, CloudLiveBackend] = {"local_intent": LocalIntentBackend()}
        else:
            self._backends = dict(backends)
        if not self._backends:
            raise ValueError("At least one backend must be provided.")
        if active_backend not in self._backends:
            raise ValueError(
                f"active_backend {active_backend!r} not in configured backends {sorted(self._backends)}."
            )
        self._active_backend_id = active_backend

        need_egl = self._mjpeg_enabled or self._vla_grounder is not None
        init_sc = None
        if self._vla_grounder is not None:
            init_sc_id = initial_scenario or (
                DEFAULT_VLA_SCENARIO_ID if self._active_backend_id == "gemini_vla" else "open_stage"
            )
            init_sc = get_scenario(init_sc_id)
        body_kwargs: dict[str, Any] = {
            "host": "127.0.0.1",
            "port": 0,
            "variant": variant,
            "assets_dir": assets_dir,
            "obstacle_x_m": obstacle_x_m,
            "enable_obstacle_geom": True,
            "step_on_write": True,
            "seed": seed,
            "offscreen_size": (960, 600) if need_egl else None,
        }
        if self._vla_grounder is not None:
            body_kwargs["spec_hook"] = prop_pool_spec_hook
        if obstacle_half_size is not None:
            body_kwargs["obstacle_half_size"] = obstacle_half_size
        self.body = BamDuckBodyServer(**body_kwargs)
        self._prop_pool_ids: dict[PropShape, tuple[int, ...]] = {}
        try:
            if self._vla_grounder is not None:
                self._prop_pool_ids = resolve_prop_pool_ids(self.body.model)
            self.scene_meta, self.mesh_blobs, self.mesh_gz_blobs = build_scene_assets(self.body.model)
            self.client = DuckBodyClient(self.body.host, self.body.port, timeout_s=2.0)
            self.daemon = SimRobotDaemon(
                self.client,
                policies,
                base_policy="walk",
                skills=skill_specs,
                limits=self.limits,
                ctrl_dt=self.ctrl_dt,
                clock=self._clock,
                tof_fail_closed=True,
            )
        except BaseException:
            self.body.close()
            raise
        self.rec_led = SimulatedRecLed()
        self.session = self._make_session(self._active_backend_id)
        self.lease = VelocityLease()
        self._egl: _LazyMjpegRenderer | None = _LazyMjpegRenderer(self.body) if need_egl else None
        self.mjpeg: _LazyMjpegRenderer | None = self._egl if self._mjpeg_enabled else None

        self._lock = threading.RLock()
        self._epoch = 0
        self._seq = 0
        self._audit_seq = 0
        self._audit: deque[dict[str, Any]] = deque(maxlen=MAX_AUDIT_ENTRIES)
        self._latest_state: dict[str, Any] | None = None
        self._last_summary: str = "Ready — press Push to Talk or type a command"
        self._last_error: str = ""
        self._turn_busy = False
        self._client_ids: set[int] = set()
        self._last_client_hb: float = self._clock()
        self._prev_tof_band: str = "clear"
        self._prev_skill_key: tuple[str, str] = ("walk", "idle")
        self._action_queue: deque[_QueuedStep] = deque()
        self._queue_settle_until: float = 0.0
        self._queue_tof_stop_since: float | None = None
        self._queue_active_input: str = ""
        self._tick_times: deque[float] = deque(maxlen=60)
        self._measured_hz: float = 50.0
        self._last_reset_by: str = ""

        self._event_listeners: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
        self._turn_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mduck-turn"
        )
        self._vla_executor: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mduck-vla")
            if self._vla_grounder is not None
            else None
        )
        self._pipeline = PipelineTracker(self._active_backend_id)
        self._active_pipeline_trace_id: int = self._pipeline.trace_id
        self._active_scenario_id: str | None = None
        self._scene_props: list[dict[str, Any]] = []
        self._scene_props_seq: int = 0
        self._vla_buffer = ActionChunkBuffer(
            max_ttl_s=self._vla_chunk_ttl_s,
            confirm_chunks=1,
            clock=self._clock,
        )
        self._vla_active: bool = False
        self._vla_run_id: int = 0
        self._vla_cancel_event = threading.Event()
        self._vla_overlay: dict[str, Any] = self._empty_vla_overlay()
        self._latest_head_cam_jpeg: bytes | None = None
        self._head_cam_seq: int = 0
        self._head_cam_inflight: dict[tuple[int, int], asyncio.Future[bytes | None]] = {}
        self._telemetry: UsageTracker | None = None
        self._current_actor: str | None = None
        self._last_daemon_tick: DaemonTick | None = None
        self._home_pose = np.asarray(L.HOME_POSE, dtype=np.float32)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False
        self._closed = False

        try:
            if self._vla_grounder is not None and init_sc is not None:
                with self.body.lock:
                    self._scene_props = apply_scenario_to_model(
                        self.body.model, self.body.data, self._prop_pool_ids, init_sc.props
                    )
                self._active_scenario_id = init_sc.id
                if self._egl is not None:
                    self._egl.set_has_props(bool(self._scene_props))
                self._scene_props_seq += 1
                self._head_cam_seq += 1
                self._vla_overlay["head_cam_seq"] = self._head_cam_seq
                if init_sc.hide_obstacle and (
                    initial_scenario is not None or self._active_backend_id == "gemini_vla"
                ):
                    self.body.set_obstacle(None)
        except BaseException:
            self.close()
            raise

        self._record_audit("info", "Status: holding position (session closed, REC LED off)")

    @staticmethod
    def _empty_vla_overlay() -> dict[str, Any]:
        return {
            "status": "idle",
            "target": "",
            "follow_up_skill": None,
            "cycle": 0,
            "bbox_1000": None,
            "dist_m": None,
            "bearing_deg": None,
            "latency_ms": None,
            "head_cam_seq": 0,
        }

    def _make_session(self, backend_id: str) -> RelaySession:
        enable_vla = backend_id == "gemini_vla" and self._vla_grounder is not None
        return RelaySession(
            backend=self._backends[backend_id],
            supervisor=self.daemon.supervisor,
            rec_led=self.rec_led,
            config=self.session_config,
            clock=self._clock,
            enable_vla=enable_vla,
            on_approach_object=self._start_vla_approach if enable_vla else None,
        )

    # ---- Lifecycle ----

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("LiveSimController is already closed.")
        if self._started:
            return
        self.body.start()
        try:
            self.client.connect()
            self.daemon.enable(kp=200)
            self._step_once()
        except BaseException:
            self.close()
            raise
        self._started = True
        self._thread = threading.Thread(target=self._loop, name="mduck-50hz", daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        with self._lock:
            self._epoch += 1
            self._cancel_vla("server_shutdown")
            self.lease.clear()
            self._clear_queue()
            try:
                self.session.close("server_shutdown")
            except Exception:
                logger.exception("Error closing RelaySession during shutdown.")
        self._turn_executor.shutdown(wait=False, cancel_futures=True)
        if self._vla_executor is not None:
            self._vla_executor.shutdown(wait=False, cancel_futures=True)
        if self.mjpeg is not None:
            self.mjpeg.close()
        if self._egl is not None and self._egl is not self.mjpeg:
            self._egl.close()
        try:
            self.daemon.disable()
        except (OSError, ProtocolError):
            pass
        self.client.close()
        self.body.close()

    # ---- Event & client bookkeeping ----

    def register_client(
        self,
        client_id: int,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[dict[str, Any]],
    ) -> None:
        with self._lock:
            self._client_ids.add(client_id)
            self._last_client_hb = self._clock()
            self._event_listeners.append((loop, queue))

    def unregister_client(self, client_id: int, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._client_ids.discard(client_id)
            self._event_listeners = [(lp, q) for (lp, q) in self._event_listeners if q is not queue]
            if not self._client_ids:
                self._cancel_vla("last browser disconnected", mark_pipeline="idle")
                if self.lease.clear():
                    self._record_audit("safety", "Velocity lease cleared (last browser disconnected)")
                self._clear_queue("last browser disconnected")

    def note_heartbeat(self) -> None:
        with self._lock:
            self._last_client_hb = self._clock()

    def _emit_event(self, payload: dict[str, Any]) -> None:
        # Caller holds self._lock.
        for loop, queue in list(self._event_listeners):
            def _put(q: asyncio.Queue[dict[str, Any]] = queue, p: dict[str, Any] = payload) -> None:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(p)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass

    def _clear_queue(self, reason: str | None = None) -> int:
        """Clear pending queued choreography steps (caller holds ``self._lock``)."""
        had = len(self._action_queue)
        self._action_queue.clear()
        self._queue_settle_until = 0.0
        self._queue_tof_stop_since = None
        if had > 0:
            self._queue_active_input = ""
            if reason:
                self._record_audit("info", f"Action queue cleared ({had} pending: {reason})")
        return had

    def set_telemetry(self, tracker: UsageTracker | None) -> None:
        with self._lock:
            self._telemetry = tracker

    def note_actor(self, actor: str | None) -> None:
        with self._lock:
            self._current_actor = actor

    def _record_telemetry(
        self,
        kind: TelemetryKind,
        text: str = "",
        meta: dict[str, Any] | None = None,
        *,
        user: str | None = None,
    ) -> None:
        tracker = self._telemetry
        if tracker is None:
            return
        tracker.record(user=user, kind=kind, text=text, meta=meta)

    def _record_audit(self, level: str, message: str, *, detail: dict[str, Any] | None = None) -> dict[str, Any]:
        # Caller holds self._lock.
        self._audit_seq += 1
        entry: dict[str, Any] = {
            "id": self._audit_seq,
            "ts": round(time.time(), 3),
            "level": level,  # info | ok | warn | block | safety
            "message": message,
        }
        if detail:
            entry["detail"] = detail
        self._audit.append(entry)
        self._emit_event({"type": "audit", "entry": entry})
        return entry

    def get_audit_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._audit)

    def get_latest_state(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest_state

    def get_config_payload(self) -> dict[str, Any]:
        with self._lock:
            snap = self.body.snapshot_state()
            return {
                "robot_label": self.robot_label,
                "default_renderer": self.default_renderer,
                "mjpeg_available": self.mjpeg is not None,
                "active_backend": self._active_backend_id,
                "backends": [_describe_backend(k) for k in self._backends],
                "gemini_configured": "gemini_genai" in self._backends,
                "vla_configured": "gemini_vla" in self._backends and self._vla_grounder is not None,
                "vla_model": self._vla_model_label,
                "scenarios": scenarios_payload() if self._vla_grounder is not None else [],
                "active_scenario": self._active_scenario_id,
                "scene_props": list(self._scene_props),
                "pipeline": self._pipeline.snapshot(),
                "skills": [
                    {
                        "name": "walk",
                        "kind": "perpetual",
                        "entry_pose": "standing",
                        "default_hold_s": 0.0,
                        "unwind_s": 0.0,
                        "duration_s": None,
                        "approved": True,
                        "preview_only": False,
                        "description": "Omnidirectional walking and standing base policy.",
                        "source": "base",
                        "badge": "",
                    },
                    *[sk.to_dict() for sk in self.loaded_skills],
                ],
                "limits": {
                    "max_vx": self.limits.max_vx,
                    "min_vx": self.limits.min_vx,
                    "max_vy": self.limits.max_vy,
                    "max_wz": self.limits.max_wz,
                    "watchdog_timeout_s": self.limits.watchdog_timeout_s,
                    "tof_stop_mm": self.limits.tof_stop_mm,
                    "tof_slow_mm": self.limits.tof_slow_mm,
                    "tof_min_valid_mm": self.limits.tof_min_valid_mm,
                    "idle_timeout_s": self.session_config.idle_timeout_s,
                    "max_session_s": self.session_config.max_session_s,
                    "obstacle_min_x_m": OBSTACLE_MIN_X_M,
                    "obstacle_max_x_m": OBSTACLE_MAX_X_M,
                    "lease_default_s": self.lease.default_duration_s,
                    "lease_max_s": self.lease.max_duration_s,
                    "max_queue_steps": MAX_ACTION_QUEUE_STEPS,
                },
                "obstacle": {
                    "enabled": snap["obstacle_x_m"] is not None,
                    "x_m": snap["obstacle_x_m"] if snap["obstacle_x_m"] is not None else 0.58,
                },
                "led_fault": self.rec_led.fail_on_enable,
                "wake_phrases": list(self.session_config.wake_phrases),
                "last_summary": self._last_summary,
                "audit": list(self._audit),
            }

    # ---- 50 Hz loop ----

    def _loop(self) -> None:
        next_t = self._clock()
        while not self._stop_event.is_set():
            try:
                self._step_once()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                logger.exception("50 Hz loop tick error")
                with self._lock:
                    self._last_error = str(exc)
            next_t += self.ctrl_dt
            now = self._clock()
            sleep_s = next_t - now
            if sleep_s > 0.0:
                self._stop_event.wait(sleep_s)
            elif sleep_s < -5.0 * self.ctrl_dt:
                next_t = now

    def _step_once(self) -> None:
        now = self._clock()
        with self._lock:
            self._tick_times.append(now)
            if len(self._tick_times) >= 2:
                span = self._tick_times[-1] - self._tick_times[0]
                if span > 1e-6:
                    self._measured_hz = (len(self._tick_times) - 1) / span

            # Client heartbeat guard: if no browser heartbeat for > timeout, clear lease
            # and pending action queue so the onboard 0.35 s VelocityWatchdog stops the robot.
            if (self.lease.active or self._action_queue or self._vla_active) and (
                not self._client_ids
                or (now - self._last_client_hb) > self.client_heartbeat_timeout_s
            ):
                if self._vla_active:
                    self._cancel_vla("browser heartbeat expired", mark_pipeline="blocked")
                if self.lease.clear():
                    self._record_audit("safety", "Velocity lease cleared (browser heartbeat expired)")
                self._clear_queue("browser heartbeat expired")

            close_reason = self.session.poll_timeouts()
            if close_reason is not None:
                self._handle_session_closed(close_reason)

            was_lease_active = self.lease.active
            was_busy = was_lease_active or self._vla_active or self.daemon.supervisor.skills.is_busy
            due = self.lease.due(now)
            if due is not None:
                if (
                    self.session.is_open
                    and not self.daemon.supervisor.estop.engaged
                    and not self.daemon.supervisor.skills.is_busy
                ):
                    vx, vy, wz, mode = due
                    self.daemon.supervisor.submit_velocity(vx, vy, wz, mode=mode)
                else:
                    self.lease.clear()
            elif (
                was_lease_active
                and not self.lease.active
                and not self.daemon.supervisor.estop.engaged
                and not self.daemon.supervisor.skills.is_busy
            ):
                # Lease expired naturally: actively command zero twist so the
                # robot ramps smoothly to a two-foot standstill immediately
                # rather than coasting until VelocityWatchdog trips.
                self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="manual")
                if (
                    self._pipeline.stage_status("policy") == "running"
                    and not self._action_queue
                    and not self._vla_active
                ):
                    ps = self._pipeline.update(
                        self._active_pipeline_trace_id, "policy", "done", detail="walk · hold"
                    )
                    if ps is not None:
                        self._emit_event(ps)
            elif (
                self._vla_active
                and self.session.is_open
                and not self.daemon.supervisor.estop.engaged
                and not self.daemon.supervisor.skills.is_busy
                and self._last_daemon_tick is not None
            ):
                self._vla_buffer.apply_to_supervisor(
                    self.daemon.supervisor,
                    posture=self.daemon.last_posture,
                    mode="vla_approach",
                )

            tick = self.daemon.tick()
            self._last_daemon_tick = tick
            if tick.command.estop:
                # Let the robot go limp under gravity while torque is cut.
                self.body.step_physics(4)
            snap = self.body.snapshot_state()

            # Compute live ToF clearance & band ONLY during upright standing outside active skills
            # (suppresses floor hits during bowing skills, falls, and E-STOP collapses) with 15 mm hysteresis.
            tof_min_mm = tick.command.tof_min_mm
            if tof_min_mm is None:
                _, tof_min_mm, _ = self.daemon.supervisor.tof_guard.forward_scale()

            tof_active_context = (
                not tick.command.estop
                and tick.posture == "standing"
                and (
                    tick.command.skill_phase == "idle"
                    or any(r.startswith("tof_stop") for r in tick.command.reasons)
                )
            )
            tof_band = "clear"
            if tof_active_context:
                for r in tick.command.reasons:
                    if r.startswith("tof_stop"):
                        tof_band = "stop"
                    elif r.startswith("tof_slow") and tof_band != "stop":
                        tof_band = "slow"
                if tof_band == "clear" and tof_min_mm is not None:
                    stop_hi = self.limits.tof_stop_mm + (15 if self._prev_tof_band == "stop" else 0)
                    slow_hi = self.limits.tof_slow_mm + (15 if self._prev_tof_band in ("stop", "slow") else 0)
                    if tof_min_mm <= stop_hi:
                        tof_band = "stop"
                    elif tof_min_mm < slow_hi:
                        tof_band = "slow"
                if tof_band != self._prev_tof_band:
                    if tof_band == "stop":
                        self._record_audit("block", f"ToF STOP triggered ({tof_min_mm} mm)")
                        self._last_summary = f"ToF STOP ({tof_min_mm} mm) — forward motion halted"
                    elif tof_band == "slow":
                        self._record_audit("warn", f"ToF SLOW zone ({tof_min_mm} mm)")
                    self._prev_tof_band = tof_band
            else:
                self._prev_tof_band = "clear"

            # Advance sequential action queue (fail-closed on E-STOP/fall/session close).
            is_busy = self.lease.active or self._vla_active or self.daemon.supervisor.skills.is_busy
            if was_busy and not is_busy and self._action_queue:
                self._queue_settle_until = max(self._queue_settle_until, now + QUEUE_SETTLE_S)
            self._advance_action_queue(now=now, posture=tick.posture, tof_band=tof_band)

            sk_key = (tick.command.policy, tick.command.skill_phase)
            if sk_key != self._prev_skill_key:
                if sk_key[1] == "hold":
                    self._record_audit("ok", f"Skill active: {sk_key[0]} (hold)")
                elif sk_key[1] == "unwind":
                    self._record_audit("info", f"Skill unwinding: {sk_key[0]}")
                elif self._prev_skill_key[1] != "idle":
                    prev_sk = self._prev_skill_key[0]
                    self._record_audit("info", f"Returned to {sk_key[0]}")
                    if (
                        self._pipeline.stage_status("policy") == "running"
                        and not self._vla_active
                        and not self._action_queue
                    ):
                        ps = self._pipeline.update(
                            self._active_pipeline_trace_id, "policy", "done", detail=f"{prev_sk} · done"
                        )
                        if ps is not None:
                            self._emit_event(ps)
                self._prev_skill_key = sk_key

            elapsed_s = self.session.elapsed_s

            # Compact pose arrays (rounded to 4 decimals = 0.1 mm / 0.1 mrad).
            xpos = np.round(snap["xpos"], 4).reshape(-1).tolist()
            xquat = np.round(snap["xquat"], 5).reshape(-1).tolist()
            tilt_deg = _tilt_deg_from_gravity(tick.sensor.gravity)
            body_vx = float(snap.get("body_vx", 0.0))
            body_wz = float(snap.get("body_wz", 0.0))
            mg_peak_a = float(snap.get("mg_peak_a", 0.0))

            self._seq += 1
            self._latest_state = {
                "type": "state",
                "seq": self._seq,
                "sim_time": round(float(snap["time"]), 3),
                "hz": round(self._measured_hz, 1),
                "posture": tick.posture,
                "policy": tick.command.policy,
                "skill_phase": tick.command.skill_phase,
                "cmd_twist": [round(float(x), 3) for x in tick.command.twist],
                "vx": round(body_vx, 3),
                "wz": round(body_wz, 3),
                "tilt_deg": round(tilt_deg, 1),
                "mg_peak_a": round(mg_peak_a, 2),
                "mouth_cmd": round(float(tick.command.mouth_cmd), 3),
                "estop": tick.command.estop,
                "estop_reason": self.daemon.supervisor.estop.reason,
                "last_reset_by": self._last_reset_by,
                "watchdog_tripped": tick.command.watchdog_tripped,
                "reasons": list(tick.command.reasons),
                "tof_min_mm": tof_min_mm,
                "tof_band": tof_band,
                "tof": _format_tof(self.daemon.last_tof),
                "obstacle_x_m": snap["obstacle_x_m"],
                "obstacle_y_m": snap.get("obstacle_y_m", 0.0),
                "tof_origin": [round(float(x), 4) for x in snap["tof_origin"]],
                "rec_active": bool(self.rec_led.active),
                "led_fault": bool(self.rec_led.fail_on_enable),
                "session_open": bool(self.session.is_open),
                "session_elapsed_s": round(elapsed_s, 1),
                "session_max_s": self.session_config.max_session_s,
                "session_reason": self.session.close_reason,
                "backend": self._active_backend_id,
                "turn_busy": self._turn_busy,
                "lease_remaining_s": round(self.lease.remaining_s(now), 2),
                "queue_remaining": len(self._action_queue),
                "queue_steps": [s.label for s in self._action_queue],
                "last_summary": self._last_summary,
                "active_scenario": self._active_scenario_id,
                "scene_props_seq": self._scene_props_seq,
                "vla_active": self._vla_active,
                "vla_overlay": dict(self._vla_overlay) if self._vla_grounder is not None else None,
                "xpos": xpos,
                "xquat": xquat,
            }

    def _advance_action_queue(self, *, now: float, posture: Posture, tof_band: str) -> None:
        """Advance pending choreography steps one at a time through ``SafetySupervisor`` (caller holds ``self._lock``)."""
        if not self._action_queue:
            self._queue_tof_stop_since = None
            return

        if self.daemon.supervisor.estop.engaged or not self.session.is_open:
            self._clear_queue("session inactive or estop")
            return
        if posture != "standing":
            self._clear_queue(f"posture={posture}")
            return

        # If a forward-walking step is ToF-stopped by an obstacle, settle and advance
        # to the next queued step (e.g. "walk forward, then bow" approaches and bows).
        if self.lease.active and self.lease.vx > 0.0 and tof_band == "stop":
            if self._queue_tof_stop_since is None:
                self._queue_tof_stop_since = now
            elif (now - self._queue_tof_stop_since) >= TOF_ADVANCE_HOLD_S:
                self.lease.clear()
                self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="manual")
                self._queue_tof_stop_since = None
                self._queue_settle_until = now + QUEUE_SETTLE_S
                self._record_audit("info", "ToF STOP held — advancing to next queued step")
            return
        self._queue_tof_stop_since = None

        if self.lease.active or self._vla_active or self.daemon.supervisor.skills.is_busy:
            return
        if now < self._queue_settle_until:
            return

        if not self.session.refresh_activity():
            self._epoch += 1
            self.lease.clear()
            reason = self.session.close_reason or "session_timeout"
            self._clear_queue(reason)
            self._record_audit("info", f"Session closed ({reason}); REC LED off")
            return

        step = self._action_queue.popleft()
        rec = self.session.dispatch_tool(step.call, posture=posture)
        self.session.audit_log.append(rec)
        if not rec.accepted:
            self._record_audit("block", f"Queued {rec.tool} blocked ({rec.reason})", detail=rec.args)
            self._last_summary = f"Queue halted: {rec.tool} blocked ({rec.reason})"
            self._clear_queue(f"step failed: {rec.reason}")
            return

        self._update_lease_from_records([rec], duration_hint_s=step.duration_s, now=now)
        if "reverse_blocked" in rec.reason:
            self._record_audit("block", "Queued vx < 0 blocked in follow_person (no rear ToF)", detail=rec.args)
        else:
            arg_s = ", ".join(f"{k}={v}" for k, v in rec.args.items())
            self._record_audit("ok", f"Queue step: {rec.tool}({arg_s})" if arg_s else f"Queue step: {rec.tool}()")

        if self._queue_active_input:
            self._last_summary = f'"{self._queue_active_input}" → {step.label}'
        else:
            self._last_summary = f"Queue step → {step.label}"

        if rec.tool == "stop":
            self._clear_queue("stop step")
        elif rec.tool in ("set_head_pose", "speak") and self._action_queue:
            self._queue_settle_until = now + QUEUE_SETTLE_S
        elif not self._action_queue:
            self._queue_active_input = ""

    # ---- Operator & safety actions ----

    def trigger_estop(self, reason: str = "operator_estop") -> dict[str, Any]:
        clean = str(reason or "operator_estop").strip()[:120]
        with self._lock:
            self._epoch += 1
            self._cancel_vla("estop", mark_pipeline="blocked")
            self.lease.clear()
            self._clear_queue("estop")
            self.daemon.supervisor.trigger_estop(clean)
            self.session.close("estop")
            try:
                self.daemon.disable()
            except (OSError, ProtocolError):
                logger.exception("Failed to send immediate torque-off on E-STOP.")
            ps = self._pipeline.update_many(
                self._active_pipeline_trace_id,
                {
                    "safety": ("blocked", None, "E-STOP latched"),
                    "policy": ("blocked", None, "torque cut"),
                },
            )
            if ps is not None:
                self._emit_event(ps)
            self._last_summary = f"E-STOP latched ({clean}) — operator reset required"
            self._record_audit("block", f"E-STOP triggered ({clean}); torque cut, REC LED off")
            return {"ok": True, "estop": True, "reason": clean}

    def reset_estop(self, *, operator: str, reset_pose: bool = False) -> dict[str, Any]:
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("Operator name/ID is required to reset the latched E-STOP.")
        op = operator.strip()[:80]
        with self._lock:
            self.daemon.supervisor.estop.reset_local(operator=op)
            self._last_reset_by = op
            self._cancel_vla("estop_reset")
            self.lease.clear()
            self._clear_queue()
            if reset_pose:
                self.body.reset()
                self.daemon.reset_state()
                self._prev_tof_band = "clear"
                self._prev_skill_key = ("walk", "idle")
            self._latest_head_cam_jpeg = None
            if self._vla_grounder is not None:
                self._head_cam_seq += 1
                self._vla_overlay = self._empty_vla_overlay()
                self._vla_overlay["head_cam_seq"] = self._head_cam_seq
            ps = self._pipeline.reset(self._active_backend_id)
            self._active_pipeline_trace_id = self._pipeline.trace_id
            self._emit_event(ps)
            self.daemon.enable(kp=200)
            self._last_summary = f"E-STOP cleared by {op}"
            self._record_audit("safety", f"E-STOP reset by operator '{op}'")
            return {"ok": True, "estop": False, "operator": op}

    def stop_motion(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_vla("stop requested", mark_pipeline="idle")
            self.lease.clear()
            self._clear_queue("stop requested")
            self.daemon.supervisor.stop_motion()
            if not self.daemon.supervisor.estop.engaged:
                self._last_summary = "Stop → holding position"
            self._record_audit("info", "Stop requested — velocity zeroed / skill unwinding")
            return {"ok": True}

    def reset_sim(self) -> dict[str, Any]:
        """Reset robot to STAND without silently clearing a latched E-STOP."""
        with self._lock:
            self._epoch += 1
            self._cancel_vla("reset")
            self.lease.clear()
            self._clear_queue("reset")
            self.body.reset()
            self.daemon.reset_state()
            self._latest_head_cam_jpeg = None
            if self._vla_grounder is not None:
                self._head_cam_seq += 1
                self._vla_overlay = self._empty_vla_overlay()
                self._vla_overlay["head_cam_seq"] = self._head_cam_seq
            self._prev_tof_band = "clear"
            self._prev_skill_key = ("walk", "idle")
            if not self.daemon.supervisor.estop.engaged:
                ps = self._pipeline.reset(self._active_backend_id)
                self._active_pipeline_trace_id = self._pipeline.trace_id
                self._emit_event(ps)
                self.daemon.enable(kp=200)
                self._last_summary = "Reset to STAND"
                self._record_audit("info", "Simulation reset to STAND")
            else:
                self.daemon.disable()
                self._last_summary = "Pose reset to STAND (E-STOP remains latched)"
                self._record_audit("warn", "Pose reset to STAND; E-STOP remains latched")
            return {"ok": True, "estop": self.daemon.supervisor.estop.engaged}

    def close_session(self, reason: str = "operator_close") -> dict[str, Any]:
        with self._lock:
            self._cancel_vla(reason, mark_pipeline="idle")
            if not self.session.is_open:
                self.lease.clear()
                self._clear_queue(reason)
                return {"ok": True, "session_open": False, "already_closed": True}
            self._epoch += 1
            self.lease.clear()
            self._clear_queue(reason)
            self.daemon.supervisor.stop_motion()
            self.session.close(reason)
            self._record_audit("info", f"Session closed ({reason}); REC LED off")
            return {"ok": True, "session_open": False}

    def set_camera_preset(self, mode: str) -> dict[str, Any]:
        if mode not in ("follow", "front", "side", "orbit"):
            raise ValueError(f"Unsupported camera preset: {mode!r}")
        if self.mjpeg is not None and mode in ("follow", "front", "side"):
            self.mjpeg.set_camera_preset(mode)
        return {"ok": True, "mode": mode}

    def set_obstacle(
        self,
        *,
        enabled: bool,
        x_m: float | None = None,
        relative: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean.")
        if not isinstance(relative, bool):
            raise TypeError("relative must be a boolean.")
        dist_m: float | None = None
        if enabled:
            if isinstance(x_m, bool) or not isinstance(x_m, (int, float)) or not math.isfinite(float(x_m)):
                raise ValueError("x_m must be a finite number when obstacle is enabled.")
            dist_m = float(np.clip(float(x_m), OBSTACLE_MIN_X_M, OBSTACLE_MAX_X_M))
        with self._lock:
            if dist_m is None:
                self.body.set_obstacle(None)
                self._record_audit("info", "Obstacle hidden")
                return {"ok": True, "enabled": False, "x_m": None, "y_m": 0.0}
            if relative:
                snap = self.body.snapshot_state()
                qpos = snap["qpos"]
                tx, ty = float(qpos[0]), float(qpos[1])
                w, qx, qy, qz = float(qpos[3]), float(qpos[4]), float(qpos[5]), float(qpos[6])
                yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                world_x = float(np.clip(tx + dist_m * math.cos(yaw), -4.0, 4.0))
                world_y = float(np.clip(ty + dist_m * math.sin(yaw), -4.0, 4.0))
            else:
                world_x = dist_m
                world_y = 0.0
            self.body.set_obstacle(world_x, world_y)
            msg = f"Obstacle placed {dist_m:.2f} m ahead" if relative else f"Obstacle placed at {world_x:.2f} m"
            self._record_audit("info", msg)
            return {"ok": True, "enabled": True, "x_m": world_x, "y_m": world_y, "rel_m": dist_m}

    def set_led_fault(self, *, enabled: bool) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean.")
        with self._lock:
            self.rec_led.fail_on_enable = enabled
            if enabled and self.session.is_open:
                self._epoch += 1
                self._cancel_vla("rec_led_fault", mark_pipeline="blocked")
                self.lease.clear()
                self._clear_queue("rec_led_fault")
                self.daemon.supervisor.stop_motion()
                self.session.close("rec_led_fault_injected")
                self._record_audit("block", "REC LED fault injected — active session closed fail-closed")
            elif enabled:
                self._record_audit("warn", "REC LED fault armed — new sessions will be blocked")
            else:
                self._record_audit("info", "REC LED fault cleared")
            return {"ok": True, "led_fault": enabled, "session_open": self.session.is_open}

    def set_backend(self, backend_id: str) -> dict[str, Any]:
        with self._lock:
            if backend_id not in self._backends:
                if backend_id == "gemini_vla":
                    raise ValueError(
                        "Backend 'gemini_vla' is not configured. Restart with --vla-url <http://...> "
                        "and Gemini credentials (--vertexai or GEMINI_API_KEY)."
                    )
                raise ValueError(
                    f"Backend {backend_id!r} is not configured on this server. "
                    "Restart with --backend gemini (and --vertexai or GEMINI_API_KEY) to enable Gemini."
                )
            if backend_id == self._active_backend_id:
                return {"ok": True, "backend": backend_id}
            self._epoch += 1
            self._cancel_vla("backend_switch")
            self.lease.clear()
            self._clear_queue("backend_switch")
            self.daemon.supervisor.stop_motion()
            if self.session.is_open:
                self.session.close("backend_switch")
            self._active_backend_id = backend_id
            self.session = self._make_session(backend_id)
            if (
                backend_id == "gemini_vla"
                and self._vla_grounder is not None
                and self._active_scenario_id in (None, "open_stage")
            ):
                self.set_scenario(DEFAULT_VLA_SCENARIO_ID, reset_robot=True)
            else:
                if self._vla_grounder is not None:
                    self._vla_overlay = self._empty_vla_overlay()
                    self._vla_overlay["head_cam_seq"] = self._head_cam_seq
                ps = self._pipeline.reset(backend_id)
                self._active_pipeline_trace_id = self._pipeline.trace_id
                self._emit_event(ps)
            label = _describe_backend(backend_id)["label"]
            self._record_audit("info", f"Switched backend to {label}")
            return {"ok": True, "backend": backend_id, "active_scenario": self._active_scenario_id}

    def run_quick_skill(self, name: str, *, hold_s: float | None = None) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Skill name must be a non-empty string.")
        skill_name = name.strip()
        if skill_name == "walk":
            return self.stop_motion()
        with self._lock:
            if self.daemon.supervisor.estop.engaged:
                self._record_audit("block", f"Skill '{skill_name}' blocked (E-STOP latched)")
                return {"ok": False, "reason": "estop"}
            args: dict[str, Any] = {"name": skill_name}
            if hold_s is not None:
                args["hold_s"] = hold_s
            rec = self.session.dispatch_tool(
                ToolCall("run_skill", args),
                posture=self.daemon.last_posture,
            )
            if rec.accepted:
                self._cancel_vla(f"quick skill {skill_name}")
                self.lease.clear()
                self._clear_queue(f"quick skill {skill_name}")
                tid, _ = self._pipeline.start(self._active_backend_id, f"skill: {skill_name}")
                self._active_pipeline_trace_id = tid
                plan_st = "router" if self._active_backend_id == "local_intent" else "planner"
                upd: dict[str, tuple[Any, float | None, str | None]] = {
                    plan_st: ("skipped", None, "quick chip"),
                    "safety": ("done", None, "entry pose ok"),
                    "policy": ("running", None, skill_name),
                }
                if self._active_backend_id == "gemini_vla":
                    upd["vla"] = ("skipped", None, "direct skill")
                    upd["servo"] = ("skipped", None, "no visual target")
                ps = self._pipeline.update_many(tid, upd)
                if ps is not None:
                    self._emit_event(ps)
                self._last_summary = f"Skill: {skill_name} → running"
                self._record_audit("ok", f"run_skill({skill_name}) accepted")
            else:
                self._last_summary = f"Skill: {skill_name} → blocked ({rec.reason})"
                self._record_audit("block", f"run_skill({skill_name}) rejected: {rec.reason}")
            return {"ok": rec.accepted, "reason": rec.reason, "skill": skill_name}

    # ---- Scenarios & closed-loop VLA runner ----

    def get_pipeline_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._pipeline.snapshot()

    def get_scenario_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            if self._vla_grounder is None or self._active_scenario_id is None:
                return None
            return {
                "type": "scenario",
                "scenario_id": self._active_scenario_id,
                "scene_props": list(self._scene_props),
            }

    def _handle_session_closed(self, reason: str, *, audit: bool = True) -> None:
        """Tear down epoch, VLA, lease, and queue when ``self.session`` closes (caller holds ``self._lock``)."""
        self._epoch += 1
        self._cancel_vla(reason, mark_pipeline="idle")
        self.lease.clear()
        self._clear_queue(reason)
        if audit:
            self._record_audit("info", f"Session closed ({reason}); REC LED off")

    async def get_head_cam_jpeg(self) -> bytes | None:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._vla_grounder is None or self._egl is None:
                return None
            cached = self._latest_head_cam_jpeg
            if cached is not None:
                return cached
            seq = self._head_cam_seq
            renderer = self._egl
            key = (id(loop), seq)
            existing = self._head_cam_inflight.get(key)
            if existing is not None:
                fut = existing
                owner = False
            else:
                fut = loop.create_future()
                self._head_cam_inflight[key] = fut
                owner = True
        if not owner:
            return await asyncio.shield(fut)
        jpg: bytes | None = None
        try:
            jpg = await asyncio.wait_for(renderer.render_head_cam_jpeg(320, 256), timeout=5.0)
        except Exception:
            logger.debug("On-demand head_camera render failed.", exc_info=True)
            jpg = None
        finally:
            with self._lock:
                self._head_cam_inflight.pop(key, None)
                if jpg is not None and self._head_cam_seq == seq and self._latest_head_cam_jpeg is None:
                    self._latest_head_cam_jpeg = jpg
                result = self._latest_head_cam_jpeg if self._head_cam_seq == seq else jpg
            if not fut.done():
                fut.set_result(result)
        return result

    def set_scenario(self, scenario_id: str, *, reset_robot: bool = True) -> dict[str, Any]:
        if self._vla_grounder is None:
            raise ValueError("Scenarios require --vla-url to be configured on this server.")
        if not isinstance(reset_robot, bool):
            raise TypeError("reset_robot must be a boolean.")
        sc = get_scenario(scenario_id)
        with self._lock:
            self._epoch += 1
            self._cancel_vla("scenario_change")
            self.lease.clear()
            self._clear_queue("scenario_change")
            with self.body.lock:
                self._scene_props = apply_scenario_to_model(
                    self.body.model, self.body.data, self._prop_pool_ids, sc.props
                )
            if sc.hide_obstacle:
                self.body.set_obstacle(None)
            if reset_robot:
                self.body.reset()
                self.daemon.reset_state()
                self._prev_tof_band = "clear"
                self._prev_skill_key = ("walk", "idle")
                if not self.daemon.supervisor.estop.engaged:
                    self.daemon.enable(kp=200)
                else:
                    self.daemon.disable()
            self._active_scenario_id = sc.id
            if self._egl is not None:
                self._egl.set_has_props(bool(self._scene_props))
            self._scene_props_seq += 1
            self._latest_head_cam_jpeg = None
            self._head_cam_seq += 1
            self._vla_overlay = self._empty_vla_overlay()
            self._vla_overlay["head_cam_seq"] = self._head_cam_seq
            self._emit_event(
                {"type": "scenario", "scenario_id": sc.id, "scene_props": list(self._scene_props)}
            )
            ps = self._pipeline.reset(self._active_backend_id)
            self._active_pipeline_trace_id = self._pipeline.trace_id
            self._emit_event(ps)
            self._last_summary = f"Scene: {sc.title}"
            self._record_audit("info", f"Loaded scenario '{sc.title}' ({len(sc.props)} props)")
            return {
                "ok": True,
                "scenario_id": sc.id,
                "title": sc.title,
                "prop_count": len(sc.props),
            }

    def _cancel_vla(
        self,
        reason: str | None = None,
        *,
        mark_pipeline: Literal["idle", "blocked", "error"] | None = None,
    ) -> bool:
        """Cancel any in-flight closed-loop VLA approach (caller holds ``self._lock``)."""
        self._vla_run_id += 1
        self._vla_cancel_event.set()
        self._vla_cancel_event = threading.Event()
        self._vla_buffer.clear_active()
        was_active = self._vla_active
        self._vla_active = False
        if was_active:
            self._vla_overlay["status"] = reason or "cancelled"
            if reason not in ("replaced", "server_shutdown"):
                if not self.daemon.supervisor.estop.engaged:
                    self.daemon.supervisor.submit_velocity(
                        0.0, 0.0, 0.0, mode="manual", feed_watchdog=False
                    )
                    self.daemon.supervisor.watchdog.trip()
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
            if mark_pipeline is not None:
                ps = self._pipeline.update_many(
                    self._active_pipeline_trace_id,
                    {
                        "vla": (mark_pipeline, None, (reason or "stopped")[:48]),
                        "policy": (
                            "blocked" if mark_pipeline == "blocked" else "idle",
                            None,
                            "stopped",
                        ),
                    },
                )
                if ps is not None:
                    self._emit_event(ps)
            if reason and reason not in ("replaced", "server_shutdown"):
                self._record_audit("info", f"VLA approach stopped ({reason})")
        return was_active

    def _build_vla_state_vec(self) -> np.ndarray | None:
        # Caller holds self._lock.
        tick = self._last_daemon_tick
        if tick is None:
            return None
        tof_mm = tick.command.tof_min_mm
        tof_m = (float(tof_mm) / 1000.0) if tof_mm is not None else DEFAULT_MAX_TOF_M
        qrel = tick.sensor.positions.astype(np.float32) - self._home_pose
        st = VlaState(
            gyro=tick.sensor.gyro.astype(np.float32),
            gravity=tick.sensor.gravity.astype(np.float32),
            joint_pos_rel=qrel,
            prev_twist=tuple(float(x) for x in tick.command.twist),
            prev_head_pose=tuple(float(x) for x in tick.command.head_pose),
            prev_mouth=float(tick.command.mouth_cmd),
            active_skill=skill_slot_for_policy(tick.command.policy),
            tof_min_m=tof_m,
            skill_busy=bool(self.daemon.supervisor.skills.is_busy),
        )
        return encode_state(st)

    def _start_vla_approach(
        self, target: str, follow_up_skill: str | None, posture: Posture
    ) -> tuple[bool, str]:
        """Start an asynchronous closed-loop VLA approach (caller holds ``self._lock``)."""
        if self._vla_grounder is None or self._egl is None or self._vla_executor is None:
            return False, "vla_not_configured"
        if self.daemon.supervisor.estop.engaged:
            return False, "estop"
        if posture != "standing":
            return False, f"bad_entry_pose:{posture}"
        if self.daemon.supervisor.skills.is_busy:
            return False, "skill_busy"

        self._cancel_vla("replaced")
        self.lease.clear()
        self._vla_buffer.reset()
        self._vla_active = True
        run_id = self._vla_run_id
        cancel_evt = self._vla_cancel_event
        epoch = self._epoch
        trace_id = self._active_pipeline_trace_id
        stop_radius_m = (
            get_scenario(self._active_scenario_id).default_stop_radius_m
            if self._active_scenario_id is not None
            else 0.30
        )
        self.daemon.supervisor.submit_head_pose(0.0, DEFAULT_APPROACH_HEAD_PITCH_RAD, 0.0, 0.0)
        self._vla_overlay = {
            "status": "starting",
            "target": target,
            "follow_up_skill": follow_up_skill,
            "cycle": 0,
            "bbox_1000": None,
            "dist_m": None,
            "bearing_deg": None,
            "latency_ms": None,
            "head_cam_seq": self._head_cam_seq,
        }
        try:
            vla_actor = self._current_actor
            vla_scenario = self._active_scenario_id
            self._vla_executor.submit(
                self._vla_worker_loop,
                run_id,
                epoch,
                trace_id,
                cancel_evt,
                target,
                follow_up_skill,
                stop_radius_m,
                vla_actor,
                vla_scenario,
            )
        except RuntimeError as exc:
            self._vla_active = False
            self._vla_overlay["status"] = "error"
            return False, f"vla_executor_closed:{exc}"
        return True, f"vla_started:{target}"

    def _vla_still_valid(self, run_id: int, epoch: int, cancel_evt: threading.Event) -> bool:
        # Caller holds self._lock.
        return (
            not cancel_evt.is_set()
            and not self._closed
            and self._vla_active
            and run_id == self._vla_run_id
            and epoch == self._epoch
            and self.session.is_open
            and not self.daemon.supervisor.estop.engaged
        )

    def _vla_worker_loop(
        self,
        run_id: int,
        epoch: int,
        trace_id: int,
        cancel_evt: threading.Event,
        target: str,
        follow_up_skill: str | None,
        stop_radius_m: float,
        actor: str | None = None,
        scenario_id: str | None = None,
    ) -> None:
        vlm_lats: list[float] = []
        last_cycle = 0
        tel_recorded = False

        def _finish_tel(outcome: str, *, reason: str | None = None) -> None:
            nonlocal tel_recorded
            if tel_recorded:
                return
            tel_recorded = True
            med = round(statistics.median(vlm_lats), 1) if vlm_lats else None
            self._record_telemetry(
                "vla",
                target,
                {
                    "outcome": outcome,
                    "reason": reason,
                    "cycles": last_cycle,
                    "follow_up_skill": follow_up_skill,
                    "scenario": scenario_id,
                    "median_vlm_ms": med,
                },
                user=actor,
            )

        def _cancel_reason() -> str | None:
            st = str(self._vla_overlay.get("status") or "").strip()
            return st if st and st not in ("arrived", "tracking", "searching", "starting", "idle") else None

        # Brief settle so head pitches down before grabbing the first head_camera frame.
        if cancel_evt.wait(0.22):
            return
        grounder = self._vla_grounder
        renderer = self._egl
        if grounder is None or renderer is None:
            return
        policy = PointingServoPolicy(
            grounder,
            stop_radius_m=stop_radius_m,
            close_confirm_hits=2,
        )
        missed_streak = 0
        tof_stall_streak = 0

        for cycle in range(1, self._vla_max_cycles + 1):
            with self._lock:
                if not self._vla_still_valid(run_id, epoch, cancel_evt):
                    _finish_tel("cancelled", reason=_cancel_reason())
                    return
                posture = self.daemon.last_posture
                if posture != "standing":
                    self._vla_active = False
                    self._vla_buffer.clear_active()
                    self._clear_queue(f"posture={posture}")
                    self._vla_overlay["status"] = f"posture:{posture}"
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
                    ps = self._pipeline.update_many(
                        trace_id,
                        {
                            "vla": ("blocked", None, f"posture: {posture}"),
                            "safety": ("blocked", None, f"posture: {posture}"),
                            "policy": ("blocked", None, "halted"),
                        },
                    )
                    if ps is not None:
                        self._emit_event(ps)
                    self._record_audit("block", f"VLA halted (posture={posture})")
                    _finish_tel("halted", reason=f"posture={posture}")
                    return
                state_vec = self._build_vla_state_vec()
                ps = self._pipeline.update(
                    trace_id, "vla", "running", detail=f"c{cycle} · querying TPU"
                )
                if ps is not None:
                    self._emit_event(ps)

            if state_vec is None:
                if cancel_evt.wait(0.05):
                    return
                continue

            try:
                rgb, jpeg = renderer.render_head_cam_sync(320, 256, timeout_s=5.0)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if not self._vla_still_valid(run_id, epoch, cancel_evt):
                        return
                    self._vla_active = False
                    self._vla_buffer.clear_active()
                    self._clear_queue("vla render failed")
                    self._vla_overlay["status"] = "render_error"
                    self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
                    ps = self._pipeline.update_many(
                        trace_id,
                        {
                            "vla": ("error", None, "camera render failed"),
                            "policy": ("idle", None, "walk · hold"),
                        },
                    )
                    if ps is not None:
                        self._emit_event(ps)
                    self._record_audit("block", f"VLA camera render failed: {exc}")
                    _finish_tel("render_error")
                return

            with self._lock:
                if not self._vla_still_valid(run_id, epoch, cancel_evt):
                    _finish_tel("cancelled", reason=_cancel_reason())
                    return
                self._latest_head_cam_jpeg = jpeg
                self._head_cam_seq += 1
                cam_seq = self._head_cam_seq

            t0 = time.monotonic()
            try:
                chunk = policy.step_target(rgb, state_vec, target=target)
            except Exception as exc:  # noqa: BLE001
                err_ms = (time.monotonic() - t0) * 1000.0
                with self._lock:
                    if not self._vla_still_valid(run_id, epoch, cancel_evt):
                        return
                    self._vla_active = False
                    self._vla_buffer.clear_active()
                    self._clear_queue("vla endpoint error")
                    self._vla_overlay["status"] = "error"
                    self._vla_overlay["head_cam_seq"] = cam_seq
                    self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
                    short_err = str(exc).splitlines()[0][:52]
                    ps = self._pipeline.update_many(
                        trace_id,
                        {
                            "vla": ("error", err_ms, short_err),
                            "policy": ("idle", None, "walk · hold"),
                        },
                    )
                    if ps is not None:
                        self._emit_event(ps)
                    self._last_summary = f"VLA error: {short_err}"
                    self._record_audit("block", f"VLA endpoint error: {exc}")
                    _finish_tel("error")
                return
            call_ms = (time.monotonic() - t0) * 1000.0
            raw_lat = getattr(grounder, "last_latency_ms", None)
            vlm_ms = float(raw_lat) if isinstance(raw_lat, (int, float)) else call_ms
            last_cycle = cycle
            if math.isfinite(vlm_ms) and vlm_ms >= 0.0:
                vlm_lats.append(vlm_ms)

            det = policy.last_detection
            dist = policy.last_dist_m
            bearing = policy.last_bearing_rad
            vx, _, wz = policy.last_twist
            arrived = policy.is_arrived

            with self._lock:
                if not self._vla_still_valid(run_id, epoch, cancel_evt):
                    _finish_tel("cancelled", reason=_cancel_reason())
                    return
                if not self.session.refresh_activity():
                    reason = self.session.close_reason or "session_timeout"
                    self._handle_session_closed(reason)
                    return

                arrived_via_tof = False
                if (
                    not arrived
                    and det is not None
                    and dist is not None
                    and dist <= stop_radius_m + 0.12
                    and abs(bearing or 0.0) <= 0.35
                    and vx > 0.0
                ):
                    tof_scale, tof_min_mm, _ = self.daemon.supervisor.tof_guard.forward_scale(
                        require_fresh=True
                    )
                    if (
                        tof_min_mm is not None
                        and tof_scale < 1.0
                        and (vx * tof_scale) < DEFAULT_DEADBAND_VX_MPS
                    ):
                        tof_stall_streak += 1
                        if tof_stall_streak >= 3:
                            arrived = True
                            arrived_via_tof = True
                    else:
                        tof_stall_streak = 0
                elif not arrived:
                    tof_stall_streak = 0

                self._vla_overlay = {
                    "status": "arrived" if arrived else ("tracking" if det is not None else "searching"),
                    "target": target,
                    "follow_up_skill": follow_up_skill,
                    "cycle": cycle,
                    "bbox_1000": [round(float(x), 1) for x in det.bbox_1000] if (det and det.bbox_1000) else None,
                    "u_norm": round(float(det.u_norm), 4) if det is not None else None,
                    "v_bot_norm": round(float(det.v_bot_norm), 4) if det is not None else None,
                    "dist_m": round(float(dist), 3) if dist is not None else None,
                    "bearing_deg": round(math.degrees(float(bearing)), 1) if bearing is not None else None,
                    "latency_ms": round(vlm_ms, 1),
                    "head_cam_seq": cam_seq,
                }

                if arrived:
                    self._vla_buffer.clear_active()
                    self.daemon.supervisor.submit_velocity(
                        0.0, 0.0, 0.0, mode="vla_approach", feed_watchdog=True
                    )
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
                    self._vla_active = False
                    if arrived_via_tof:
                        dist_txt = f"{dist:.2f} m · ToF hold" if dist is not None else "ToF hold"
                    else:
                        dist_txt = f"{dist:.2f} m · arrived" if dist is not None else "at target"
                    if follow_up_skill:
                        ok, sk_reason = self.daemon.supervisor.request_skill(
                            follow_up_skill, posture=self.daemon.last_posture
                        )
                        self.session.audit_log.append(
                            DispatchRecord(
                                "run_skill",
                                ok,
                                sk_reason,
                                {"name": follow_up_skill, "source": "vla_arrival"},
                            )
                        )
                        if ok:
                            ps = self._pipeline.update_many(
                                trace_id,
                                {
                                    "vla": ("done", vlm_ms, f"c{cycle} · arrived"),
                                    "servo": ("done", None, dist_txt),
                                    "safety": ("done", None, f"approved {follow_up_skill}"),
                                    "policy": ("running", None, follow_up_skill),
                                },
                                note=f"Arrived at {target} in {cycle} cycles",
                            )
                            self._last_summary = f"Arrived at {target} → {follow_up_skill}"
                            self._record_audit(
                                "ok", f"VLA arrived at '{target}' (c{cycle}) → {follow_up_skill}"
                            )
                        else:
                            ps = self._pipeline.update_many(
                                trace_id,
                                {
                                    "vla": ("done", vlm_ms, f"c{cycle} · arrived"),
                                    "servo": ("done", None, dist_txt),
                                    "safety": ("blocked", None, f"blocked: {sk_reason[:32]}"),
                                    "policy": ("done", None, "walk · hold"),
                                },
                            )
                            self._last_summary = f"Arrived at {target} ({follow_up_skill} blocked)"
                            self._record_audit(
                                "block",
                                f"VLA arrived at '{target}', skill {follow_up_skill} rejected: {sk_reason}",
                            )
                    else:
                        ps = self._pipeline.update_many(
                            trace_id,
                            {
                                "vla": ("done", vlm_ms, f"c{cycle} · arrived"),
                                "servo": ("done", None, dist_txt),
                                "safety": ("done", None, "hold · zero twist"),
                                "policy": ("done", None, "walk · hold"),
                            },
                            note=f"Arrived at {target} in {cycle} cycles",
                        )
                        self._last_summary = f"Arrived at {target}"
                        self._record_audit("ok", f"VLA arrived at '{target}' (c{cycle})")
                    if ps is not None:
                        self._emit_event(ps)
                    _finish_tel("tof_hold" if arrived_via_tof else "arrived")
                    return

                if det is None:
                    missed_streak += 1
                else:
                    missed_streak = 0

                try:
                    self._vla_buffer.push(
                        VlaActionChunk(
                            seq=cycle,
                            fps=10.0,
                            ttl_s=self._vla_chunk_ttl_s,
                            actions=chunk,
                        )
                    )
                except ValueError as exc:
                    logger.warning("Failed to push VLA chunk: %s", exc)

                tof_band = self._prev_tof_band
                if det is None:
                    vla_detail = f"c{cycle} · not in view"
                    servo_status: Literal["idle", "done"] = "idle"
                    servo_detail = "no target lock"
                elif dist is None:
                    vla_detail = f"c{cycle} · {vlm_ms:.0f} ms"
                    servo_status = "idle"
                    servo_detail = "above horizon"
                else:
                    vla_detail = f"c{cycle} · {vlm_ms:.0f} ms"
                    servo_status = "done"
                    servo_detail = f"{dist:.2f} m · {math.degrees(bearing or 0.0):+.0f}°"

                safety_status: Literal["done", "blocked"] = "blocked" if tof_band == "stop" else "done"
                safety_detail = (
                    "ToF STOP"
                    if tof_band == "stop"
                    else f"vx {vx:.2f} · ωz {wz:+.2f}"
                )
                if policy.close_streak > 0:
                    pol_detail = f"confirming ({policy.close_streak}/{policy.close_confirm_hits})"
                elif vx > 0.0:
                    pol_detail = f"walk · {vx:.2f} m/s"
                elif abs(wz) > 0.05:
                    pol_detail = "walk · turning"
                else:
                    pol_detail = "walk · hold"

                if missed_streak >= 8:
                    self._vla_active = False
                    self._vla_buffer.clear_active()
                    self._clear_queue("vla target lost")
                    self._vla_overlay["status"] = "lost"
                    self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
                    self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
                    ps = self._pipeline.update_many(
                        trace_id,
                        {
                            "vla": ("error", vlm_ms, "not in camera view"),
                            "servo": ("idle", None, "no target lock"),
                            "policy": ("idle", None, "walk · hold"),
                        },
                    )
                    if ps is not None:
                        self._emit_event(ps)
                    self._last_summary = f"VLA could not see '{target}' — try Reset"
                    self._record_audit("warn", f"VLA lost target '{target}' after {missed_streak} misses")
                    _finish_tel("lost")
                    return

                ps = self._pipeline.update_many(
                    trace_id,
                    {
                        "vla": ("running", vlm_ms, vla_detail),
                        "servo": (servo_status, None, servo_detail),
                        "safety": (safety_status, None, safety_detail),
                        "policy": ("running", None, pol_detail),
                    },
                )
                if ps is not None:
                    self._emit_event(ps)

            rem = 0.08 - (call_ms / 1000.0)
            if rem > 0.0 and cancel_evt.wait(rem):
                with self._lock:
                    _finish_tel("cancelled", reason=_cancel_reason())
                return

        with self._lock:
            if not self._vla_still_valid(run_id, epoch, cancel_evt):
                return
            self._vla_active = False
            self._vla_buffer.clear_active()
            self._clear_queue("vla timeout")
            self._vla_overlay["status"] = "timeout"
            self.daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
            self.daemon.supervisor.submit_head_pose(0.0, 0.0, 0.0, 0.0)
            ps = self._pipeline.update_many(
                trace_id,
                {
                    "vla": ("error", None, f"timeout ({self._vla_max_cycles} cycles)"),
                    "policy": ("idle", None, "walk · hold"),
                },
            )
            if ps is not None:
                self._emit_event(ps)
            self._last_summary = f"VLA timed out approaching '{target}'"
            self._record_audit("warn", f"VLA timed out after {self._vla_max_cycles} cycles")
            _finish_tel("timeout")

    # ---- Non-blocking voice/text turns ----

    def _update_lease_from_records(
        self,
        records: list[DispatchRecord],
        *,
        duration_hint_s: float | None,
        now: float,
    ) -> None:
        # Caller holds self._lock.
        for rec in records:
            if not rec.accepted:
                continue
            if rec.tool == "stop" or rec.tool == "run_skill" or self.daemon.supervisor.skills.is_busy:
                self.lease.clear()
            elif rec.tool == "set_velocity":
                vx = float(rec.args.get("vx", 0.0))
                vy = float(rec.args.get("vy", 0.0))
                wz = float(rec.args.get("wz", 0.0))
                step_dur = _extract_call_duration_s(ToolCall(rec.tool, rec.args), duration_hint_s)
                self.lease.grant(vx, vy, wz, mode="manual", duration_s=step_dur, now=now)
            elif rec.tool == "follow_person":
                vx = float(rec.args.get("vx", 0.0))
                wz = float(rec.args.get("wz", 0.0))
                if vx < 0.0:
                    # Keep the blocked reverse visible; do not lease forward/reverse motion.
                    self.lease.clear()
                else:
                    step_dur = _extract_call_duration_s(ToolCall(rec.tool, rec.args), duration_hint_s)
                    self.lease.grant(vx, 0.0, wz, mode="follow_person", duration_s=step_dur, now=now)

    def _apply_turn_with_queue(
        self,
        turn: CloudTurn,
        *,
        duration_hint_s: float | None,
        now: float,
        input_label: str,
    ) -> list[DispatchRecord]:
        """Dispatch step 0 immediately and enqueue remaining validated steps sequentially (caller holds ``self._lock``)."""
        self.session.note_spoken_text(turn.spoken_text)

        # Any turn containing a non-speak action (or ending the session) replaces any pending queue.
        if turn.end_session or any(c.name != "speak" for c in turn.tool_calls):
            self._cancel_vla("replaced")
            self._clear_queue("replaced by new command")

        records: list[DispatchRecord] = []
        has_blocking = False
        halt_reason: str | None = None
        action_steps = 0
        queued_idx = 0
        posture = self.daemon.last_posture

        for call in turn.tool_calls:
            raw_args = dict(call.args) if isinstance(call.args, dict) else {}
            if halt_reason is not None:
                records.append(DispatchRecord(call.name, False, halt_reason, raw_args))
                continue

            # If a motion command arrives while an onboard skill is active/unwinding,
            # queue it (and any follow-on steps) behind the active skill instead of
            # dropping step 0 and failing step 1 with skill_busy.
            queue_behind_skill = (
                not has_blocking
                and not turn.end_session
                and self.daemon.supervisor.skills.is_busy
                and call.name in ("set_velocity", "follow_person", "approach_object")
            )
            if queue_behind_skill:
                has_blocking = True

            # Enforce strict queue & total-step cap across ALL queued calls (including speak).
            if (has_blocking and len(self._action_queue) >= MAX_ACTION_QUEUE_STEPS) or (
                (has_blocking or call.name != "speak") and action_steps >= MAX_ACTION_QUEUE_STEPS
            ):
                records.append(DispatchRecord(call.name, False, "queue_limit_exceeded", raw_args))
                continue

            # If a blocking motion/skill step has already started and this turn is not
            # immediately closing the session, validate and enqueue subsequent steps.
            if has_blocking:
                if turn.end_session:
                    records.append(DispatchRecord(call.name, False, "session_ending", raw_args))
                    continue
                valid, reason, _ = self.session.validate_tool_call(call)
                if not valid:
                    records.append(DispatchRecord(call.name, False, reason, raw_args))
                    continue
                queued_idx += 1
                action_steps += 1
                step_dur = _extract_call_duration_s(call, duration_hint_s)
                self._action_queue.append(
                    _QueuedStep(call=call, duration_s=step_dur, label=_format_tool_label(call))
                )
                records.append(DispatchRecord(call.name, True, f"queued:step_{queued_idx}", raw_args))
                if call.name == "stop":
                    halt_reason = "halted_by_stop"
                continue

            # Execute immediately (step 0 or leading non-blocking head/speak calls).
            rec = self.session.dispatch_tool(call, posture=posture)
            records.append(rec)
            if not rec.accepted:
                if call.name in _BLOCKING_TOOLS and (
                    rec.reason.startswith("skill_busy")
                    or rec.reason.startswith("bad_entry_pose")
                    or rec.reason.startswith("estop")
                ):
                    halt_reason = f"halted_by_error:{rec.reason}"
                continue

            if call.name != "speak":
                action_steps += 1
            step_dur = _extract_call_duration_s(call, duration_hint_s)
            self._update_lease_from_records([rec], duration_hint_s=step_dur, now=now)
            if call.name == "stop":
                halt_reason = "halted_by_stop"
            elif call.name in ("run_skill", "approach_object") or (
                call.name in ("set_velocity", "follow_person") and self.lease.active
            ):
                has_blocking = True

        self._queue_active_input = input_label if self._action_queue else ""
        self.session.submit_dispatch_records(records)
        return records

    def _execute_turn_sync(
        self,
        *,
        text: str | None = None,
        pcm16: bytes | None = None,
        sample_rate_hz: int = 16000,
        trigger: str = "ptt",
        snapshot_jpeg: bytes | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._last_client_hb = self._clock()
            if self.daemon.supervisor.estop.engaged:
                self._record_audit("block", "Command blocked: E-STOP is latched")
                return {"type": "turn_result", "ok": False, "code": "estop", "reason": "E-STOP is latched."}

            # Poll session timeouts first so an expired session NEVER silently re-opens
            # without passing through the wake-word and fail-closed REC LED gates.
            timeout_reason = self.session.poll_timeouts()
            if timeout_reason is not None:
                self._handle_session_closed(timeout_reason)

            if self.session.is_open and not self.session.refresh_activity():
                self._handle_session_closed(self.session.close_reason or "session_timeout")

            # Gate session open through RelaySession (fail-closed REC LED).
            if not self.session.is_open:
                if trigger == "wake":
                    if text is None or not self.session.matches_wake_word(text):
                        return {
                            "type": "turn_result",
                            "ok": False,
                            "code": "no_wake_word",
                            "reason": "Session closed; wake phrase not detected.",
                        }
                    open_trigger = "wake_word"
                elif trigger == "text":
                    open_trigger = "text_input"
                else:
                    open_trigger = "ptt_button"
                try:
                    opened = self.session.open_on_trigger(trigger=open_trigger)
                except RecLedError as exc:
                    self._last_summary = "Blocked: REC LED failed to engage (0 bytes sent)"
                    self._record_audit("block", f"REC LED fail-closed: {exc}")
                    return {
                        "type": "turn_result",
                        "ok": False,
                        "code": "rec_led_error",
                        "reason": str(exc),
                    }
                except Exception as exc:  # noqa: BLE001
                    self._last_summary = f"Backend open failed: {exc}"
                    self._record_audit("block", f"Backend open failed: {exc}")
                    return {
                        "type": "turn_result",
                        "ok": False,
                        "code": "backend_open_failed",
                        "reason": str(exc),
                    }
                if not opened:
                    return {
                        "type": "turn_result",
                        "ok": False,
                        "code": "session_blocked",
                        "reason": self.session.close_reason,
                    }
                self._record_audit("info", f"Session opened ({open_trigger}); REC LED on")

            if snapshot_jpeg is not None:
                try:
                    self.session.stream_video_jpeg(snapshot_jpeg)
                except Exception as exc:  # noqa: BLE001
                    self._record_audit("warn", f"Snapshot dropped: {exc}")
                if not self.session.is_open:
                    self._handle_session_closed("snapshot_session_closed", audit=False)
                    self._last_summary = f"Session closed during snapshot ({self.session.close_reason})"
                    self._record_audit("block", f"Session closed during snapshot ({self.session.close_reason})")
                    return {
                        "type": "turn_result",
                        "ok": False,
                        "code": "session_closed",
                        "reason": f"Session closed during snapshot: {self.session.close_reason}",
                    }

            epoch = self._epoch
            backend = self.session.backend
            backend_id = self._active_backend_id
            self._turn_busy = True
            plan_stage = "router" if backend_id == "local_intent" else "planner"
            trace_id, _ = self._pipeline.start(
                backend_id, text if text is not None else "voice clip"
            )
            self._active_pipeline_trace_id = trace_id
            ps = self._pipeline.update(
                trace_id,
                plan_stage,
                "running",
                detail="matching phrase..." if plan_stage == "router" else "calling Gemini...",
            )
            if ps is not None:
                self._emit_event(ps)

        # Run the potentially slow backend call OUTSIDE self._lock so 50 Hz
        # physics, ToF braking, and E-STOP never block on the network.
        turn: CloudTurn | None = None
        call_err: Exception | None = None
        t_plan = time.monotonic()
        try:
            if text is not None:
                turn = backend.send_text(text)
            elif pcm16 is not None:
                turn = backend.send_audio_pcm(pcm16, sample_rate_hz=sample_rate_hz)
            else:
                raise ValueError("Either text or pcm16 must be provided.")
        except Exception as exc:  # noqa: BLE001
            call_err = exc
        plan_ms = (time.monotonic() - t_plan) * 1000.0

        with self._lock:
            self._turn_busy = False
            if epoch != self._epoch or not self.session.is_open or self.daemon.supervisor.estop.engaged:
                self._record_audit("safety", "Late backend response discarded (session closed or E-STOP)")
                return {
                    "type": "turn_result",
                    "ok": False,
                    "code": "discarded",
                    "discarded": True,
                    "reason": "Response discarded because session state changed.",
                }
            if call_err is not None:
                self._epoch += 1
                self._cancel_vla("backend_error")
                self.lease.clear()
                self._clear_queue("backend_error")
                self.session.close("backend_error")
                ps = self._pipeline.update(
                    trace_id, plan_stage, "error", elapsed_ms=plan_ms, detail=str(call_err)[:52]
                )
                if ps is not None:
                    self._emit_event(ps)
                self._last_summary = f"Backend error: {call_err}"
                self._record_audit("block", f"Backend error ({backend_id}): {call_err}")
                return {
                    "type": "turn_result",
                    "ok": False,
                    "code": "backend_error",
                    "reason": str(call_err),
                }
            if turn is None:
                empty_upd: dict[str, tuple[Any, float | None, str | None]] = {
                    plan_stage: ("done", plan_ms, "no reply"),
                }
                if backend_id == "gemini_vla":
                    empty_upd["vla"] = ("skipped", None, "no command")
                    empty_upd["servo"] = ("skipped", None, "no command")
                ps = self._pipeline.update_many(trace_id, empty_upd)
                if ps is not None:
                    self._emit_event(ps)
                empty_res = {
                    "type": "turn_result",
                    "ok": True,
                    "backend": backend_id,
                    "input": text or f"[audio {len(pcm16 or b'')} B]",
                    "spoken_text": "",
                    "records": [],
                }
                self._emit_event(empty_res)
                return empty_res

            now = self._clock()
            inp_label = (text or "").strip() if text is not None else "voice clip"
            if len(inp_label) > 48:
                inp_label = inp_label[:45] + "..."
            duration_hint = getattr(backend, "last_duration_hint_s", None)
            try:
                records = self._apply_turn_with_queue(
                    turn, duration_hint_s=duration_hint, now=now, input_label=inp_label
                )
            except Exception as exc:  # noqa: BLE001
                self._epoch += 1
                self._cancel_vla("backend_error")
                self.lease.clear()
                self._clear_queue("backend_error")
                self._last_summary = f"Backend error: {exc}"
                self._record_audit("block", f"Backend tool-result sync failed ({backend_id}): {exc}")
                return {
                    "type": "turn_result",
                    "ok": False,
                    "code": "backend_error",
                    "reason": str(exc),
                }

            for rec in records:
                if not rec.accepted:
                    self._record_audit("block", f"{rec.tool} blocked ({rec.reason})", detail=rec.args)
                elif "reverse_blocked" in rec.reason:
                    self._record_audit("block", "vx < 0 blocked in follow_person (no rear ToF)", detail=rec.args)
                elif rec.reason.startswith("queued:"):
                    arg_s = ", ".join(f"{k}={v}" for k, v in rec.args.items())
                    self._record_audit("info", f"Queued {rec.tool}({arg_s})" if arg_s else f"Queued {rec.tool}()")
                else:
                    arg_s = ", ".join(f"{k}={v}" for k, v in rec.args.items())
                    self._record_audit("ok", f"{rec.tool}({arg_s})" if arg_s else f"{rec.tool}()")

            if turn.end_session:
                self._epoch += 1
                self._cancel_vla("backend_end_session")
                self.lease.clear()
                self._clear_queue("backend_end_session")
                self.session.close("backend_end_session")
                self._record_audit("info", "Session closed by goodbye; REC LED off")

            if records:
                r0 = records[0]
                if "reverse_blocked" in r0.reason:
                    outcome = "vx < 0 blocked (no rear ToF)"
                elif not r0.accepted:
                    outcome = f"{r0.tool} blocked ({r0.reason})"
                elif self._action_queue:
                    outcome = _format_tool_label(ToolCall(r0.tool, r0.args))
                elif r0.tool == "run_skill":
                    outcome = f"skill: {r0.args.get('name', '')}"
                elif r0.tool == "set_velocity":
                    outcome = f"set_velocity(vx={r0.args.get('vx', 0)}, wz={r0.args.get('wz', 0)})"
                elif r0.tool == "follow_person":
                    outcome = f"follow_person(vx={r0.args.get('vx', 0)})"
                elif r0.tool == "approach_object":
                    outcome = _format_tool_label(ToolCall(r0.tool, r0.args))
                else:
                    outcome = r0.tool
            else:
                outcome = turn.spoken_text[:48] if turn.spoken_text else "no action"
            self._last_summary = f'"{inp_label}" → {outcome}'

            # Emit real pipeline transition after backend reply + supervisor dispatch.
            non_speak = [r for r in records if r.tool != "speak"]
            plan_detail = (
                ", ".join(_format_tool_label(ToolCall(r.tool, r.args)) for r in non_speak)[:52]
                if non_speak
                else "spoken reply"
            )
            used_vla = (not turn.end_session) and any(
                r.tool == "approach_object" and r.accepted and not r.reason.startswith("queued:")
                for r in records
            )
            all_rejected_now = bool(records) and all(not r.accepted for r in records)
            p_updates: dict[str, tuple[Any, float | None, str | None]] = {
                plan_stage: ("done", plan_ms, plan_detail),
            }
            has_queued_vla = (not turn.end_session) and any(
                r.tool == "approach_object" and r.accepted and r.reason.startswith("queued:")
                for r in records
            )
            if backend_id == "gemini_vla":
                if used_vla:
                    p_updates["vla"] = ("running", None, "starting loop...")
                    p_updates["servo"] = ("idle", None, "waiting")
                    p_updates["safety"] = ("idle", None, "armed")
                    p_updates["policy"] = ("idle", None, "standby")
                elif has_queued_vla:
                    p_updates["vla"] = ("idle", None, "queued")
                    p_updates["servo"] = ("idle", None, "queued")
                else:
                    p_updates["vla"] = ("skipped", None, "direct tool call")
                    p_updates["servo"] = ("skipped", None, "no visual target")
            if not used_vla:
                if all_rejected_now:
                    p_updates["safety"] = ("blocked", None, records[0].reason[:44])
                    p_updates["policy"] = ("idle", None, "not started")
                elif non_speak:
                    has_rev_blk = any("reverse_blocked" in r.reason for r in non_speak)
                    p_updates["safety"] = (
                        "blocked" if has_rev_blk else "done",
                        None,
                        "vx < 0 blocked" if has_rev_blk else "bounds & ToF ok",
                    )
                    moving = self.lease.active or self.daemon.supervisor.skills.is_busy
                    p_updates["policy"] = ("running" if moving else "done", None, outcome[:40])
                else:
                    p_updates["safety"] = ("done", None, "beak lip-sync")
                    p_updates["policy"] = ("done", None, "speak")
            ps = self._pipeline.update_many(trace_id, p_updates)
            if ps is not None:
                self._emit_event(ps)

            all_rejected = bool(records) and all(not r.accepted for r in records)
            base_spoken = turn.spoken_text
            if not base_spoken:
                for rec in records:
                    if rec.tool == "speak" and rec.accepted:
                        txt = str(rec.args.get("text", "")).strip()
                        if txt:
                            base_spoken = txt
                            break
            spoken = (
                f"Cannot run that right now ({records[0].reason})."
                if all_rejected
                else base_spoken
            )
            result = {
                "type": "turn_result",
                "ok": not all_rejected,
                "backend": backend_id,
                "input": text if text is not None else f"[audio {len(pcm16 or b'')} B]",
                "spoken_text": spoken,
                "end_session": turn.end_session,
                "records": [
                    {"tool": r.tool, "accepted": r.accepted, "reason": r.reason, "args": r.args}
                    for r in records
                ],
                "queued_steps": [s.label for s in self._action_queue],
                "summary": self._last_summary,
            }
            self._emit_event(result)
            return result

    async def submit_utterance(
        self,
        text: str,
        *,
        trigger: str = "text",
        snapshot_jpeg: bytes | None = None,
    ) -> dict[str, Any]:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("text must not be empty.")
        if len(cleaned) > MAX_TEXT_CHARS:
            raise ValueError(f"text exceeds {MAX_TEXT_CHARS} characters.")
        if trigger not in ("ptt", "text", "wake"):
            raise ValueError(f"Invalid trigger {trigger!r}; expected ptt, text, or wake.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._turn_executor,
            lambda: self._execute_turn_sync(
                text=cleaned, trigger=trigger, snapshot_jpeg=snapshot_jpeg
            ),
        )

    async def submit_audio_pcm(
        self,
        pcm16: bytes,
        *,
        sample_rate_hz: int = 16000,
        snapshot_jpeg: bytes | None = None,
    ) -> dict[str, Any]:
        if len(pcm16) == 0:
            raise ValueError("Audio payload is empty.")
        if len(pcm16) > MAX_AUDIO_BYTES:
            raise ValueError(f"Audio payload exceeds {MAX_AUDIO_BYTES} bytes.")
        if len(pcm16) % 2 != 0:
            raise ValueError("PCM16 audio payload length must be even.")
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or not (8000 <= sample_rate_hz <= 48000):
            raise ValueError(f"sample_rate_hz must be an int in [8000, 48000], got {sample_rate_hz!r}.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._turn_executor,
            lambda: self._execute_turn_sync(
                pcm16=pcm16,
                sample_rate_hz=int(sample_rate_hz),
                trigger="ptt",
                snapshot_jpeg=snapshot_jpeg,
            ),
        )


def _decode_b64_bounded(raw: Any, *, max_bytes: int, label: str) -> bytes:
    if not isinstance(raw, str):
        raise TypeError(f"{label} must be a base64 string.")
    # Quick upper-bound check before decoding to avoid large allocations.
    if len(raw) > ((max_bytes + 2) // 3) * 4 + 16:
        raise ValueError(f"{label} exceeds maximum size of {max_bytes} bytes.")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 in {label}: {exc}") from exc
    if len(data) > max_bytes:
        raise ValueError(f"{label} exceeds maximum size of {max_bytes} bytes.")
    return data


def _is_same_origin(request: web.Request) -> bool:
    fetch_site = request.headers.get("Sec-Fetch-Site")
    fetch_site_norm = fetch_site.strip().lower() if fetch_site is not None else None
    if fetch_site_norm is not None and fetch_site_norm not in ("same-origin", "none"):
        return False
    origin = request.headers.get("Origin")
    if not origin:
        fetch_mode = request.headers.get("Sec-Fetch-Mode")
        if fetch_mode is None:
            return True
        # Same-origin <img> / subresource requests legitimately omit Origin when
        # Sec-Fetch-Site is same-origin/none, whereas WebSocket handshakes always send Origin.
        return fetch_site_norm in ("same-origin", "none") and fetch_mode.strip().lower() != "websocket"
    parsed = urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    if any((parsed.path, parsed.params, parsed.query, parsed.fragment, parsed.username, parsed.password)):
        return False
    return parsed.netloc.lower() == request.host.lower()


def _csp_header(nonce: str | None = None) -> str:
    script_src = f"'self' 'nonce-{nonce}'" if nonce else "'self'"
    return (
        "default-src 'self'; "
        f"script-src {script_src}; "
        "style-src 'self'; "
        "img-src 'self' data: blob:; "
        "font-src 'self'; "
        "connect-src 'self' ws: wss:; "
        "media-src 'self' blob:; "
        "object-src 'none'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'"
    )


def create_app(
    controller: LiveSimController,
    *,
    static_dir: str | Path = DEFAULT_STATIC_DIR,
    vendor_dir: str | Path | None = None,
    fonts_dir: str | Path | None = None,
    manage_lifecycle: bool = True,
    admin_emails: Sequence[str] | str | None = None,
    trust_iap_headers: bool = False,
    telemetry: UsageTracker | None = None,
    mjpeg_orphan_grace_s: float = 10.0,
) -> web.Application:
    """Build the single-port ``aiohttp`` application for Microduck Live."""
    static_root = Path(static_dir).resolve()
    vendor_root = (Path(vendor_dir) if vendor_dir is not None else default_threejs_dir()).resolve()
    fonts_root = (Path(fonts_dir) if fonts_dir is not None else default_fonts_dir()).resolve()
    admins = parse_admin_emails(admin_emails)
    if telemetry is not None:
        controller.set_telemetry(telemetry)
    active_ws: set[web.WebSocketResponse] = set()
    live_clients: dict[int, tuple[str, str]] = {}
    max_mjpeg_streams = 3
    active_mjpeg_streams = 0

    def _caller_me(request: web.Request) -> dict[str, Any]:
        email = resolve_iap_user(request.headers, trust_iap_headers=trust_iap_headers)
        return {"email": email, "is_admin": bool(email is not None and email in admins)}

    def _live_users_snapshot() -> list[dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for user_label, connected_at in live_clients.values():
            rec = grouped.get(user_label)
            if rec is None:
                grouped[user_label] = {
                    "user": user_label,
                    "connected_at": connected_at,
                    "connections": 1,
                }
            else:
                rec["connections"] += 1
                if connected_at < rec["connected_at"]:
                    rec["connected_at"] = connected_at
        return sorted(grouped.values(), key=lambda x: x["connected_at"], reverse=True)

    async def on_response_prepare(_request: web.Request, resp: web.StreamResponse) -> None:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("Permissions-Policy", "microphone=(self)")
        resp.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Content-Security-Policy", _csp_header())

    app = web.Application(client_max_size=MAX_WS_MSG_BYTES)
    app.on_response_prepare.append(on_response_prepare)

    async def handle_index(_request: web.Request) -> web.Response:
        index_path = static_root / "index.html"
        if not index_path.is_file():
            raise web.HTTPNotFound(text="UI frontend index.html not found.")
        nonce = secrets.token_urlsafe(18)
        html = index_path.read_text(encoding="utf-8").replace("__CSP_NONCE__", nonce)
        return web.Response(
            text=html,
            content_type="text/html",
            charset="utf-8",
            headers={
                "Content-Security-Policy": _csp_header(nonce),
                "Cache-Control": "no-store",
            },
        )

    async def handle_static(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        ctype = ALLOWED_STATIC_FILES.get(name)
        if ctype is None:
            raise web.HTTPNotFound()
        path = (static_root / name).resolve()
        if path.parent != static_root or not path.is_file():
            raise web.HTTPNotFound()
        return web.Response(
            body=path.read_bytes(),
            headers={"Content-Type": ctype, "Cache-Control": "no-store"},
        )

    async def handle_font(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        if "/" in name or "\\" in name or ".." in name:
            raise web.HTTPNotFound()
        ctype = ALLOWED_FONT_SUFFIXES.get(Path(name).suffix.lower())
        if ctype is None:
            raise web.HTTPNotFound()
        for candidate_root in ((static_root / "fonts").resolve(), fonts_root):
            path = (candidate_root / name).resolve()
            if path.parent == candidate_root and path.is_file():
                return web.Response(
                    body=path.read_bytes(),
                    headers={"Content-Type": ctype, "Cache-Control": "public, max-age=86400"},
                )
        raise web.HTTPNotFound()

    async def handle_vendor(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        ctype = ALLOWED_VENDOR_FILES.get(name)
        if ctype is None:
            raise web.HTTPNotFound()
        path = (vendor_root / name).resolve()
        if path.parent != vendor_root or not path.is_file():
            raise web.HTTPNotFound(
                text=f"Missing cached Three.js asset {name}. Run: python3 scripts/fetch_assets.py --with-threejs"
            )
        return web.Response(
            body=path.read_bytes(),
            headers={"Content-Type": ctype, "Cache-Control": "public, max-age=86400"},
        )

    async def handle_admin_index(request: web.Request) -> web.Response:
        me = _caller_me(request)
        if not me["is_admin"]:
            return web.Response(
                status=403,
                text=(
                    "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
                    "<title>Admin access required · Microduck Live</title>"
                    "<link rel='stylesheet' href='/static/styles.css'></head>"
                    "<body class='admin-denied-body'><main class='admin-denied-card'>"
                    "<h1>Admin access required</h1>"
                    "<p>This view is restricted to configured admins.</p>"
                    "<a href='/'>Return to Microduck Live</a>"
                    "</main></body></html>"
                ),
                content_type="text/html",
                charset="utf-8",
                headers={"Cache-Control": "no-store"},
            )
        return await handle_index(request)

    async def handle_me(request: web.Request) -> web.Response:
        return web.json_response(_caller_me(request), headers={"Cache-Control": "no-store"})

    async def handle_admin_telemetry(request: web.Request) -> web.Response:
        if not _is_same_origin(request):
            raise web.HTTPForbidden(text="Cross-origin admin request rejected.")
        me = _caller_me(request)
        if not me["is_admin"]:
            raise web.HTTPForbidden(text="Admin access required.")
        raw_days = request.query.get("days", "30")
        try:
            days = max(1, min(90, int(raw_days)))
        except ValueError as exc:
            raise web.HTTPBadRequest(text="days must be an integer between 1 and 90.") from exc
        exclude_self = request.query.get("exclude_self", "false").strip().lower() in ("1", "true", "yes")
        excl = me["email"] if exclude_self else None
        live = _live_users_snapshot()
        if telemetry is None:
            summary = summarize_events([], days=days, exclude_user=excl, live_users=live, store_backend="disabled")
        else:
            loop = asyncio.get_running_loop()
            summary = await loop.run_in_executor(
                None,
                lambda: telemetry.summarize(days=days, exclude_user=excl, live_users=live),
            )
        return web.json_response(summary, headers={"Cache-Control": "no-store"})

    async def handle_scene(request: web.Request) -> web.Response:
        me = _caller_me(request)
        if telemetry is not None:
            telemetry.record(user=me["email"], kind="visit", text="Opened Microduck Live", meta={"surface": "stage"})
        payload = {
            "scene": controller.scene_meta,
            "config": controller.get_config_payload(),
            "state": controller.get_latest_state(),
            "me": me,
        }
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    async def handle_mesh(request: web.Request) -> web.Response:
        raw_id = request.match_info["id"]
        if not raw_id.isascii() or not raw_id.isdigit():
            raise web.HTTPNotFound()
        mid = int(raw_id)
        if not (0 <= mid < len(controller.mesh_blobs)):
            raise web.HTTPNotFound()
        accept_enc = request.headers.get("Accept-Encoding", "")
        headers = {
            "Content-Type": "application/octet-stream",
            "Cache-Control": "public, max-age=3600",
            "Vary": "Accept-Encoding",
        }
        if "gzip" in accept_enc.lower():
            headers["Content-Encoding"] = "gzip"
            return web.Response(body=controller.mesh_gz_blobs[mid], headers=headers)
        return web.Response(body=controller.mesh_blobs[mid], headers=headers)

    async def handle_health(_request: web.Request) -> web.Response:
        st = controller.get_latest_state()
        return web.json_response(
            {
                "ok": True,
                "seq": st["seq"] if st else 0,
                "hz": st["hz"] if st else 0.0,
                "backend": controller._active_backend_id,
                "estop": bool(st["estop"]) if st else False,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def handle_mjpeg(request: web.Request) -> web.StreamResponse:
        nonlocal active_mjpeg_streams
        if controller.mjpeg is None:
            raise web.HTTPNotFound(text="MJPEG fallback is disabled.")
        if not _is_same_origin(request):
            raise web.HTTPForbidden(text="Cross-origin MJPEG stream rejected.")
        if active_mjpeg_streams >= max_mjpeg_streams:
            raise web.HTTPTooManyRequests(text="Too many concurrent MJPEG streams.")
        active_mjpeg_streams += 1
        boundary = "mduckframe"
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
                "Cache-Control": "no-store",
            },
        )
        try:
            await resp.prepare(request)
            is_osmesa = os.environ.get("MUJOCO_GL", "").strip().lower() == "osmesa"
            orphan_grace = max(0.0, float(mjpeg_orphan_grace_s))
            no_ws_since: float | None = None
            last_active_ts = time.monotonic()
            while True:
                if request.transport is None or request.transport.is_closing():
                    break
                now = time.monotonic()
                if not active_ws:
                    if no_ws_since is None:
                        no_ws_since = now
                    elif (now - no_ws_since) >= orphan_grace:
                        break
                else:
                    no_ws_since = None
                jpg = await controller.mjpeg.render_jpeg()
                part = (
                    f"--{boundary}\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpg)}\r\n\r\n"
                ).encode("ascii") + jpg + b"\r\n"
                await asyncio.wait_for(resp.write(part), timeout=5.0)
                if is_osmesa:
                    st = controller.get_latest_state()
                    busy = bool(
                        controller._vla_active
                        or (
                            st is not None
                            and (
                                st.get("skill_phase") not in (None, "idle")
                                or abs(float(st.get("vx") or 0.0)) > 0.02
                                or abs(float(st.get("wz") or 0.0)) > 0.05
                            )
                        )
                    )
                    if busy:
                        last_active_ts = now
                    await asyncio.sleep(0.08 if (now - last_active_ts) < 1.5 else 0.35)
                else:
                    await asyncio.sleep(0.05)
        except (asyncio.CancelledError, asyncio.TimeoutError, ConnectionResetError, BrokenPipeError, RuntimeError):
            pass
        finally:
            active_mjpeg_streams -= 1
        return resp

    async def handle_head_cam(request: web.Request) -> web.Response:
        if controller._vla_grounder is None:
            raise web.HTTPNotFound(text="Head camera endpoint requires VLA mode.")
        if not _is_same_origin(request):
            raise web.HTTPForbidden(text="Cross-origin head camera request rejected.")
        jpg = await controller.get_head_cam_jpeg()
        if jpg is None:
            raise web.HTTPServiceUnavailable(text="Head camera frame unavailable.")
        return web.Response(
            body=jpg,
            headers={"Content-Type": "image/jpeg", "Cache-Control": "no-store"},
        )

    async def _handle_ws_op(
        ws: web.WebSocketResponse,
        msg: dict[str, Any],
        pending_turns: set[asyncio.Task[None]],
        ws_user: str | None = None,
    ) -> None:
        op = msg.get("op")
        if op in ("ping", "heartbeat"):
            controller.note_heartbeat()
            if op == "ping":
                await ws.send_json({"type": "pong", "ts": msg.get("ts")})
            return
        controller.note_heartbeat()

        def _spawn_turn(coro: Any) -> bool:
            if len(pending_turns) >= 4:
                coro.close()
                return False
            task = asyncio.create_task(coro)
            pending_turns.add(task)
            task.add_done_callback(pending_turns.discard)
            return True

        if op == "utterance":
            snap_raw = msg.get("snapshot_jpeg_b64")
            snap = (
                _decode_b64_bounded(snap_raw, max_bytes=MAX_SNAPSHOT_BYTES, label="snapshot_jpeg_b64")
                if snap_raw is not None
                else None
            )
            text = msg.get("text", "")
            raw_trigger = msg.get("trigger", "text")
            if not isinstance(raw_trigger, str):
                raise TypeError("trigger must be a string.")
            # Run without blocking the WS reader so an E-STOP message on the same
            # socket is still processed immediately while Gemini is thinking.
            async def _run_text() -> None:
                try:
                    t0 = time.monotonic()
                    controller.note_actor(ws_user)
                    res = await controller.submit_utterance(text, trigger=raw_trigger, snapshot_jpeg=snap)
                    if telemetry is not None:
                        tools = [
                            str(r.get("tool"))
                            for r in (res.get("records") or [])
                            if isinstance(r, dict) and r.get("accepted")
                        ]
                        telemetry.record(
                            user=ws_user,
                            kind="command",
                            text=text,
                            meta={
                                "backend": res.get("backend") or controller._active_backend_id,
                                "trigger": raw_trigger,
                                "scenario": controller._active_scenario_id,
                                "tools": tools,
                                "ok": bool(res.get("ok")),
                                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                            },
                        )
                    if not res.get("ok") and not ws.closed:
                        await ws.send_json(res)
                except (TypeError, ValueError) as exc:
                    if not ws.closed:
                        await ws.send_json({"type": "error", "code": "invalid_request", "message": str(exc)})
                except (asyncio.CancelledError, ConnectionResetError):
                    pass
                except Exception:
                    logger.exception("Unexpected error while handling voice turn.")
                    if not ws.closed:
                        await ws.send_json(
                            {"type": "error", "code": "internal_error", "message": "Internal turn execution error."}
                        )

            if not _spawn_turn(_run_text()):
                await ws.send_json({"type": "error", "code": "busy", "message": "Too many queued voice turns."})
            return

        if op == "audio_pcm":
            pcm = _decode_b64_bounded(msg.get("pcm16_b64"), max_bytes=MAX_AUDIO_BYTES, label="pcm16_b64")
            sr = msg.get("sample_rate_hz", 16000)
            snap_raw = msg.get("snapshot_jpeg_b64")
            snap = (
                _decode_b64_bounded(snap_raw, max_bytes=MAX_SNAPSHOT_BYTES, label="snapshot_jpeg_b64")
                if snap_raw is not None
                else None
            )

            async def _run_audio() -> None:
                try:
                    t0 = time.monotonic()
                    controller.note_actor(ws_user)
                    res = await controller.submit_audio_pcm(pcm, sample_rate_hz=sr, snapshot_jpeg=snap)
                    if telemetry is not None:
                        dur_s = round(len(pcm) / max(1, 2 * int(sr)), 1)
                        tools = [
                            str(r.get("tool"))
                            for r in (res.get("records") or [])
                            if isinstance(r, dict) and r.get("accepted")
                        ]
                        telemetry.record(
                            user=ws_user,
                            kind="command",
                            text=f"[voice {dur_s:.1f}s]",
                            meta={
                                "backend": res.get("backend") or controller._active_backend_id,
                                "trigger": "audio_pcm",
                                "scenario": controller._active_scenario_id,
                                "tools": tools,
                                "ok": bool(res.get("ok")),
                                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                            },
                        )
                    if not res.get("ok") and not ws.closed:
                        await ws.send_json(res)
                except (TypeError, ValueError) as exc:
                    if not ws.closed:
                        await ws.send_json({"type": "error", "code": "invalid_request", "message": str(exc)})
                except (asyncio.CancelledError, ConnectionResetError):
                    pass
                except Exception:
                    logger.exception("Unexpected error while handling voice turn.")
                    if not ws.closed:
                        await ws.send_json(
                            {"type": "error", "code": "internal_error", "message": "Internal turn execution error."}
                        )

            if not _spawn_turn(_run_audio()):
                await ws.send_json({"type": "error", "code": "busy", "message": "Too many queued voice turns."})
            return

        if op == "quick_skill":
            sk_name = str(msg.get("name", ""))
            res = controller.run_quick_skill(sk_name, hold_s=msg.get("hold_s"))
            if telemetry is not None:
                telemetry.record(user=ws_user, kind="skill", text=sk_name, meta={"ok": bool(res.get("ok"))})
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "stop":
            res = controller.stop_motion()
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "close_session":
            res = controller.close_session()
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "estop":
            reason = str(msg.get("reason", "operator_estop"))
            res = controller.trigger_estop(reason)
            if telemetry is not None:
                telemetry.record(user=ws_user, kind="safety", text=f"E-STOP ({reason})", meta={"action": "estop"})
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "reset_estop":
            raw_op = msg.get("operator")
            raw_reset_pose = msg.get("reset_pose", False)
            if not isinstance(raw_op, str):
                raise TypeError("operator must be a non-empty string.")
            if not isinstance(raw_reset_pose, bool):
                raise TypeError("reset_pose must be a boolean.")
            res = controller.reset_estop(operator=raw_op, reset_pose=raw_reset_pose)
            if telemetry is not None:
                telemetry.record(
                    user=ws_user,
                    kind="safety",
                    text=f"E-STOP cleared ({raw_op.strip()[:80]})",
                    meta={"action": "reset_estop", "operator": raw_op.strip()[:80]},
                )
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "reset_sim":
            res = controller.reset_sim()
            if telemetry is not None:
                telemetry.record(user=ws_user, kind="safety", text="Reset to STAND", meta={"action": "reset_sim"})
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "set_obstacle":
            raw_rel = msg.get("relative", False)
            res = controller.set_obstacle(
                enabled=msg.get("enabled"),
                x_m=msg.get("x_m"),
                relative=raw_rel,
            )
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "set_camera":
            res = controller.set_camera_preset(str(msg.get("mode", "")))
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "set_led_fault":
            res = controller.set_led_fault(enabled=msg.get("enabled"))
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "set_backend":
            be_id = str(msg.get("backend", ""))
            res = controller.set_backend(be_id)
            if telemetry is not None and res.get("ok"):
                telemetry.record(user=ws_user, kind="backend", text=be_id, meta={"ok": True})
            await ws.send_json({"type": "ack", "op": op, **res})
        elif op == "set_scenario":
            raw_reset = msg.get("reset_robot", True)
            if not isinstance(raw_reset, bool):
                raise TypeError("reset_robot must be a boolean.")
            sc_id = str(msg.get("scenario_id", ""))
            res = controller.set_scenario(sc_id, reset_robot=raw_reset)
            if telemetry is not None and res.get("ok"):
                telemetry.record(user=ws_user, kind="scenario", text=sc_id, meta={"ok": True})
            await ws.send_json({"type": "ack", "op": op, **res})
        else:
            await ws.send_json({"type": "error", "code": "unknown_op", "message": f"Unknown op: {op!r}"})

    async def handle_ws(request: web.Request) -> web.StreamResponse:
        if not _is_same_origin(request):
            raise web.HTTPForbidden(text="Cross-origin WebSocket connection rejected.")
        ws = web.WebSocketResponse(max_msg_size=MAX_WS_MSG_BYTES, heartbeat=15.0)
        await ws.prepare(request)
        active_ws.add(ws)
        loop = asyncio.get_running_loop()
        ev_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        ws_user = _caller_me(request)["email"]
        cid = id(ws)
        live_clients[cid] = (ws_user or "anonymous", now_iso())
        if telemetry is not None:
            telemetry.record(user=ws_user, kind="visit", text="Connected live session", meta={"surface": "stage"})
        controller.register_client(cid, loop, ev_queue)
        await ws.send_str(json.dumps(controller.get_pipeline_snapshot(), separators=(",", ":")))
        sc_snap = controller.get_scenario_snapshot()
        if sc_snap is not None:
            await ws.send_str(json.dumps(sc_snap, separators=(",", ":")))

        async def _pump_state() -> None:
            interval = 1.0 / controller.stream_hz
            last_seq = -1
            try:
                while not ws.closed:
                    st = controller.get_latest_state()
                    if st is not None and st["seq"] != last_seq:
                        last_seq = st["seq"]
                        await ws.send_str(json.dumps(st, separators=(",", ":")))
                    await asyncio.sleep(interval)
            except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
                pass

        async def _pump_events() -> None:
            try:
                while not ws.closed:
                    ev = await ev_queue.get()
                    await ws.send_str(json.dumps(ev, separators=(",", ":")))
            except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
                pass

        pending_turns: set[asyncio.Task[None]] = set()
        state_task = asyncio.create_task(_pump_state())
        event_task = asyncio.create_task(_pump_events())
        try:
            async for raw in ws:
                if raw.type == WSMsgType.TEXT:
                    if len(raw.data.encode("utf-8")) > MAX_WS_MSG_BYTES:
                        await ws.send_json({"type": "error", "code": "payload_too_large", "message": "Message too large."})
                        continue
                    try:
                        parsed = json.loads(raw.data)
                    except json.JSONDecodeError as exc:
                        await ws.send_json({"type": "error", "code": "invalid_json", "message": str(exc)})
                        continue
                    if not isinstance(parsed, dict):
                        await ws.send_json({"type": "error", "code": "invalid_request", "message": "Expected JSON object."})
                        continue
                    try:
                        await _handle_ws_op(ws, parsed, pending_turns, ws_user=ws_user)
                    except (TypeError, ValueError) as exc:
                        code = "payload_too_large" if "exceeds" in str(exc) else "invalid_request"
                        await ws.send_json({"type": "error", "code": code, "message": str(exc)})
                    except Exception:
                        logger.exception("WebSocket op error")
                        await ws.send_json({"type": "error", "code": "internal_error", "message": "Command failed."})
                elif raw.type == WSMsgType.BINARY:
                    if len(raw.data) > MAX_AUDIO_BYTES:
                        await ws.send_json({"type": "error", "code": "payload_too_large", "message": "Binary audio exceeds 2 MiB."})
                        continue
                    await ws.send_json({"type": "error", "code": "unsupported_binary", "message": "Send JSON op='audio_pcm' with pcm16_b64."})
                elif raw.type == WSMsgType.ERROR:
                    logger.warning("WebSocket error: %s", ws.exception())
                    break
        finally:
            state_task.cancel()
            event_task.cancel()
            for t in list(pending_turns):
                t.cancel()
            await asyncio.gather(state_task, event_task, *pending_turns, return_exceptions=True)
            controller.unregister_client(cid, ev_queue)
            live_clients.pop(cid, None)
            active_ws.discard(ws)
        return ws

    app.router.add_get("/", handle_index)
    app.router.add_get("/admin", handle_admin_index)
    app.router.add_get("/admin/", handle_admin_index)
    app.router.add_get("/static/{name}", handle_static)
    app.router.add_get("/static/fonts/{name}", handle_font)
    app.router.add_get("/vendor/{name}", handle_vendor)
    app.router.add_get("/api/me", handle_me)
    app.router.add_get("/api/admin/telemetry", handle_admin_telemetry)
    app.router.add_get("/api/scene", handle_scene)
    app.router.add_get("/api/mesh/{id}.bin", handle_mesh)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/frame.mjpg", handle_mjpeg)
    app.router.add_get("/api/head_cam.jpg", handle_head_cam)
    app.router.add_get("/ws", handle_ws)

    async def _on_startup(_app: web.Application) -> None:
        if manage_lifecycle:
            controller.start()

    async def _on_shutdown(_app: web.Application) -> None:
        for ws in list(active_ws):
            await ws.close(code=1001, message=b"server shutdown")
        if manage_lifecycle:
            controller.close()
        if telemetry is not None:
            telemetry.close()

    app.on_startup.append(_on_startup)
    app.on_shutdown.append(_on_shutdown)
    return app
