"""Wake-word-gated Cloud Multimodal Live relay session with fail-closed REC LED.

Privacy & safety invariants (spec Slice 4 / D8a):
  - Session stays CLOSED until an explicit local wake-word or button event fires.
  - **Fail-closed REC LED:** if ``RecLedController.set_recording(True)`` returns
    ``False`` or raises, the cloud session is NEVER opened and zero audio/video
    frames leave the host.
  - Enforces BOTH ``idle_timeout_s`` and a hard ``max_session_s`` wall-clock cap.
  - Always turns the REC LED off when the session closes (including on error/e-stop).
  - Exposes ONLY bounded tool calls (``set_velocity``, ``follow_person``,
    ``set_head_pose``, ``run_skill``, ``stop``, ``speak``); every command passes
    through ``SafetySupervisor``. Cloud tools can NEVER trigger raw torques or
    reset a latched local emergency stop.
  - Keeps ``mouth="robot"``: ``speak`` computes a simple speech-envelope mouth
    angle in ``[MOUTH_CLOSED, MOUTH_OPEN]`` and writes it via ``submit_mouth``.
  - Note: before deploying with real children on physical hardware, complete the
    under-13/COPPA and non-training data-retention review for the chosen cloud
    API account (tracked as a hardware-gate prerequisite, not bypassed in code).
"""

from __future__ import annotations

import io
import logging
import math
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from microduck_tpu.envs.layout import MOUTH_CLOSED, MOUTH_OPEN
from microduck_tpu.relay.safety import Posture, SafetyLimits, SafetySupervisor

logger = logging.getLogger(__name__)


class RecLedError(RuntimeError):
    """Raised when the physical/simulated camera+mic REC LED fails to engage."""


class RecLedController(Protocol):
    def set_recording(self, active: bool) -> bool:
        """Set recording indicator state; return True only when verified active/off."""
        ...


class SimulatedRecLed:
    """In-memory REC LED controller for simulation & fail-closed fault-injection tests."""

    def __init__(self, *, fail_on_enable: bool = False, raise_on_enable: bool = False) -> None:
        self.active = False
        self.fail_on_enable = fail_on_enable
        self.raise_on_enable = raise_on_enable
        self.transitions: list[bool] = []

    def set_recording(self, active: bool) -> bool:
        if active and self.raise_on_enable:
            raise OSError("REC LED GPIO write failed")
        if active and self.fail_on_enable:
            return False
        self.active = bool(active)
        self.transitions.append(self.active)
        return True


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CloudTurn:
    """One response from a Cloud Multimodal Live backend."""

    spoken_text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    end_session: bool = False


class CloudLiveBackend(Protocol):
    """Abstract interface for a Cloud Multimodal Live session."""

    backend_name: str

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None: ...
    def send_text(self, text: str) -> CloudTurn: ...
    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None: ...
    def send_video_jpeg(self, jpeg_bytes: bytes) -> None: ...
    def close(self) -> None: ...


class ScriptedLiveBackend:
    """Deterministic local rehearsal backend for offline sim tests (NOT a live cloud call)."""

    backend_name = "scripted_rehearsal"

    def __init__(self, routes: dict[str, CloudTurn] | None = None) -> None:
        self.routes = dict(routes or {})
        self.is_open = False
        self.open_count = 0
        self.close_count = 0
        self.received_texts: list[str] = []
        self.received_audio_bytes = 0
        self.received_video_frames = 0
        self.last_tools: list[dict[str, Any]] = []

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None:
        self.is_open = True
        self.open_count += 1
        self.last_tools = list(tool_declarations)

    def send_text(self, text: str) -> CloudTurn:
        if not self.is_open:
            raise RuntimeError("ScriptedLiveBackend is not open.")
        self.received_texts.append(text)
        key = text.strip().lower()
        if key in self.routes:
            return self.routes[key]
        for pattern, turn in self.routes.items():
            if pattern in key:
                return turn
        return CloudTurn(spoken_text="Quack! I heard you.")

    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
        if not self.is_open:
            raise RuntimeError("ScriptedLiveBackend is not open.")
        self.received_audio_bytes += len(pcm16)
        return None

    def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
        if not self.is_open:
            raise RuntimeError("ScriptedLiveBackend is not open.")
        self.received_video_frames += 1

    def close(self) -> None:
        if self.is_open:
            self.is_open = False
            self.close_count += 1


def _pcm16_to_wav(pcm16: bytes, sample_rate_hz: int) -> bytes:
    """Wrap mono signed 16-bit little-endian PCM bytes in a 44-byte WAV container."""
    if isinstance(sample_rate_hz, bool) or int(sample_rate_hz) <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz!r}.")
    if len(pcm16) % 2 != 0:
        raise ValueError(f"PCM16 payload length must be even, got {len(pcm16)} bytes.")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate_hz))
        wf.writeframes(pcm16)
    return buf.getvalue()


class GeminiLiveBackend:
    """Optional ``google-genai`` adapter for non-streaming, turn-based Gemini chat sessions.

    Uses synchronous ``client.chats.create`` / ``send_message`` (turn-based
    ``generateContent`` with tool calling, NOT the bidirectional streaming
    WebSocket Gemini Live API). Lazy-imports ``google.genai`` so offline
    simulation and unit tests have zero cloud SDK or API-key requirement.
    Requires ``GEMINI_API_KEY`` or Vertex AI ADC (``vertexai=True``) when opened.
    """

    backend_name = "gemini_genai"

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        vertexai: bool = False,
        project: str | None = None,
        location: str = "us-central1",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.vertexai = vertexai
        self.project = project
        self.location = location
        self.api_key = api_key
        self._client: Any = None
        self._chat: Any = None
        self._config: Any = None
        self._latest_jpeg: bytes | None = None
        self._pending_function_calls: list[str] = []
        self._pending_tool_responses: list[tuple[str, dict[str, Any]]] = []

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None:
        from google import genai
        from google.genai import types

        self.close()
        if self.vertexai:
            self._client = genai.Client(vertexai=True, project=self.project, location=self.location)
        else:
            self._client = genai.Client(api_key=self.api_key)
        try:
            self._config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(function_declarations=tool_declarations)],
                temperature=0.4,
            )
            self._chat = self._client.chats.create(model=self.model, config=self._config)
        except Exception:
            self.close()
            raise

    def submit_tool_results(self, records: Sequence[DispatchRecord]) -> None:
        """Queue tool execution results as ``function_response`` parts for the next chat turn."""
        for rec in records:
            self._pending_tool_responses.append(
                (rec.tool, {"accepted": bool(rec.accepted), "reason": str(rec.reason)})
            )
            if rec.tool in self._pending_function_calls:
                self._pending_function_calls.remove(rec.tool)

    def _send_parts(self, user_part: Any) -> tuple[str, tuple[ToolCall, ...]]:
        from google.genai import types

        fn_parts: list[Any] = [
            types.Part.from_function_response(name=name, response=payload)
            for name, payload in self._pending_tool_responses
        ]
        for name in self._pending_function_calls:
            fn_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"accepted": False, "reason": "not_executed"},
                )
            )
        if fn_parts:
            # Flush pending tool responses in their own turn BEFORE sending the new
            # user message; Vertex AI / Gemini ignores or misattributes user text
            # bundled into a function_response turn.
            self._pending_tool_responses.clear()
            self._pending_function_calls.clear()
            tool_cfg_cls = getattr(types, "ToolConfig", None)
            fc_cfg_cls = getattr(types, "FunctionCallingConfig", None)
            mode_enum = getattr(types, "FunctionCallingConfigMode", None)
            if tool_cfg_cls is not None and fc_cfg_cls is not None and mode_enum is not None:
                ack_cfg = types.GenerateContentConfig(
                    tool_config=tool_cfg_cls(
                        function_calling_config=fc_cfg_cls(mode=mode_enum.NONE)
                    ),
                    max_output_tokens=32,
                )
                self._chat.send_message(fn_parts, config=ack_cfg)
            else:
                self._chat.send_message(fn_parts)

        parts: list[Any] = [user_part]
        if self._latest_jpeg is not None:
            parts.append(types.Part.from_bytes(data=self._latest_jpeg, mime_type="image/jpeg"))
            self._latest_jpeg = None

        resp = self._chat.send_message(parts)
        calls = tuple(
            ToolCall(name=str(fc.name), args=dict(fc.args or {}))
            for fc in (getattr(resp, "function_calls", None) or [])
        )
        self._pending_function_calls = [c.name for c in calls]
        candidates = getattr(resp, "candidates", None)
        if candidates:
            text_chunks: list[str] = []
            content = getattr(candidates[0], "content", None)
            for part in (getattr(content, "parts", None) or []):
                if getattr(part, "thought", False):
                    continue
                t = getattr(part, "text", None)
                if isinstance(t, str) and t.strip():
                    text_chunks.append(t.strip())
            spoken = " ".join(text_chunks)
        else:
            spoken = str(getattr(resp, "text", "") or "")
        return spoken, calls

    def send_text(self, text: str) -> CloudTurn:
        if self._chat is None:
            raise RuntimeError("GeminiLiveBackend is not open.")
        spoken, calls = self._send_parts(text)
        return CloudTurn(spoken_text=spoken, tool_calls=calls)

    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
        if self._chat is None:
            raise RuntimeError("GeminiLiveBackend is not open.")
        from google.genai import types

        wav_bytes = _pcm16_to_wav(pcm16, sample_rate_hz)
        part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")
        spoken, calls = self._send_parts(part)
        if not spoken and not calls:
            return None
        return CloudTurn(spoken_text=spoken, tool_calls=calls)

    def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
        if self._chat is None:
            raise RuntimeError("GeminiLiveBackend is not open.")
        self._latest_jpeg = jpeg_bytes

    def close(self) -> None:
        client = self._client
        self._chat = None
        self._client = None
        self._config = None
        self._latest_jpeg = None
        self._pending_function_calls.clear()
        self._pending_tool_responses.clear()
        if client is not None and callable(getattr(client, "close", None)):
            client.close()


def build_tool_declarations(
    skill_names: Sequence[str],
    *,
    limits: SafetyLimits | None = None,
    enable_vla: bool = False,
) -> list[dict[str, Any]]:
    """Bounded function-calling schema exposed to the cloud model (zero raw-torque tools)."""
    lim = limits or SafetyLimits()
    (np_lo, np_hi), (hp_lo, hp_hi), (hy_lo, hy_hi), (hr_lo, hr_hi) = lim.head_limits
    tools: list[dict[str, Any]] = [
        {
            "name": "set_velocity",
            "description": (
                "Command bounded walking velocity (m/s, rad/s). Clamped and ToF-gated onboard. "
                "The walking policy has a standstill deadband below |vx| < 0.17 m/s and |vy| < 0.16 m/s; "
                "use vx=0.23 for normal walk forward, vx=0.18 for slow walk, vx=0.28 for fast walk, "
                "vx=-0.23 for walk backward, vy=±0.18 for strafe left/right, and wz=±0.75 for turn left/right."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "vx": {
                        "type": "NUMBER",
                        "description": (
                            f"Forward speed in m/s ({lim.min_vx} to {lim.max_vx}). "
                            "Use 0.23 normal, 0.18 slow, 0.28 fast, -0.23 backward (never between -0.16 and +0.16)."
                        ),
                    },
                    "vy": {
                        "type": "NUMBER",
                        "description": (
                            f"Lateral speed in m/s ({-lim.max_vy} to {lim.max_vy}). "
                            "Use +0.18 strafe left, -0.18 strafe right."
                        ),
                    },
                    "wz": {
                        "type": "NUMBER",
                        "description": (
                            f"Yaw rate in rad/s ({-lim.max_wz} to {lim.max_wz}). "
                            "Use +0.75 turn left, -0.75 turn right."
                        ),
                    },
                    "duration_s": {
                        "type": "NUMBER",
                        "description": "Optional duration in seconds (0.5 to 6.0; default ~2.2). Set when chaining multi-step moves.",
                    },
                },
                "required": ["vx"],
            },
        },
        {
            "name": "follow_person",
            "description": "Approach/track a visible person. Reverse (vx < 0) is strictly blocked onboard.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "vx": {
                        "type": "NUMBER",
                        "description": (
                            f"Non-negative forward speed (0.0 to {lim.max_vx:.2f} m/s; "
                            "use 0.22 normal, >=0.16 to clear standstill deadband)."
                        ),
                    },
                    "wz": {
                        "type": "NUMBER",
                        "description": f"Yaw turn rate toward target ({-lim.max_wz} to {lim.max_wz} rad/s).",
                    },
                    "duration_s": {
                        "type": "NUMBER",
                        "description": "Optional duration in seconds (0.5 to 6.0; default ~3.0).",
                    },
                },
                "required": ["vx", "wz"],
            },
        },
        {
            "name": "set_head_pose",
            "description": "Set head/neck joint deltas [rad] from HOME.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "neck_pitch": {"type": "NUMBER", "description": f"Delta in rad ({np_lo} to {np_hi})."},
                    "head_pitch": {"type": "NUMBER", "description": f"Delta in rad ({hp_lo} to {hp_hi})."},
                    "head_yaw": {"type": "NUMBER", "description": f"Delta in rad ({hy_lo} to {hy_hi})."},
                    "head_roll": {"type": "NUMBER", "description": f"Delta in rad ({hr_lo} to {hr_hi})."},
                },
            },
        },
        {
            "name": "run_skill",
            "description": f"Trigger a verified onboard ONNX skill. Available: {list(skill_names)}.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING", "enum": list(skill_names) if skill_names else ["none"]},
                    "hold_s": {"type": "NUMBER", "description": "Hold duration in seconds (0.5 to 10.0)."},
                },
                "required": ["name"],
            },
        },
        {
            "name": "stop",
            "description": "Stop walking and smoothly unwind any active held-pose skill.",
            "parameters": {"type": "OBJECT", "properties": {}},
        },
        {
            "name": "speak",
            "description": "Speak a short friendly line with robot-owned beak lip-sync.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "text": {"type": "STRING"},
                    "duration_s": {"type": "NUMBER"},
                },
                "required": ["text"],
            },
        },
    ]
    if enable_vla:
        tools.append(
            {
                "name": "approach_object",
                "description": (
                    "Hand off closed-loop visual navigation to the TPU Vision-Language-Action (VLA) "
                    "model to walk to a visible object (e.g. 'orange ball', 'red cube', "
                    "'yellow cylinder', 'tall red cylinder'), and optionally trigger one installed "
                    "onboard skill on arrival. Use ONLY when the user asks to go to, approach, or "
                    "interact with a visible object; for in-place skills or blind walking/turning, "
                    "call run_skill or set_velocity directly."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "target": {
                            "type": "STRING",
                            "description": (
                                "Concise visual phrase naming the target object (include color "
                                "and shape, e.g. 'orange ball', 'red cube', 'tall red cylinder')."
                            ),
                        },
                        "follow_up_skill": {
                            "type": "STRING",
                            "enum": ["none", *skill_names] if skill_names else ["none"],
                            "description": (
                                "Optional installed skill to run automatically once Microduck "
                                "arrives at the object, or 'none'."
                            ),
                        },
                    },
                    "required": ["target"],
                },
            }
        )
    return tools


VLA_SYSTEM_INSTRUCTION_ADDENDUM = (
    " You also have the approach_object tool backed by a live Vision-Language-Action (VLA) model "
    "running on TPU. Whenever the user asks to walk to, go to, head to, or approach a visible "
    "object (optionally followed by a trick like bowing, tilting, peeking, crouching, or "
    "stargazing), invoke ONE approach_object(target=..., follow_up_skill=...) call and do NOT "
    "emit separate set_velocity or run_skill calls for that approach or follow-up. "
    "Include both color and shape in target (for example 'red cube' or 'tall red cylinder'). "
    "If the user requests a trick or walk with no target object (such as 'do a moonwalk' or "
    "'owl look'), call run_skill or set_velocity directly without calling approach_object."
)


DEFAULT_SYSTEM_INSTRUCTION = (
    "You are Microduck, a small expressive bipedal companion robot. "
    "Keep spoken replies to 1 short, warm sentence. "
    "Whenever the user asks you to greet, bow, look around, walk, turn, lean, "
    "follow, or do a trick, ALWAYS invoke the matching declared tool "
    "(run_skill, set_velocity, follow_person, set_head_pose, or stop) in addition "
    "to replying. For multi-step requests such as 'walk backward, turn left, then bow', "
    "emit ALL steps in order as multiple tool calls in a single turn (include duration_s, "
    "e.g. 2.0, on each set_velocity or follow_person call); the robot queues and executes "
    "them sequentially with a short settle pause. Each velocity command automatically times "
    "out after a few seconds, so if the user repeats a command like 'walk forward' or "
    "'turn left', ALWAYS call the tool again rather than assuming you are still moving. "
    "If a requested skill is not installed, say so clearly and offer an installed skill "
    "instead. Never attempt unsafe or unverified moves."
)


@dataclass(frozen=True)
class SessionConfig:
    wake_phrases: tuple[str, ...] = ("hey duck", "hi duck", "okay duck")
    idle_timeout_s: float = 15.0
    max_session_s: float = 120.0
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.idle_timeout_s)
            or not math.isfinite(self.max_session_s)
            or self.idle_timeout_s <= 0
            or self.max_session_s <= 0
        ):
            raise ValueError("idle_timeout_s and max_session_s must be finite and positive.")
        if self.idle_timeout_s > self.max_session_s:
            raise ValueError("idle_timeout_s must not exceed max_session_s.")


@dataclass(frozen=True)
class DispatchRecord:
    tool: str
    accepted: bool
    reason: str
    args: dict[str, Any] = field(default_factory=dict)


class RelaySession:
    """Wake-word-gated, fail-closed-LED relay connecting a cloud backend to ``SafetySupervisor``."""

    def __init__(
        self,
        *,
        backend: CloudLiveBackend,
        supervisor: SafetySupervisor,
        rec_led: RecLedController,
        config: SessionConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        enable_vla: bool = False,
        on_approach_object: Callable[[str, str | None, Posture], tuple[bool, str]] | None = None,
    ) -> None:
        self.backend = backend
        self.supervisor = supervisor
        self.rec_led = rec_led
        self.config = config or SessionConfig()
        self._clock = clock
        self.enable_vla = bool(enable_vla)
        self._on_approach_object = on_approach_object

        self._open = False
        self._opened_at: float = 0.0
        self._last_activity: float = 0.0
        self._close_reason: str = "init"
        self._speech_until: float = 0.0
        self._last_spoken: str = ""
        self.audit_log: list[DispatchRecord] = []

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def close_reason(self) -> str:
        return self._close_reason

    @property
    def elapsed_s(self) -> float:
        if not self._open:
            return 0.0
        return max(0.0, self._clock() - self._opened_at)

    @property
    def last_spoken(self) -> str:
        return self._last_spoken

    def matches_wake_word(self, transcript: str) -> bool:
        low = transcript.strip().lower()
        return any(phrase.strip().lower() in low for phrase in self.config.wake_phrases if phrase.strip())

    def refresh_activity(self) -> bool:
        """Poll timeouts and refresh activity timestamp only if the session stays open.

        Never implicitly re-opens a timed-out session (preserves wake-word and
        ``max_session_s`` privacy gates).
        """
        if not self._open:
            return False
        if self.poll_timeouts() is not None:
            return False
        self._last_activity = self._clock()
        return True

    def open_on_trigger(self, *, trigger: str = "wake_word") -> bool:
        """Open a cloud session ONLY after verifying the REC LED engaged."""
        self.poll_timeouts()
        if self.supervisor.estop.engaged:
            if self._open:
                self.close("estop")
            self._close_reason = "blocked_by_estop"
            return False
        if self._open:
            self._last_activity = self._clock()
            return True

        # Fail-closed REC LED gate BEFORE opening any cloud connection.
        try:
            led_ok = self.rec_led.set_recording(True) is True
        except Exception as exc:
            self._close_reason = f"rec_led_error:{exc}"
            self._safe_led_off()
            raise RecLedError(f"Refusing to open cloud session: REC LED failed ({exc})") from exc
        if not led_ok:
            self._close_reason = "rec_led_refused"
            self._safe_led_off()
            raise RecLedError("Refusing to open cloud session: REC LED returned False.")

        try:
            tools = build_tool_declarations(
                self.supervisor.skills.registered_names,
                limits=self.supervisor.limits,
                enable_vla=self.enable_vla,
            )
            sys_instr = self.config.system_instruction
            if self.enable_vla:
                sys_instr = f"{sys_instr}{VLA_SYSTEM_INSTRUCTION_ADDENDUM}"
            self.backend.open(
                tool_declarations=tools,
                system_instruction=sys_instr,
            )
        except Exception as exc:
            self._close_reason = f"backend_open_failed:{exc}"
            self._safe_led_off()
            raise

        now = self._clock()
        self._open = True
        self._opened_at = now
        self._last_activity = now
        self._close_reason = f"open:{trigger}"
        return True

    def _safe_led_off(self) -> None:
        try:
            if not self.rec_led.set_recording(False):
                logger.warning("REC LED returned False when turning off.")
        except Exception:
            logger.exception("Failed to turn off REC LED.")

    def close(self, reason: str = "closed") -> None:
        self._speech_until = 0.0
        try:
            if self._open:
                try:
                    self.backend.close()
                finally:
                    self._open = False
        finally:
            self._safe_led_off()
            self._close_reason = reason
            self.supervisor.submit_mouth(MOUTH_CLOSED)

    def poll_timeouts(self) -> str | None:
        """Enforce idle timeout, hard max-session cap, e-stop, and lip-sync mouth envelope."""
        now = self._clock()
        # Update robot-owned mouth lip-sync envelope while speaking.
        if now < self._speech_until and not self.supervisor.estop.engaged:
            phase = 2.0 * math.pi * 5.0 * now
            angle = MOUTH_CLOSED + 0.32 * abs(math.sin(phase))
            self.supervisor.submit_mouth(min(angle, MOUTH_OPEN))
        else:
            self.supervisor.submit_mouth(MOUTH_CLOSED)

        if not self._open:
            return None
        if self.supervisor.estop.engaged:
            self.close("estop")
            return "estop"
        if (now - self._opened_at) >= self.config.max_session_s:
            self.close("max_session_timeout")
            return "max_session_timeout"
        if (now - self._last_activity) >= self.config.idle_timeout_s:
            self.close("idle_timeout")
            return "idle_timeout"
        return None

    def handle_utterance(
        self,
        text: str,
        *,
        posture: Posture,
        auto_wake: bool = True,
    ) -> list[DispatchRecord]:
        """Process a user utterance (stays closed if no wake word and session is closed)."""
        self.poll_timeouts()
        if not self._open:
            if auto_wake and self.matches_wake_word(text):
                if not self.open_on_trigger(trigger="wake_word"):
                    return [DispatchRecord("session_open", False, self._close_reason)]
            else:
                return [DispatchRecord("session_gate", False, "session_closed_no_wake_word")]

        self._last_activity = self._clock()
        try:
            turn = self.backend.send_text(text)
        except Exception:
            self.close("backend_error")
            raise
        records = self._apply_turn(turn, posture=posture)
        if turn.end_session:
            self.close("backend_end_session")
        return records

    def stream_audio(self, pcm16: bytes, *, posture: Posture, sample_rate_hz: int = 16000) -> list[DispatchRecord]:
        """Forward PCM16 audio ONLY while session is open (and REC LED is verified on)."""
        self.poll_timeouts()
        if not self._open:
            return []
        self._last_activity = self._clock()
        try:
            turn = self.backend.send_audio_pcm(pcm16, sample_rate_hz=sample_rate_hz)
        except Exception:
            self.close("backend_error")
            raise
        if turn is None:
            return []
        records = self._apply_turn(turn, posture=posture)
        if turn.end_session:
            self.close("backend_end_session")
        return records

    def stream_video_jpeg(self, jpeg_bytes: bytes) -> bool:
        """Forward a camera frame ONLY while session is open (and REC LED is verified on)."""
        self.poll_timeouts()
        if not self._open:
            return False
        try:
            self.backend.send_video_jpeg(jpeg_bytes)
        except Exception:
            self.close("backend_error")
            raise
        return True

    def note_spoken_text(self, spoken_text: str) -> None:
        """Record spoken reply text and update the beak lip-sync speaking window."""
        if spoken_text:
            self._last_spoken = spoken_text
            dur = max(0.8, min(6.0, len(spoken_text) * 0.055))
            self._speech_until = self._clock() + dur

    def submit_dispatch_records(self, records: Sequence[DispatchRecord]) -> None:
        """Append records to the session audit log and forward tool results to the backend."""
        rec_list = list(records)
        self.audit_log.extend(rec_list)
        if rec_list:
            submit_fn = getattr(self.backend, "submit_tool_results", None)
            if callable(submit_fn):
                try:
                    submit_fn(rec_list)
                except Exception:
                    self.close("backend_error")
                    raise

    def apply_turn(self, turn: CloudTurn, *, posture: Posture) -> list[DispatchRecord]:
        """Apply a ``CloudTurn`` produced outside the 50 Hz lock through ``SafetySupervisor``."""
        return self._apply_turn(turn, posture=posture)

    def _apply_turn(self, turn: CloudTurn, *, posture: Posture) -> list[DispatchRecord]:
        self.note_spoken_text(turn.spoken_text)
        records = [self.dispatch_tool(call, posture=posture) for call in turn.tool_calls]
        self.submit_dispatch_records(records)
        return records

    def validate_tool_call(self, call: ToolCall) -> tuple[bool, str, dict[str, Any]]:
        """Validate a cloud ``ToolCall`` without executing it (shared by dispatch and queueing)."""
        if not isinstance(call.args, dict):
            return False, "invalid_args:args_must_be_dict", {}
        a = call.args

        def _num(key: str, default: float = 0.0) -> float:
            val = a.get(key, default)
            if val is None:
                return float(default)
            if isinstance(val, bool):
                raise TypeError(f"{key} must be a number, not bool")
            return float(val)

        def _opt_duration(lo: float = 0.5, hi: float = 6.0) -> float | None:
            raw = a.get("duration_s")
            if raw is None:
                return None
            if isinstance(raw, bool):
                raise TypeError("duration_s must be a number, not bool")
            val = float(raw)
            if not math.isfinite(val) or not (lo <= val <= hi):
                raise ValueError(f"duration_s={raw!r} outside [{lo}, {hi}]")
            return val

        try:
            if call.name == "set_velocity":
                vx, vy, wz = _num("vx"), _num("vy"), _num("wz")
                if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
                    return False, "non_finite_twist", {}
                parsed: dict[str, Any] = {"vx": vx, "vy": vy, "wz": wz}
                dur = _opt_duration()
                if dur is not None:
                    parsed["duration_s"] = dur
                return True, "ok", parsed
            if call.name == "follow_person":
                vx, wz = _num("vx"), _num("wz")
                if not (math.isfinite(vx) and math.isfinite(wz)):
                    return False, "non_finite_twist", {}
                parsed = {"vx": vx, "wz": wz}
                dur = _opt_duration()
                if dur is not None:
                    parsed["duration_s"] = dur
                return True, "ok", parsed
            if call.name == "set_head_pose":
                np_r, hp_r, hy_r, hr_r = (
                    _num("neck_pitch"),
                    _num("head_pitch"),
                    _num("head_yaw"),
                    _num("head_roll"),
                )
                if not all(math.isfinite(v) for v in (np_r, hp_r, hy_r, hr_r)):
                    return False, "non_finite_head_pose", {}
                parsed = {
                    "neck_pitch": np_r,
                    "head_pitch": hp_r,
                    "head_yaw": hy_r,
                    "head_roll": hr_r,
                }
                return True, "ok", parsed
            if call.name == "run_skill":
                skill_name = str(a.get("name", ""))
                if skill_name not in self.supervisor.skills.registered_names:
                    return False, f"unknown_skill:{skill_name}", {}
                raw_hold = a.get("hold_s")
                if raw_hold is None:
                    hold = None
                elif isinstance(raw_hold, bool):
                    raise ValueError("hold_s must be a number, not bool")
                else:
                    hold = float(raw_hold)
                    if not math.isfinite(hold) or not (0.5 <= hold <= 10.0):
                        raise ValueError(f"hold_s={raw_hold!r} outside [0.5, 10.0]")
                return True, "ok", {"name": skill_name, "hold_s": hold}
            if call.name == "stop":
                return True, "ok", {}
            if call.name == "speak":
                text = str(a.get("text", ""))
                raw_dur = a.get("duration_s")
                if raw_dur is None:
                    dur = max(0.8, min(6.0, len(text) * 0.055))
                elif isinstance(raw_dur, bool):
                    raise ValueError("duration_s must be a number, not bool")
                else:
                    dur = float(raw_dur)
                    if not math.isfinite(dur) or dur <= 0.0:
                        raise ValueError(f"duration_s must be finite and positive, got {raw_dur!r}")
                return True, "ok", {"text": text, "duration_s": dur}
            if call.name == "approach_object":
                if not self.enable_vla:
                    return False, "forbidden_tool:approach_object", {}
                raw_target = a.get("target")
                if not isinstance(raw_target, str) or not raw_target.strip():
                    raise ValueError("target must be a non-empty string")
                target = raw_target.strip()
                if len(target) > 120:
                    raise ValueError("target exceeds 120 characters")
                raw_skill = a.get("follow_up_skill")
                follow_up: str | None
                if raw_skill is None:
                    follow_up = None
                elif not isinstance(raw_skill, str):
                    raise ValueError("follow_up_skill must be a string or null")
                else:
                    sk_clean = raw_skill.strip()
                    if not sk_clean or sk_clean.lower() in ("none", "null"):
                        follow_up = None
                    elif sk_clean not in self.supervisor.skills.registered_names:
                        return False, f"unknown_skill:{sk_clean}", {}
                    else:
                        follow_up = sk_clean
                return True, "ok", {"target": target, "follow_up_skill": follow_up}
            return False, f"forbidden_tool:{call.name}", {}
        except (TypeError, ValueError, OverflowError) as exc:
            return False, f"invalid_args:{exc}", {}

    def dispatch_tool(self, call: ToolCall, *, posture: Posture) -> DispatchRecord:
        """Validate and route a single cloud tool call through ``SafetySupervisor``."""
        valid, reason, parsed = self.validate_tool_call(call)
        if not valid:
            return DispatchRecord(
                tool=call.name,
                accepted=False,
                reason=reason,
                args=dict(call.args) if isinstance(call.args, dict) else {},
            )

        a = call.args
        if call.name == "set_velocity":
            ok, reason = self.supervisor.submit_velocity(
                parsed["vx"], parsed["vy"], parsed["wz"], mode="manual"
            )
        elif call.name == "follow_person":
            vx = parsed["vx"]
            ok, reason = self.supervisor.submit_velocity(
                vx, 0.0, parsed["wz"], mode="follow_person"
            )
            if ok and vx < 0.0:
                reason = "ok:reverse_blocked_in_follow_person"
        elif call.name == "set_head_pose":
            ok, reason = self.supervisor.submit_head_pose(
                parsed["neck_pitch"],
                parsed["head_pitch"],
                parsed["head_yaw"],
                parsed["head_roll"],
            )
        elif call.name == "run_skill":
            ok, reason = self.supervisor.request_skill(
                parsed["name"], posture=posture, hold_s=parsed["hold_s"]
            )
        elif call.name == "stop":
            self.supervisor.stop_motion()
            ok, reason = True, "ok"
        elif call.name == "speak":
            self._last_spoken = parsed["text"]
            self._speech_until = self._clock() + max(0.1, min(parsed["duration_s"], 10.0))
            ok, reason = True, "ok"
        elif call.name == "approach_object":
            if self._on_approach_object is None:
                ok, reason = False, "vla_unavailable"
            else:
                ok, reason = self._on_approach_object(
                    parsed["target"], parsed["follow_up_skill"], posture
                )
        else:
            ok, reason = False, f"forbidden_tool:{call.name}"
        return DispatchRecord(tool=call.name, accepted=ok, reason=reason, args=dict(a))
