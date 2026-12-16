"""Deterministic zero-key local intent router implementing ``CloudLiveBackend``.

Clearly labeled ``backend_name = "local_intent"``: this is a rule-based offline
command parser for local testing and demos, NOT a live cloud LLM. It maps
natural spoken or typed phrases to the exact same bounded tool calls exposed to
``GeminiLiveBackend`` (``set_velocity``, ``follow_person``, ``set_head_pose``,
``run_skill``, ``stop``, ``speak``) so every command still traverses
``RelaySession`` and ``SafetySupervisor``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from microduck_tpu.relay.session import CloudTurn, ToolCall

_WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:hey|hi|okay)\s+duck[\s,.:;!?-]*",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"\b(?:don't|dont|do not|never)\b", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s-]+")
_DURATION_RE = re.compile(r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b")

# Friendly synonyms for well-known Microduck skills (only matched if installed).
_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "greeting-bow": ("say hello", "say hi", "greet", "bow", "take a bow", "polite bow"),
    "deep-bow": ("deep bow", "big bow", "low bow"),
    "curious-tilt": ("curious", "tilt your head", "head tilt", "confused", "wonder"),
    "owl-look": ("owl", "look like an owl", "look around", "scan the room"),
    "shy-peek": ("shy", "peek", "hide", "bashful"),
    "side-lean": ("side lean", "lean", "sway", "lean sideways"),
    "proud-duck": ("proud", "chest out", "stand proud", "strike a pose"),
    "happy-crouch": ("crouch", "squat", "happy crouch", "get low", "duck down"),
    "stargaze": ("stargaze", "stars", "look at the sky", "look at the stars"),
}

_SKILL_REPLIES: dict[str, str] = {
    "greeting-bow": "Hello there! Nice to meet you!",
    "deep-bow": "A very polite bow for you!",
    "curious-tilt": "Hmm? What is that?",
    "owl-look": "Taking a good look around!",
    "shy-peek": "Oh! Just peeking.",
    "side-lean": "Leaning into it!",
    "proud-duck": "Quack! Standing tall and proud!",
    "happy-crouch": "Getting low!",
    "stargaze": "Ooh, look up there!",
}


def _normalize(text: str) -> str:
    stripped = _WAKE_PREFIX_RE.sub("", text.strip())
    cleaned = _PUNCT_RE.sub(" ", stripped.lower())
    return " ".join(cleaned.split())


def _extract_duration(text: str, *, default: float, lo: float = 0.5, hi: float = 8.0) -> float:
    m = _DURATION_RE.search(text.lower())
    val = float(default) if not m else float(m.group(1))
    return max(lo, min(hi, val))


def _has_any(norm: str, phrases: Sequence[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", norm) for p in phrases)


class LocalIntentBackend:
    """Deterministic local phrase-to-tool router (NOT a live cloud LLM)."""

    backend_name = "local_intent"

    def __init__(
        self,
        *,
        default_walk_vx: float = 0.23,
        default_back_vx: float = -0.20,
        default_strafe_vy: float = 0.18,
        default_turn_wz: float = 0.75,
        default_hold_s: float = 2.4,
    ) -> None:
        self.default_walk_vx = float(default_walk_vx)
        self.default_back_vx = float(default_back_vx)
        self.default_strafe_vy = float(default_strafe_vy)
        self.default_turn_wz = float(default_turn_wz)
        self.default_hold_s = float(default_hold_s)
        self.is_open = False
        self._skills: list[str] = []
        self.last_duration_hint_s: float | None = None

    @property
    def skills(self) -> tuple[str, ...]:
        return tuple(self._skills)

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None:
        del system_instruction
        skills: list[str] = []
        for decl in tool_declarations:
            if decl.get("name") == "run_skill":
                enum = (
                    decl.get("parameters", {})
                    .get("properties", {})
                    .get("name", {})
                    .get("enum", [])
                )
                skills = [str(s) for s in enum if s and s != "none"]
                break
        self._skills = skills
        self.is_open = True

    def close(self) -> None:
        self.is_open = False
        self.last_duration_hint_s = None

    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
        del pcm16, sample_rate_hz
        if not self.is_open:
            raise RuntimeError("LocalIntentBackend is not open.")
        self.last_duration_hint_s = None
        return CloudTurn(
            spoken_text="Local intent mode uses browser speech-to-text or typed text; switch to Gemini for raw audio.",
        )

    def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
        del jpeg_bytes
        if not self.is_open:
            raise RuntimeError("LocalIntentBackend is not open.")

    def _match_skill(self, norm: str) -> str | None:
        # 1. Exact/longest installed skill slug (with hyphens or spaces).
        for name in sorted(self._skills, key=len, reverse=True):
            low = name.lower()
            spaced = low.replace("-", " ").replace("_", " ")
            if _has_any(norm, (low, spaced)):
                return name
        # 2. Longest alias match across installed skills only.
        best: tuple[int, str] | None = None
        for name in self._skills:
            for alias in _SKILL_ALIASES.get(name.lower(), ()):
                if _has_any(norm, (alias,)) and (best is None or len(alias) > best[0]):
                    best = (len(alias), name)
        if best is not None:
            return best[1]
        # 3. Bare "hello" maps to greeting-bow only when it is the entire utterance.
        if norm == "hello":
            for name in self._skills:
                if name.lower() == "greeting-bow":
                    return name
        return None

    def send_text(self, text: str) -> CloudTurn:
        if not self.is_open:
            raise RuntimeError("LocalIntentBackend is not open.")
        self.last_duration_hint_s = None
        raw = text.strip()
        norm = _normalize(raw)

        if not norm:
            return CloudTurn(spoken_text="Quack! I'm listening.")

        # 1. Stop / halt / freeze (always wins, including negated phrases like "don't stop").
        if _has_any(norm, ("stop", "halt", "freeze", "stay", "stand still", "whoa", "enough", "cancel")):
            return CloudTurn(
                spoken_text="Stopping right here.",
                tool_calls=(ToolCall("stop", {}),),
            )

        # 2. Simple negation guard so "don't walk forward" never triggers motion.
        if _NEGATION_RE.search(raw):
            return CloudTurn(
                spoken_text="Okay, I won't do that — staying put.",
                tool_calls=(ToolCall("stop", {}),),
            )

        # 3. Session close
        if _has_any(norm, ("goodbye", "bye", "bye bye", "go to sleep", "end session", "close session")):
            return CloudTurn(
                spoken_text="Bye for now!",
                tool_calls=(ToolCall("stop", {}),),
                end_session=True,
            )

        # Speed modifier shared by follow and locomotion commands.
        speed_scale = 1.0
        if _has_any(norm, ("slow", "slowly", "gentle", "carefully")):
            speed_scale = 0.80
        elif _has_any(norm, ("fast", "faster", "quick", "quickly", "run")):
            speed_scale = 1.35

        # 4. Follow mode (intentionally passes negative vx when asked to reverse
        #    so SafetySupervisor enforces and logs the no-reverse safety gate).
        if _has_any(norm, ("follow me", "follow")):
            self.last_duration_hint_s = _extract_duration(raw, default=3.5)
            if _has_any(norm, ("back", "backward", "backwards", "reverse")):
                return CloudTurn(
                    spoken_text="I cannot reverse in follow mode — no rear sensor!",
                    tool_calls=(ToolCall("follow_person", {"vx": -round(abs(self.default_walk_vx), 3), "wz": 0.0}),),
                )
            wz = 0.0
            if _has_any(norm, ("left",)):
                wz = round(0.45 * speed_scale, 3)
            elif _has_any(norm, ("right",)):
                wz = round(-0.45 * speed_scale, 3)
            return CloudTurn(
                spoken_text="Following safely!",
                tool_calls=(ToolCall("follow_person", {"vx": round(self.default_walk_vx * speed_scale, 3), "wz": wz}),),
            )

        # Explicit head-reset commands (checked before skills so e.g. "reset head pose" centers).
        if _has_any(norm, ("center head", "reset head")):
            return CloudTurn(
                spoken_text="Eyes forward!",
                tool_calls=(ToolCall("set_head_pose", {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0}),),
            )

        # 5. Installed ONNX skills (before generic "look" head poses).
        skill = self._match_skill(norm)
        if skill is not None:
            hold_s = _extract_duration(
                raw,
                default=2.2 if skill == "greeting-bow" else self.default_hold_s,
                lo=0.5,
                hi=10.0,
            )
            reply = _SKILL_REPLIES.get(skill, f"Running {skill.replace('-', ' ')}!")
            return CloudTurn(
                spoken_text=reply,
                tool_calls=(ToolCall("run_skill", {"name": skill, "hold_s": hold_s}),),
            )

        # 6. Head pose steering (checked before locomotion so "look forward" does not match "forward").
        #    Deltas from HOME in rad (neck_pitch -Y, head_pitch +Y, head_yaw +Z, head_roll -X).
        if _has_any(norm, ("look left",)):
            return CloudTurn(
                spoken_text="Looking left.",
                tool_calls=(ToolCall("set_head_pose", {"head_yaw": 0.65}),),
            )
        if _has_any(norm, ("look right",)):
            return CloudTurn(
                spoken_text="Looking right.",
                tool_calls=(ToolCall("set_head_pose", {"head_yaw": -0.65}),),
            )
        if _has_any(norm, ("look up",)):
            return CloudTurn(
                spoken_text="Looking up!",
                tool_calls=(ToolCall("set_head_pose", {"neck_pitch": 0.25, "head_pitch": -0.45}),),
            )
        if _has_any(norm, ("look down",)):
            return CloudTurn(
                spoken_text="Looking down.",
                tool_calls=(ToolCall("set_head_pose", {"neck_pitch": -0.30, "head_pitch": 0.40}),),
            )
        if _has_any(norm, ("look straight", "look forward", "look ahead")):
            return CloudTurn(
                spoken_text="Eyes forward!",
                tool_calls=(ToolCall("set_head_pose", {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0}),),
            )

        # 7. Locomotion: backward, turn, strafe, forward
        if _has_any(norm, ("walk back", "walk backward", "walk backwards", "step back", "back up", "go back", "reverse", "backward", "backwards")):
            self.last_duration_hint_s = _extract_duration(raw, default=2.5)
            # Keep backward speed within the policy's stable reverse band ([-0.20, -0.17]).
            back_vx = round(min(-0.17, self.default_back_vx * speed_scale), 3) if speed_scale < 1.0 else round(self.default_back_vx * speed_scale, 3)
            return CloudTurn(
                spoken_text="Backing up carefully.",
                tool_calls=(ToolCall("set_velocity", {"vx": back_vx, "vy": 0.0, "wz": 0.0}),),
            )

        if _has_any(norm, ("turn left", "spin left", "rotate left", "go left")):
            self.last_duration_hint_s = _extract_duration(raw, default=2.2)
            return CloudTurn(
                spoken_text="Turning left!",
                tool_calls=(ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(self.default_turn_wz * speed_scale, 3)}),),
            )

        if _has_any(norm, ("turn right", "spin right", "rotate right", "go right")):
            self.last_duration_hint_s = _extract_duration(raw, default=2.2)
            return CloudTurn(
                spoken_text="Turning right!",
                tool_calls=(ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(-self.default_turn_wz * speed_scale, 3)}),),
            )

        if _has_any(norm, ("spin", "turn around", "circle")):
            self.last_duration_hint_s = _extract_duration(raw, default=3.5)
            return CloudTurn(
                spoken_text="Spinning around!",
                tool_calls=(ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(self.default_turn_wz * speed_scale, 3)}),),
            )

        if _has_any(norm, ("strafe left", "sidestep left", "step left", "slide left", "walk left")):
            self.last_duration_hint_s = _extract_duration(raw, default=2.0)
            return CloudTurn(
                spoken_text="Stepping left.",
                tool_calls=(ToolCall("set_velocity", {"vx": 0.0, "vy": round(self.default_strafe_vy * speed_scale, 3), "wz": 0.0}),),
            )

        if _has_any(norm, ("strafe right", "sidestep right", "step right", "slide right", "walk right")):
            self.last_duration_hint_s = _extract_duration(raw, default=2.0)
            return CloudTurn(
                spoken_text="Stepping right.",
                tool_calls=(ToolCall("set_velocity", {"vx": 0.0, "vy": round(-self.default_strafe_vy * speed_scale, 3), "wz": 0.0}),),
            )

        if _has_any(norm, ("walk", "walk forward", "go forward", "move forward", "come here", "come closer", "forward", "advance", "march")):
            self.last_duration_hint_s = _extract_duration(raw, default=3.0)
            return CloudTurn(
                spoken_text="On my way!",
                tool_calls=(ToolCall("set_velocity", {"vx": round(self.default_walk_vx * speed_scale, 3), "vy": 0.0, "wz": 0.0}),),
            )

        # 8. Speak / quack
        if _has_any(norm, ("quack", "speak", "talk", "sing")):
            return CloudTurn(
                spoken_text="Quack quack! Ready for the next trick!",
                tool_calls=(ToolCall("speak", {"text": "Quack quack! Ready for the next trick!", "duration_s": 1.6}),),
            )

        # 9. Honest fallback for unsupported/uninstalled commands (e.g. "cartwheel")
        installed = ", ".join(self._skills) if self._skills else "none"
        return CloudTurn(
            spoken_text=(
                f"I don't know that move yet in local mode. Try walk forward, turn left, "
                f"look up, stop, or an installed skill ({installed})."
            ),
        )
