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
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:,\s*(?:and\s+)?then\s+|;\s*|\s+and\s+then\s+|\s+then\s+|,\s*and\s+|,\s*)\s*",
    re.IGNORECASE,
)
_GREETING_FILLER = frozenset({"hello", "hi", "hey", "ok", "okay", "please", "now"})
MAX_INTENT_STEPS = 8

# Friendly synonyms for well-known Microduck skills (only matched if installed).
_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "greeting-bow": ("say hello", "say hi", "greet", "bow", "take a bow", "polite bow"),
    "deep-bow": ("deep bow", "big bow", "low bow"),
    "curious-tilt": ("curious", "tilt your head", "head tilt", "confused", "wonder"),
    "owl-look": ("owl", "look like an owl", "look around", "scan the room"),
    "shy-peek": ("shy", "peek", "hide", "bashful"),
    "side-lean": ("side lean", "lean", "sway", "lean sideways"),
    "proud-duck": ("proud", "chest out", "stand proud", "strike a pose"),
    "happy-crouch": ("crouch", "happy crouch", "get low", "duck down"),
    "stargaze": ("stargaze", "stars", "look at the sky", "look at the stars"),
    "running": ("running", "sprint", "jog", "go for a run", "run fast", "run forward", "start running"),
    "happy-hop": ("happy hop", "hop", "jump", "bounce", "boing"),
    "moonwalk": ("moonwalk", "moon walk", "glide back", "michael jackson"),
    "squat": ("squat", "squats", "deep squat", "do a squat"),
    "one-legged-bow": ("one legged bow", "one-legged bow", "flamingo bow", "single leg bow", "balance bow"),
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
    "running": "Zoom! Watch me sprint!",
    "happy-hop": "Boing! Boing! Happy duck hops!",
    "moonwalk": "Hee-hee! Check out this smooth moonwalk!",
    "squat": "Duck squats! Getting those legs strong!",
    "one-legged-bow": "Ta-da! A fancy one-legged bow!",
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
        default_back_vx: float = -0.23,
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
        # 3. Bare "hello" -> greeting-bow, standalone "run" (+ optional please/duration/now) -> running
        #    without hijacking "run <other-skill>" or "run backwards".
        if norm == "hello":
            for name in self._skills:
                if name.lower() == "greeting-bow":
                    return name
        if re.fullmatch(
            r"(?:please\s+)?run(?:\s+for\s+\d+(?:\.\d+|\s+\d+)?\s*(?:s|sec|secs|second|seconds))?(?:\s+now)?",
            norm,
        ):
            for name in self._skills:
                if name.lower() == "running":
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

        # 3b. Multi-step choreography parsing (e.g. "walk backward, turn left, then bow").
        stripped_raw = _WAKE_PREFIX_RE.sub("", raw)
        raw_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(stripped_raw) if c.strip()]
        if len(raw_clauses) >= 2:
            step_calls: list[ToolCall] = []
            step_durs: list[float | None] = []
            for clause in raw_clauses:
                c_norm = _normalize(clause)
                if not c_norm or c_norm in _GREETING_FILLER:
                    continue
                if len(step_calls) >= MAX_INTENT_STEPS:
                    break
                parsed_step = self._parse_action_clause(clause, c_norm)
                if parsed_step is None:
                    continue
                call, dur = parsed_step
                if dur is not None and call.name in ("set_velocity", "follow_person"):
                    args_with_dur = dict(call.args)
                    args_with_dur["duration_s"] = round(min(6.0, max(0.5, dur)), 2)
                    call = ToolCall(call.name, args_with_dur)
                step_calls.append(call)
                step_durs.append(dur)
            if len(step_calls) >= 2:
                self.last_duration_hint_s = step_durs[0]
                return CloudTurn(
                    spoken_text=f"Got it — running {len(step_calls)} steps!",
                    tool_calls=tuple(step_calls),
                )

        single = self._parse_action_clause(raw, norm)
        if single is not None:
            call, dur = single
            self.last_duration_hint_s = dur
            spoken = self._spoken_for_call(call)
            return CloudTurn(spoken_text=spoken, tool_calls=(call,))

        # 9. Honest fallback for unsupported/uninstalled commands (e.g. "cartwheel")
        installed = ", ".join(self._skills) if self._skills else "none"
        return CloudTurn(
            spoken_text=(
                f"I don't know that move yet in local mode. Try walk forward, turn left, "
                f"look up, stop, or an installed skill ({installed})."
            ),
        )

    def _spoken_for_call(self, call: ToolCall) -> str:
        if call.name == "run_skill":
            sk = str(call.args.get("name", ""))
            return _SKILL_REPLIES.get(sk, f"Running {sk.replace('-', ' ')}!")
        if call.name == "follow_person":
            if float(call.args.get("vx", 0.0)) < 0.0:
                return "I cannot reverse in follow mode — no rear sensor!"
            return "Following safely!"
        if call.name == "set_head_pose":
            hy = float(call.args.get("head_yaw", 0.0))
            hp = float(call.args.get("head_pitch", 0.0))
            if hy > 0.1:
                return "Looking left."
            if hy < -0.1:
                return "Looking right."
            if hp < -0.1:
                return "Looking up!"
            if hp > 0.1:
                return "Looking down."
            return "Eyes forward!"
        if call.name == "set_velocity":
            vx = float(call.args.get("vx", 0.0))
            vy = float(call.args.get("vy", 0.0))
            wz = float(call.args.get("wz", 0.0))
            if vx < 0.0:
                return "Backing up carefully."
            if vx > 0.0:
                return "On my way!"
            if vy > 0.0:
                return "Stepping left."
            if vy < 0.0:
                return "Stepping right."
            if wz > 0.0:
                return "Turning left!"
            if wz < 0.0:
                return "Turning right!"
            return "Holding position."
        if call.name == "speak":
            return str(call.args.get("text", "Quack!"))
        return "Done!"

    def _parse_action_clause(self, raw: str, norm: str) -> tuple[ToolCall, float | None] | None:
        # Speed modifier shared by follow and locomotion commands.
        speed_scale = 1.0
        if _has_any(norm, ("slow", "slowly", "gentle", "carefully")):
            speed_scale = 0.80
        elif _has_any(norm, ("fast", "faster", "quick", "quickly", "run")):
            speed_scale = 1.35

        # 4. Follow mode (intentionally passes negative vx when asked to reverse
        #    so SafetySupervisor enforces and logs the no-reverse safety gate).
        if _has_any(norm, ("follow me", "follow")):
            dur = _extract_duration(raw, default=3.5)
            if _has_any(norm, ("back", "backward", "backwards", "reverse")):
                return (
                    ToolCall("follow_person", {"vx": -round(abs(self.default_walk_vx), 3), "wz": 0.0}),
                    dur,
                )
            wz = 0.0
            if _has_any(norm, ("left",)):
                wz = round(0.45 * speed_scale, 3)
            elif _has_any(norm, ("right",)):
                wz = round(-0.45 * speed_scale, 3)
            return (
                ToolCall("follow_person", {"vx": round(self.default_walk_vx * speed_scale, 3), "wz": wz}),
                dur,
            )

        # Explicit head-reset commands (checked before skills so e.g. "reset head pose" centers).
        if _has_any(norm, ("center head", "reset head")):
            return (
                ToolCall("set_head_pose", {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0}),
                None,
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
            return ToolCall("run_skill", {"name": skill, "hold_s": hold_s}), None

        # 6. Head pose steering (checked before locomotion so "look forward" does not match "forward").
        if _has_any(norm, ("look left",)):
            return ToolCall("set_head_pose", {"head_yaw": 0.65}), None
        if _has_any(norm, ("look right",)):
            return ToolCall("set_head_pose", {"head_yaw": -0.65}), None
        if _has_any(norm, ("look up",)):
            return ToolCall("set_head_pose", {"neck_pitch": 0.25, "head_pitch": -0.45}), None
        if _has_any(norm, ("look down",)):
            return ToolCall("set_head_pose", {"neck_pitch": -0.30, "head_pitch": 0.40}), None
        if _has_any(norm, ("look straight", "look forward", "look ahead")):
            return (
                ToolCall("set_head_pose", {"neck_pitch": 0.0, "head_pitch": 0.0, "head_yaw": 0.0, "head_roll": 0.0}),
                None,
            )

        # 7. Locomotion: backward, turn, strafe, forward
        if _has_any(norm, ("walk back", "walk backward", "walk backwards", "step back", "back up", "go back", "reverse", "backward", "backwards")):
            dur = _extract_duration(raw, default=2.5)
            # Keep backward speed within the policy's stable reverse band ([-0.25, -0.17]).
            back_vx = (
                round(min(-0.17, self.default_back_vx * speed_scale), 3)
                if speed_scale < 1.0
                else round(self.default_back_vx * speed_scale, 3)
            )
            return ToolCall("set_velocity", {"vx": back_vx, "vy": 0.0, "wz": 0.0}), dur

        if _has_any(norm, ("turn left", "spin left", "rotate left", "go left")):
            dur = _extract_duration(raw, default=2.2)
            return (
                ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(self.default_turn_wz * speed_scale, 3)}),
                dur,
            )

        if _has_any(norm, ("turn right", "spin right", "rotate right", "go right")):
            dur = _extract_duration(raw, default=2.2)
            return (
                ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(-self.default_turn_wz * speed_scale, 3)}),
                dur,
            )

        if _has_any(norm, ("spin", "turn around", "circle")):
            dur = _extract_duration(raw, default=3.5)
            return (
                ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(self.default_turn_wz * speed_scale, 3)}),
                dur,
            )

        if _has_any(norm, ("strafe left", "sidestep left", "step left", "slide left", "walk left")):
            dur = _extract_duration(raw, default=2.0)
            return (
                ToolCall("set_velocity", {"vx": 0.0, "vy": round(self.default_strafe_vy * speed_scale, 3), "wz": 0.0}),
                dur,
            )

        if _has_any(norm, ("strafe right", "sidestep right", "step right", "slide right", "walk right")):
            dur = _extract_duration(raw, default=2.0)
            return (
                ToolCall("set_velocity", {"vx": 0.0, "vy": round(-self.default_strafe_vy * speed_scale, 3), "wz": 0.0}),
                dur,
            )

        if _has_any(norm, ("walk", "walk forward", "go forward", "move forward", "come here", "come closer", "forward", "advance", "march")):
            dur = _extract_duration(raw, default=3.0)
            return (
                ToolCall("set_velocity", {"vx": round(self.default_walk_vx * speed_scale, 3), "vy": 0.0, "wz": 0.0}),
                dur,
            )

        # 8. Speak / quack
        if _has_any(norm, ("quack", "speak", "talk", "sing")):
            return (
                ToolCall("speak", {"text": "Quack quack! Ready for the next trick!", "duration_s": 1.6}),
                None,
            )

        return None
