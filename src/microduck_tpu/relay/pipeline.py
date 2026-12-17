"""Real backend-driven execution pipeline trace for Microduck Live.

Pure Python with zero external dependencies. Every stage transition is emitted
only when the corresponding backend step actually starts, completes, skips, is
blocked by safety, or errors — never driven by simulated timers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

StageStatus = Literal["idle", "running", "done", "skipped", "blocked", "error"]
_VALID_STATUSES = frozenset({"idle", "running", "done", "skipped", "blocked", "error"})


@dataclass
class PipelineStage:
    id: str
    label: str
    status: StageStatus = "idle"
    elapsed_ms: float | None = None
    detail: str = ""
    gate: bool = False

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
        }
        if self.elapsed_ms is not None:
            out["elapsed_ms"] = round(float(self.elapsed_ms), 1)
        if self.gate:
            out["gate"] = True
        return out


@dataclass(frozen=True)
class LevelSpec:
    level: int
    title: str
    caption: str
    stages: tuple[tuple[str, str, bool], ...]  # (id, label, is_gate)


LEVEL_SPECS: dict[str, LevelSpec] = {
    "local_intent": LevelSpec(
        level=1,
        title="Local",
        caption="Matches phrases locally with zero cloud or vision calls.",
        stages=(
            ("input", "Command", False),
            ("router", "Local router", False),
            ("safety", "Safety gate", True),
            ("policy", "50 Hz ONNX", False),
        ),
    ),
    "gemini_genai": LevelSpec(
        level=2,
        title="Gemini",
        caption="Gemini translates natural language into bounded tool calls.",
        stages=(
            ("input", "Command", False),
            ("planner", "Gemini", False),
            ("safety", "Safety gate", True),
            ("policy", "50 Hz ONNX", False),
        ),
    ),
    "gemini_vla": LevelSpec(
        level=3,
        title="Gemini + VLA",
        caption="Gemini sets the goal; TPU v6e VLA steers visually toward the object.",
        stages=(
            ("input", "Command", False),
            ("planner", "Gemini", False),
            ("vla", "TPU v6e VLA", False),
            ("servo", "Floor servo", False),
            ("safety", "Safety gate", True),
            ("policy", "50 Hz ONNX", False),
        ),
    ),
}


def spec_for_backend(backend_id: str) -> LevelSpec:
    return LEVEL_SPECS.get(backend_id, LEVEL_SPECS["local_intent"])


class PipelineTracker:
    """Mutable holder for the latest command's real stage-by-stage trace."""

    def __init__(self, backend_id: str = "local_intent") -> None:
        self._trace_id: int = 0
        self._backend_id: str = backend_id
        self._input_text: str = ""
        self._note: str = ""
        self._stages: list[PipelineStage] = []
        self._by_id: dict[str, PipelineStage] = {}
        self.reset(backend_id)

    @property
    def trace_id(self) -> int:
        return self._trace_id

    @property
    def backend_id(self) -> str:
        return self._backend_id

    def reset(self, backend_id: str, *, note: str = "") -> dict[str, Any]:
        spec = spec_for_backend(backend_id)
        self._trace_id += 1
        self._backend_id = backend_id
        self._input_text = ""
        self._note = note
        self._stages = [
            PipelineStage(id=sid, label=label, status="idle", gate=is_gate)
            for sid, label, is_gate in spec.stages
        ]
        self._by_id = {st.id: st for st in self._stages}
        return self.snapshot()

    def start(self, backend_id: str, input_text: str, *, note: str = "") -> tuple[int, dict[str, Any]]:
        spec = spec_for_backend(backend_id)
        self._trace_id += 1
        self._backend_id = backend_id
        cleaned = str(input_text).strip()
        self._input_text = cleaned[:72] + ("..." if len(cleaned) > 72 else "")
        self._note = note
        self._stages = [
            PipelineStage(id=sid, label=label, status="idle", gate=is_gate)
            for sid, label, is_gate in spec.stages
        ]
        self._by_id = {st.id: st for st in self._stages}
        if "input" in self._by_id:
            self._by_id["input"].status = "done"
            self._by_id["input"].detail = self._input_text[:28] + (
                "..." if len(self._input_text) > 28 else ""
            )
        return self._trace_id, self.snapshot()

    def update(
        self,
        trace_id: int,
        stage_id: str,
        status: StageStatus,
        *,
        elapsed_ms: float | None = None,
        detail: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any] | None:
        """Update one stage if ``trace_id`` matches the active trace."""
        if trace_id != self._trace_id:
            return None
        if status not in _VALID_STATUSES:
            raise ValueError(f"Invalid pipeline stage status {status!r}.")
        st = self._by_id.get(stage_id)
        if st is None:
            return None
        st.status = status
        if elapsed_ms is not None:
            st.elapsed_ms = float(elapsed_ms)
        if detail is not None:
            st.detail = str(detail)[:64]
        if note is not None:
            self._note = str(note)[:120]
        return self.snapshot()

    def update_many(
        self,
        trace_id: int,
        updates: dict[str, tuple[StageStatus, float | None, str | None]],
        *,
        note: str | None = None,
    ) -> dict[str, Any] | None:
        if trace_id != self._trace_id:
            return None
        changed = False
        for sid, (status, elapsed_ms, detail) in updates.items():
            if status not in _VALID_STATUSES:
                raise ValueError(f"Invalid pipeline stage status {status!r}.")
            st = self._by_id.get(sid)
            if st is None:
                continue
            st.status = status
            if elapsed_ms is not None:
                st.elapsed_ms = float(elapsed_ms)
            if detail is not None:
                st.detail = str(detail)[:64]
            changed = True
        if note is not None:
            self._note = str(note)[:120]
            changed = True
        return self.snapshot() if changed else None

    def stage_status(self, stage_id: str) -> StageStatus | None:
        st = self._by_id.get(stage_id)
        return st.status if st is not None else None

    def snapshot(self) -> dict[str, Any]:
        spec = spec_for_backend(self._backend_id)
        return {
            "type": "pipeline",
            "trace_id": self._trace_id,
            "backend": self._backend_id,
            "level": spec.level,
            "title": spec.title,
            "caption": spec.caption,
            "input": self._input_text,
            "note": self._note,
            "stages": [st.to_dict() for st in self._stages],
        }
