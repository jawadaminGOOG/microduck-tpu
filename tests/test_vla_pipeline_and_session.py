"""Unit tests for PipelineTracker, VLA RelaySession gating, step_target, and CLI guards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from microduck_tpu.relay.pipeline import PipelineTracker
from microduck_tpu.relay.safety import SafetySupervisor, SkillSpec
from microduck_tpu.relay.session import (
    RelaySession,
    ScriptedLiveBackend,
    SimulatedRecLed,
    ToolCall,
    build_tool_declarations,
)
from microduck_tpu.vla.contract import STATE_DIM, decode_command
from microduck_tpu.vla.pointing import (
    ParsedInstruction,
    PointingDetection,
    PointingServoPolicy,
)


def test_pipeline_tracker_levels_and_stale_trace() -> None:
    pt = PipelineTracker("local_intent")
    s1 = pt.snapshot()
    assert s1["level"] == 1
    assert [st["id"] for st in s1["stages"]] == ["input", "router", "safety", "policy"]
    assert s1["stages"][2].get("gate") is True

    tid, _ = pt.start("gemini_vla", "Walk to the red cube and bow")
    assert pt.snapshot()["level"] == 3
    assert len(pt.snapshot()["stages"]) == 6
    assert pt.stage_status("input") == "done"

    upd = pt.update_many(
        tid,
        {
            "planner": ("done", 142.3, "approach red cube"),
            "vla": ("skipped", None, "direct tool call"),
        },
    )
    assert upd is not None
    by_id = {st["id"]: st for st in upd["stages"]}
    assert by_id["planner"]["elapsed_ms"] == 142.3
    assert by_id["vla"]["status"] == "skipped"

    # Stale trace IDs are ignored.
    assert pt.update(tid - 1, "safety", "blocked") is None
    with pytest.raises(ValueError):
        pt.update(tid, "safety", "bogus")  # type: ignore[arg-type]


def test_session_approach_object_gating_and_validation() -> None:
    sup = SafetySupervisor(
        skills={"deep-bow": SkillSpec(name="deep-bow", kind="perpetual", default_hold_s=2.0, unwind_s=1.0)}
    )
    tools_no_vla = [t["name"] for t in build_tool_declarations(["deep-bow"], enable_vla=False)]
    assert "approach_object" not in tools_no_vla
    tools_vla = [t["name"] for t in build_tool_declarations(["deep-bow"], enable_vla=True)]
    assert "approach_object" in tools_vla

    # Disabled: fail-closed forbidden_tool
    s_off = RelaySession(backend=ScriptedLiveBackend(), supervisor=sup, rec_led=SimulatedRecLed())
    ok, reason, _ = s_off.validate_tool_call(ToolCall("approach_object", {"target": "orange ball"}))
    assert not ok and reason == "forbidden_tool:approach_object"

    # Enabled: validates target + follow_up_skill and invokes callback
    calls: list[tuple[str, str | None, str]] = []

    def _on_approach(target: str, skill: str | None, posture: str) -> tuple[bool, str]:
        calls.append((target, skill, posture))
        return True, f"vla_started:{target}"

    s_on = RelaySession(
        backend=ScriptedLiveBackend(),
        supervisor=sup,
        rec_led=SimulatedRecLed(),
        enable_vla=True,
        on_approach_object=_on_approach,
    )
    assert s_on.open_on_trigger(trigger="text_input")
    assert any(t["name"] == "approach_object" for t in s_on.backend.last_tools)  # type: ignore[attr-defined]

    rec_bad_target = s_on.dispatch_tool(ToolCall("approach_object", {"target": "   "}), posture="standing")
    assert not rec_bad_target.accepted and rec_bad_target.reason.startswith("invalid_args:")

    rec_bad_skill = s_on.dispatch_tool(
        ToolCall("approach_object", {"target": "red cube", "follow_up_skill": "backflip"}),
        posture="standing",
    )
    assert not rec_bad_skill.accepted and rec_bad_skill.reason == "unknown_skill:backflip"

    rec_ok = s_on.dispatch_tool(
        ToolCall("approach_object", {"target": "red cube", "follow_up_skill": "deep-bow"}),
        posture="standing",
    )
    assert rec_ok.accepted and rec_ok.reason == "vla_started:red cube"
    assert calls == [("red cube", "deep-bow", "standing")]

    rec_none = s_on.dispatch_tool(
        ToolCall("approach_object", {"target": "blue ball", "follow_up_skill": "none"}),
        posture="standing",
    )
    assert rec_none.accepted
    assert calls[-1] == ("blue ball", None, "standing")


class _StubGrounder:
    def __init__(self, det: PointingDetection | None) -> None:
        self.det = det
        self.parse_calls = 0
        self.locate_targets: list[str] = []

    def parse_instruction(self, prompt: str) -> ParsedInstruction:
        self.parse_calls += 1
        return ParsedInstruction(target=prompt)

    def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
        self.locate_targets.append(target)
        return self.det


def test_pointing_step_target_skips_parse_and_tracks_telemetry() -> None:
    g = _StubGrounder(PointingDetection(u_norm=0.5, v_bot_norm=0.92, bbox_1000=(460, 820, 540, 920)))
    pol = PointingServoPolicy(g, stop_radius_m=0.50, close_confirm_hits=2)
    rgb = np.zeros((256, 320, 3), dtype=np.uint8)
    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[5] = -1.0  # upright gravity -Z
    state[12] = 0.28  # head_pitch

    with pytest.raises(ValueError, match="target"):
        pol.step_target(rgb, state, target="   ")
    with pytest.raises(ValueError, match="target"):
        pol.step_target(rgb, state, target=None)  # type: ignore[arg-type]

    c1 = pol.step_target(rgb, state, target="red cube")
    assert g.parse_calls == 0
    assert g.locate_targets == ["red cube"]
    assert pol.last_dist_m is not None and pol.last_dist_m <= 0.50
    assert not pol.is_arrived and pol.close_streak == 1
    assert decode_command(c1[0]).done == 0.0

    c2 = pol.step_target(rgb, state, target="red cube")
    assert pol.is_arrived
    assert decode_command(c2[0]).done == 1.0

    # Changing target resets arrival state.
    pol.step_target(rgb, state, target="blue ball")
    assert not pol.is_arrived and pol.close_streak == 1

    # Calling __call__ then step_target with the same target phrase resets episode state.
    pol.reset()
    pol(rgb, state, "red cube")
    pol(rgb, state, "red cube")
    assert pol.is_arrived
    pol.step_target(rgb, state, target="red cube")
    assert not pol.is_arrived and pol.close_streak == 1


def test_run_live_ui_cli_vla_fail_fast(tmp_path: Path) -> None:
    dummy = tmp_path / "walk.onnx"
    dummy.write_bytes(b"0")
    res = subprocess.run(
        [
            sys.executable,
            "scripts/run_live_ui.py",
            "--walk-onnx",
            str(dummy),
            "--renderer",
            "mjpeg",
            "--backend",
            "gemini_vla",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert "--vla-url" in res.stderr

    res2 = subprocess.run(
        [
            sys.executable,
            "scripts/run_live_ui.py",
            "--walk-onnx",
            str(dummy),
            "--renderer",
            "mjpeg",
            "--scenario",
            "color_balls",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode != 0
    assert "--vla-url" in res2.stderr
