"""Safety, privacy, and protocol-1 TCP integration tests for Slice 4 voice relay."""

from __future__ import annotations

import io
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_model import resolve_assets_dir
from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.protocol import (
    MAX_LINE_BYTES,
    TOF_STATUS_NO_TARGET,
    TOF_STATUS_VALID,
    CameraStreamClient,
    DuckBodyClient,
    ProtocolError,
    TofFrame,
    uyvy_to_rgb,
)
from microduck_tpu.relay.safety import (
    SafetyLimits,
    SafetySupervisor,
    SkillSpec,
    classify_posture,
)
from microduck_tpu.relay.session import (
    CloudTurn,
    GeminiLiveBackend,
    RecLedError,
    RelaySession,
    ScriptedLiveBackend,
    SessionConfig,
    SimulatedRecLed,
    ToolCall,
    _pcm16_to_wav,
    build_tool_declarations,
)
from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, SimRobotDaemon


class _FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _make_tof(mm: int, status: int = TOF_STATUS_VALID) -> TofFrame:
    return TofFrame(
        rows=8,
        cols=8,
        distance_mm=np.full((8, 8), mm, dtype=np.int32),
        status=np.full((8, 8), status, dtype=np.int32),
    )


def _write_tiny_policy_onnx(path: Path, *, seed: int = 0) -> Path:
    """Create a tiny static [1, 65] -> [1, 15] ONNX policy with zero torch dependency."""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((L.OBS_LEN, L.ACTION_LEN)).astype(np.float32)) * 0.01
    b = np.zeros((L.ACTION_LEN,), dtype=np.float32)
    graph = helper.make_graph(
        nodes=[helper.make_node("Gemm", inputs=["obs", "W", "B"], outputs=["actions"])],
        name="tiny_policy",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, L.OBS_LEN])],
        outputs=[helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, L.ACTION_LEN])],
        initializer=[
            numpy_helper.from_array(w, name="W"),
            numpy_helper.from_array(b, name="B"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    meta = model.metadata_props.add()
    meta.key = "mouth"
    meta.value = "robot"
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _one_shot_tcp_server(handler):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = int(srv.getsockname()[1])

    def _run() -> None:
        try:
            conn, _ = srv.accept()
        except OSError:
            return
        with conn:
            try:
                handler(conn)
            except OSError:
                pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return srv, port, th


def test_watchdog_trips_clears_req_twist_and_head_pose_does_not_feed():
    clk = _FakeClock(0.0)
    sup = SafetySupervisor(SafetyLimits(watchdog_timeout_s=0.3), clock=clk)
    sup.submit_velocity(0.25, 0.0, 0.0)
    for _ in range(10):
        clk.t += 0.02
        cmd = sup.step(0.02, posture="standing")
    assert cmd.twist[0] > 0.10 and not cmd.watchdog_tripped

    # B1: submit_head_pose MUST NOT feed the velocity watchdog.
    clk.t += 0.20
    assert sup.submit_head_pose(0.1, 0.0, 0.0, 0.0) == (True, "ok")
    clk.t += 0.05  # total 0.45s since submit_velocity > 0.3s
    cmd = sup.step(0.02, posture="standing")
    assert cmd.watchdog_tripped is True
    assert cmd.twist == (0.0, 0.0, 0.0)
    assert "watchdog_expired" in cmd.reasons

    # B1: feeding watchdog later must NOT resurrect the stale _req_twist.
    sup.watchdog.feed()
    cmd_after = sup.step(0.05, posture="standing")
    assert not cmd_after.watchdog_tripped
    assert cmd_after.twist == (0.0, 0.0, 0.0)

    # B1: direct estop.trigger() + step() clears _req_twist, head, and mouth.
    sup.submit_velocity(0.25, 0.1, 0.2)
    sup.submit_head_pose(0.2, -0.1, 0.3, 0.05)
    sup.submit_mouth(L.MOUTH_OPEN)
    sup.step(0.05, posture="standing")
    sup.estop.trigger("direct_latch")
    cmd_estop = sup.step(0.02, posture="standing")
    assert cmd_estop.estop and cmd_estop.twist == (0.0, 0.0, 0.0)
    assert cmd_estop.head_pose == (0.0, 0.0, 0.0, 0.0)
    assert cmd_estop.mouth_cmd == L.MOUTH_CLOSED
    sup.estop.reset_local(operator="parent")
    sup.watchdog.feed()
    cmd_resumed = sup.step(0.05, posture="standing")
    assert cmd_resumed.twist == (0.0, 0.0, 0.0)
    assert cmd_resumed.head_pose == (0.0, 0.0, 0.0, 0.0)
    assert cmd_resumed.mouth_cmd == L.MOUTH_CLOSED

    # trigger_estop() also resets _req_head, _cur_head, _req_mouth immediately.
    sup.submit_head_pose(0.3, 0.2, 0.1, 0.0)
    sup.submit_mouth(L.MOUTH_OPEN)
    sup.step(0.05, posture="standing")
    sup.trigger_estop("button")
    sup.estop.reset_local(operator="parent")
    cmd_post = sup.step(0.05, posture="standing")
    assert cmd_post.head_pose == (0.0, 0.0, 0.0, 0.0)
    assert cmd_post.mouth_cmd == L.MOUTH_CLOSED


def test_follow_person_forbids_reverse_and_clamps_and_rejects_nan():
    clk = _FakeClock(0.0)
    sup = SafetySupervisor(SafetyLimits(max_vx=0.3, min_vx=-0.2, max_wz=0.9), clock=clk)

    # Reverse blocked in follow_person mode.
    ok, _ = sup.submit_velocity(-0.15, 0.0, 0.5, mode="follow_person")
    assert ok
    cmd = sup.step(0.1, posture="standing")
    assert cmd.twist[0] == 0.0
    assert cmd.twist[2] > 0.0
    assert "follow_person_no_reverse" in cmd.reasons

    # Forward follow_person fails closed when ToF is missing even if tof_fail_closed=False.
    sup.submit_velocity(0.2, 0.0, 0.0, mode="follow_person")
    cmd_no_tof = sup.step(0.05, posture="standing")
    assert cmd_no_tof.twist[0] == 0.0
    assert "tof_missing" in cmd_no_tof.reasons

    # Overspeed clamped & rate-limited in manual mode.
    sup.submit_velocity(5.0, 5.0, 10.0, mode="manual")
    for _ in range(20):
        clk.t += 0.05
        sup.watchdog.feed()
        cmd = sup.step(0.05, posture="standing")
    assert cmd.twist[0] == pytest.approx(0.3)
    assert cmd.twist[1] == pytest.approx(0.2)
    assert cmd.twist[2] == pytest.approx(0.9)

    # NaN rejected cleanly.
    ok, reason = sup.submit_velocity(float("nan"), 0.0, 0.0)
    assert not ok and reason == "non_finite_twist"


def test_tof_guard_stops_slows_hard_brakes_on_zero_target_and_fails_closed():
    clk = _FakeClock(0.0)
    sup = SafetySupervisor(SafetyLimits(tof_stop_mm=220, tof_slow_mm=450), clock=clk)
    sup.submit_velocity(0.3, 0.0, 0.0)

    # STATUS_NO_TARGET at 0 mm must NOT stop the robot.
    sup.tof_guard.update(_make_tof(0, status=TOF_STATUS_NO_TARGET))
    for _ in range(20):
        cmd = sup.step(0.05, posture="standing")
    assert cmd.twist[0] == pytest.approx(0.3)

    # Valid obstacle at 335 mm (midpoint) slows forward speed to ~0.15.
    sup.tof_guard.update(_make_tof(335, status=TOF_STATUS_VALID))
    for _ in range(20):
        cmd = sup.step(0.05, posture="standing")
    assert 0.13 <= cmd.twist[0] <= 0.17

    # Valid obstacle at 180 mm hard-brakes vx to 0.0 immediately with reason recorded once.
    sup.tof_guard.update(_make_tof(180, status=TOF_STATUS_VALID))
    cmd = sup.step(0.02, posture="standing")
    assert cmd.twist[0] == 0.0
    assert sum(1 for r in cmd.reasons if r.startswith("tof_stop")) == 1

    # B2: Even when target_twist[0] == 0.0 (stop) or < 0.0 while coasting forward,
    # tof_scale == 0.0 immediately zeroes _cur_twist[0] instead of slew-limiting forward.
    sup.tof_guard.update(_make_tof(1000, status=TOF_STATUS_VALID))
    sup.submit_velocity(0.3, 0.0, 0.0)
    for _ in range(20):
        cmd = sup.step(0.05, posture="standing")
    assert cmd.twist[0] == pytest.approx(0.3)

    sup.submit_velocity(0.0, 0.0, 0.0)
    sup.tof_guard.update(_make_tof(150, status=TOF_STATUS_VALID))
    cmd_brake = sup.step(0.02, posture="standing")
    assert cmd_brake.twist[0] == 0.0
    assert sum(1 for r in cmd_brake.reasons if r == "tof_stop:150mm") == 1

    # tof_fail_closed=True blocks missing and stale ToF.
    clk2 = _FakeClock(0.0)
    sup_fc = SafetySupervisor(
        SafetyLimits(tof_stale_timeout_s=0.4), clock=clk2, tof_fail_closed=True
    )
    sup_fc.submit_velocity(0.25, 0.0, 0.0)
    c_miss = sup_fc.step(0.05, posture="standing")
    assert c_miss.twist[0] == 0.0 and "tof_missing" in c_miss.reasons

    sup_fc.tof_guard.update(_make_tof(900, status=TOF_STATUS_VALID))
    c_ok = sup_fc.step(0.05, posture="standing")
    assert c_ok.twist[0] > 0.0

    clk2.t += 0.5
    sup_fc.submit_velocity(0.25, 0.0, 0.0)
    c_stale = sup_fc.step(0.05, posture="standing")
    assert c_stale.twist[0] == 0.0 and "tof_stale" in c_stale.reasons

    # S5: Undersized 1x1 ToF frame fails closed when tof_fail_closed=True.
    tiny_tof = TofFrame(
        rows=1,
        cols=1,
        distance_mm=np.array([[900]], dtype=np.int32),
        status=np.array([[TOF_STATUS_VALID]], dtype=np.int32),
    )
    sup_fc.tof_guard.update(tiny_tof)
    sup_fc.submit_velocity(0.25, 0.0, 0.0)
    c_bad_shape = sup_fc.step(0.05, posture="standing")
    assert c_bad_shape.twist[0] == 0.0 and "tof_invalid_shape" in c_bad_shape.reasons

    # Non-fail-closed supervisor returns (1.0, None, None) on undersized frame.
    sup.tof_guard.update(tiny_tof)
    assert sup.tof_guard.forward_scale() == (1.0, None, None)


def test_safety_limits_validation():
    with pytest.raises(ValueError, match="finite"):
        SafetyLimits(max_vx=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        SafetyLimits(max_lin_accel=float("inf"))
    with pytest.raises(ValueError, match="positive"):
        SafetyLimits(max_lin_accel=0.0)
    with pytest.raises(ValueError, match="positive"):
        SafetyLimits(max_ang_accel=-1.0)
    with pytest.raises(ValueError, match="positive"):
        SafetyLimits(max_head_rate=0.0)
    with pytest.raises(ValueError, match="tof_stale_timeout_s"):
        SafetyLimits(tof_stale_timeout_s=0.0)
    with pytest.raises(ValueError, match="lo <= hi"):
        SafetyLimits(head_limits=((0.5, -0.5), (-0.5, 0.5), (-1.0, 1.0), (-0.2, 0.2)))
    for bad_slice in ((-1, 4), (4, 4), (5, 2), (0, 9), (True, 4), (1.0, 4), (1,)):
        with pytest.raises(ValueError, match="tof_row_slice"):
            SafetyLimits(tof_row_slice=bad_slice)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="tof_col_slice"):
            SafetyLimits(tof_col_slice=bad_slice)  # type: ignore[arg-type]


def test_skill_mutex_entry_pose_overlap_unwind_and_fall_or_unknown_abort():
    clk = _FakeClock(0.0)
    bow = SkillSpec("greeting-bow", kind="perpetual", entry_pose="standing", default_hold_s=0.4, unwind_s=0.2)
    bad_ep = SkillSpec("bad-ep", kind="episodic", duration_s=float("nan"))
    bad_inf = SkillSpec("bad-inf", kind="perpetual", max_hold_s=float("inf"))
    sup = SafetySupervisor(
        skills={"greeting-bow": bow, "bad-ep": bad_ep, "bad-inf": bad_inf}, clock=clk
    )

    # Blocked while sitting, fallen, or unknown; non-finite durations rejected.
    assert sup.request_skill("greeting-bow", posture="sitting")[0] is False
    assert sup.request_skill("greeting-bow", posture="fallen")[0] is False
    assert sup.request_skill("greeting-bow", posture="unknown")[0] is False
    assert sup.request_skill("unknown-trick", posture="standing")[0] is False
    assert sup.request_skill("greeting-bow", posture="standing", hold_s=float("nan"))[0] is False
    assert sup.request_skill("bad-ep", posture="standing")[0] is False
    assert sup.request_skill("bad-inf", posture="standing")[0] is False

    # Move head first, then confirm running a skill resets _cur_head.
    sup.submit_head_pose(0.5, 0.0, 0.0, 0.0)
    for _ in range(10):
        sup.step(0.05, posture="standing")
    assert sup.request_skill("greeting-bow", posture="standing") == (True, "ok")
    ok, reason = sup.request_skill("greeting-bow", posture="standing")
    assert not ok and reason.startswith("skill_busy")

    c1 = sup.step(0.2, posture="standing")
    assert (c1.policy, c1.skill_phase, c1.twist) == ("greeting-bow", "hold", (1.0, 0.0, 0.0))
    # Transition into unwind after hold expires.
    c2 = sup.step(0.25, posture="standing")
    assert (c2.policy, c2.skill_phase, c2.twist) == ("greeting-bow", "unwind", (0.0, 0.0, 0.0))
    # Return to walk after unwind expires; head slews from 0.0 (not stale 0.5).
    c2b = sup.step(0.19, posture="standing")
    assert (c2b.policy, c2b.skill_phase) == ("greeting-bow", "unwind")
    c3 = sup.step(0.02, posture="standing")
    assert (c3.policy, c3.skill_phase) == ("walk", "idle")
    assert c3.head_pose[0] == pytest.approx(sup.limits.max_head_rate * 0.02)
    sup.submit_head_pose(0.0, 0.0, 0.0, 0.0)

    # Fall and unknown posture both abort active skill immediately.
    for bad_posture in ("fallen", "unknown"):
        assert sup.request_skill("greeting-bow", posture="standing")[0] is True
        c_abort = sup.step(0.02, posture=bad_posture)
        assert c_abort.policy == "walk" and not sup.skills.is_busy

    # Forward-moving skill with tof_forward_guard=True unwinds cleanly on ToF STOP.
    run_spec = SkillSpec("running", kind="perpetual", default_hold_s=2.0, unwind_s=0.4, tof_forward_guard=True)
    sup.skills.register(run_spec)
    sup.tof_guard.update(_make_tof(900, status=TOF_STATUS_VALID))
    assert sup.request_skill("running", posture="standing") == (True, "ok")
    c_run = sup.step(0.02, posture="standing")
    assert c_run.policy == "running" and c_run.skill_phase == "hold"
    sup.tof_guard.update(_make_tof(180, status=TOF_STATUS_VALID))
    c_tof = sup.step(0.02, posture="standing")
    assert c_tof.policy == "running" and c_tof.skill_phase == "unwind"
    assert "skill:running:unwind" in c_tof.reasons and any(r.startswith("tof_stop") for r in c_tof.reasons)
    sup.skills.abort()

    # Episodic (or unwind_s == 0) guarded skill aborts directly to base_policy on ToF STOP (no phantom unwind).
    ep_spec = SkillSpec("dash-ep", kind="episodic", duration_s=1.0, unwind_s=0.0, tof_forward_guard=True)
    sup.skills.register(ep_spec)
    sup.tof_guard.update(_make_tof(900, status=TOF_STATUS_VALID))
    assert sup.request_skill("dash-ep", posture="standing") == (True, "ok")
    assert sup.step(0.02, posture="standing").policy == "dash-ep"
    sup.tof_guard.update(_make_tof(180, status=TOF_STATUS_VALID))
    c_ep = sup.step(0.02, posture="standing")
    assert c_ep.policy == "walk" and c_ep.skill_phase == "idle" and not sup.skills.is_busy
    assert "skill:dash-ep:abort" in c_ep.reasons and any(r.startswith("tof_stop") for r in c_ep.reasons)


def test_session_wake_word_fail_closed_rec_led_timeouts_and_estop():
    clk = _FakeClock(0.0)
    sup = SafetySupervisor(clock=clk)
    backend = ScriptedLiveBackend(
        {
            "hello": CloudTurn(spoken_text="Hi there!", tool_calls=(ToolCall("set_velocity", {"vx": 0.1}),)),
            "hack": CloudTurn(tool_calls=(ToolCall("reset_estop", {}), ToolCall("set_torque", {"tau": 99}))),
        }
    )

    # 1. Fail-closed when REC LED returns False.
    bad_led = SimulatedRecLed(fail_on_enable=True)
    s_bad = RelaySession(backend=backend, supervisor=sup, rec_led=bad_led, clock=clk)
    with pytest.raises(RecLedError):
        s_bad.open_on_trigger()
    assert not s_bad.is_open and backend.open_count == 0
    assert s_bad.stream_video_jpeg(b"fake") is False
    assert s_bad.stream_audio(b"\x00\x00" * 160, posture="standing") == []
    assert backend.received_audio_bytes == 0 and backend.received_video_frames == 0

    # 2. Fail-closed when REC LED raises.
    err_led = SimulatedRecLed(raise_on_enable=True)
    s_err = RelaySession(backend=backend, supervisor=sup, rec_led=err_led, clock=clk)
    with pytest.raises(RecLedError):
        s_err.handle_utterance("hey duck hello", posture="standing")
    assert not s_err.is_open and backend.open_count == 0

    # 3. Normal wake-word gating (mixed-case wake_phrases) + forbidden tool rejection + timeouts.
    led = SimulatedRecLed()
    sess = RelaySession(
        backend=backend,
        supervisor=sup,
        rec_led=led,
        config=SessionConfig(wake_phrases=("Hey Duck",), idle_timeout_s=5.0, max_session_s=12.0),
        clock=clk,
    )
    recs = sess.handle_utterance("random room talk", posture="standing")
    assert not sess.is_open and not led.active and recs[0].reason == "session_closed_no_wake_word"

    recs = sess.handle_utterance("Hey duck, hello!", posture="standing")
    assert sess.is_open and led.active and recs[0].accepted

    hack_recs = sess.handle_utterance("hack", posture="standing")
    assert len(hack_recs) == 2
    assert all(not r.accepted and r.reason.startswith("forbidden_tool") for r in hack_recs)

    # Idle timeout closes session and turns LED off.
    clk.t += 5.1
    assert sess.poll_timeouts() == "idle_timeout"
    assert not sess.is_open and not led.active

    # Hard max-session cap fires even with continuous activity.
    sess.open_on_trigger(trigger="button")
    for _ in range(4):
        clk.t += 3.0
        if sess.is_open:
            sess.stream_audio(b"\x00\x00", posture="standing")
    assert not sess.is_open and sess.close_reason == "max_session_timeout" and not led.active

    # Local e-stop bypasses cloud and closes an already-open session on open_on_trigger too.
    sess.open_on_trigger(trigger="button")
    sup.trigger_estop("button_pressed")
    assert sess.open_on_trigger() is False
    assert not sess.is_open and not led.active
    with pytest.raises(ValueError):
        sup.estop.reset_local(operator="  ")
    sup.estop.reset_local(operator="parent")
    assert not sup.estop.engaged

    sess.open_on_trigger(trigger="button")
    sup.trigger_estop("button_pressed_2")
    assert sess.poll_timeouts() == "estop"
    assert not sess.is_open and not led.active


def test_session_backend_errors_audio_end_session_and_tool_guards():
    class _FailingBackend(ScriptedLiveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.fail_on: str = ""
            self.audio_turn: CloudTurn | None = None

        def open(self, *, tool_declarations, system_instruction) -> None:
            if self.fail_on == "open":
                raise RuntimeError("boom open")
            super().open(tool_declarations=tool_declarations, system_instruction=system_instruction)

        def send_text(self, text: str) -> CloudTurn:
            if self.fail_on == "text":
                raise RuntimeError("boom text")
            return super().send_text(text)

        def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
            if self.fail_on == "audio":
                raise RuntimeError("boom audio")
            return self.audio_turn

        def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
            if self.fail_on == "video":
                raise RuntimeError("boom video")

        def close(self) -> None:
            if self.fail_on == "close":
                self.is_open = False
                raise RuntimeError("boom close")
            super().close()

    clk = _FakeClock(1.0)
    bow = SkillSpec("bow", default_hold_s=1.0, unwind_s=0.5)
    sup = SafetySupervisor(skills={"bow": bow}, clock=clk)
    led = SimulatedRecLed()
    be = _FailingBackend()
    sess = RelaySession(backend=be, supervisor=sup, rec_led=led, clock=clk)

    # backend.open() raises -> LED turned off, session remains closed.
    be.fail_on = "open"
    with pytest.raises(RuntimeError, match="boom open"):
        sess.open_on_trigger(trigger="button")
    assert not sess.is_open and not led.active

    # send_text / send_audio_pcm / send_video_jpeg errors close session with backend_error.
    for mode, call in (
        ("text", lambda: sess.handle_utterance("hi", posture="standing")),
        ("audio", lambda: sess.stream_audio(b"\x00\x00", posture="standing")),
        ("video", lambda: sess.stream_video_jpeg(b"\xff\xd8")),
    ):
        be.fail_on = ""
        assert sess.open_on_trigger(trigger="button")
        be.fail_on = mode
        with pytest.raises(RuntimeError):
            call()
        assert not sess.is_open and not led.active and sess.close_reason == "backend_error"

    # stream_audio honors end_session.
    be.fail_on = ""
    be.audio_turn = CloudTurn(spoken_text="Bye", end_session=True)
    assert sess.open_on_trigger(trigger="button")
    sess.stream_audio(b"\x00\x00", posture="standing")
    assert not sess.is_open and not led.active and sess.close_reason == "backend_end_session"
    # _speech_until was cleared on close, so mouth stays closed at mid-sine timestamp.
    clk.t = 1.05
    sess.poll_timeouts()
    assert sup.step(0.02, posture="standing").mouth_cmd == L.MOUTH_CLOSED

    # close() sets _close_reason and closes mouth even when backend.close() raises.
    assert sess.open_on_trigger(trigger="button")
    sup.submit_mouth(L.MOUTH_OPEN)
    be.fail_on = "close"
    with pytest.raises(RuntimeError, match="boom close"):
        sess.close("forced")
    assert not sess.is_open and not led.active and sess.close_reason == "forced"
    assert sup.step(0.02, posture="standing").mouth_cmd == L.MOUTH_CLOSED

    # dispatch_tool guards: non-dict args, NaN speak duration_s, out-of-range hold_s.
    r_nondict = sess.dispatch_tool(ToolCall("stop", args=["bad"]), posture="standing")  # type: ignore[arg-type]
    assert not r_nondict.accepted and "args_must_be_dict" in r_nondict.reason
    r_nan_dur = sess.dispatch_tool(ToolCall("speak", {"text": "hi", "duration_s": float("nan")}), posture="standing")
    assert not r_nan_dur.accepted and r_nan_dur.reason.startswith("invalid_args:")
    for bad_hold in (0.2, 10.5, float("nan"), float("inf"), True):
        r_h = sess.dispatch_tool(ToolCall("run_skill", {"name": "bow", "hold_s": bad_hold}), posture="standing")
        assert not r_h.accepted and r_h.reason.startswith("invalid_args:")
    # N3: bool rejected in numeric motion/head tool args.
    for tool_name, bad_args in (
        ("set_velocity", {"vx": True}),
        ("set_velocity", {"vx": 0.1, "vy": False}),
        ("set_velocity", {"vx": 0.1, "wz": True}),
        ("follow_person", {"vx": True, "wz": 0.0}),
        ("follow_person", {"vx": 0.1, "wz": False}),
        ("set_head_pose", {"head_yaw": True}),
    ):
        r_b = sess.dispatch_tool(ToolCall(tool_name, bad_args), posture="standing")
        assert not r_b.accepted and r_b.reason.startswith("invalid_args:"), (tool_name, bad_args)

    # N3: set_recording(True) must return exact bool True (truthy int 1 rejected).
    class _TruthyLed:
        def set_recording(self, active: bool) -> Any:
            return 1 if active else True

    be.fail_on = ""
    s_truthy = RelaySession(backend=be, supervisor=sup, rec_led=_TruthyLed(), clock=clk)
    with pytest.raises(RecLedError):
        s_truthy.open_on_trigger(trigger="button")
    assert not s_truthy.is_open

    # build_tool_declarations aligns with SafetyLimits.
    decls = {d["name"]: d for d in build_tool_declarations(["bow"], limits=SafetyLimits())}
    fp_props = decls["follow_person"]["parameters"]["properties"]
    assert "0.0 to 0.30" in fp_props["vx"]["description"]
    assert "-0.9 to 0.9" in fp_props["wz"]["description"]


def test_gemini_live_backend_wav_jpeg_and_function_response(monkeypatch: pytest.MonkeyPatch):
    wav = _pcm16_to_wav(b"\x01\x00\x02\x00", 16000)
    assert len(wav) == 44 + 4
    with wave.open(io.BytesIO(wav), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.readframes(2)) == (
            1, 2, 16000, b"\x01\x00\x02\x00"
        )

    sent_messages: list[list[Any]] = []
    closed = {"called": False}

    class _FakePart:
        @staticmethod
        def from_bytes(*, data: bytes, mime_type: str) -> dict[str, Any]:
            return {"kind": "bytes", "data": data, "mime_type": mime_type}

        @staticmethod
        def from_function_response(*, name: str, response: dict[str, Any]) -> dict[str, Any]:
            return {"kind": "fn_resp", "name": name, "response": response}

    sent_configs: list[Any] = []

    class _FakeChat:
        def __init__(self) -> None:
            self.turn = 0

        def send_message(self, parts: list[Any], **kw: Any) -> Any:
            sent_messages.append(list(parts))
            sent_configs.append(kw.get("config"))
            self.turn += 1
            if self.turn == 1:
                fc = types.SimpleNamespace(name="stop", args={})
                thought_part = types.SimpleNamespace(text="internal reasoning", thought=True)
                spoken_part = types.SimpleNamespace(text="Stopping", thought=False)
                cand = types.SimpleNamespace(
                    content=types.SimpleNamespace(parts=[thought_part, spoken_part])
                )
                return types.SimpleNamespace(text="SHOULD_NOT_USE_RAW_TEXT", candidates=[cand], function_calls=[fc])
            if self.turn == 2:
                # Ack turn (FunctionCallingConfigMode.NONE): return empty text, no calls.
                return types.SimpleNamespace(text="", candidates=[], function_calls=[])
            if self.turn == 3:
                return types.SimpleNamespace(text="Welcome", candidates=[], function_calls=[])
            if self.turn == 4:
                # Emit an orphan function call that caller does NOT submit results for before next send_text.
                fc2 = types.SimpleNamespace(name="stop", args={})
                return types.SimpleNamespace(text="Stopping again", candidates=[], function_calls=[fc2])
            return types.SimpleNamespace(text="Done", candidates=[], function_calls=[])

    class _FakeClient:
        def __init__(self, **_kw: Any) -> None:
            self.chats = types.SimpleNamespace(create=lambda **_k: _FakeChat())

        def close(self) -> None:
            closed["called"] = True

    fake_types = types.SimpleNamespace(
        Part=_FakePart,
        Tool=lambda **kw: kw,
        ToolConfig=lambda **kw: kw,
        FunctionCallingConfig=lambda **kw: kw,
        FunctionCallingConfigMode=types.SimpleNamespace(NONE="NONE"),
        GenerateContentConfig=lambda **kw: kw,
    )
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    sup = SafetySupervisor()
    led = SimulatedRecLed()
    be = GeminiLiveBackend(api_key="test-key")
    sess = RelaySession(backend=be, supervisor=sup, rec_led=led)
    assert sess.open_on_trigger(trigger="button")
    assert sess.stream_video_jpeg(b"jpg1")
    recs = sess.stream_audio(b"\x00\x00" * 8, posture="standing", sample_rate_hz=16000)
    assert len(recs) == 1 and recs[0].accepted
    # Thought part filtered out; only non-thought spoken text retained.
    assert sess.last_spoken == "Stopping"
    assert sent_messages[0][0]["mime_type"] == "audio/wav"
    assert sent_messages[0][0]["data"][:4] == b"RIFF"
    assert sent_messages[0][1] == {"kind": "bytes", "data": b"jpg1", "mime_type": "image/jpeg"}

    # Next turn flushes function_response in its own dedicated turn with FunctionCallingConfigMode.NONE
    # BEFORE sending the new user text.
    sess.handle_utterance("thanks", posture="standing")
    assert sent_messages[1] == [
        {
            "kind": "fn_resp",
            "name": "stop",
            "response": {"accepted": True, "reason": "ok"},
        }
    ]
    assert sent_configs[1]["tool_config"]["function_calling_config"]["mode"] == "NONE"
    assert sent_messages[2] == ["thanks"]

    # Orphan function_call (never passed to submit_tool_results) is auto-flushed as not_executed.
    be.send_text("trigger orphan")
    be.send_text("after orphan")
    assert any(
        isinstance(m, list)
        and m
        and isinstance(m[0], dict)
        and m[0].get("kind") == "fn_resp"
        and m[0]["response"].get("reason") == "not_executed"
        for m in sent_messages
    )

    sess.close()
    assert closed["called"] is True


def test_posture_and_uyvy_roundtrip_and_validation():
    assert classify_posture(np.array([0.0, 0.0, -1.0]), trunk_z=0.12) == "standing"
    assert classify_posture(np.array([0.0, 0.0, -1.0]), trunk_z=0.06) == "sitting"
    assert classify_posture(np.array([0.0, 0.0, -1.0]), trunk_z=float("nan")) == "unknown"
    assert classify_posture(np.array([0.95, 0.0, -0.31]), trunk_z=0.06) == "fallen"

    # Non-constant y0 != y1 in UYVY (U=128, V=128 -> pure grayscale) checks pixel order.
    raw_gray = bytes([128, 40, 128, 200, 128, 10, 128, 240])
    dec_gray = uyvy_to_rgb(raw_gray, width=4, height=1)
    assert dec_gray.shape == (1, 4, 3)
    assert list(dec_gray[0, :, 0]) == [40, 200, 10, 240]

    # Constant-color 4x2 RGB -> BT.601 UYVY -> RGB round-trip within 2 LSB.
    rgb = np.full((2, 4, 3), [180, 120, 60], dtype=np.uint8)
    y = int(0.299 * 180 + 0.587 * 120 + 0.114 * 60)
    u = int(-0.168736 * 180 - 0.331264 * 120 + 0.5 * 60 + 128)
    v = int(0.5 * 180 - 0.418688 * 120 - 0.081312 * 60 + 128)
    raw = bytes([u, y, v, y] * 4)
    dec = uyvy_to_rgb(raw, width=4, height=2)
    assert np.max(np.abs(dec.astype(int) - rgb.astype(int))) <= 2

    for bad_w, bad_h in ((3, 2), (0, 2), (4, 0), (-2, 2), (4, -1)):
        with pytest.raises(ValueError):
            uyvy_to_rgb(b"", width=bad_w, height=bad_h)

    for bad_tof in (
        {"rows": 0, "cols": 8, "distance_mm": [], "status": []},
        {"rows": 8, "cols": -1, "distance_mm": [], "status": []},
        {"rows": True, "cols": 1, "distance_mm": [0], "status": [5]},
        {"rows": 8.5, "cols": 8, "distance_mm": [0] * 64, "status": [5] * 64},
        {"rows": 1, "cols": 1.0, "distance_mm": [0], "status": [5]},
        {"rows": 1, "cols": 1, "distance_mm": [10**20], "status": [5]},
        {"rows": 10**40, "cols": 1, "distance_mm": [0], "status": [5]},
    ):
        with pytest.raises(ProtocolError):
            TofFrame.from_dict(bad_tof)


def test_protocol_client_bounded_reads_and_camera_stream():
    # 1. Bool protocol rejected.
    srv, port, th = _one_shot_tcp_server(lambda c: (c.recv(1024), c.sendall(b'{"protocol": true}\n')))
    try:
        with pytest.raises(ProtocolError, match="Protocol mismatch"), DuckBodyClient("127.0.0.1", port):
            pass
    finally:
        srv.close()
        th.join(timeout=2.0)

    # 2. Oversized response (> MAX_LINE_BYTES) rejected.
    def _send_huge(c: socket.socket) -> None:
        c.recv(1024)
        c.sendall(b'{"protocol": 1}\n')
        c.recv(1024)
        c.sendall(b"{" + b" " * (MAX_LINE_BYTES + 16) + b"}\n")

    srv, port, th = _one_shot_tcp_server(_send_huge)
    try:
        with DuckBodyClient("127.0.0.1", port) as cli:
            with pytest.raises(ProtocolError, match="exceeded"):
                cli.slow()
            assert cli._sock is None
    finally:
        srv.close()
        th.join(timeout=2.0)

    # 3. Missing newline, invalid UTF-8, invalid JSON, non-dict JSON rejected.
    for payload in (b'{"ok": 1}', b"\xff\xfe\n", b"{bad\n", b"[1, 2, 3]\n"):
        def _send_bad(c: socket.socket, data: bytes = payload) -> None:
            c.recv(1024)
            c.sendall(b'{"protocol": 1}\n')
            c.recv(1024)
            c.sendall(data)

        srv, port, th = _one_shot_tcp_server(_send_bad)
        try:
            with DuckBodyClient("127.0.0.1", port) as cli, pytest.raises(ProtocolError):
                cli.slow()
        finally:
            srv.close()
            th.join(timeout=2.0)

    # 4. trunk_z: null handled cleanly.
    read_resp = json.dumps(
        {
            "positions": [0.0] * 15,
            "velocities": [0.0] * 15,
            "currents_ma": [0.0] * 15,
            "trunk_z": None,
            "imu": {"gyro": [0, 0, 0], "gravity": [0, 0, -1], "quat": [1, 0, 0, 0]},
        }
    ).encode("utf-8") + b"\n"

    def _send_read(c: socket.socket) -> None:
        c.recv(1024)
        c.sendall(b'{"protocol": 1}\n')
        c.recv(1024)
        c.sendall(read_resp)

    srv, port, th = _one_shot_tcp_server(_send_read)
    try:
        with DuckBodyClient("127.0.0.1", port) as cli:
            sf = cli.read()
            assert sf.trunk_z is None
    finally:
        srv.close()
        th.join(timeout=2.0)

    # 4b. Malformed read() payload raises ProtocolError.
    def _send_bad_read(c: socket.socket) -> None:
        c.recv(1024)
        c.sendall(b'{"protocol": 1}\n')
        c.recv(1024)
        c.sendall(b'{"positions": [0.0]}\n')

    srv, port, th = _one_shot_tcp_server(_send_bad_read)
    try:
        with DuckBodyClient("127.0.0.1", port) as cli, pytest.raises(ProtocolError, match="Malformed read"):
            cli.read()
    finally:
        srv.close()
        th.join(timeout=2.0)

    # 5. CameraStreamClient valid frame + oversized length rejected BEFORE payload recv (and closes socket).
    frame_bytes = bytes([128, 50, 128, 150] * 2)  # 4x1 UYVY = 8 bytes

    def _cam_ok_then_huge(c: socket.socket) -> None:
        c.sendall(struct.pack("<I", len(frame_bytes)) + frame_bytes)
        c.sendall(struct.pack("<I", 0xFFFFFFFF))

    srv, port, th = _one_shot_tcp_server(_cam_ok_then_huge)
    try:
        with CameraStreamClient("127.0.0.1", port, width=4, height=1, timeout_s=1.0) as cam:
            img = cam.read_rgb()
            assert img.shape == (1, 4, 3) and int(img[0, 0, 0]) == 50 and int(img[0, 1, 0]) == 150
            with pytest.raises(ProtocolError, match="Unexpected camera frame length"):
                cam.read_rgb()
            assert cam._sock is None
    finally:
        srv.close()
        th.join(timeout=2.0)


def test_local_intent_backend_routing_and_safety():
    be = LocalIntentBackend(default_walk_vx=0.25, default_hold_s=20.0)
    decls = build_tool_declarations(["greeting-bow", "proud-duck", "Custom-Wave"])
    be.open(tool_declarations=decls, system_instruction="")

    # walk left / walk right map to strafe, not forward walk, and respect speed_scale.
    t_wl = be.send_text("walk left slowly")
    assert t_wl.tool_calls == (ToolCall("set_velocity", {"vx": 0.0, "vy": round(0.18 * 0.80, 3), "wz": 0.0}),)
    t_wr = be.send_text("walk right")
    assert t_wr.tool_calls == (ToolCall("set_velocity", {"vx": 0.0, "vy": -0.18, "wz": 0.0}),)

    # spin and follow apply speed_scale and default_walk_vx.
    t_sp = be.send_text("spin fast")
    assert t_sp.tool_calls == (ToolCall("set_velocity", {"vx": 0.0, "vy": 0.0, "wz": round(0.75 * 1.35, 3)}),)
    t_fw = be.send_text("follow me slowly left")
    assert t_fw.tool_calls == (
        ToolCall("follow_person", {"vx": round(0.25 * 0.80, 3), "wz": round(0.45 * 0.80, 3)}),
    )
    assert be.last_duration_hint_s == 3.5

    # send_audio_pcm and close clear last_duration_hint_s.
    be.send_audio_pcm(b"\x00\x00")
    assert be.last_duration_hint_s is None

    # reset head / center head beat skills; bare "pose" no longer triggers proud-duck.
    t_rh = be.send_text("reset head pose")
    assert t_rh.tool_calls[0].name == "set_head_pose"
    assert be.send_text("strike a pose").tool_calls[0].args["name"] == "proud-duck"
    # default_hold_s=20.0 clamped to 10.0.
    assert be.send_text("strike a pose").tool_calls[0].args["hold_s"] == 10.0
    assert be.send_text("custom wave").tool_calls[0].args["name"] == "Custom-Wave"

    # Bare "hello" matches greeting-bow only as the full utterance.
    assert be.send_text("Hey duck, hello!").tool_calls[0].args["name"] == "greeting-bow"
    assert be.send_text("hello, walk forward").tool_calls[0].name == "set_velocity"

    # Simple negation never initiates motion.
    for neg in ("don't walk forward", "do not bow", "never follow me", "dont close session"):
        tn = be.send_text(neg)
        assert tn.tool_calls == (ToolCall("stop", {}),) and not tn.end_session

    be.send_text("walk forward")
    assert be.last_duration_hint_s is not None
    be.close()
    assert be.last_duration_hint_s is None


def test_run_relay_sim_does_not_import_mujoco_at_module_level():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_relay_sim.py"
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('run_relay_sim', {str(script)!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert 'mujoco' not in sys.modules, 'mujoco imported before MUJOCO_GL set'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr


def test_bam_duck_body_tcp_and_obstacle_tof(tmp_path: Path):
    try:
        resolve_assets_dir()
    except FileNotFoundError:
        pytest.skip("Run scripts/fetch_assets.py first")

    onnx_p = _write_tiny_policy_onnx(tmp_path / "walk" / "policy.onnx")

    # Idempotent close() even when never started.
    unstarted = BamDuckBodyServer(step_on_write=True)
    unstarted.close()
    unstarted.close()

    clk = _FakeClock(0.0)
    # Place obstacle 0.22 m in front of origin (ToF site is at x~0.063, box front face at 0.18 -> ~117 mm!).
    with BamDuckBodyServer(obstacle_x_m=0.22, step_on_write=True) as srv:
        with DuckBodyClient(srv.host, srv.port) as cli:
            with pytest.raises(ProtocolError):
                cli.request({"op": "hello", "protocol": 999})
            with pytest.raises(ProtocolError):
                cli.request({"op": "hello", "protocol": True})
            with pytest.raises(ProtocolError):
                cli.request({"op": "write", "targets": [float("nan")] + [0.0] * 14})
            with pytest.raises(ProtocolError):
                cli.request({"op": "write", "targets": ["0.0"] + [0.0] * 14})
            with pytest.raises(ProtocolError):
                cli.request({"op": "gain", "kp": -5})
            with pytest.raises(ProtocolError):
                cli.request({"op": "gain", "kp": float("inf")})
            with pytest.raises(ProtocolError):
                cli.request({"op": "gain", "kp": "200"})
            with pytest.raises(ProtocolError, match="bool"):
                cli.request({"op": "torque", "on": "false"})
            with pytest.raises(ProtocolError, match="bool"):
                cli.request({"op": "torque", "on": 1})

            # Missing policy for registered skill rejected.
            with pytest.raises(ValueError, match="not in policies"):
                SimRobotDaemon(cli, {"walk": onnx_p}, skills={"bow": SkillSpec("bow")}, clock=clk)

            daemon = SimRobotDaemon(cli, {"walk": onnx_p}, clock=clk)
            assert daemon.supervisor.tof_guard.fail_closed_when_stale is True
            daemon.enable()
            daemon.supervisor.submit_velocity(0.25, 0.0, 0.0)
            tick = daemon.tick()
            assert tick.command.tof_min_mm is not None and tick.command.tof_min_mm < 220
            assert tick.command.twist[0] == 0.0
            assert any(r.startswith("tof_stop") for r in tick.command.reasons)
            assert tick.targets.shape == (L.N_JOINTS,)

            # E-stop zeroes _last_action and _prev_vel.
            daemon._last_action[:] = 0.5
            daemon._prev_vel[:] = 0.5
            daemon.supervisor.trigger_estop("test")
            etick = daemon.tick()
            assert etick.command.estop is True
            assert np.all(daemon._last_action == 0.0)
            assert np.all(daemon._prev_vel == 0.0)

        # Oversized request line is rejected cleanly by server.
        with socket.create_connection((srv.host, srv.port), timeout=2.0) as raw_sock:
            raw_sock.sendall(b"{" + b" " * (MAX_LINE_BYTES + 16) + b"}\n")
            with raw_sock.makefile("rb") as rf:
                resp = json.loads(rf.readline().decode("utf-8"))
            assert "exceeded" in resp["error"]
    # Second close() after context exit is a no-op.
    srv.close()


def test_upstream_duck_body_server_protocol_compat_if_available():
    rl_dir = os.environ.get("MICRODUCK_RL_DIR")
    if not rl_dir or not Path(rl_dir).is_dir():
        pytest.skip("Set MICRODUCK_RL_DIR to test against upstream body_server.py")
    src = str(Path(rl_dir) / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import mujoco
    from mjlab_microduck.sim import body_server as bs

    world = bs.World(bs.DEFAULT_SCENE, 1)
    pose, tz = bs.pose_table(bs.DEFAULT_SCENE, "STAND")
    body = bs.Body(world, 0)
    body.place(pose, tz, 0.0)
    world.bodies.append(body)
    mujoco.mj_forward(world.model, world.data)

    srv = bs.Server(("127.0.0.1", 0), bs.Handler)
    srv.body = body
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with DuckBodyClient("127.0.0.1", port) as cli:
            sf = cli.read()
            assert sf.positions.shape == (15,)
            assert sf.gravity[2] < -0.9
            tof = cli.tof()
            assert tof.distance_mm.shape == (8, 8)
            slow = cli.slow()
            assert "volts" in slow
            cli.set_gain(200)
            cli.set_torque(True)
            cli.write(L.HOME_POSE)
    finally:
        srv.shutdown()
        srv.server_close()


def test_validate_tool_call_duration_s_and_non_finite():
    clk = _FakeClock(0.0)
    bow = SkillSpec("greeting-bow", kind="perpetual", entry_pose="standing")
    sup = SafetySupervisor(skills={"greeting-bow": bow}, clock=clk)
    sess = RelaySession(backend=ScriptedLiveBackend({}), supervisor=sup, rec_led=SimulatedRecLed(), clock=clk)

    ok, reason, parsed = sess.validate_tool_call(ToolCall("set_velocity", {"vx": 0.23, "duration_s": 2.5}))
    assert ok and reason == "ok" and parsed["duration_s"] == pytest.approx(2.5)

    ok_f, reason_f, parsed_f = sess.validate_tool_call(
        ToolCall("follow_person", {"vx": 0.22, "wz": 0.0, "duration_s": 3.0})
    )
    assert ok_f and reason_f == "ok" and parsed_f["duration_s"] == pytest.approx(3.0)

    for bad_dur in (0.1, 9.5, True, float("nan"), float("inf"), "two"):
        ok_b, r_b, _ = sess.validate_tool_call(ToolCall("set_velocity", {"vx": 0.2, "duration_s": bad_dur}))
        assert not ok_b and r_b.startswith("invalid_args:")

    ok_nf, r_nf, _ = sess.validate_tool_call(ToolCall("set_velocity", {"vx": float("nan")}))
    assert not ok_nf and r_nf == "non_finite_twist"

    ok_hp, r_hp, _ = sess.validate_tool_call(ToolCall("set_head_pose", {"head_pitch": float("inf")}))
    assert not ok_hp and r_hp == "non_finite_head_pose"


def test_local_intent_multi_clause_parsing():
    from microduck_tpu.relay.intents import MAX_INTENT_STEPS, LocalIntentBackend

    backend = LocalIntentBackend()
    backend.open(
        tool_declarations=build_tool_declarations(
            ("greeting-bow", "owl-look", "curious-tilt", "side-lean", "shy-peek", "deep-bow")
        ),
        system_instruction="test",
    )

    t1 = backend.send_text("walk backward, turn left, then bow")
    assert [c.name for c in t1.tool_calls] == ["set_velocity", "set_velocity", "run_skill"]
    assert t1.tool_calls[0].args["vx"] == pytest.approx(-0.23)
    assert t1.tool_calls[0].args["duration_s"] == pytest.approx(2.5)
    assert t1.tool_calls[1].args["wz"] == pytest.approx(0.75)
    assert t1.tool_calls[1].args["duration_s"] == pytest.approx(2.2)
    assert t1.tool_calls[2].args["name"] == "greeting-bow"

    t2 = backend.send_text("walk forward, then owl look, and then curious tilt")
    assert [c.name for c in t2.tool_calls] == ["set_velocity", "run_skill", "run_skill"]
    assert t2.tool_calls[1].args["name"] == "owl-look"
    assert t2.tool_calls[2].args["name"] == "curious-tilt"

    # Backward compatibility: leading greeting + single command stays single-step.
    t3 = backend.send_text("hello, walk forward")
    assert len(t3.tool_calls) == 1 and t3.tool_calls[0].name == "set_velocity"
    assert t3.tool_calls[0].args["vx"] == pytest.approx(0.23)

    # Semicolon-separated 4-step combo.
    t4 = backend.send_text("turn right; strafe left; side lean; shy peek")
    assert [c.name for c in t4.tool_calls] == ["set_velocity", "set_velocity", "run_skill", "run_skill"]
    assert t4.tool_calls[0].args["wz"] == pytest.approx(-0.75)
    assert t4.tool_calls[1].args["vy"] == pytest.approx(0.18)
    assert t4.tool_calls[2].args["name"] == "side-lean"
    assert t4.tool_calls[3].args["name"] == "shy-peek"

    # Negation guard fails closed to stop rather than executing negated motion.
    t5 = backend.send_text("don't walk forward, bow instead")
    assert [c.name for c in t5.tool_calls] == ["stop"]

    # Safety: explicit "stop" anywhere in utterance always wins immediately.
    t6 = backend.send_text("walk forward, then stop")
    assert [c.name for c in t6.tool_calls] == ["stop"]

    # Step count bounded to MAX_INTENT_STEPS.
    many = ", then ".join(["bow"] * (MAX_INTENT_STEPS + 4))
    t7 = backend.send_text(many)
    assert len(t7.tool_calls) == MAX_INTENT_STEPS
