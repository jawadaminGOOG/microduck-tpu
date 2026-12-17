"""Unit tests for ActionChunkBuffer watchdog isolation and hysteresis."""

from __future__ import annotations

import numpy as np
import pytest

from microduck_tpu.relay.protocol import TOF_COLS, TOF_ROWS, TOF_STATUS_VALID, TofFrame
from microduck_tpu.relay.safety import SafetyLimits, SafetySupervisor, SkillSpec
from microduck_tpu.vla.chunk_buffer import ActionChunkBuffer
from microduck_tpu.vla.contract import VlaActionChunk, VlaCommand, encode_command


def _clear_tof() -> TofFrame:
    return TofFrame(
        rows=TOF_ROWS,
        cols=TOF_COLS,
        distance_mm=np.full((TOF_ROWS, TOF_COLS), 2000, dtype=np.int32),
        status=np.full((TOF_ROWS, TOF_COLS), TOF_STATUS_VALID, dtype=np.uint8),
    )


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _make_chunk(seq: int, cmd: VlaCommand, *, h: int = 10, fps: float = 10.0, ttl_s: float = 0.35) -> VlaActionChunk:
    vec = encode_command(cmd)
    acts = np.repeat(vec[None, :], h, axis=0)
    return VlaActionChunk(seq=seq, fps=fps, ttl_s=ttl_s, actions=acts)


def test_rejects_oversized_ttl_and_stale_seq() -> None:
    clk = FakeClock()
    buf = ActionChunkBuffer(max_ttl_s=0.35, clock=clk)
    walk = VlaCommand.for_skill("walk", twist=(0.22, 0.0, 0.0))

    with pytest.raises(ValueError, match="exceeds max_ttl_s"):
        buf.push(_make_chunk(0, walk, ttl_s=0.50))

    assert buf.push(_make_chunk(5, walk))[0] is True
    ok, reason = buf.push(_make_chunk(5, walk))
    assert not ok and "stale_seq" in reason
    ok, reason = buf.push(_make_chunk(3, walk))
    assert not ok and buf.dropped_stale == 2


def test_buffered_replay_never_self_renews_watchdog() -> None:
    clk = FakeClock()
    limits = SafetyLimits(watchdog_timeout_s=0.35)
    sup = SafetySupervisor(limits=limits, clock=clk)
    buf = ActionChunkBuffer(max_ttl_s=0.35, clock=clk)
    sup.tof_guard.update(_clear_tof())

    buf.push(_make_chunk(0, VlaCommand.for_skill("walk", twist=(0.24, 0.0, 0.0)), ttl_s=0.35))
    # Tick at 50 Hz without sending a second chunk.
    moved = False
    for _ in range(15):  # 0.00 -> 0.28 s (inside 0.35 s watchdog)
        buf.apply_to_supervisor(sup, posture="standing")
        cmd = sup.step(0.02, posture="standing")
        if cmd.twist[0] > 0.05:
            moved = True
        assert not cmd.watchdog_tripped
        clk.advance(0.02)
    assert moved

    # Advance past 0.35 s without pushing a new chunk -> watchdog MUST trip.
    clk.advance(0.10)  # t = 0.40 s
    res = buf.apply_to_supervisor(sup, posture="standing")
    assert res.expired
    cmd = sup.step(0.02, posture="standing")
    assert cmd.watchdog_tripped
    assert cmd.twist == (0.0, 0.0, 0.0)


def test_skill_hysteresis_requires_confirm_chunks() -> None:
    clk = FakeClock()
    sup = SafetySupervisor(
        skills={"greeting-bow": SkillSpec(name="greeting-bow", kind="perpetual", unwind_s=1.0)},
        clock=clk,
    )
    buf = ActionChunkBuffer(max_ttl_s=0.35, confirm_chunks=2, clock=clk)
    bow = VlaCommand.for_skill("greeting-bow")

    # Single chunk must NOT trigger skill.
    buf.push(_make_chunk(1, bow))
    r1 = buf.apply_to_supervisor(sup, posture="standing")
    assert r1.triggered_skill is None
    assert not sup.skills.is_busy

    # Second consecutive chunk triggers skill.
    clk.advance(0.10)
    buf.push(_make_chunk(2, bow))
    r2 = buf.apply_to_supervisor(sup, posture="standing")
    assert r2.triggered_skill == "greeting-bow"
    assert sup.skills.is_busy


def test_chunk_buffer_guards_and_edge_states() -> None:
    for kw in (
        {"max_ttl_s": 0.0},
        {"max_ttl_s": True},
        {"skill_threshold": 0.0},
        {"skill_threshold": True},
        {"done_threshold": 1.5},
        {"done_threshold": float("nan")},
        {"confirm_chunks": 0},
        {"confirm_chunks": True},
        {"confirm_chunks": 1.5},
    ):
        with pytest.raises(ValueError):
            ActionChunkBuffer(**kw)  # type: ignore[arg-type]

    clk = FakeClock()
    buf = ActionChunkBuffer(max_ttl_s=0.35, confirm_chunks=2, clock=clk, enable_deadband_snap=False)
    ok, reason = buf.push("not-a-chunk")  # type: ignore[arg-type]
    assert not ok and reason == "invalid_type" and buf.dropped_invalid == 1

    # Short TTL < watchdog_timeout_s must immediately trip watchdog (no coasting).
    sup = SafetySupervisor(limits=SafetyLimits(watchdog_timeout_s=0.35), clock=clk)
    sup.tof_guard.update(_clear_tof())
    buf.push(_make_chunk(0, VlaCommand.for_skill("walk", twist=(0.24, 0.0, 0.0)), ttl_s=0.20))
    buf.apply_to_supervisor(sup, posture="standing")
    sup.step(0.10, posture="standing")
    clk.advance(0.25)  # past 0.20 s TTL, still inside 0.35 s watchdog
    res = buf.apply_to_supervisor(sup, posture="standing")
    assert res.expired and res.reason == "ttl_expired"
    cmd = sup.step(0.02, posture="standing")
    assert cmd.watchdog_tripped and cmd.twist == (0.0, 0.0, 0.0)

    # Expiry resets hysteresis while preserving latest_seq (seq=0 still rejected).
    bow = VlaCommand.for_skill("greeting-bow")
    assert buf.push(_make_chunk(0, bow))[0] is False
    buf.push(_make_chunk(1, bow, ttl_s=0.10))
    clk.advance(0.20)
    assert buf.sample().expired
    buf.push(_make_chunk(2, bow, ttl_s=0.30))
    assert buf.sample().triggered_skill is None  # did NOT pair with pre-expiry seq=1

    # done_confirmed zeroes twist even when enable_deadband_snap=False.
    done_cmd = VlaCommand.for_skill("walk", twist=(0.25, 0.0, 0.2), done=1.0)
    buf.push(_make_chunk(3, done_cmd))
    buf.push(_make_chunk(4, done_cmd))
    r_done = buf.sample()
    assert r_done.done_confirmed and r_done.command is not None and r_done.command.twist == (0.0, 0.0, 0.0)

    # Horizon exhausted + interpolate=True + stand + reset().
    buf_i = ActionChunkBuffer(max_ttl_s=0.35, interpolate=True, clock=clk)
    a0 = encode_command(VlaCommand.for_skill("walk", twist=(0.0, 0.0, 0.0)))
    a1 = encode_command(VlaCommand.for_skill("walk", twist=(0.20, 0.0, 0.0)))
    buf_i.push(VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=np.stack([a0, a1])))
    clk.advance(0.05)
    ri = buf_i.sample()
    assert ri.active and ri.command is not None and ri.command.twist[0] == pytest.approx(0.18, abs=1e-5)
    clk.advance(0.25)  # 0.30 > 2/10 = 0.20 horizon
    assert buf_i.sample().reason == "horizon_exhausted"
    buf_i.reset()
    assert buf_i.latest_seq == -1

    # Rejected request_skill zeros velocity and returns triggered_skill=None.
    buf_r = ActionChunkBuffer(max_ttl_s=0.35, confirm_chunks=1, clock=clk)
    sup.tof_guard.update(_clear_tof())
    buf_r.push(_make_chunk(0, VlaCommand.for_skill("walk", twist=(0.25, 0.0, 0.0))))
    buf_r.apply_to_supervisor(sup, posture="standing")
    buf_r.push(_make_chunk(1, VlaCommand.for_skill("greeting-bow")))  # unregistered on sup
    rr = buf_r.apply_to_supervisor(sup, posture="standing")
    assert rr.triggered_skill is None and rr.reason.startswith("skill_rejected:")
    assert sup._req_twist.tolist() == [0.0, 0.0, 0.0]

    # stand triggers stop_motion; posture != standing clears active chunk.
    buf_r.push(_make_chunk(2, VlaCommand.for_skill("stand")))
    rs = buf_r.apply_to_supervisor(sup, posture="standing")
    assert rs.triggered_skill == "stand"
    buf_r.push(_make_chunk(3, VlaCommand.for_skill("walk", twist=(0.2, 0.0, 0.0))))
    rf = buf_r.apply_to_supervisor(sup, posture="fallen")
    assert not rf.active and rf.reason == "posture:fallen"
    assert buf_r.sample().reason == "empty" and buf_r.latest_seq == 3


def test_safety_body_pose_tof_overrides_and_vla_approach() -> None:
    clk = FakeClock()
    # Invalid SafetyLimits body_limits / max_body_rate.
    with pytest.raises(ValueError, match="body_limits"):
        SafetyLimits(body_limits=((0.0, 0.0),))
    with pytest.raises(ValueError, match="body-rate"):
        SafetyLimits(max_body_rate=0.0)

    # Default body_limits clamps any finite body_pose to zeros.
    sup = SafetySupervisor(clock=clk)
    assert sup.submit_body_pose(1.0, 2.0)[0] is False
    assert sup.submit_body_pose(True, 0, 0, 0, 0, 0)[0] is False  # type: ignore[arg-type]
    assert sup.submit_body_pose(float("nan"), 0, 0, 0, 0, 0)[0] is False
    assert sup.submit_body_pose(1e6, -1e6, 5.0, 0.0, 0.0, 0.0)[0] is True
    sup.submit_velocity(0.0, 0.0, 0.0)
    cmd = sup.step(0.02, posture="standing")
    assert cmd.body_pose == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert "body_clamped" in cmd.reasons

    # Non-zero body_limits clamps, slew-limits, and resets on stop/watchdog.
    lim = SafetyLimits(body_limits=((-0.2, 0.2),) * 6, max_body_rate=1.0)
    sup2 = SafetySupervisor(limits=lim, clock=clk)
    sup2.submit_velocity(0.0, 0.0, 0.0)
    sup2.submit_body_pose(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    c1 = sup2.step(0.05, posture="standing")
    assert c1.body_pose[0] == pytest.approx(0.05, abs=1e-6)  # slew-limited
    clk.advance(0.50)
    c2 = sup2.step(0.02, posture="standing")
    assert c2.watchdog_tripped and c2.body_pose == (0.0,) * 6

    # vla_approach requires fresh ToF and blocks vx < 0.
    sup3 = SafetySupervisor(clock=clk)
    sup3.submit_velocity(0.25, 0.0, 0.0, mode="vla_approach")
    cm = sup3.step(0.02, posture="standing")
    assert cm.twist[0] == 0.0 and "tof_missing" in cm.reasons
    sup3.tof_guard.update(_clear_tof())
    sup3.submit_velocity(-0.20, 0.0, 0.0, mode="vla_approach")
    cr = sup3.step(0.02, posture="standing")
    assert cr.twist[0] == 0.0 and "vla_approach_no_reverse" in cr.reasons

    # ToF override validation runs before early returns & rejects bool / stop <= min_valid.
    with pytest.raises(ValueError, match="tof_override_stop_mm"):
        SkillSpec(name="k", tof_override_stop_mm=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tof_override_stop_mm"):
        SkillSpec(name="k", tof_override_stop_mm=300, tof_override_slow_mm=200)
    with pytest.raises(ValueError, match="stop_mm < slow_mm"):
        sup.tof_guard.forward_scale(stop_mm_override=500, slow_mm_override=450)
    with pytest.raises(ValueError, match="tof_min_valid_mm"):
        sup.tof_guard.forward_scale(stop_mm_override=20, slow_mm_override=300)
    with pytest.raises(ValueError, match="stop_mm_override"):
        sup.tof_guard.forward_scale(stop_mm_override=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stop_mm < slow_mm"):
        SafetySupervisor(skills={"bad": SkillSpec(name="bad", tof_forward_guard=True, tof_override_stop_mm=500)})
