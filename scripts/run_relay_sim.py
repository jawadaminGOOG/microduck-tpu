"""Offline Slice 4 voice-relay rehearsal against the protocol-1 BAM duck-body twin.

Uses the deterministic, offline ``ScriptedLiveBackend`` (no live cloud/LLM call)
over real localhost TCP protocol 1, full-mesh MuJoCo, and mixed BAM M6 to test:
  1. Closed session ignores non-wake-word speech (REC LED off, zero cloud traffic).
  2. Wake word ("Hey duck, walk forward") engages REC LED, opens relay session,
     dispatches bounded ``set_velocity`` through ``SafetySupervisor``.
  3. 8x8 VL53L5CX ToF detects the obstacle wall ahead and brakes/stops forward motion.
  4. "Hey duck, say hello" triggers hot-swap to ``greeting-bow`` (hold + lip-sync +
     1.5 s unwind back to standing ``walk``).
  5. Simulated relay silence trips the independent onboard ``VelocityWatchdog``.
  6. Optional ``--render-gif`` writes an annotated showcase GIF with live REC LED,
     spoken prompt, active policy, and ToF distance HUD.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from microduck_tpu.relay.protocol import DuckBodyClient, ProtocolError
from microduck_tpu.relay.safety import SafetyLimits, SkillSpec
from microduck_tpu.relay.session import (
    CloudTurn,
    RelaySession,
    ScriptedLiveBackend,
    SessionConfig,
    SimulatedRecLed,
    ToolCall,
)


class _SimClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def run_rehearsal(
    *,
    walk_onnx: str | Path,
    bow_onnx: str | Path | None = None,
    assets_dir: str | None = None,
    obstacle_x_m: float = 0.58,
    render_gif: str | Path | None = None,
    contact_sheet: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    want_render = bool(render_gif or contact_sheet)
    if want_render:
        os.environ.setdefault("MUJOCO_GL", "egl")

    import mujoco

    from microduck_tpu.eval.showcase import annotate_frame, save_contact_sheet, save_gif
    from microduck_tpu.eval.sim2sim import _apply_studio_lighting
    from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, SimRobotDaemon

    clock = _SimClock()
    policies: dict[str, str | Path] = {"walk": walk_onnx}
    skills: dict[str, SkillSpec] = {}
    if bow_onnx:
        policies["greeting-bow"] = bow_onnx
        skills["greeting-bow"] = SkillSpec(
            name="greeting-bow",
            kind="perpetual",
            entry_pose="standing",
            active_twist=(1.0, 0.0, 0.0),
            idle_twist=(0.0, 0.0, 0.0),
            default_hold_s=2.2,
            unwind_s=1.5,
        )

    routes = {
        "walk forward": CloudTurn(
            spoken_text="On my way!",
            tool_calls=(ToolCall("set_velocity", {"vx": 0.22, "vy": 0.0, "wz": 0.0}),),
        ),
        "follow me": CloudTurn(
            spoken_text="Following safely!",
            tool_calls=(ToolCall("follow_person", {"vx": -0.20, "wz": 0.0}),),  # tests reverse block!
        ),
        "say hello": CloudTurn(
            spoken_text="Hello there! Nice to meet you!",
            tool_calls=(ToolCall("run_skill", {"name": "greeting-bow", "hold_s": 2.2}),),
        ),
        "goodbye": CloudTurn(
            spoken_text="Bye!",
            tool_calls=(ToolCall("stop", {}),),
            end_session=True,
        ),
    }

    backend = ScriptedLiveBackend(routes)
    led = SimulatedRecLed()
    limits = SafetyLimits(watchdog_timeout_s=0.35, tof_stop_mm=240, tof_slow_mm=460)
    offscreen = (640, 440) if want_render else None

    events: list[dict[str, Any]] = []
    frames: list[np.ndarray] = []
    tof_stop_seen = False
    tof_slow_seen = False
    watchdog_seen = False
    reverse_blocked_seen = False
    bow_seen = False
    unwind_seen = False
    min_tof_seen: int | None = None
    max_x = 0.0
    caption = "Idle (session closed, REC LED off)"

    with BamDuckBodyServer(
        obstacle_x_m=obstacle_x_m,
        assets_dir=assets_dir,
        step_on_write=True,
        seed=seed,
        offscreen_size=offscreen,
    ) as server:
        renderer = None
        cam = None
        opt = None
        try:
            if want_render:
                _apply_studio_lighting(server.model)
                renderer = mujoco.Renderer(server.model, height=440, width=640)
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(cam)
                cam.distance = 0.92
                cam.elevation = -18.0
                cam.azimuth = 112.0
                cam.lookat[:] = [0.24, 0.0, 0.14]
                opt = mujoco.MjvOption()
                opt.geomgroup[3] = 0
                opt.geomgroup[4] = 0
                opt.geomgroup[5] = 0

            with DuckBodyClient(server.host, server.port) as client:
                daemon = SimRobotDaemon(
                    client,
                    policies,
                    base_policy="walk",
                    skills=skills,
                    limits=limits,
                    ctrl_dt=0.02,
                    clock=clock,
                    tof_fail_closed=True,
                )
                session = RelaySession(
                    backend=backend,
                    supervisor=daemon.supervisor,
                    rec_led=led,
                    config=SessionConfig(idle_timeout_s=10.0, max_session_s=60.0),
                    clock=clock,
                )
                try:
                    daemon.enable(kp=200)

                    total_steps = 520  # 10.4 s at 50 Hz
                    for step in range(total_steps):
                        t = step * 0.02
                        clock.t = t

                        if step == 10:
                            # Non-wake-word chatter MUST be ignored.
                            recs = session.handle_utterance("nice weather today", posture="standing")
                            events.append({"t": t, "event": "no_wake_ignored", "open": session.is_open, "reason": recs[0].reason})
                            caption = 'Ignored (no wake word): "nice weather today"'
                        elif step == 35:
                            recs = session.handle_utterance("Hey duck, walk forward!", posture=daemon.last_posture)
                            events.append({"t": t, "event": "wake_walk", "open": session.is_open, "led": led.active, "recs": [r.reason for r in recs]})
                            caption = 'Voice: "Hey duck, walk forward!" -> set_velocity(0.22)'
                        elif 35 < step < 210 and step % 10 == 0:
                            # Keep feeding relay velocity heartbeat while approaching obstacle.
                            daemon.supervisor.submit_velocity(0.22, 0.0, 0.0, mode="manual")
                        elif step == 210:
                            # Simulate relay heartbeat drop for 0.8 s -> onboard watchdog trips!
                            caption = "Simulated relay drop -> onboard watchdog zeroes vx"
                        elif step == 255:
                            recs = session.handle_utterance("follow me backwards", posture=daemon.last_posture)
                            events.append({"t": t, "event": "follow_reverse_test", "recs": [r.reason for r in recs]})
                            caption = "follow_person(vx=-0.20) -> reverse BLOCKED (no rear ToF)"
                        elif step == 280 and bow_onnx:
                            recs = session.handle_utterance("say hello!", posture=daemon.last_posture)
                            events.append({"t": t, "event": "run_bow", "recs": [r.reason for r in recs]})
                            caption = 'Voice: "Say hello!" -> skill: greeting-bow + lip-sync'
                        elif step == 480:
                            session.handle_utterance("goodbye", posture=daemon.last_posture)
                            events.append({"t": t, "event": "close", "open": session.is_open, "led": led.active})
                            caption = 'Voice: "Goodbye" -> session closed, REC LED off'

                        session.poll_timeouts()
                        tick = daemon.tick()

                        if tick.sensor.trunk is not None:
                            max_x = max(max_x, tick.sensor.trunk[0])
                        if tick.command.tof_min_mm is not None:
                            min_tof_seen = (
                                tick.command.tof_min_mm
                                if min_tof_seen is None
                                else min(min_tof_seen, tick.command.tof_min_mm)
                            )
                        for r in tick.command.reasons:
                            if r.startswith("tof_stop"):
                                tof_stop_seen = True
                                if 35 <= step < 210:
                                    caption = f"8x8 ToF STOP ({tick.command.tof_min_mm} mm) — obstacle ahead!"
                            elif r.startswith("tof_slow"):
                                tof_slow_seen = True
                            elif r == "follow_person_no_reverse":
                                reverse_blocked_seen = True
                        if 210 <= step < 255 and tick.command.watchdog_tripped:
                            watchdog_seen = True
                        if tick.command.policy == "greeting-bow" and tick.command.skill_phase == "hold":
                            bow_seen = True
                        if tick.command.policy == "greeting-bow" and tick.command.skill_phase == "unwind":
                            unwind_seen = True
                            caption = "greeting-bow: unwind (1.5 s) -> return to walk"

                        if renderer is not None and cam is not None and step % 2 == 0:
                            with server.lock:
                                renderer.update_scene(server.data, camera=cam, scene_option=opt)
                            fr = renderer.render().copy()
                            tof_txt = (
                                f"ToF {tick.command.tof_min_mm}mm"
                                if tick.command.tof_min_mm is not None
                                else "ToF clear"
                            )
                            top_r = f"REC · {tof_txt}" if led.active else f"OFF · {tof_txt}"
                            cmd_txt = (
                                f"vx={tick.command.twist[0]:+.2f}"
                                if tick.command.policy == "walk"
                                else f"flag={tick.command.twist[0]:.1f}"
                            )
                            top_l = f"Relay (scripted) · {tick.command.policy} ({cmd_txt})"
                            frames.append(annotate_frame(fr, top_left=top_l, top_right=top_r, bottom_bar=caption, rec_active=led.active))

                    final_posture = daemon.last_posture
                    led_off_at_end = not led.active
                    session_closed_at_end = not session.is_open
                finally:
                    try:
                        session.close("rehearsal_exit")
                    finally:
                        try:
                            daemon.disable()
                        except (OSError, ProtocolError):
                            pass
        finally:
            if renderer is not None:
                renderer.close()

    if render_gif and frames:
        save_gif(frames, render_gif, fps=25, max_width=600)
    if contact_sheet and frames:
        save_contact_sheet(
            frames,
            contact_sheet,
            num_samples=6,
            cols=3,
            title="Slice 4 Voice-Relay Sim Rehearsal (scripted, offline)",
        )

    return {
        "backend": backend.backend_name,
        "final_posture": final_posture,
        "max_x_m": round(max_x, 4),
        "obstacle_x_m": obstacle_x_m,
        "min_tof_mm": min_tof_seen,
        "tof_slow_seen": tof_slow_seen,
        "tof_stop_seen": tof_stop_seen,
        "watchdog_tripped_on_drop": watchdog_seen,
        "follow_person_reverse_blocked": reverse_blocked_seen,
        "bow_hold_seen": bow_seen,
        "bow_unwind_seen": unwind_seen,
        "led_off_at_end": led_off_at_end,
        "session_closed_at_end": session_closed_at_end,
        "events": events,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(
        description=(
            "Run offline Slice 4 voice-relay sim rehearsal over duck-body TCP "
            "using the deterministic ScriptedLiveBackend (no live cloud call)."
        )
    )
    p.add_argument("--walk-onnx", required=True)
    p.add_argument("--bow-onnx", default="")
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--obstacle-x", type=float, default=0.58)
    p.add_argument("--render-gif", default="")
    p.add_argument("--contact-sheet", default="")
    p.add_argument("--out-json", default="")
    args = p.parse_args(argv)
    res = run_rehearsal(
        walk_onnx=args.walk_onnx,
        bow_onnx=args.bow_onnx or None,
        assets_dir=args.assets_dir,
        obstacle_x_m=args.obstacle_x,
        render_gif=args.render_gif or None,
        contact_sheet=args.contact_sheet or None,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("RELAY_SIM_JSON=" + json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    main()
