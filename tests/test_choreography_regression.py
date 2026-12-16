"""Permanent end-to-end choreography, locomotion, and stability regression suite.

Runs in ``.venv-eval`` (zero ``torch`` / ``jax`` imports) against trained ONNX
policies when available via environment variables (or default local paths):

  - ``MICRODUCK_WALK_ONNX``: path to walking base ONNX policy
  - ``MICRODUCK_BOW_ONNX``: optional path to ``greeting-bow`` ONNX policy
  - ``MICRODUCK_SKILL_BANK``: optional path to promoted ``skill_bank/`` directory

Opt-in live server / Gemini integration test:
  - Set ``RUN_LIVE_GEMINI=1`` (and optionally ``MICRODUCK_LIVE_URL=http://127.0.0.1:8765``)
    to validate multi-step choreography combos over WebSocket against a live server.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from pathlib import Path
from typing import Any

import pytest

from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.safety import SkillSpec
from microduck_tpu.relay.web_server import (
    LiveSimController,
    LoadedSkill,
    load_skill_bank,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSETS = _REPO_ROOT / "assets_cache" / "microduck_rl_5cb94ac" / "robot" / "microduck"


def _resolve_walk_onnx() -> Path | None:
    env = os.environ.get("MICRODUCK_WALK_ONNX")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    for cand in (
        _REPO_ROOT / "checkpoints" / "walk" / "policy.onnx",
        _REPO_ROOT / "models" / "walk.onnx",
    ):
        if cand.is_file():
            return cand
    return None


def _resolve_bow_onnx() -> Path | None:
    env = os.environ.get("MICRODUCK_BOW_ONNX")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    cand = _REPO_ROOT / "models" / "greeting_bow.onnx"
    return cand if cand.is_file() else None


def _resolve_skill_bank() -> Path | None:
    env = os.environ.get("MICRODUCK_SKILL_BANK")
    p = Path(env) if env else (_REPO_ROOT / "skill_bank")
    return p if p.is_dir() else None


_WALK_ONNX = _resolve_walk_onnx()
requires_real_walk = pytest.mark.skipif(
    _WALK_ONNX is None or not (_DEFAULT_ASSETS / "scene_walk.xml").is_file(),
    reason="Set MICRODUCK_WALK_ONNX to a trained walk policy.onnx to run real-policy regression tests.",
)


def _trunk_xy_yaw(st: dict[str, Any]) -> tuple[float, float, float]:
    xpos = st["xpos"]
    xquat = st["xquat"]
    x, y = float(xpos[3]), float(xpos[4])
    w, qx, qy, qz = float(xquat[4]), float(xquat[5]), float(xquat[6]), float(xquat[7])
    yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return x, y, yaw


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _build_controller(*, obstacle_x_m: float | None = None) -> tuple[LiveSimController, list[float]]:
    assert _WALK_ONNX is not None
    loaded: list[LoadedSkill] = []
    bow_path = _resolve_bow_onnx()
    if bow_path is not None:
        loaded.append(
            LoadedSkill(
                name="greeting-bow",
                onnx_path=bow_path,
                spec=SkillSpec(
                    "greeting-bow",
                    kind="perpetual",
                    entry_pose="standing",
                    default_hold_s=1.8,
                    unwind_s=1.0,
                ),
                approved=True,
                preview_only=False,
                description="Greeting bow skill.",
                source="regression",
            )
        )
    bank_dir = _resolve_skill_bank()
    if bank_dir is not None:
        seen = {sk.name for sk in loaded}
        for sk in load_skill_bank(bank_dir):
            if sk.name not in seen:
                loaded.append(sk)
                seen.add(sk.name)

    now_box = [1000.0]

    def _clock() -> float:
        return now_box[0]

    ctrl = LiveSimController(
        walk_onnx=_WALK_ONNX,
        skills=loaded,
        backends={"local_intent": LocalIntentBackend()},
        active_backend="local_intent",
        assets_dir=_DEFAULT_ASSETS,
        obstacle_x_m=obstacle_x_m,
        clock=_clock,
        enable_mjpeg=False,
        client_heartbeat_timeout_s=30.0,
    )
    ctrl.body.start()
    ctrl.client.connect()
    ctrl.daemon.enable(kp=200)
    ctrl._client_ids.add(1)
    ctrl._last_client_hb = now_box[0]
    ctrl._step_once()
    return ctrl, now_box


def _step_for(
    ctrl: LiveSimController,
    now_box: list[float],
    seconds: float,
    *,
    dt: float = 0.02,
) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    steps = max(1, round(seconds / dt))
    for _ in range(steps):
        now_box[0] += dt
        ctrl._last_client_hb = now_box[0]
        ctrl._step_once()
        st = ctrl.get_latest_state()
        assert st is not None
        history.append(st)
    return history


@requires_real_walk
def test_regression_idle_zero_drift() -> None:
    """Trained walk policy must stand still with negligible drift and tilt."""
    ctrl, now_box = _build_controller()
    try:
        st0 = ctrl.get_latest_state()
        assert st0 is not None
        x0, y0, _ = _trunk_xy_yaw(st0)
        hist = _step_for(ctrl, now_box, 4.0)
        x1, y1, _ = _trunk_xy_yaw(hist[-1])
        drift_m = math.hypot(x1 - x0, y1 - y0)
        max_tilt = max(float(s["tilt_deg"]) for s in hist)
        assert drift_m < 0.02, f"Idle drift {drift_m:.4f} m exceeded 2 cm threshold"
        assert max_tilt < 6.0, f"Idle max tilt {max_tilt:.1f} deg exceeded 6 deg"
        assert all(s["posture"] == "standing" for s in hist)
    finally:
        ctrl.close()


@requires_real_walk
def test_regression_all_installed_skills_from_settled_stand() -> None:
    """Every installed skill must execute hold + unwind cleanly from a fully settled 2.0 s stand."""
    ctrl, now_box = _build_controller(obstacle_x_m=None)
    try:
        installed = list(ctrl.daemon.supervisor.skills.registered_names)
        if not installed:
            pytest.skip("Requires at least one installed skill (MICRODUCK_BOW_ONNX or MICRODUCK_SKILL_BANK).")
        for sk in installed:
            ctrl.reset_sim()
            _step_for(ctrl, now_box, 2.0)
            res = ctrl.run_quick_skill(sk)
            assert res["ok"] is True, f"Skill {sk!r} failed to start: {res}"
            hist = _step_for(ctrl, now_box, 4.8)
            fell = [i * 0.02 for i, s in enumerate(hist) if s["posture"] == "fallen"]
            assert not fell, f"Skill {sk!r} fell at t={fell[0]:.2f}s from settled stand"
            assert any(s["policy"] == sk for s in hist), f"Skill {sk!r} never activated"
            assert hist[-1]["policy"] == "walk", f"Skill {sk!r} did not unwind back to walk"
    finally:
        ctrl.close()


@requires_real_walk
@pytest.mark.parametrize(
    ("utterance", "metric", "threshold"),
    [
        ("walk forward", "dx_pos", 0.15),
        ("walk slowly", "dx_pos", 0.08),
        ("walk fast", "dx_pos", 0.22),
        ("walk backward", "dx_neg", -0.15),
        ("turn left", "dyaw_pos", 0.60),
        ("turn right", "dyaw_neg", -0.60),
        ("strafe left", "dy_pos", 0.06),
        ("strafe right", "dy_neg", -0.06),
        ("follow me", "dx_pos", 0.15),
        ("follow me backward", "reverse_blocked", 0.0),
    ],
)
def test_regression_base_locomotion_commands(utterance: str, metric: str, threshold: float) -> None:
    """Every base voice locomotion command must produce real motion (or block safely) without falling."""
    ctrl, now_box = _build_controller()
    try:
        _step_for(ctrl, now_box, 0.5)
        st0 = ctrl.get_latest_state()
        assert st0 is not None
        x0, y0, yaw0 = _trunk_xy_yaw(st0)

        res = ctrl._execute_turn_sync(text=utterance, trigger="text")
        assert res["ok"] is True

        if metric == "reverse_blocked":
            assert any("reverse_blocked" in r["reason"] for r in res["records"])
            hist = _step_for(ctrl, now_box, 1.0)
            x1, y1, _ = _trunk_xy_yaw(hist[-1])
            assert math.hypot(x1 - x0, y1 - y0) < 0.03
            return

        hist = _step_for(ctrl, now_box, 2.8)
        x1, y1, yaw1 = _trunk_xy_yaw(hist[-1])
        dx = x1 - x0
        dy = y1 - y0
        dyaw = _wrap_angle(yaw1 - yaw0)
        max_tilt = max(float(s["tilt_deg"]) for s in hist)

        assert all(s["posture"] == "standing" for s in hist), f"Robot fell during {utterance!r}"
        assert max_tilt < 20.0, f"Excessive tilt {max_tilt:.1f} deg during {utterance!r}"
        if metric == "dx_pos":
            assert dx >= threshold, f"{utterance!r}: dx={dx:.3f} < {threshold}"
        elif metric == "dx_neg":
            assert dx <= threshold, f"{utterance!r}: dx={dx:.3f} > {threshold}"
        elif metric == "dy_pos":
            assert dy >= threshold, f"{utterance!r}: dy={dy:.3f} < {threshold}"
        elif metric == "dy_neg":
            assert dy <= threshold, f"{utterance!r}: dy={dy:.3f} > {threshold}"
        elif metric == "dyaw_pos":
            assert dyaw >= threshold, f"{utterance!r}: dyaw={dyaw:.3f} < {threshold}"
        elif metric == "dyaw_neg":
            assert dyaw <= threshold, f"{utterance!r}: dyaw={dyaw:.3f} > {threshold}"
    finally:
        ctrl.close()


@requires_real_walk
def test_regression_multistep_choreography_combos() -> None:
    """Multi-step locomotion + promoted skill combos execute sequentially without falling."""
    ctrl, now_box = _build_controller()
    try:
        installed = set(ctrl.daemon.supervisor.skills.registered_names)

        # Combo 1: "walk backward, turn left, then bow" (requires greeting-bow if present, else 2-step)
        ctrl.reset_sim()
        _step_for(ctrl, now_box, 0.4)
        st0 = ctrl.get_latest_state()
        assert st0 is not None
        x0, _, yaw0 = _trunk_xy_yaw(st0)

        phrase1 = "walk backward, turn left, then bow" if "greeting-bow" in installed else "walk backward, then turn left"
        res1 = ctrl._execute_turn_sync(text=phrase1, trigger="text")
        assert res1["ok"] is True
        assert len(res1["queued_steps"]) >= 1

        hist1 = _step_for(ctrl, now_box, 12.0 if "greeting-bow" in installed else 7.0)
        assert all(s["posture"] == "standing" for s in hist1)
        min_x = min(_trunk_xy_yaw(s)[0] for s in hist1)
        max_dyaw = max(_wrap_angle(_trunk_xy_yaw(s)[2] - yaw0) for s in hist1)
        assert (min_x - x0) < -0.10, f"Expected backward motion, got min_dx={min_x - x0:.3f}"
        assert max_dyaw > 0.35, f"Expected left turn, got max_dyaw={max_dyaw:.3f}"
        if "greeting-bow" in installed:
            assert any(s["policy"] == "greeting-bow" for s in hist1), "greeting-bow never activated"
        assert hist1[-1]["queue_remaining"] == 0
        assert hist1[-1]["policy"] == "walk"

        # Combo 2: head pose -> walk forward -> trailing head pose
        ctrl.reset_sim()
        _step_for(ctrl, now_box, 0.4)
        st_h0 = ctrl.get_latest_state()
        assert st_h0 is not None
        xh0, _, _ = _trunk_xy_yaw(st_h0)
        res_h = ctrl._execute_turn_sync(text="look left, walk forward, then look up", trigger="text")
        assert res_h["ok"] is True
        assert res_h["queued_steps"] == ["head pose"]
        hist_h = _step_for(ctrl, now_box, 4.5)
        assert all(s["posture"] == "standing" for s in hist_h)
        assert (_trunk_xy_yaw(hist_h[-1])[0] - xh0) > 0.15
        assert hist_h[-1]["queue_remaining"] == 0

        # Combo 3: promoted multi-skill + locomotion chain if skill_bank is populated
        if {"owl-look", "curious-tilt"}.issubset(installed):
            ctrl.reset_sim()
            _step_for(ctrl, now_box, 0.4)
            res2 = ctrl._execute_turn_sync(
                text="walk forward, then owl look, then curious tilt",
                trigger="text",
            )
            assert res2["ok"] is True
            assert res2["queued_steps"] == ["owl-look", "curious-tilt"]
            hist2 = _step_for(ctrl, now_box, 14.0)
            policies_seen = [s["policy"] for s in hist2]
            assert "owl-look" in policies_seen and "curious-tilt" in policies_seen
            assert policies_seen.index("owl-look") < policies_seen.index("curious-tilt")
            assert all(s["posture"] == "standing" for s in hist2)
            assert hist2[-1]["queue_remaining"] == 0
            assert hist2[-1]["policy"] == "walk"

        if {"side-lean", "shy-peek"}.issubset(installed):
            ctrl.reset_sim()
            _step_for(ctrl, now_box, 0.4)
            res3 = ctrl._execute_turn_sync(
                text="turn right, strafe left, then side lean, then shy peek",
                trigger="text",
            )
            assert res3["ok"] is True
            assert res3["queued_steps"] == ["strafe left", "side-lean", "shy-peek"]
            hist3 = _step_for(ctrl, now_box, 16.0)
            policies_seen3 = [s["policy"] for s in hist3]
            assert "side-lean" in policies_seen3 and "shy-peek" in policies_seen3
            assert policies_seen3.index("side-lean") < policies_seen3.index("shy-peek")
            assert all(s["posture"] == "standing" for s in hist3)
            assert hist3[-1]["queue_remaining"] == 0

        if {"squat", "moonwalk", "stargaze"}.issubset(installed):
            ctrl.reset_sim()
            _step_for(ctrl, now_box, 0.4)
            res4 = ctrl._execute_turn_sync(
                text="do a squat, then moonwalk, then stargaze",
                trigger="text",
            )
            assert res4["ok"] is True
            assert res4["queued_steps"] == ["moonwalk", "stargaze"]
            hist4 = _step_for(ctrl, now_box, 16.0)
            policies_seen4 = [s["policy"] for s in hist4]
            assert "squat" in policies_seen4 and "moonwalk" in policies_seen4 and "stargaze" in policies_seen4
            assert policies_seen4.index("squat") < policies_seen4.index("moonwalk") < policies_seen4.index("stargaze")
            assert all(s["posture"] == "standing" for s in hist4)
            assert hist4[-1]["queue_remaining"] == 0

        if {"proud-duck", "running", "moonwalk"}.issubset(installed):
            ctrl.reset_sim()
            _step_for(ctrl, now_box, 0.4)
            res5 = ctrl._execute_turn_sync(
                text="stand proud, then sprint, then moonwalk",
                trigger="text",
            )
            assert res5["ok"] is True
            assert res5["queued_steps"] == ["running", "moonwalk"]
            hist5 = _step_for(ctrl, now_box, 16.0)
            policies_seen5 = [s["policy"] for s in hist5]
            assert {"proud-duck", "running", "moonwalk"}.issubset(set(policies_seen5))
            assert (
                policies_seen5.index("proud-duck")
                < policies_seen5.index("running")
                < policies_seen5.index("moonwalk")
            )
            assert all(s["posture"] == "standing" for s in hist5)
            assert hist5[-1]["queue_remaining"] == 0
    finally:
        ctrl.close()


@requires_real_walk
def test_regression_obstacle_approach_then_bow() -> None:
    """'walk forward, then bow' with a close obstacle must ToF-brake safely and advance into bow."""
    ctrl, now_box = _build_controller(obstacle_x_m=0.30)
    try:
        installed = set(ctrl.daemon.supervisor.skills.registered_names)
        skill = "deep-bow" if "deep-bow" in installed else ("greeting-bow" if "greeting-bow" in installed else None)
        if skill is None:
            pytest.skip("Requires greeting-bow or deep-bow skill to test obstacle-approach-then-bow")
        phrase = f"walk forward, then {skill.replace('-', ' ')}"
        _step_for(ctrl, now_box, 0.4)
        res = ctrl._execute_turn_sync(text=phrase, trigger="text")
        assert res["ok"] is True
        assert res["queued_steps"] == [skill]

        hist = _step_for(ctrl, now_box, 6.0)
        assert any(s["tof_band"] == "stop" for s in hist), "Expected ToF STOP before obstacle"
        assert any(s["policy"] == skill for s in hist), f"Expected queue to advance into {skill}"
        assert all(s["posture"] == "standing" for s in hist)
        assert hist[-1]["queue_remaining"] == 0
    finally:
        ctrl.close()


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_GEMINI") != "1",
    reason="Set RUN_LIVE_GEMINI=1 to run live WebSocket choreography checks against a running server.",
)
def test_live_server_gemini_and_local_combos() -> None:
    """Live API regression check against a deployed Microduck Live server (both Local Intent and Gemini)."""
    import aiohttp

    base_url = os.environ.get("MICRODUCK_LIVE_URL", "http://127.0.0.1:8765").rstrip("/")
    ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://") + "/ws"

    async def _run_combo(ws: Any, text: str, *, expect_min_steps: int, wait_s: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        await ws.send_json({"op": "utterance", "text": text, "trigger": "text"})
        turn_res: dict[str, Any] | None = None
        deadline = time.monotonic() + 25.0
        last_hb = time.monotonic()
        while turn_res is None and time.monotonic() < deadline:
            if time.monotonic() - last_hb >= 0.4:
                await ws.send_json({"op": "heartbeat"})
                last_hb = time.monotonic()
            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=min(0.4, max(0.05, deadline - time.monotonic())))
            except TimeoutError:
                continue
            if msg.get("type") == "turn_result":
                turn_res = msg
        assert turn_res is not None, f"Timed out waiting for turn_result on {text!r}"
        assert turn_res["ok"] is True, f"Turn failed on {text!r}: {turn_res}"
        accepted = [r for r in turn_res["records"] if r["accepted"]]
        assert len(accepted) >= expect_min_steps, f"{text!r}: expected >= {expect_min_steps} steps, got {turn_res['records']}"

        states: list[dict[str, Any]] = []
        saw_activity = False
        idle_streak = 0
        start_t = time.monotonic()
        end_t = start_t + wait_s
        while time.monotonic() < end_t:
            if time.monotonic() - last_hb >= 0.4:
                await ws.send_json({"op": "heartbeat"})
                last_hb = time.monotonic()
            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=0.4)
            except TimeoutError:
                continue
            if msg.get("type") == "state":
                states.append(msg)
                is_busy = (
                    msg["queue_remaining"] > 0
                    or msg["policy"] != "walk"
                    or msg["lease_remaining_s"] > 0
                )
                if is_busy:
                    saw_activity = True
                    idle_streak = 0
                elif saw_activity and (time.monotonic() - start_t) >= 2.0:
                    idle_streak += 1
                    if idle_streak >= 25:  # ~0.8 s steady idle after queue & skill finish
                        break
        return turn_res, states

    async def _drain_ws(ws: Any, seconds: float = 0.4) -> None:
        end_t = time.monotonic() + seconds
        while time.monotonic() < end_t:
            try:
                await asyncio.wait_for(ws.receive_json(), timeout=max(0.05, end_t - time.monotonic()))
            except TimeoutError:
                break

    async def _main() -> None:
        async with aiohttp.ClientSession() as sess:
            async with sess.get(f"{base_url}/api/scene") as resp:
                assert resp.status == 200
                scene = await resp.json()
            assert scene["config"]["gemini_configured"] is True

            async with sess.ws_connect(ws_url, headers={"Origin": base_url}) as ws:
                await ws.send_json({"op": "set_obstacle", "enabled": False})
                await ws.send_json({"op": "reset_sim"})
                await _drain_ws(ws, 0.5)

                # 1. Local Intent combo: walk backward, turn left, then bow
                await ws.send_json({"op": "set_backend", "backend": "local_intent"})
                await _drain_ws(ws, 0.3)
                tr1, st1 = await _run_combo(ws, "walk backward, turn left, then bow", expect_min_steps=3, wait_s=15.0)
                assert any(s["policy"] == "greeting-bow" for s in st1), f"Local combo missed bow: {tr1}"
                assert all(s["posture"] == "standing" for s in st1)

                # 2. Switch to live Gemini and test diverse multi-step combos
                await ws.send_json({"op": "reset_sim"})
                await ws.send_json({"op": "set_backend", "backend": "gemini_genai"})
                await _drain_ws(ws, 0.6)

                tr_g1, st_g1 = await _run_combo(
                    ws,
                    "walk backward, turn left, then bow",
                    expect_min_steps=3,
                    wait_s=16.0,
                )
                assert any(s["policy"] == "greeting-bow" for s in st_g1), f"Gemini combo 1 missed bow: {tr_g1}"
                assert all(s["posture"] == "standing" for s in st_g1)

                await ws.send_json({"op": "reset_sim"})
                await _drain_ws(ws, 0.6)
                tr_g2, st_g2 = await _run_combo(
                    ws,
                    "walk forward, do an owl look, and then a curious tilt",
                    expect_min_steps=3,
                    wait_s=18.0,
                )
                seen_g2 = {s["policy"] for s in st_g2}
                assert {"owl-look", "curious-tilt"}.issubset(seen_g2), f"Gemini combo 2 policies={seen_g2}, tr={tr_g2}"
                assert all(s["posture"] == "standing" for s in st_g2)

                await ws.send_json({"op": "reset_sim"})
                await _drain_ws(ws, 0.6)
                tr_g3, st_g3 = await _run_combo(
                    ws,
                    "do a side lean, then shy peek, and finish with a deep bow",
                    expect_min_steps=3,
                    wait_s=20.0,
                )
                seen_g3 = {s["policy"] for s in st_g3}
                assert {"side-lean", "shy-peek", "deep-bow"}.issubset(seen_g3), (
                    f"Gemini combo 3 policies={seen_g3}, tr={tr_g3}"
                )
                assert all(s["posture"] == "standing" for s in st_g3)

                installed_live = {sk["name"] for sk in scene["config"]["skills"]}
                if {"squat", "moonwalk", "stargaze"}.issubset(installed_live):
                    await ws.send_json({"op": "reset_sim"})
                    await _drain_ws(ws, 0.6)
                    tr_g4, st_g4 = await _run_combo(
                        ws,
                        "do a squat, then moonwalk, and finish by stargazing",
                        expect_min_steps=3,
                        wait_s=22.0,
                    )
                    seen_g4 = {s["policy"] for s in st_g4}
                    assert {"squat", "moonwalk", "stargaze"}.issubset(seen_g4), (
                        f"Gemini combo 4 policies={seen_g4}, tr={tr_g4}"
                    )
                    assert all(s["posture"] == "standing" for s in st_g4)

                if {"proud-duck", "running", "moonwalk"}.issubset(installed_live):
                    await ws.send_json({"op": "reset_sim"})
                    await _drain_ws(ws, 0.6)
                    tr_g5, st_g5 = await _run_combo(
                        ws,
                        "stand proud like a proud duck, then go for a sprint, and finish with a moonwalk",
                        expect_min_steps=3,
                        wait_s=22.0,
                    )
                    seen_g5 = {s["policy"] for s in st_g5}
                    assert {"proud-duck", "running", "moonwalk"}.issubset(seen_g5), (
                        f"Gemini combo 5 policies={seen_g5}, tr={tr_g5}"
                    )
                    assert all(s["posture"] == "standing" for s in st_g5)

                # 3. Clean reset + restore default obstacle
                await ws.send_json({"op": "reset_sim"})
                await ws.send_json({"op": "set_obstacle", "enabled": True, "x_m": 0.58, "relative": True})

    asyncio.run(_main())
