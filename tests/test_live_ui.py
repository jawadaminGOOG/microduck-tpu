"""Unit, HTTP/WebSocket integration, and safety/security tests for Slice 4B live UI.

Runs cleanly in ``.venv-eval`` with ZERO ``torch`` or ``jax`` imports.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.util
import json
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Self

import numpy as np
import onnx
import pytest
from aiohttp import ClientError, WSMsgType
from aiohttp.test_utils import TestClient, TestServer
from onnx import TensorProto, helper

from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.session import (
    CloudTurn,
    ToolCall,
    _pcm16_to_wav,
    build_tool_declarations,
)
from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, SimRobotDaemon
from microduck_tpu.relay.web_server import (
    MAX_AUDIO_BYTES,
    MESH_HEADER_STRUCT,
    MESH_MAGIC,
    PREVIEW_BADGE,
    LiveSimController,
    VelocityLease,
    create_app,
    is_loopback_host,
    load_preview_candidates,
    load_skill_bank,
    pack_mesh_binary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSETS = REPO_ROOT / "assets_cache" / "microduck_rl_5cb94ac" / "robot" / "microduck"
requires_assets = pytest.mark.skipif(
    not (_DEFAULT_ASSETS / "scene_walk.xml").is_file(),
    reason="Microduck MJCF/STL assets not cached; run scripts/fetch_assets.py",
)


def _write_zero_onnx(path: Path) -> Path:
    """Create a minimal valid static [1, 65] -> [1, 15] zero-action ONNX policy (no torch)."""
    w = helper.make_tensor("W", TensorProto.FLOAT, [65, 15], np.zeros(65 * 15, dtype=np.float32).tolist())
    node = helper.make_node("MatMul", inputs=["obs", "W"], outputs=["actions"])
    graph = helper.make_graph(
        [node],
        "zero_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 65])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 15])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _load_run_live_ui_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_live_ui_mod", REPO_ROOT / "scripts" / "run_live_ui.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_manifest(name: str, *, kind: str = "perpetual", unwind_s: float = 1.5) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "model_api": 3,
        "name": name,
        "kind": kind,
        "entry_pose": "standing",
        "unwind_s": unwind_s,
        "duration_s": None,
        "description": f"Test skill {name}",
    }


# ---------------------------------------------------------------------------
# 1. LocalIntentBackend
# ---------------------------------------------------------------------------


def test_local_intent_backend_routing_and_edge_cases() -> None:
    be = LocalIntentBackend()
    assert be.backend_name == "local_intent"
    with pytest.raises(RuntimeError, match="not open"):
        be.send_text("walk forward")

    tools = build_tool_declarations(["greeting-bow", "deep-bow", "curious-tilt", "proud-duck"])
    be.open(tool_declarations=tools, system_instruction="test")

    # Forward / backward / turn / strafe (incl. "walk left" / "walk right")
    t = be.send_text("Hey duck, walk forward for 4 seconds")
    assert t.tool_calls[0].name == "set_velocity"
    assert t.tool_calls[0].args["vx"] > 0
    assert be.last_duration_hint_s == pytest.approx(4.0)

    t = be.send_text("back up slowly")
    assert t.tool_calls[0].name == "set_velocity"
    assert -0.12 < t.tool_calls[0].args["vx"] < 0.0

    t = be.send_text("turn left")
    assert t.tool_calls[0].args["wz"] > 0
    t = be.send_text("turn right")
    assert t.tool_calls[0].args["wz"] < 0

    t = be.send_text("walk left")
    assert t.tool_calls[0].name == "set_velocity"
    assert t.tool_calls[0].args["vx"] == 0.0 and t.tool_calls[0].args["vy"] > 0.0
    t = be.send_text("walk right")
    assert t.tool_calls[0].args["vx"] == 0.0 and t.tool_calls[0].args["vy"] < 0.0

    # Head pose must NOT collide with "forward" walk or "proud-duck" pose alias
    t = be.send_text("look forward")
    assert t.tool_calls[0].name == "set_head_pose"
    assert all(v == 0.0 for v in t.tool_calls[0].args.values())

    t = be.send_text("reset head pose")
    assert t.tool_calls[0].name == "set_head_pose"

    t = be.send_text("look up")
    assert t.tool_calls[0].name == "set_head_pose"

    # "hello, walk forward" must walk rather than hijacking into greeting-bow
    t = be.send_text("hello, walk forward")
    assert t.tool_calls[0].name == "set_velocity" and t.tool_calls[0].args["vx"] > 0
    t = be.send_text("hello")
    assert t.tool_calls[0].name == "run_skill" and t.tool_calls[0].args["name"] == "greeting-bow"

    # Longest skill match ("deep bow" vs "bow")
    t = be.send_text("do a deep bow for 3s")
    assert t.tool_calls[0].name == "run_skill"
    assert t.tool_calls[0].args["name"] == "deep-bow"
    assert t.tool_calls[0].args["hold_s"] == pytest.approx(3.0)

    # Follow mode forward + reverse (reverse passed to SafetySupervisor to block)
    t = be.send_text("follow me")
    assert t.tool_calls[0].name == "follow_person" and t.tool_calls[0].args["vx"] > 0
    t = be.send_text("follow me backwards")
    assert t.tool_calls[0].name == "follow_person" and t.tool_calls[0].args["vx"] < 0

    # Negation does not move
    t = be.send_text("don't walk forward")
    assert all(c.name != "set_velocity" for c in t.tool_calls)

    # Stop & goodbye
    assert be.send_text("stop").tool_calls[0].name == "stop"
    bye = be.send_text("goodbye")
    assert bye.end_session is True and bye.tool_calls[0].name == "stop"

    # Unknown / uninstalled move
    unk = be.send_text("do a cartwheel")
    assert unk.tool_calls == ()
    assert "don't know" in unk.spoken_text

    # Audio PCM returns honest message and clears duration hint
    be.send_text("walk forward for 5s")
    assert be.last_duration_hint_s == pytest.approx(5.0)
    aud = be.send_audio_pcm(b"\x00\x00" * 16)
    assert aud is not None and "Gemini" in aud.spoken_text
    assert be.last_duration_hint_s is None

    be.close()
    assert not be.is_open


# ---------------------------------------------------------------------------
# 2. VelocityLease, WAV framing, binary mesh packing, host & skill-bank gates
# ---------------------------------------------------------------------------


def test_velocity_lease_cap_expiry_and_clear() -> None:
    with pytest.raises(ValueError):
        VelocityLease(default_duration_s=10.0, max_duration_s=8.0)

    lease = VelocityLease(default_duration_s=3.0, max_duration_s=8.0, heartbeat_interval_s=0.1)
    assert not lease.active
    assert lease.due(0.0) is None

    # Capped at max_duration_s = 8.0
    assert lease.grant(0.2, 0.0, 0.1, duration_s=99.0, now=10.0)
    assert lease.remaining_s(10.0) == pytest.approx(8.0)
    assert lease.due(10.05) is None
    assert lease.due(10.10) == (0.2, 0.0, 0.1, "manual")
    assert lease.due(18.01) is None
    assert not lease.active

    # Zero twist clears immediately
    assert lease.grant(0.2, 0.0, 0.0, now=20.0)
    assert not lease.grant(0.0, 0.0, 0.0, now=20.1)
    assert not lease.active

    # Non-finite clears and returns False; bool raises
    assert lease.grant(0.2, 0.0, 0.0, now=21.0)
    assert not lease.grant(float("nan"), 0.0, 0.0, now=21.1)
    assert not lease.active
    with pytest.raises(ValueError):
        lease.grant(True, 0.0, 0.0, now=22.0)  # type: ignore[arg-type]


def test_pcm16_wav_header_and_mesh_packing() -> None:
    pcm = b"\x01\x02" * 80
    wav = _pcm16_to_wav(pcm, 16000)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert len(wav) == 44 + len(pcm)

    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    blob = pack_mesh_binary(verts, faces)
    magic, nv, nf, flags = MESH_HEADER_STRUCT.unpack_from(blob, 0)
    assert (magic, nv, nf, flags) == (MESH_MAGIC, 3, 1, 0)
    assert len(blob) == 16 + 3 * 12 + 1 * 12

    with pytest.raises(ValueError):
        pack_mesh_binary(np.zeros((3, 2), dtype=np.float32), faces)


def test_skill_bank_approval_gate_and_preview_candidates(tmp_path: Path) -> None:
    # Unapproved candidate directory rejected by load_skill_bank
    unapproved = tmp_path / "cands" / "curious-tilt"
    _write_zero_onnx(unapproved / "policy.onnx")
    (unapproved / "manifest.json").write_text(json.dumps(_make_manifest("curious-tilt")), encoding="utf-8")
    # Incomplete sibling skipped with warning in preview mode
    (tmp_path / "cands" / "proud-duck").mkdir(parents=True)

    with pytest.raises(ValueError, match="missing approval.json"):
        load_skill_bank(tmp_path / "cands")

    previews = load_preview_candidates(tmp_path / "cands")
    assert len(previews) == 1
    assert previews[0].name == "curious-tilt"
    assert previews[0].approved is False
    assert previews[0].preview_only is True
    assert previews[0].badge == PREVIEW_BADGE

    # Approved bank entry with valid approval.json loads cleanly
    bank = tmp_path / "bank"
    sk = bank / "curious-tilt"
    _write_zero_onnx(sk / "policy.onnx")
    man_bytes = json.dumps(_make_manifest("curious-tilt")).encode("utf-8")
    (sk / "manifest.json").write_bytes(man_bytes)
    onnx_sha = hashlib.sha256((sk / "policy.onnx").read_bytes()).hexdigest()
    man_sha = hashlib.sha256(man_bytes).hexdigest()
    approval = {
        "reviewer": "alice",
        "watched_video": True,
        "approved_utc": "2026-12-15T20:00:00Z",
        "spec_sha256": "0" * 64,
        "onnx_sha256": onnx_sha,
        "manifest_sha256": man_sha,
    }
    (sk / "approval.json").write_text(json.dumps(approval), encoding="utf-8")
    approved = load_skill_bank(bank)
    assert len(approved) == 1 and approved[0].approved is True and approved[0].badge == ""

    # Candidate with pending_human_review candidate_report.json rejected EVEN WITH valid approval.json
    (sk / "candidate_report.json").write_text(
        json.dumps({"status": "pending_human_review"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unapproved candidate"):
        load_skill_bank(bank)
    (sk / "candidate_report.json").unlink()

    # Tampered policy.onnx SHA rejected
    bad_app = {**approval, "onnx_sha256": "f" * 64}
    (sk / "approval.json").write_text(json.dumps(bad_app), encoding="utf-8")
    with pytest.raises(ValueError, match="policy.onnx SHA-256 mismatch"):
        load_skill_bank(bank)

    # Tampered manifest.json SHA rejected
    (sk / "approval.json").write_text(json.dumps({**approval, "manifest_sha256": "e" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest.json SHA-256 mismatch"):
        load_skill_bank(bank)

    # rejected_utc rejected
    (sk / "approval.json").write_text(
        json.dumps({**approval, "rejected_utc": "2026-12-15T21:00:00Z"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="rejected"):
        load_skill_bank(bank)

    # watched_video=False rejected
    (sk / "approval.json").write_text(json.dumps({**approval, "watched_video": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="verified human approval"):
        load_skill_bank(bank)

    # Explicit status != approved rejected
    (sk / "approval.json").write_text(json.dumps({**approval, "status": "pending_human_review"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not 'approved'"):
        load_skill_bank(bank)

    # Symlink rejection for both skill_bank and preview_candidates
    sym_root = tmp_path / "sym_bank"
    sym_root.symlink_to(bank)
    with pytest.raises(ValueError, match="symlink"):
        load_skill_bank(sym_root)
    with pytest.raises(ValueError, match="symlink"):
        load_preview_candidates(sym_root)
    (sk / "approval.json").unlink()
    real_app = tmp_path / "external_approval.json"
    real_app.write_text(json.dumps(approval), encoding="utf-8")
    (sk / "approval.json").symlink_to(real_app)
    with pytest.raises(ValueError, match="approval.json"):
        load_skill_bank(bank)


def test_cli_host_and_gemini_fail_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("192.168.1.10")

    mod = _load_run_live_ui_module()
    with pytest.raises(ValueError, match="--allow-remote"):
        mod.validate_host("0.0.0.0", allow_remote=False)
    mod.validate_host("0.0.0.0", allow_remote=True)

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    args = mod.parse_args(["--walk-onnx", str(walk), "--backend", "gemini"])
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    # Missing google-genai -> fail fast
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(SystemExit, match="google-genai"):
        mod._validate_and_build_backends(args)

    # Installed google-genai but no key and no --vertexai -> fail fast
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    with pytest.raises(SystemExit, match="--vertexai"):
        mod._validate_and_build_backends(args)


# ---------------------------------------------------------------------------
# 3. BamDuckBodyServer additive methods & full aiohttp HTTP/WS integration
# ---------------------------------------------------------------------------


@requires_assets
def test_body_server_reset_obstacle_and_snapshot() -> None:
    with BamDuckBodyServer(
        assets_dir=_DEFAULT_ASSETS,
        obstacle_x_m=0.58,
        enable_obstacle_geom=True,
        obstacle_half_size=(0.06, 0.08, 0.12),
    ) as srv:
        snap0 = srv.snapshot_state()
        assert snap0["xpos"].shape == (srv.model.nbody, 3)
        assert snap0["xquat"].shape == (srv.model.nbody, 4)
        assert snap0["obstacle_x_m"] == pytest.approx(0.58)
        assert snap0["time"] == pytest.approx(0.0)

        # Toggle obstacle off (parks underground, disables collision) and back on
        srv.set_obstacle(None)
        assert srv.snapshot_state()["obstacle_x_m"] is None
        obs_id = srv.obstacle_geom_id
        assert obs_id >= 0
        assert int(srv.model.geom_contype[obs_id]) == 0
        assert float(srv.model.geom_pos[obs_id, 2]) < -1.0

        srv.set_obstacle(0.72)
        assert srv.snapshot_state()["obstacle_x_m"] == pytest.approx(0.72)
        assert int(srv.model.geom_contype[obs_id]) == 1

        # Step physics then reset
        srv.step_physics(8)
        assert srv.snapshot_state()["time"] > 0.0
        srv.reset()
        snap1 = srv.snapshot_state()
        assert snap1["time"] == pytest.approx(0.0)
        assert snap1["mg_peak_a"] == pytest.approx(0.0)
        assert np.allclose(snap1["qpos"], snap0["qpos"], atol=1e-9)

        with pytest.raises(ValueError):
            srv.set_obstacle(float("nan"))


class _SlowBackend:
    """Test backend that blocks on an Event so we can trigger E-STOP mid-turn."""

    backend_name = "slow_test"

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None:
        del tool_declarations, system_instruction

    def send_text(self, text: str) -> CloudTurn:
        del text
        self.calls += 1
        self.started.set()
        self.release.wait(timeout=5.0)
        return CloudTurn(
            spoken_text="Walking now!",
            tool_calls=(ToolCall("set_velocity", {"vx": 0.2, "vy": 0.0, "wz": 0.0}),),
        )

    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
        del pcm16, sample_rate_hz
        return None

    def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
        del jpeg_bytes

    def close(self) -> None:
        pass


async def _recv_until(ws: Any, pred: Any, *, timeout: float = 4.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise AssertionError("Timed out waiting for matching WebSocket message.")
        msg = await asyncio.wait_for(ws.receive_json(), timeout=rem)
        if pred(msg):
            return msg


@requires_assets
def test_live_ui_http_ws_safety_and_security(tmp_path: Path) -> None:
    async def _run() -> None:
        walk = _write_zero_onnx(tmp_path / "walk.onnx")
        static_dir = tmp_path / "static"
        static_dir.mkdir()
        (static_dir / "index.html").write_text(
            '<!doctype html><script type="importmap" nonce="__CSP_NONCE__">{}</script>',
            encoding="utf-8",
        )
        slow = _SlowBackend()
        ctrl = LiveSimController(
            walk_onnx=walk,
            backends={"local_intent": LocalIntentBackend(), "slow_test": slow},
            active_backend="local_intent",
            assets_dir=_DEFAULT_ASSETS,
            obstacle_x_m=0.90,
            stream_hz=25.0,
            client_heartbeat_timeout_s=0.4,
            enable_mjpeg=False,
        )
        app = create_app(ctrl, static_dir=static_dir)
        async with TestClient(TestServer(app)) as client:
            # 1. GET / sets CSP nonce & security headers
            r = await client.get("/")
            assert r.status == 200
            body = await r.text()
            assert "__CSP_NONCE__" not in body
            assert "nonce-" in r.headers["Content-Security-Policy"]
            assert r.headers["X-Content-Type-Options"] == "nosniff"
            assert r.headers["Referrer-Policy"] == "no-referrer"
            assert r.headers["Permissions-Policy"] == "microphone=(self)"
            assert r.headers["Cross-Origin-Resource-Policy"] == "same-origin"

            # 2. GET /api/scene & /api/mesh/{id}.bin (incl. 404 bounds check)
            rs = await client.get("/api/scene")
            assert rs.status == 200
            scene_json = await rs.json()
            assert scene_json["scene"]["nbody"] == 17
            assert scene_json["scene"]["nmesh"] == 39
            m0 = await client.get("/api/mesh/0.bin", headers={"Accept-Encoding": "identity"})
            assert m0.status == 200
            m0_bytes = await m0.read()
            assert m0_bytes[:4] == MESH_MAGIC
            assert len(m0_bytes) == scene_json["scene"]["meshes"][0]["byte_length"]
            _, nv, nf, _ = struct.unpack_from("<4sIII", m0_bytes, 0)
            assert len(m0_bytes) == 16 + 12 * (nv + nf)
            assert (await client.get("/api/mesh/9999.bin")).status == 404
            assert (await client.get("/api/mesh/abc.bin")).status == 404
            assert (await client.get("/api/mesh/-1.bin")).status == 404
            r_mjpg_404 = await client.get("/api/frame.mjpg")
            assert r_mjpg_404.status == 404
            # HTTPException responses also receive security headers via on_response_prepare
            assert r_mjpg_404.headers["Cross-Origin-Resource-Policy"] == "same-origin"
            assert r_mjpg_404.headers["X-Content-Type-Options"] == "nosniff"
            # Static / vendor / font allowlist & traversal checks
            assert (await client.get("/static/secret.txt")).status == 404
            assert (await client.get("/vendor/evil.js")).status == 404
            assert (await client.get("/static/fonts/bad.txt")).status == 404

            # 3. Cross-origin / malformed-origin WebSocket rejected with 403
            host_hdr = f"{client.host}:{client.port}"
            for hdrs in (
                {"Origin": "https://evil.example"},
                {"Origin": f"http://{client.host}:{client.port + 1}"},
                {"Origin": f"http://{host_hdr}.evil.example"},
                {"Origin": "null"},
                {"Origin": f"http://{host_hdr}/path"},
                {"Sec-Fetch-Site": "cross-site"},
                {"Sec-Fetch-Site": "same-site"},
                {"Sec-Fetch-Mode": "websocket"},
                {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "websocket"},
            ):
                bad = await client.get("/ws", headers=hdrs)
                assert bad.status == 403, f"Expected 403 for headers={hdrs!r}, got {bad.status}"
                assert bad.headers["Cross-Origin-Resource-Policy"] == "same-origin"

            # 4. Live WS stream + utterance -> REC LED on -> vx > 0 -> stop -> vx == 0
            async with client.ws_connect("/ws", headers={"Origin": f"http://{host_hdr}"}) as ws:
                st0 = await _recv_until(ws, lambda m: m.get("type") == "state")
                assert len(st0["xpos"]) == 17 * 3
                assert st0["rec_active"] is False

                # Invalid JSON & unknown op & oversized audio payload
                await ws.send_str("{bad json")
                err = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert err["code"] == "invalid_json"

                await ws.send_json({"op": "nope"})
                err = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert err["code"] == "unknown_op"

                # Oversized text frame (> 3 MiB MAX_WS_MSG_BYTES) must be rejected by server
                oversized_rejected = False
                try:
                    await ws.send_json({"op": "audio_pcm", "pcm16_b64": "A" * (MAX_AUDIO_BYTES * 2)})
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        msg = await asyncio.wait_for(ws.receive(), timeout=max(0.1, deadline - time.monotonic()))
                        if msg.type in {WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR}:
                            oversized_rejected = True
                            break
                except (ConnectionError, ClientError):
                    oversized_rejected = True
                assert oversized_rejected

            async with client.ws_connect("/ws", headers={"Origin": f"http://{host_hdr}"}) as ws:
                await ws.send_bytes(b"\x00" * (MAX_AUDIO_BYTES + 16))
                err = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert err["code"] == "payload_too_large"

                # Wake trigger without wake phrase rejected while session is closed
                await ws.send_json({"op": "utterance", "text": "walk forward", "trigger": "wake"})
                nw = await _recv_until(ws, lambda m: m.get("type") == "turn_result")
                assert nw["ok"] is False and nw["code"] == "no_wake_word"

                # Wake trigger WITH wake phrase opens session and walks
                await ws.send_json({"op": "utterance", "text": "Hey duck, walk forward", "trigger": "wake"})
                tr = await _recv_until(ws, lambda m: m.get("type") == "turn_result")
                assert tr["ok"] is True
                st_walk = await _recv_until(
                    ws, lambda m: m.get("type") == "state" and m["rec_active"] and m["cmd_twist"][0] > 0.0
                )
                assert st_walk["session_open"] is True
                assert st_walk["lease_remaining_s"] > 0.0

                # Stop clears lease & zeroes velocity
                await ws.send_json({"op": "stop"})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "stop")
                st_stop = await _recv_until(
                    ws, lambda m: m.get("type") == "state" and m["lease_remaining_s"] == 0.0 and m["cmd_twist"][0] == 0.0
                )
                assert st_stop["cmd_twist"][0] == 0.0

                # REC LED fault closes open session & blocks new utterance (0 calls sent to backend)
                await ws.send_json({"op": "set_backend", "backend": "slow_test"})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_backend")
                calls_before = slow.calls
                await ws.send_json({"op": "set_led_fault", "enabled": True})
                ack = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_led_fault")
                assert ack["session_open"] is False
                await ws.send_json({"op": "utterance", "text": "walk forward", "trigger": "ptt"})
                blocked = await _recv_until(ws, lambda m: m.get("type") == "turn_result")
                assert blocked["ok"] is False and blocked["code"] == "rec_led_error"
                assert slow.calls == calls_before
                await ws.send_json({"op": "set_led_fault", "enabled": False})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_led_fault")
                await ws.send_json({"op": "set_backend", "backend": "local_intent"})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_backend")

                # Unconfigured Gemini switch returns structured error (never fakes it)
                await ws.send_json({"op": "set_backend", "backend": "gemini_genai"})
                berr = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert "not configured" in berr["message"]

                # E-STOP during in-flight slow backend turn discards late response
                await ws.send_json({"op": "set_backend", "backend": "slow_test"})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_backend")
                await ws.send_json({"op": "utterance", "text": "walk forward", "trigger": "ptt"})
                assert await asyncio.get_running_loop().run_in_executor(None, slow.started.wait, 3.0)
                await ws.send_json({"op": "estop", "reason": "test_estop"})
                eack = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "estop")
                assert eack["estop"] is True
                slow.release.set()
                disc = await _recv_until(ws, lambda m: m.get("type") == "turn_result")
                assert disc["ok"] is False and disc.get("discarded") is True
                assert not ctrl.lease.active

                # reset_sim does NOT clear latched E-STOP; empty operator rejected
                await ws.send_json({"op": "reset_sim"})
                rack = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "reset_sim")
                assert rack["estop"] is True
                await ws.send_json({"op": "reset_estop", "operator": None})
                nerr = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert "operator" in nerr["message"].lower()
                await ws.send_json({"op": "reset_estop", "operator": "   "})
                oerr = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert "Operator" in oerr["message"]
                await ws.send_json({"op": "reset_estop", "operator": "alice", "reset_pose": True})
                ok_r = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "reset_estop")
                assert ok_r["estop"] is False

                # Valid base64 PCM16 smoke + odd-length rejection
                await ws.send_json({"op": "audio_pcm", "pcm16_b64": base64.b64encode(b"\x00\x01\x02").decode()})
                aerr = await _recv_until(ws, lambda m: m.get("type") == "error")
                assert "even" in aerr["message"]

                # Obstacle toggle + duck-relative placement + camera preset
                await ws.send_json({"op": "set_obstacle", "enabled": False})
                oack = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_obstacle")
                assert oack["enabled"] is False and oack["x_m"] is None
                await ws.send_json({"op": "set_obstacle", "enabled": True, "x_m": 0.65, "relative": True})
                rack_obs = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_obstacle")
                assert rack_obs["enabled"] is True and rack_obs["rel_m"] == pytest.approx(0.65)
                await ws.send_json({"op": "set_camera", "mode": "front"})
                cack = await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_camera")
                assert cack["mode"] == "front"

                # Client heartbeat expiry clears lease
                await ws.send_json({"op": "set_backend", "backend": "local_intent"})
                await _recv_until(ws, lambda m: m.get("type") == "ack" and m["op"] == "set_backend")
                await ws.send_json({"op": "utterance", "text": "walk forward", "trigger": "ptt"})
                await _recv_until(ws, lambda m: m.get("type") == "turn_result" and m["ok"])
                assert ctrl.lease.active
                await asyncio.sleep(0.6)
                assert not ctrl.lease.active

    asyncio.run(_run())


def test_sim_robot_daemon_reset_state(tmp_path: Path) -> None:
    from microduck_tpu.relay.protocol import SensorFrame, TofFrame

    walk = _write_zero_onnx(tmp_path / "walk.onnx")

    class _StubClient:
        def read(self) -> SensorFrame:
            return SensorFrame(
                positions=np.zeros(15, dtype=np.float32),
                velocities=np.ones(15, dtype=np.float32) * 0.2,
                currents_ma=np.zeros(15, dtype=np.float32),
                gyro=np.zeros(3, dtype=np.float32),
                gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
                quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                trunk_z=0.19,
            )

        def tof(self) -> TofFrame:
            return TofFrame(
                rows=8,
                cols=8,
                distance_mm=np.full((8, 8), 1000, dtype=np.int32),
                status=np.full((8, 8), 5, dtype=np.int32),
            )

        def write(self, targets: Any) -> None:
            del targets

        def set_torque(self, enabled: bool) -> None:
            del enabled

        def set_gain(self, kp: int) -> None:
            del kp

    daemon = SimRobotDaemon(_StubClient(), {"walk": walk})  # type: ignore[arg-type]
    daemon.supervisor.submit_velocity(0.2, 0.0, 0.1, mode="follow_person")
    daemon.supervisor.submit_head_pose(0.1, 0.1, 0.2, 0.0)
    daemon.supervisor.submit_mouth(0.25)
    daemon.tick()
    assert daemon._step == 1
    assert daemon.last_posture == "standing"

    # First verify reset_state() clears active commands BEFORE E-STOP is ever triggered
    daemon.reset_state()
    assert daemon._step == 0
    assert daemon.last_posture == "unknown"
    assert daemon.last_tof is None
    assert daemon.supervisor.estop.engaged is False
    from microduck_tpu.envs.layout import MOUTH_CLOSED

    cmd_after_reset = daemon.supervisor.step(0.02, posture="standing")
    assert cmd_after_reset.twist == (0.0, 0.0, 0.0)
    assert cmd_after_reset.head_pose == (0.0, 0.0, 0.0, 0.0)
    assert cmd_after_reset.mouth_cmd == pytest.approx(MOUTH_CLOSED)

    # Second verify reset_state() does NOT clear a latched E-STOP
    daemon.supervisor.trigger_estop("test")
    daemon.reset_state()
    assert daemon.supervisor.estop.engaged is True
    assert float(np.max(np.abs(daemon._last_action))) == 0.0
    assert float(np.max(np.abs(daemon._prev_vel))) == 0.0


@requires_assets
def test_session_timeout_wake_gate_and_mjpeg_security_headers(tmp_path: Path) -> None:
    """Regression tests for Gate C Blocking #1 (timeout wake-word gate) & #2 (MJPEG CORP headers)."""
    from microduck_tpu.relay.session import SessionConfig

    async def _run() -> None:
        walk = _write_zero_onnx(tmp_path / "walk.onnx")
        static_dir = tmp_path / "static"
        static_dir.mkdir()
        (static_dir / "index.html").write_text("<!doctype html>ok", encoding="utf-8")

        now_box = [100.0]

        def fake_clock() -> float:
            return now_box[0]

        ctrl = LiveSimController(
            walk_onnx=walk,
            backends={"local_intent": LocalIntentBackend()},
            active_backend="local_intent",
            assets_dir=_DEFAULT_ASSETS,
            session_config=SessionConfig(idle_timeout_s=5.0, max_session_s=10.0),
            enable_mjpeg=False,
            clock=fake_clock,
        )

        # Attach a tiny stub MJPEG renderer so we verify StreamResponse headers without needing EGL
        class _StubMjpeg:
            async def render_jpeg(self) -> bytes:
                return b"\xff\xd8\xff\xd9"

            def close(self) -> None:
                pass

        ctrl.mjpeg = _StubMjpeg()  # type: ignore[assignment]
        app = create_app(ctrl, static_dir=static_dir)
        async with TestClient(TestServer(app)) as client:
            # Blocking #2: /api/frame.mjpg sends CORP & nosniff on the wire, rejects cross-origin,
            # allows real browser same-origin <img> requests (Sec-Fetch-Mode: no-cors, no Origin),
            # and enforces the concurrent-stream cap (429 on 4th stream).
            bad_mjpg = await client.get("/api/frame.mjpg", headers={"Origin": "https://evil.example"})
            assert bad_mjpg.status == 403
            assert bad_mjpg.headers["Cross-Origin-Resource-Policy"] == "same-origin"
            bad_mjpg2 = await client.get(
                "/api/frame.mjpg",
                headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
            )
            assert bad_mjpg2.status == 403

            img_hdrs = {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors"}
            async with client.get("/api/frame.mjpg", headers=img_hdrs) as mresp:
                assert mresp.status == 200
                assert mresp.headers["Cross-Origin-Resource-Policy"] == "same-origin"
                assert mresp.headers["X-Content-Type-Options"] == "nosniff"
                assert mresp.headers["X-Frame-Options"] == "DENY"
                chunk = await mresp.content.readany()
                assert b"--mduckframe" in chunk

            # Concurrent MJPEG stream cap (max 3 -> 4th gets 429)
            async with (
                client.get("/api/frame.mjpg", headers=img_hdrs) as s1,
                client.get("/api/frame.mjpg", headers=img_hdrs) as s2,
                client.get("/api/frame.mjpg", headers=img_hdrs) as s3,
            ):
                assert s1.status == 200 and s2.status == 200 and s3.status == 200
                s4 = await client.get("/api/frame.mjpg", headers=img_hdrs)
                assert s4.status == 429

            # Blocking #1: open session, advance clock past idle_timeout_s, then send wake turn
            # WITHOUT wake phrase -> MUST be rejected with no_wake_word (NOT silently re-opened)
            res_open = await ctrl.submit_utterance("walk forward", trigger="ptt")
            assert res_open["ok"] is True
            assert ctrl.session.is_open is True

            now_box[0] = 106.0  # > 5.0 s idle_timeout_s
            res_wake = await ctrl.submit_utterance("walk forward", trigger="wake")
            assert res_wake["ok"] is False
            assert res_wake["code"] == "no_wake_word"
            assert ctrl.session.is_open is False

            # With REC LED fault armed after expiry, PTT turn returns structured rec_led_error
            ctrl.set_led_fault(enabled=True)
            res_fault = await ctrl.submit_utterance("walk forward", trigger="ptt")
            assert res_fault["ok"] is False
            assert res_fault["code"] == "rec_led_error"

    asyncio.run(_run())


def test_fetch_threejs_assets_sha256_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("fetch_assets_mod", repo_root / "scripts" / "fetch_assets.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    good_bytes = b"export const ok = 1;\n"
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(mod, "_open_https", lambda req, timeout_s=60.0: _FakeResp(good_bytes))
    dst = tmp_path / "three.module.min.js"
    out = mod._fetch_verified_file("https://example.com/three.module.min.js", good_sha, dst)
    assert out == dst
    assert dst.read_bytes() == good_bytes

    # Mismatched SHA-256 fails closed and does not write file
    bad_dst = tmp_path / "bad.js"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mod._fetch_verified_file("https://example.com/bad.js", "0" * 64, bad_dst)
    assert not bad_dst.exists()


def test_web_server_does_not_import_torch_or_jax() -> None:
    import subprocess

    code = (
        "import sys; import microduck_tpu.relay.web_server, microduck_tpu.relay.intents; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'jax' not in sys.modules, 'jax imported'; "
        "print('CLEAN')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN" in proc.stdout
