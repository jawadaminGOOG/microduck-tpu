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
    assert -0.20 < t.tool_calls[0].args["vx"] < 0.0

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
        fonts_dir = tmp_path / "fonts"
        fonts_dir.mkdir()
        (fonts_dir / "cabin-latin-var.woff2").write_bytes(b"wOF2stub")
        (tmp_path / "secret.woff2").write_bytes(b"nope")
        app = create_app(ctrl, static_dir=static_dir, fonts_dir=fonts_dir)
        async with TestClient(TestServer(app)) as client:
            rf = await client.get("/static/fonts/cabin-latin-var.woff2")
            assert rf.status == 200
            assert rf.headers["Content-Type"] == "font/woff2"
            assert await rf.read() == b"wOF2stub"
            assert (await client.get("/static/fonts/..%2Fsecret.woff2")).status in (400, 404)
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

            def set_has_props(self, has_props: bool) -> None:
                self.has_props = bool(has_props)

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


class _RecordingScriptedBackend:
    """Mock Gemini-style backend that returns scripted turns and records 1-to-1 tool results."""

    backend_name = "recording_gemini"

    def __init__(self, turns: dict[str, CloudTurn]) -> None:
        self._turns = dict(turns)
        self.tool_results_batches: list[list[Any]] = []

    def open(self, *, tool_declarations: list[dict[str, Any]], system_instruction: str) -> None:
        del tool_declarations, system_instruction

    def send_text(self, text: str) -> CloudTurn:
        return self._turns[text]

    def send_audio_pcm(self, pcm16: bytes, sample_rate_hz: int = 16000) -> CloudTurn | None:
        del pcm16, sample_rate_hz
        return None

    def send_video_jpeg(self, jpeg_bytes: bytes) -> None:
        del jpeg_bytes

    def submit_tool_results(self, records: list[Any]) -> None:
        self.tool_results_batches.append(list(records))

    def close(self) -> None:
        pass


@requires_assets
def test_live_ui_multistep_action_queue_execution_and_preemption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from microduck_tpu.relay import web_server as ws_mod
    from microduck_tpu.relay.safety import SkillSpec
    from microduck_tpu.relay.web_server import (
        MAX_ACTION_QUEUE_STEPS,
        LoadedSkill,
    )

    # Zero-action dummy ONNX tips over after ~2.0 s; tighten settle pause so the
    # 3-step state-machine check completes while the dummy policy is still upright.
    monkeypatch.setattr(ws_mod, "QUEUE_SETTLE_S", 0.20)
    QUEUE_SETTLE_S = ws_mod.QUEUE_SETTLE_S

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    bow = _write_zero_onnx(tmp_path / "bow.onnx")
    now_box = [100.0]

    def _clock() -> float:
        return now_box[0]

    loaded_bow = LoadedSkill(
        name="greeting-bow",
        onnx_path=bow,
        spec=SkillSpec("greeting-bow", kind="perpetual", entry_pose="standing", default_hold_s=1.0, unwind_s=0.4),
        approved=True,
        preview_only=False,
        description="Greeting bow",
        source="test",
    )

    too_many = tuple(ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}) for _ in range(MAX_ACTION_QUEUE_STEPS + 2))
    speak_flood = (
        ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}),
        *(ToolCall("speak", {"text": f"line {i}"}) for i in range(MAX_ACTION_QUEUE_STEPS + 3)),
    )
    rec_backend = _RecordingScriptedBackend(
        {
            "combo": CloudTurn(
                spoken_text="Running your three-step combo!",
                tool_calls=(
                    ToolCall("set_velocity", {"vx": -0.22, "duration_s": 0.5}),
                    ToolCall("set_velocity", {"wz": 0.75, "duration_s": 0.5}),
                    ToolCall("run_skill", {"name": "greeting-bow", "hold_s": 0.6}),
                ),
            ),
            "too_many": CloudTurn(spoken_text="Many steps!", tool_calls=too_many),
            "speak_flood": CloudTurn(spoken_text="Chatty!", tool_calls=speak_flood),
            "halt_on_stop": CloudTurn(
                spoken_text="Stop!",
                tool_calls=(
                    ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}),
                    ToolCall("stop", {}),
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                ),
            ),
            "bad_queued_step": CloudTurn(
                spoken_text="Invalid step!",
                tool_calls=(
                    ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}),
                    ToolCall("run_skill", {"name": "nonexistent-skill"}),
                    ToolCall("set_velocity", {"vx": float("nan")}),
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                ),
            ),
            "skill_first_combo": CloudTurn(
                spoken_text="Bow then walk!",
                tool_calls=(
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                    ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}),
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                ),
            ),
            "move_then_bow": CloudTurn(
                spoken_text="Walk then bow!",
                tool_calls=(
                    ToolCall("set_velocity", {"vx": 0.2, "duration_s": 0.6}),
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                ),
            ),
            "goodbye_combo": CloudTurn(
                spoken_text="Bye!",
                tool_calls=(
                    ToolCall("set_velocity", {"vx": 0.2, "duration_s": 1.0}),
                    ToolCall("run_skill", {"name": "greeting-bow"}),
                ),
                end_session=True,
            ),
        }
    )

    ctrl = LiveSimController(
        walk_onnx=walk,
        skills=[loaded_bow],
        backends={"local_intent": LocalIntentBackend(), "gemini_genai": rec_backend},
        active_backend="gemini_genai",
        assets_dir=_DEFAULT_ASSETS,
        obstacle_x_m=None,
        clock=_clock,
        enable_mjpeg=False,
        client_heartbeat_timeout_s=10.0,
    )
    ctrl.body.start()
    try:
        ctrl.client.connect()
        ctrl.daemon.enable(kp=200)
        # Register a dummy client so heartbeat stays valid while stepping deterministically.
        ctrl._client_ids.add(1)
        ctrl._last_client_hb = now_box[0]
        ctrl._step_once()

        # 1. Multi-step combo executes sequentially and reports 1-to-1 records to Gemini backend.
        res = ctrl._execute_turn_sync(text="combo", trigger="text")
        assert res["ok"] is True
        assert [r["reason"] for r in res["records"]] == ["ok", "queued:step_1", "queued:step_2"]
        assert res["queued_steps"] == ["turn left", "greeting-bow"]
        assert len(rec_backend.tool_results_batches) == 1
        assert len(rec_backend.tool_results_batches[0]) == 3
        assert ctrl.lease.active is True and ctrl.lease.vx == pytest.approx(-0.22)

        # Advance past step 0 (0.5 s) + settle (0.35 s) -> step 1 (turn left, wz=0.75) should start.
        for _ in range(50):  # 1.0 s at 50 Hz
            now_box[0] += 0.02
            ctrl._last_client_hb = now_box[0]
            ctrl._step_once()
        st_mid = ctrl.get_latest_state()
        assert st_mid is not None
        assert st_mid["queue_remaining"] == 1
        assert st_mid["queue_steps"] == ["greeting-bow"]
        assert st_mid["cmd_twist"][2] > 0.2

        # Advance past step 1 (0.5 s) + settle (0.35 s) -> step 2 (greeting-bow) should activate.
        seen_bow = False
        for _ in range(55):  # 1.1 s
            now_box[0] += 0.02
            ctrl._last_client_hb = now_box[0]
            ctrl._step_once()
            st = ctrl.get_latest_state()
            if st and st["policy"] == "greeting-bow":
                seen_bow = True
                break
        assert seen_bow is True
        assert ctrl.get_latest_state()["queue_remaining"] == 0

        # Let bow finish hold + unwind back to walk (or reset if dummy zero-ONNX tips after ~2 s).
        ctrl.reset_sim()

        # 2. Queue cap rejects steps beyond MAX_ACTION_QUEUE_STEPS.
        res_cap = ctrl._execute_turn_sync(text="too_many", trigger="text")
        accepted_cnt = sum(1 for r in res_cap["records"] if r["accepted"])
        rejected_reasons = [r["reason"] for r in res_cap["records"] if not r["accepted"]]
        assert accepted_cnt == MAX_ACTION_QUEUE_STEPS
        assert rejected_reasons == ["queue_limit_exceeded", "queue_limit_exceeded"]
        assert len(rec_backend.tool_results_batches[-1]) == MAX_ACTION_QUEUE_STEPS + 2

        # 3. Stop preempts and clears remaining queue immediately.
        ctrl.stop_motion()
        ctrl._step_once()
        assert ctrl.get_latest_state()["queue_remaining"] == 0

        # 4. E-STOP clears remaining queue fail-closed.
        ctrl._execute_turn_sync(text="combo", trigger="text")
        assert len(ctrl._action_queue) == 2
        ctrl.trigger_estop("test_estop")
        assert len(ctrl._action_queue) == 0
        ctrl.reset_estop(operator="tester", reset_pose=True)

        # 5. Browser heartbeat expiry clears lease and queue.
        ctrl._execute_turn_sync(text="combo", trigger="text")
        assert len(ctrl._action_queue) == 2
        now_box[0] += 11.0  # > 10.0 s client_heartbeat_timeout_s
        ctrl._step_once()
        assert len(ctrl._action_queue) == 0 and not ctrl.lease.active

        # 6. Fallen posture aborts queue fail-closed.
        ctrl._last_client_hb = now_box[0]
        ctrl._execute_turn_sync(text="combo", trigger="text")
        assert len(ctrl._action_queue) == 2
        now_box[0] += 1.0 + QUEUE_SETTLE_S + 0.1
        ctrl._last_client_hb = now_box[0]
        with ctrl._lock:
            ctrl._advance_action_queue(now=now_box[0], posture="fallen", tof_band="clear")
        assert len(ctrl._action_queue) == 0

        # 7. end_session=True closes session immediately and leaves 0 queued steps.
        res_bye = ctrl._execute_turn_sync(text="goodbye_combo", trigger="text")
        assert res_bye["end_session"] is True
        assert ctrl.session.is_open is False
        assert len(ctrl._action_queue) == 0

        # 8. speak flood still respects MAX_ACTION_QUEUE_STEPS (bounded queue).
        ctrl.reset_sim()
        ctrl._step_once()
        res_sp = ctrl._execute_turn_sync(text="speak_flood", trigger="text")
        assert len(ctrl._action_queue) <= MAX_ACTION_QUEUE_STEPS
        assert any(r["reason"] == "queue_limit_exceeded" for r in res_sp["records"])

        # 9. Queued stop halts any subsequent calls in the same turn with halted_by_stop.
        res_hs = ctrl._execute_turn_sync(text="halt_on_stop", trigger="text")
        assert [r["reason"] for r in res_hs["records"]] == ["ok", "queued:step_1", "halted_by_stop"]
        assert len(ctrl._action_queue) == 1

        # 10. Invalid queued steps (unknown skill / NaN) rejected immediately; valid steps still queue.
        res_bad = ctrl._execute_turn_sync(text="bad_queued_step", trigger="text")
        assert [r["accepted"] for r in res_bad["records"]] == [True, False, False, True]
        assert res_bad["records"][1]["reason"] == "unknown_skill:nonexistent-skill"
        assert res_bad["records"][2]["reason"] == "non_finite_twist"
        assert res_bad["queued_steps"] == ["greeting-bow"]

        # 11. Multi-step turn starting with run_skill on bad_entry_pose halts ALL subsequent steps.
        ctrl.stop_motion()
        ctrl.daemon.last_posture = "sitting"
        res_bp = ctrl._execute_turn_sync(text="skill_first_combo", trigger="text")
        assert res_bp["records"][0]["accepted"] is False
        assert res_bp["records"][0]["reason"].startswith("bad_entry_pose")
        assert all(
            not r["accepted"] and r["reason"].startswith("halted_by_error:bad_entry_pose")
            for r in res_bp["records"][1:]
        )
        assert not ctrl.lease.active and len(ctrl._action_queue) == 0

        # 12. Multi-step turn starting with set_velocity while a skill is busy queues behind active skill.
        ctrl.daemon.last_posture = "standing"
        assert ctrl.run_quick_skill("greeting-bow")["ok"] is True
        assert ctrl.daemon.supervisor.skills.is_busy is True
        res_busy = ctrl._execute_turn_sync(text="move_then_bow", trigger="text")
        assert [r["reason"] for r in res_busy["records"]] == ["queued:step_1", "queued:step_2"]
        assert res_busy["queued_steps"] == ["walk forward", "greeting-bow"]

        # 13. Runtime step rejection inside _advance_action_queue halts and clears remaining queue.
        ctrl.stop_motion()
        ctrl.reset_sim()
        ctrl._step_once()
        ctrl._execute_turn_sync(text="move_then_bow", trigger="text")
        ctrl.lease.clear()
        with ctrl._lock:
            ctrl._action_queue.appendleft(
                ws_mod._QueuedStep(
                    call=ToolCall("run_skill", {"name": "nonexistent-runtime"}),
                    duration_s=None,
                    label="nonexistent-runtime",
                )
            )
            ctrl._queue_settle_until = 0.0
            ctrl._advance_action_queue(now=now_box[0], posture="standing", tof_band="clear")
        assert len(ctrl._action_queue) == 0
        assert "Queue halted" in ctrl._last_summary
    finally:
        ctrl.close()


@requires_assets
def test_live_ui_queue_tof_early_advance(tmp_path: Path) -> None:
    from microduck_tpu.relay.safety import SkillSpec
    from microduck_tpu.relay.web_server import LoadedSkill

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    bow = _write_zero_onnx(tmp_path / "bow.onnx")
    now_box = [200.0]

    def _clock() -> float:
        return now_box[0]

    loaded_bow = LoadedSkill(
        name="greeting-bow",
        onnx_path=bow,
        spec=SkillSpec("greeting-bow", kind="perpetual", entry_pose="standing", default_hold_s=1.0, unwind_s=0.4),
        approved=True,
        preview_only=False,
        description="Greeting bow",
        source="test",
    )

    # Place obstacle 0.25 m ahead -> immediately inside 220 mm ToF STOP zone!
    ctrl = LiveSimController(
        walk_onnx=walk,
        skills=[loaded_bow],
        backends={"local_intent": LocalIntentBackend()},
        active_backend="local_intent",
        assets_dir=_DEFAULT_ASSETS,
        obstacle_x_m=0.25,
        clock=_clock,
        enable_mjpeg=False,
        client_heartbeat_timeout_s=10.0,
    )
    ctrl.body.start()
    try:
        ctrl.client.connect()
        ctrl.daemon.enable(kp=200)
        ctrl._client_ids.add(1)
        ctrl._last_client_hb = now_box[0]
        ctrl._step_once()

        # Submit a 5-second forward walk followed by bow; ToF STOP should early-advance
        # well before the 5.0 s lease expires!
        res = ctrl._execute_turn_sync(text="walk forward, then bow", trigger="text")
        assert res["ok"] is True
        assert res["queued_steps"] == ["greeting-bow"]

        seen_bow_at: float | None = None
        t0 = now_box[0]
        for _ in range(90):  # 1.8 s (< 2.5 s walk lease!)
            now_box[0] += 0.02
            ctrl._last_client_hb = now_box[0]
            ctrl._step_once()
            st = ctrl.get_latest_state()
            if st and st["policy"] == "greeting-bow":
                seen_bow_at = now_box[0] - t0
                break
        assert seen_bow_at is not None, "Expected ToF STOP to early-advance queue into greeting-bow"
        assert seen_bow_at < 1.8
    finally:
        ctrl.close()


def test_promote_and_load_skill_bank_tof_forward_guard(tmp_path: Path) -> None:
    from microduck_tpu.factory.approval import (
        approve_candidate,
        promote_candidate,
        write_candidate_report,
    )
    from microduck_tpu.factory.proposer import marketplace_seed_specs
    from microduck_tpu.relay.web_server import _detect_forward_skill

    mkt = {s.name: s for s in marketplace_seed_specs()}
    bank = tmp_path / "bank"
    for name in ("running", "moonwalk"):
        cdir = tmp_path / "cands" / name
        cdir.mkdir(parents=True)
        onnx_p = _write_zero_onnx(cdir / "policy.onnx")
        man_p = cdir / "manifest.json"
        man_p.write_text(json.dumps({"name": name, "kind": "perpetual", "unwind_s": 1.4}), encoding="utf-8")
        spec = mkt[name]
        rep_p = write_candidate_report(
            cdir,
            candidate_id=f"{name}-001",
            spec_dict=spec.to_dict(),
            spec_sha256=spec.sha256(),
            onnx_path=onnx_p,
            manifest_path=man_p,
            safety={"passed": True, "reasons": [], "checks": {}},
            score={"scorer": "kinematic_rubric", "score_0_100": 85.0},
            telemetry={"survived": True},
        )
        approve_candidate(rep_p, reviewer="tester", watched_video=True)
        promote_candidate(rep_p, bank)

    loaded = {sk.name: sk for sk in load_skill_bank(bank)}
    assert loaded["running"].spec.tof_forward_guard is True
    assert loaded["moonwalk"].spec.tof_forward_guard is False
    assert (bank / "running" / "trick_spec.json").is_file()

    # Tampered trick_spec.json in skill_bank fails SHA-256 verification.
    (bank / "running" / "trick_spec.json").write_text(
        json.dumps(mkt["moonwalk"].to_dict()), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="trick_spec.json SHA-256 mismatch"):
        load_skill_bank(bank)

    # Preview candidate with malformed {"targets": null} does not crash; manifest flag works too.
    prev = tmp_path / "prev"
    p_bad = prev / "bad-targets"
    p_bad.mkdir(parents=True)
    _write_zero_onnx(p_bad / "policy.onnx")
    (p_bad / "manifest.json").write_text(
        json.dumps({"name": "bad-targets", "kind": "perpetual", "tof_forward_guard": True}),
        encoding="utf-8",
    )
    (p_bad / "trick_spec.json").write_text(json.dumps({"targets": None}), encoding="utf-8")
    assert _detect_forward_skill(p_bad) is False
    prev_loaded = {sk.name: sk for sk in load_preview_candidates(prev)}
    assert prev_loaded["bad-targets"].spec.tof_forward_guard is True


def test_guarded_forward_skill_surfaces_tof_stop_telemetry(tmp_path: Path) -> None:
    if not (_DEFAULT_ASSETS / "scene_walk.xml").is_file():
        pytest.skip("Assets cache not present.")

    from microduck_tpu.relay.safety import SkillSpec
    from microduck_tpu.relay.web_server import LoadedSkill

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    run_onnx = _write_zero_onnx(tmp_path / "run.onnx")
    now_box = [1000.0]

    loaded_run = LoadedSkill(
        name="running",
        onnx_path=run_onnx,
        spec=SkillSpec(
            "running",
            kind="perpetual",
            entry_pose="standing",
            default_hold_s=2.6,
            unwind_s=1.0,
            tof_forward_guard=True,
        ),
        approved=True,
        preview_only=False,
        description="Forward sprint.",
        source="test",
    )
    ctrl = LiveSimController(
        walk_onnx=walk,
        skills=[loaded_run],
        backends={"local_intent": LocalIntentBackend()},
        active_backend="local_intent",
        assets_dir=_DEFAULT_ASSETS,
        obstacle_x_m=0.25,
        clock=lambda: now_box[0],
        enable_mjpeg=False,
        client_heartbeat_timeout_s=10.0,
    )
    ctrl.body.start()
    try:
        ctrl.client.connect()
        ctrl.daemon.enable(kp=200)
        ctrl._client_ids.add(1)
        ctrl._last_client_hb = now_box[0]
        ctrl._step_once()

        res = ctrl._execute_turn_sync(text="sprint", trigger="text")
        assert res["ok"] is True

        seen_tof_stop = False
        for _ in range(15):
            now_box[0] += 0.02
            ctrl._last_client_hb = now_box[0]
            ctrl._step_once()
            st = ctrl.get_latest_state()
            if st and st.get("tof_band") == "stop":
                seen_tof_stop = True
                break
        assert seen_tof_stop, "Expected guarded forward skill at obstacle to surface tof_band='stop'"
    finally:
        ctrl.close()


def test_local_intent_bare_run_does_not_hijack_other_skills() -> None:
    backend = LocalIntentBackend()
    backend.open(
        system_instruction="test",
        tool_declarations=build_tool_declarations(["running", "squat"]),
    )
    for phrase in (
        "run",
        "run forward",
        "start running",
        "please run for 3 seconds",
        "please run for 2.5 seconds",
        "run now",
    ):
        turn = backend.send_text(phrase)
        assert len(turn.tool_calls) == 1, f"Expected 1 tool call for {phrase!r}"
        assert turn.tool_calls[0].name == "run_skill"
        assert turn.tool_calls[0].args["name"] == "running"
        if "2.5" in phrase:
            assert turn.tool_calls[0].args["hold_s"] == pytest.approx(2.5)

    # "run backwards" must map to backward velocity, never forward running.
    t_back = backend.send_text("run backwards")
    assert len(t_back.tool_calls) == 1
    assert t_back.tool_calls[0].name == "set_velocity"
    assert t_back.tool_calls[0].args["vx"] < 0.0

    # Multi-clause choreography ending in bare "run".
    t_combo = backend.send_text("walk forward, then run")
    assert [tc.name for tc in t_combo.tool_calls] == ["set_velocity", "run_skill"]
    assert t_combo.tool_calls[1].args["name"] == "running"

    # Must not hijack "run <other-skill>".
    t_sq = backend.send_text("run squat")
    assert t_sq.tool_calls[0].name == "run_skill"
    assert t_sq.tool_calls[0].args["name"] == "squat"
    backend.close()

    # When "running" is not installed, bare "run" / "run forward" must not invoke run_skill.
    backend_no_run = LocalIntentBackend()
    backend_no_run.open(
        system_instruction="test",
        tool_declarations=build_tool_declarations(["squat"]),
    )
    for phrase in ("run", "run forward"):
        turn = backend_no_run.send_text(phrase)
        assert all(tc.name != "run_skill" for tc in turn.tool_calls)
    backend_no_run.close()


@requires_assets
def test_live_controller_vla_lifecycle_and_head_cam(tmp_path: Path) -> None:
    """Integration checks for LiveSimController VLA guards, head_cam, scenario, and pipeline."""
    from microduck_tpu.relay.session import CloudTurn, ScriptedLiveBackend, SessionConfig, ToolCall
    from microduck_tpu.vla.pointing import ParsedInstruction, PointingDetection

    class _StubGrounder:
        def __init__(self) -> None:
            self.last_latency_ms = 12.5
            self.calls = 0

        def parse_instruction(self, prompt: str) -> ParsedInstruction:
            return ParsedInstruction(target=prompt)

        def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
            self.calls += 1
            return PointingDetection(u_norm=0.5, v_bot_norm=0.6, bbox_1000=(450, 500, 550, 600))

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    grounder = _StubGrounder()

    # vla_chunk_ttl_s > 0.35 rejected fail-fast
    with pytest.raises(ValueError, match="0.35"):
        LiveSimController(walk_onnx=walk, assets_dir=_DEFAULT_ASSETS, vla_grounder=grounder, vla_chunk_ttl_s=0.5)

    # Invalid initial_scenario rejected fail-fast without leaking body/executors
    with pytest.raises(ValueError, match="Unknown scenario"):
        LiveSimController(
            walk_onnx=walk,
            assets_dir=_DEFAULT_ASSETS,
            vla_grounder=grounder,
            initial_scenario="does_not_exist",
        )

    async def _run() -> None:
        static_dir = tmp_path / "static"
        static_dir.mkdir()
        (static_dir / "index.html").write_text("<!doctype html>ok", encoding="utf-8")

        now_box = [100.0]
        scripted = ScriptedLiveBackend(
            routes={
                "go orange": CloudTurn(
                    spoken_text="On my way!",
                    tool_calls=(ToolCall("approach_object", {"target": "orange ball"}),),
                ),
                "direct stop": CloudTurn(spoken_text="Stopping.", tool_calls=(ToolCall("stop"),)),
            }
        )
        ctrl = LiveSimController(
            walk_onnx=walk,
            backends={"local_intent": LocalIntentBackend(), "gemini_vla": scripted},
            active_backend="local_intent",
            assets_dir=_DEFAULT_ASSETS,
            session_config=SessionConfig(idle_timeout_s=5.0, max_session_s=20.0),
            client_heartbeat_timeout_s=60.0,
            enable_mjpeg=False,
            clock=lambda: now_box[0],
            vla_grounder=grounder,
            vla_model_label="stub-vla",
        )

        render_calls = [0]

        class _StubEgl:
            def render_head_cam_sync(self, width: int = 320, height: int = 256, *, timeout_s: float = 5.0):
                render_calls[0] += 1
                return np.zeros((height, width, 3), dtype=np.uint8), b"\xff\xd8\xff\xe0stub\xff\xd9"

            async def render_head_cam_jpeg(self, width: int = 320, height: int = 256) -> bytes:
                render_calls[0] += 1
                await asyncio.sleep(0.05)
                return b"\xff\xd8\xff\xe0stub\xff\xd9"

            def set_has_props(self, has_props: bool) -> None:
                self.has_props = bool(has_props)

            def close(self) -> None:
                pass

        ctrl._egl = _StubEgl()  # type: ignore[assignment]
        ctrl.body.start()
        try:
            ctrl.client.connect()
            ctrl.daemon.enable(kp=200)
            ctrl._step_once()
            ctrl.register_client(1, asyncio.get_running_loop(), asyncio.Queue())
            app = create_app(ctrl, static_dir=static_dir, manage_lifecycle=False)
            async with TestClient(TestServer(app)) as client:
                cfg = ctrl.get_config_payload()
                assert cfg["vla_configured"] is True
                assert cfg["mjpeg_available"] is False
                assert len(cfg["scenarios"]) >= 5

                # /api/head_cam.jpg rejects cross-origin & coalesces concurrent cold-cache renders
                bad = await client.get("/api/head_cam.jpg", headers={"Origin": "https://evil.example"})
                assert bad.status == 403
                r1, r2, r3 = await asyncio.gather(
                    client.get("/api/head_cam.jpg"),
                    client.get("/api/head_cam.jpg"),
                    client.get("/api/head_cam.jpg"),
                )
                assert r1.status == r2.status == r3.status == 200
                assert render_calls[0] == 1

                # Switch to gemini_vla auto-loads color_balls and exposes approach_object
                sw = ctrl.set_backend("gemini_vla")
                assert sw["ok"] and sw["active_scenario"] == "color_balls"
                assert ctrl.get_pipeline_snapshot()["level"] == 3

                # Direct non-visual command marks VLA & servo skipped
                res_dir = await ctrl.submit_utterance("direct stop", trigger="text")
                assert res_dir["ok"]
                st_map = {s["id"]: s["status"] for s in ctrl.get_pipeline_snapshot()["stages"]}
                assert st_map["vla"] == "skipped" and st_map["servo"] == "skipped"

                # Silent audio (turn is None) does not leave planner stuck in running
                res_aud = await ctrl.submit_audio_pcm(b"\x00\x00" * 160, sample_rate_hz=16000)
                assert res_aud["ok"]
                st_map = {s["id"]: s["status"] for s in ctrl.get_pipeline_snapshot()["stages"]}
                assert st_map["planner"] == "done"

                # Step once so posture refreshes from reset STAND keyframe (no background thread race)
                ctrl._step_once()
                res_vla = await ctrl.submit_utterance("go orange", trigger="text")
                assert res_vla["ok"], res_vla
                assert ctrl._vla_active is True
                ctrl.trigger_estop("test_estop")
                assert ctrl._vla_active is False
                st_map = {s["id"]: s["status"] for s in ctrl.get_pipeline_snapshot()["stages"]}
                assert st_map["safety"] == "blocked" and st_map["policy"] == "blocked"
                ctrl.reset_estop(operator="tester", reset_pose=True)
                ctrl._step_once()
                st_map_clr = {s["id"]: s["status"] for s in ctrl.get_pipeline_snapshot()["stages"]}
                assert st_map_clr["safety"] == "idle" and st_map_clr["policy"] == "idle"
                assert ctrl._vla_overlay["status"] == "idle"

                # Session timeout during _execute_turn_sync deterministically cancels _vla_active
                res_vla2 = await ctrl.submit_utterance("go orange", trigger="text")
                assert res_vla2["ok"] and ctrl._vla_active is True, res_vla2
                now_box[0] = 107.0  # > 5 s idle_timeout_s, < 60 s heartbeat timeout
                res_wake = await ctrl.submit_utterance("no wake phrase", trigger="wake")
                assert res_wake["ok"] is False and res_wake["code"] == "no_wake_word"
                assert ctrl._vla_active is False
        finally:
            ctrl.close()

    asyncio.run(_run())


def test_mjpeg_orphan_stream_closes_without_ws_and_caches_frames(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient, TestServer

    from microduck_tpu.relay.web_server import _LazyMjpegRenderer

    renders = {"n": 0}

    class _StubMjpeg(_LazyMjpegRenderer):
        def __init__(self) -> None:
            super().__init__(body=None, min_interval_s=1.0)  # type: ignore[arg-type]

        def _render_once(self) -> bytes:
            renders["n"] += 1
            return b"\xff\xd8\xff\xd9"

    class _StubCtrl:
        scene_meta: dict[str, Any] = {}
        mesh_blobs: list[bytes] = []
        mesh_gz_blobs: list[bytes] = []
        _vla_grounder = None
        _vla_active = False
        _active_backend_id = "local_intent"
        _active_scenario_id = None

        def __init__(self, mjpeg: _StubMjpeg) -> None:
            self.mjpeg = mjpeg

        def get_latest_state(self) -> dict[str, Any]:
            return {"seq": 1, "hz": 50.0, "estop": False, "skill_phase": "idle", "vx": 0.0, "wz": 0.0}

        def get_config_payload(self) -> dict[str, Any]:
            return {}

    async def _run() -> None:
        mjpeg = _StubMjpeg()
        try:
            # Frame cache coalesces rapid calls within min_interval_s into 1 render.
            f1 = await mjpeg.render_jpeg()
            f2 = await mjpeg.render_jpeg()
            assert f1 == f2 == b"\xff\xd8\xff\xd9"
            assert renders["n"] == 1
            mjpeg.set_camera_preset("front")  # invalidates cache
            await mjpeg.render_jpeg()
            assert renders["n"] == 2

            # Orphaned MJPEG stream (no open /ws client) closes cleanly after mjpeg_orphan_grace_s.
            app = create_app(
                _StubCtrl(mjpeg),  # type: ignore[arg-type]
                manage_lifecycle=False,
                mjpeg_orphan_grace_s=0.15,
            )
            async with TestClient(TestServer(app)) as client:
                async with client.get("/api/frame.mjpg") as resp:
                    assert resp.status == 200
                    body = await asyncio.wait_for(resp.read(), timeout=3.0)
                    assert b"--mduckframe" in body
        finally:
            mjpeg.close()

    asyncio.run(_run())
