"""Unit and HTTP/WS integration tests for admin auth and usage telemetry."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.session import CloudTurn, ScriptedLiveBackend, SessionConfig, ToolCall
from microduck_tpu.relay.telemetry import (
    TelemetryStore,
    UsageTracker,
    build_event,
    parse_admin_emails,
    resolve_iap_user,
    summarize_events,
)
from microduck_tpu.relay.web_server import LiveSimController, create_app
from microduck_tpu.vla.pointing import ParsedInstruction, PointingDetection

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ASSETS = _REPO_ROOT / "assets_cache" / "microduck_rl_5cb94ac" / "robot" / "microduck"
requires_assets = pytest.mark.skipif(
    not (_DEFAULT_ASSETS / "robot_groundcontact.xml").is_file(),
    reason="Cached Microduck MJCF assets not present.",
)


def _write_zero_onnx(path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 65])
    y = helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 15])
    w = numpy_helper.from_array(np.zeros((65, 15), dtype=np.float32), name="W")
    node = helper.make_node("MatMul", ["obs", "W"], ["actions"])
    graph = helper.make_graph([node], "zero_policy", [x], [y], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


def test_parse_admin_emails_and_resolve_iap_user() -> None:
    assert parse_admin_emails(None) == frozenset()
    assert parse_admin_emails("") == frozenset()
    assert parse_admin_emails("Alice@Example.com, bob@example.com , notanemail") == frozenset(
        {"alice@example.com", "bob@example.com"}
    )
    assert parse_admin_emails('["Admin@Example.com"]') == frozenset({"admin@example.com"})

    hdr = {"X-Goog-Authenticated-User-Email": "accounts.google.com:Admin@Example.com"}
    # Fail-closed when trust_iap_headers is False (prevents local header spoofing).
    assert resolve_iap_user(hdr, trust_iap_headers=False) is None
    assert resolve_iap_user(hdr, trust_iap_headers=True) == "admin@example.com"
    assert (
        resolve_iap_user({"x-goog-authenticated-user-email": "iap:sa@proj.iam.gserviceaccount.com"}, trust_iap_headers=True)
        == "sa@proj.iam.gserviceaccount.com"
    )
    # Reject unknown issuers, whitespace, control chars, or malformed emails.
    assert resolve_iap_user({"X-Goog-Authenticated-User-Email": "evil:admin@example.com"}, trust_iap_headers=True) is None
    assert resolve_iap_user({"X-Goog-Authenticated-User-Email": "accounts.google.com:no-at"}, trust_iap_headers=True) is None
    assert resolve_iap_user({"X-Goog-Authenticated-User-Email": "accounts.google.com:a b@x.com"}, trust_iap_headers=True) is None
    assert resolve_iap_user({}, trust_iap_headers=True) is None


def test_telemetry_store_local_persistence_dedup_and_prune(tmp_path: Path) -> None:
    store = TelemetryStore(local_dir=tmp_path)
    tracker = UsageTracker(store, visit_dedup_sec=300.0)

    assert tracker.record(user="alice@example.com", kind="visit", text="open", meta={"surface": "stage"}) is not None
    # Same user + surface within dedup window is dropped.
    assert tracker.record(user="ALICE@example.com", kind="visit", text="open", meta={"surface": "stage"}) is None
    # Different user is recorded.
    assert tracker.record(user="bob@example.com", kind="visit", text="open", meta={"surface": "stage"}) is not None
    tracker.record(
        user="alice@example.com",
        kind="command",
        text="Walk to the orange ball",
        meta={"backend": "gemini_vla", "ok": True, "tools": ["approach_object"]},
    )
    tracker.record(
        user="alice@example.com",
        kind="vla",
        text="orange ball",
        meta={"outcome": "arrived", "cycles": 24, "median_vlm_ms": 186.5},
    )
    tracker.record(
        user="bob@example.com",
        kind="scenario",
        text="shape_studio",
        meta={"ok": True},
    )
    tracker.record(
        user="bob@example.com",
        kind="safety",
        text="E-STOP (ui)",
        meta={"action": "estop"},
    )
    # Invalid kind never raises.
    assert tracker.record(user="bob@example.com", kind="not_a_kind", text="x") is None  # type: ignore[arg-type]

    # Reload from disk into a fresh store instance (simulates Cloud Run scale-to-zero restart).
    reloaded = UsageTracker(TelemetryStore(local_dir=tmp_path))
    snap = reloaded.summarize(days=30, exclude_user=None)
    assert snap["store"] == "local"
    assert snap["totals"]["unique_users"] == 2
    assert snap["totals"]["visits"] == 2
    assert snap["totals"]["commands"] == 1
    assert snap["totals"]["commands_l3"] == 1
    assert snap["totals"]["vla_runs"] == 1
    assert snap["totals"]["vla_arrived"] == 1
    assert snap["totals"]["vla_median_ms"] == 186.5
    assert snap["totals"]["scenarios"] == 1
    assert snap["totals"]["estops"] == 1

    # exclude_user hides alice cleanly.
    excl = reloaded.summarize(days=30, exclude_user="alice@example.com")
    assert excl["totals"]["unique_users"] == 1
    assert [u["user"] for u in excl["users"]] == ["bob@example.com"]

    # Shard older than retention window is pruned.
    old_day = (datetime.now(timezone.utc) - timedelta(days=120)).strftime("%Y-%m-%d")
    store.append_event(build_event(user="old@example.com", kind="visit", at=f"{old_day}T00:00:00+00:00"))
    assert old_day in store.days_index()
    assert store.prune() == 1
    assert old_day not in store.days_index()
    assert not (tmp_path / "days" / f"{old_day}.json").exists()

    # Path traversal rejected.
    with pytest.raises(ValueError, match="Invalid telemetry shard name"):
        store.get_json("../secret.json")
    with pytest.raises(ValueError, match="Invalid GCS bucket name"):
        TelemetryStore(gcs_bucket="INVALID BUCKET!")


def test_summarize_events_truncation_and_window() -> None:
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    evs = [
        build_event(user="u@example.com", kind="command", text="x" * 900, at=(now - timedelta(days=2)).isoformat()),
        build_event(user="u@example.com", kind="command", text="old", at=(now - timedelta(days=20)).isoformat()),
    ]
    assert len(evs[0]["text"]) == 300
    s7 = summarize_events(evs, days=7, now=now)
    assert s7["totals"]["commands"] == 1
    s30 = summarize_events(evs, days=30, now=now)
    assert s30["totals"]["commands"] == 2


def test_gcs_batching_buffered_summarize_and_dedup(tmp_path: Path) -> None:
    """Rapid GCS-mode writes coalesce into one batch, remain visible in summarize() immediately, and flush on close."""
    disk = TelemetryStore(local_dir=tmp_path)

    class _CountingGcsProxy(TelemetryStore):
        def __init__(self) -> None:
            super().__init__(gcs_bucket="example-telemetry-bucket")
            self.batches: list[int] = []

        def append_events(self, events: Any) -> bool:
            evs = list(events)
            self.batches.append(len(evs))
            return disk.append_events(evs)

        def days_index(self) -> list[str]:
            return disk.days_index()

        def day_events(self, day: str) -> list[dict[str, Any]]:
            return disk.day_events(day)

        def prune(self, *, now: datetime | None = None, retention_days: int = 90) -> int:
            return disk.prune(now=now, retention_days=retention_days)

    proxy = _CountingGcsProxy()
    tracker = UsageTracker(proxy, flush_interval_s=30.0, flush_batch_size=50)
    try:
        for i in range(12):
            tracker.record(user="alice@example.com", kind="scenario", text=f"sc_{i}")
        # Nothing flushed yet (well under 30s and 50 events), preventing GCS 1-write/s 429s.
        assert proxy.batches == []
        # Yet summarize() already merges pending buffered events immediately without forcing a GCS write.
        mid = tracker.summarize(days=7)
        assert mid["totals"]["scenarios"] == 12
        assert proxy.batches == []
    finally:
        tracker.close()

    assert proxy.batches == [12]
    # Reloading from backing store sees all 12 events exactly once.
    reloaded = UsageTracker(TelemetryStore(local_dir=tmp_path))
    assert reloaded.summarize(days=7)["totals"]["scenarios"] == 12

    # Duplicate event IDs are ignored on append_events (safe under 503-after-commit retry).
    ev = build_event(user="bob@example.com", kind="skill", text="moonwalk")
    assert disk.append_events([ev, ev]) is False
    assert disk.append_events([ev]) is False
    assert sum(1 for e in disk.day_events(ev["at"][:10]) if e["id"] == ev["id"]) == 1


def test_gcs_open_retries_429_and_refreshes_401(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.error
    from email.message import Message

    from microduck_tpu.relay import telemetry as tel_mod

    store = TelemetryStore(gcs_bucket="example-telemetry-bucket")
    refreshes: list[bool] = []
    sleeps: list[float] = []
    calls = {"n": 0}

    def _fake_token(*, force: bool = False) -> str:
        refreshes.append(force)
        return f"tok-{len(refreshes)}"

    class _OkResp:
        def read(self) -> bytes:
            return b'{"ok":true}'

        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> Any:
        calls["n"] += 1
        n = calls["n"]
        if n == 1:
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", Message(), io.BytesIO(b""))
        if n == 2:
            hdrs = Message()
            hdrs["Retry-After"] = "2.5"
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", hdrs, io.BytesIO(b""))
        if n == 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", Message(), io.BytesIO(b""))
        return _OkResp()

    monkeypatch.setattr(store, "_access_token", _fake_token)
    monkeypatch.setattr(tel_mod.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(tel_mod.time, "sleep", lambda s: sleeps.append(float(s)))

    with store._gcs_open("https://storage.googleapis.com/example") as resp:
        assert resp.read() == b'{"ok":true}'
    assert calls["n"] == 4
    # Force-refresh happened strictly once (for the 401), not on subsequent 429/503 retries.
    assert refreshes == [False, True, False, False]
    assert sleeps == [2.5, 2.4]


@requires_assets
def test_admin_routes_gating_and_ws_hooks(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    from aiohttp.test_utils import TestClient, TestServer

    class _StubGrounder:
        last_latency_ms = 14.0

        def parse_instruction(self, prompt: str) -> ParsedInstruction:
            return ParsedInstruction(target=prompt)

        def locate(self, rgb: np.ndarray, target: str) -> PointingDetection:
            return PointingDetection(u_norm=0.5, v_bot_norm=0.95, bbox_1000=(450, 800, 550, 950))

    walk = _write_zero_onnx(tmp_path / "walk.onnx")
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<!doctype html>ok", encoding="utf-8")

    admin_hdr = {"X-Goog-Authenticated-User-Email": "accounts.google.com:boss@example.com"}
    viewer_hdr = {"X-Goog-Authenticated-User-Email": "accounts.google.com:viewer@example.com"}

    async def _run() -> None:
        scripted = ScriptedLiveBackend(
            routes={"stop now": CloudTurn(spoken_text="Stopping.", tool_calls=(ToolCall("stop"),))}
        )
        ctrl = LiveSimController(
            walk_onnx=walk,
            backends={"local_intent": LocalIntentBackend(), "gemini_vla": scripted},
            active_backend="gemini_vla",
            assets_dir=_DEFAULT_ASSETS,
            session_config=SessionConfig(idle_timeout_s=30.0, max_session_s=60.0),
            enable_mjpeg=False,
            vla_grounder=_StubGrounder(),
        )
        tracker = UsageTracker(TelemetryStore(local_dir=tmp_path / "tel"), visit_dedup_sec=300.0)
        app = create_app(
            ctrl,
            static_dir=static_dir,
            manage_lifecycle=False,
            admin_emails="boss@example.com",
            trust_iap_headers=True,
            telemetry=tracker,
        )
        ctrl.body.start()
        try:
            ctrl.client.connect()
            ctrl.daemon.enable(kp=200)
            ctrl._step_once()
            async with TestClient(TestServer(app)) as client:
                # 1. Anonymous & viewer rejected (403) on /admin and /api/admin/telemetry
                assert (await client.get("/api/me")).status == 200
                assert await (await client.get("/api/me")).json() == {"email": None, "is_admin": False}
                assert (await client.get("/admin")).status == 403
                assert (await client.get("/api/admin/telemetry")).status == 403

                assert await (await client.get("/api/me", headers=viewer_hdr)).json() == {
                    "email": "viewer@example.com",
                    "is_admin": False,
                }
                r_v_admin = await client.get("/admin", headers=viewer_hdr)
                assert r_v_admin.status == 403
                assert "Admin access required" in await r_v_admin.text()
                assert (await client.get("/api/admin/telemetry", headers=viewer_hdr)).status == 403

                # Cross-origin admin request rejected even for admin
                assert (
                    await client.get("/api/admin/telemetry", headers={**admin_hdr, "Origin": "https://evil.example"})
                ).status == 403

                # 2. Admin allowed on /admin and /api/admin/telemetry
                assert await (await client.get("/api/me", headers=admin_hdr)).json() == {
                    "email": "boss@example.com",
                    "is_admin": True,
                }
                assert (await client.get("/admin", headers=admin_hdr)).status == 200
                scene_a = await (await client.get("/api/scene", headers=admin_hdr)).json()
                assert scene_a["me"] == {"email": "boss@example.com", "is_admin": True}
                scene_v = await (await client.get("/api/scene", headers=viewer_hdr)).json()
                assert scene_v["me"] == {"email": "viewer@example.com", "is_admin": False}

                # 3. Viewer connects via WS, switches scenario, sends command, triggers & clears E-STOP
                async with client.ws_connect("/ws", headers=viewer_hdr) as ws:
                    await ws.send_json({"op": "set_scenario", "scenario_id": "shape_studio", "reset_robot": True})
                    await ws.send_json({"op": "utterance", "text": "stop now", "trigger": "text"})
                    await ws.send_json({"op": "estop", "reason": "qa"})
                    await ws.send_json({"op": "reset_estop", "operator": "viewer", "reset_pose": True})
                    for _ in range(30):
                        msg: dict[str, Any] = await ws.receive_json(timeout=5.0)
                        if msg.get("type") == "ack" and msg.get("op") == "reset_estop":
                            break
                    # Wait briefly for async turn task to finish recording
                    await asyncio.sleep(0.4)

                    # While viewer WS is connected, live_users reports viewer online
                    snap = await (await client.get("/api/admin/telemetry?days=30", headers=admin_hdr)).json()
                    assert any(u["user"] == "viewer@example.com" for u in snap["live_users"])
                    assert snap["totals"]["online_now"] >= 1
                    assert snap["totals"]["scenarios"] >= 1
                    assert snap["totals"]["commands"] >= 1
                    assert snap["totals"]["estops"] >= 1
                    # /api/scene + /ws visit deduped to 1 visit for viewer!
                    v_row = next(u for u in snap["users"] if u["user"] == "viewer@example.com")
                    assert v_row["visits"] == 1
                    assert v_row["online"] is True

                    # exclude_self=true hides boss@example.com
                    snap_ex = await (
                        await client.get("/api/admin/telemetry?days=30&exclude_self=true", headers=admin_hdr)
                    ).json()
                    assert all(u["user"] != "boss@example.com" for u in snap_ex["users"])
        finally:
            tracker.close()
            ctrl.close()

    asyncio.run(_run())
