"""Unit tests for HttpVLGrounder against a real loopback HTTP server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from microduck_tpu.vla.http_grounder import HttpVLGrounder
from microduck_tpu.vla.pointing import Grounder


def _start_server(state: dict[str, Any]) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                code = int(state.get("health_code", 200))
                self._send(code, b'{"status":"ok"}' if code == 200 else b"nope")
                return
            if self.path == "/v1/models":
                code = int(state.get("models_code", 200))
                self._send(code, b'{"data":[{"id":"test"}]}' if code == 200 else b"err")
                return
            self._send(404, b"not found")

        def do_POST(self) -> None:  # noqa: N802
            if "redirect_to" in state:
                self.send_response(302)
                self.send_header("Location", state["redirect_to"])
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            state["last_path"] = self.path
            state["last_auth"] = self.headers.get("Authorization")
            state["last_body"] = json.loads(raw.decode("utf-8"))
            code = int(state.get("post_code", 200))
            if "post_raw" in state:
                self._send(code, state["post_raw"])
                return
            self._send(code, json.dumps(state["post_json"]).encode("utf-8"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}"


def test_http_grounder_validation() -> None:
    with pytest.raises(ValueError):
        HttpVLGrounder("")
    with pytest.raises(ValueError):
        HttpVLGrounder("ftp://127.0.0.1:8000")
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000?x=1")
    with pytest.raises(ValueError, match="credentials"):
        HttpVLGrounder("http://user:pass@127.0.0.1:8000")
    with pytest.raises(ValueError, match="whitespace"):
        HttpVLGrounder("http://127.0.0.1:8000/bad path")
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", model="   ")
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", vlm_width=300)
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", vlm_height=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", timeout_s=0.0)
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", timeout_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", max_new_tokens=4)
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", jpeg_quality=10)
    with pytest.raises(ValueError):
        HttpVLGrounder("http://127.0.0.1:8000", max_area_frac=1.5)


def test_http_grounder_locate_parse_and_health() -> None:
    state: dict[str, Any] = {
        "post_json": {"choices": [{"message": {"content": '[{"bbox_2d": [200, 300, 400, 500], "label": "ball"}]'}}]}
    }
    srv, url = _start_server(state)
    try:
        g = HttpVLGrounder(url + "/", model="Qwen/Qwen3-VL-2B-Instruct", api_key="tok-123")
        assert isinstance(g, Grounder)
        assert g.base_url == url

        ok, msg = g.health_check()
        assert ok and msg == "ok"

        state["health_code"] = 404
        ok, msg = g.health_check()
        assert ok and msg == "ok"

        state["health_code"] = 503
        ok, msg = g.health_check()
        assert not ok and msg == "http_503"

        img = np.zeros((256, 320, 3), dtype=np.uint8)
        det = g.locate(img, "orange ball")
        assert det is not None
        assert det.bbox_1000 == (200.0, 300.0, 400.0, 500.0)
        assert pytest.approx(det.u_norm) == 0.3
        assert pytest.approx(det.v_bot_norm) == 0.5
        assert g.n_locate_calls == 1
        assert g.last_latency_ms is not None and g.last_latency_ms >= 0.0
        assert state["last_path"] == "/v1/chat/completions"
        assert state["last_auth"] == "Bearer tok-123"
        assert state["last_body"]["model"] == "Qwen/Qwen3-VL-2B-Instruct"

        # List-style content blocks + empty detection
        state["post_json"] = {"choices": [{"message": {"content": [{"type": "text", "text": "[]"}]}}]}
        assert g.locate(img, "missing ball") is None

        # parse_instruction
        state["post_json"] = {
            "choices": [{"message": {"content": '{"target": "blue ball", "skill": "greeting-bow"}'}}]
        }
        parsed = g.parse_instruction("walk to the blue ball and bow")
        assert parsed.target == "blue ball"
        assert parsed.follow_up_skill == "greeting-bow"

        # Non-uint8 image rejected
        with pytest.raises(ValueError, match="uint8"):
            g.locate(np.zeros((256, 320, 3), dtype=np.float32), "ball")

        # HTTP error raises RuntimeError
        state["post_code"] = 500
        state["post_raw"] = b"boom"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            g.locate(img, "ball")

        # Invalid JSON raises RuntimeError
        state["post_code"] = 200
        state["post_raw"] = b"{not-json"
        with pytest.raises(RuntimeError, match="invalid JSON"):
            g.locate(img, "ball")

        # Oversized response (> 1 MiB) rejected
        state["post_code"] = 200
        state["post_raw"] = b"x" * (1_048_576 + 10)
        with pytest.raises(RuntimeError, match="exceeded"):
            g.locate(img, "ball")

        # 3xx redirect blocked
        state.pop("post_raw", None)
        state["redirect_to"] = "http://127.0.0.1:9999/v1/chat/completions"
        with pytest.raises(RuntimeError, match="HTTP 302"):
            g.locate(img, "ball")
    finally:
        srv.shutdown()
        srv.server_close()
