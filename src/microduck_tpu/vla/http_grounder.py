"""OpenAI-compatible HTTP ``Grounder`` client for remote TPU VLA inference.

Targets a ``vllm-torchtpu`` (or compatible ``/v1/chat/completions``) server
hosting ``Qwen/Qwen3-VL-2B-Instruct`` over HTTP/HTTPS. Uses only the Python
standard library plus NumPy and Pillow so the live relay UI never imports
PyTorch or Transformers.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any
from urllib.parse import urlparse

import numpy as np

from microduck_tpu.vla.pointing import (
    ALLOWED_FOLLOW_UP_SKILLS,
    ParsedInstruction,
    PointingDetection,
    format_locate_prompt,
    format_parse_instruction_prompt,
    parse_bbox_or_point_json,
    parse_instruction_json,
)

_PATCH_STRIDE = 32
_MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB safety cap on JSON replies


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx redirects so callers cannot be downgraded to HTTP or redirected off-host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked ({msg})", headers, fp)


_HTTP_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _validate_base_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("base_url must be a non-empty http(s) URL.")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url.strip()):
        raise ValueError(f"base_url must not contain whitespace or control characters, got {url!r}.")
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"base_url must be an http:// or https:// URL with a host, got {url!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not embed credentials; pass api_key instead.")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError(f"base_url must not contain params, query, or fragment components, got {url!r}.")
    return cleaned


class HttpVLGrounder:
    """``Grounder`` calling an OpenAI-compatible ``/v1/chat/completions`` endpoint."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "Qwen/Qwen3-VL-2B-Instruct",
        vlm_width: int = 640,
        vlm_height: int = 512,
        timeout_s: float = 10.0,
        max_new_tokens: int = 48,
        jpeg_quality: int = 85,
        max_area_frac: float = 0.92,
        api_key: str | None = None,
    ) -> None:
        self.base_url = _validate_base_url(base_url)
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"model must be a non-empty string, got {model!r}.")
        for name, val in (("vlm_width", vlm_width), ("vlm_height", vlm_height)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val % _PATCH_STRIDE != 0:
                raise ValueError(
                    f"{name} must be a positive multiple of {_PATCH_STRIDE}, got {val!r}."
                )
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s!r}.")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 8:
            raise ValueError(f"max_new_tokens must be an int >= 8, got {max_new_tokens!r}.")
        if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int) or not (30 <= jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be an int in [30, 100], got {jpeg_quality!r}.")
        if (
            isinstance(max_area_frac, bool)
            or not math.isfinite(float(max_area_frac))
            or not (0.0 < float(max_area_frac) <= 1.0)
        ):
            raise ValueError(f"max_area_frac must be in (0, 1], got {max_area_frac!r}.")

        self.model = model.strip()
        self.vlm_width = int(vlm_width)
        self.vlm_height = int(vlm_height)
        self.timeout_s = float(timeout_s)
        self.max_new_tokens = int(max_new_tokens)
        self.jpeg_quality = int(jpeg_quality)
        self.max_area_frac = float(max_area_frac)
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None

        self.n_locate_calls: int = 0
        self.locate_latencies_s: deque[float] = deque(maxlen=4096)
        self.last_raw_text: str = ""
        self.last_latency_ms: float | None = None

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        hdrs = {"Accept": "application/json"}
        if json_body:
            hdrs["Content-Type"] = "application/json"
        if self._api_key is not None:
            hdrs["Authorization"] = f"Bearer {self._api_key}"
        return hdrs

    def _chat_completion(self, messages: list[dict[str, Any]], *, max_tokens: int) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers=self._headers(json_body=True),
            method="POST",
        )
        try:
            with _HTTP_OPENER.open(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(512).decode("utf-8", errors="replace").strip()
            except OSError:
                pass
            raise RuntimeError(f"VLA HTTP {exc.code} from {url}: {detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"VLA request to {url} failed: {exc}") from exc

        if len(raw_bytes) > _MAX_RESPONSE_BYTES:
            raise RuntimeError(f"VLA response exceeded {_MAX_RESPONSE_BYTES} bytes.")
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"VLA returned invalid JSON: {exc}") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("VLA response missing non-empty 'choices' list.")
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
            text = " ".join(p for p in parts if p)
        elif isinstance(content, str):
            text = content
        else:
            raise RuntimeError("VLA response choice missing message content.")
        self.last_raw_text = text
        return text

    def health_check(self, *, timeout_s: float = 2.0) -> tuple[bool, str]:
        """Probe ``/health`` (falling back to ``/v1/models``) on the remote VLA server."""
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and positive, got {timeout_s!r}.")
        last_err = "unreachable"
        for path in ("/health", "/v1/models"):
            req = urllib.request.Request(
                f"{self.base_url}{path}",
                headers=self._headers(),
                method="GET",
            )
            try:
                with _HTTP_OPENER.open(req, timeout=float(timeout_s)) as resp:
                    if 200 <= int(resp.status) < 300:
                        return True, "ok"
                    last_err = f"http_{resp.status}"
            except urllib.error.HTTPError as exc:
                last_err = f"http_{exc.code}"
                if exc.code != 404:
                    return False, last_err
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = str(exc)
        return False, last_err

    def parse_instruction(self, prompt: str) -> ParsedInstruction:
        """Ask the remote VLM once per unique prompt for target phrase + follow-up skill."""
        query = format_parse_instruction_prompt(prompt, ALLOWED_FOLLOW_UP_SKILLS)
        msgs = [{"role": "user", "content": query}]
        raw = self._chat_completion(msgs, max_tokens=48)
        return parse_instruction_json(raw, fallback_prompt=prompt)

    def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
        """Locate ``target`` in ``rgb`` ``(H, W, 3)`` uint8 via Qwen3-VL's ``bbox_2d`` prompt."""
        from PIL import Image

        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB image (H, W, 3), got shape={arr.shape}, dtype={arr.dtype}."
            )
        im = Image.fromarray(arr, mode="RGB")
        if im.size != (self.vlm_width, self.vlm_height):
            im = im.resize((self.vlm_width, self.vlm_height), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.jpeg_quality)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        query = format_locate_prompt(target)
        msgs: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": query},
                ],
            }
        ]
        t0 = time.monotonic()
        raw = self._chat_completion(msgs, max_tokens=self.max_new_tokens)
        dt = time.monotonic() - t0
        self.locate_latencies_s.append(dt)
        self.last_latency_ms = dt * 1000.0
        self.n_locate_calls += 1
        return parse_bbox_or_point_json(raw, max_area_frac=self.max_area_frac)
