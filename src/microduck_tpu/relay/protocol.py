"""TCP protocol-1 client for upstream ``duck-body`` (``mjlab_microduck.sim.body_server``)
and length-prefixed UYVY head-camera stream reader (``sim/camera.py``).

Zero JAX, PyTorch, or MuJoCo imports so the relay runs on any lightweight LAN host.
"""

from __future__ import annotations

import json
import socket
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np

from microduck_tpu.envs.layout import N_JOINTS

DUCK_BODY_PROTOCOL = 1
MAX_LINE_BYTES = 1024 * 1024  # 1 MiB cap per NDJSON request/response line
TOF_ROWS = 8
TOF_COLS = 8
TOF_STATUS_VALID = 5
TOF_STATUS_NO_TARGET = 255
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 360


class ProtocolError(RuntimeError):
    """Raised on handshake mismatch, malformed frame, or server-reported error."""


@dataclass(frozen=True)
class SensorFrame:
    positions: np.ndarray  # (15,) float32
    velocities: np.ndarray  # (15,) float32
    currents_ma: np.ndarray  # (15,) float32
    gyro: np.ndarray  # (3,) float32
    gravity: np.ndarray  # (3,) float32
    quat: np.ndarray  # (4,) float32
    sim_time: float = 0.0
    trunk_z: float | None = None
    trunk: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class TofFrame:
    rows: int
    cols: int
    distance_mm: np.ndarray  # (rows, cols) int32
    status: np.ndarray  # (rows, cols) int32

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TofFrame:
        rows_raw = payload.get("rows")
        cols_raw = payload.get("cols")
        if (
            isinstance(rows_raw, bool)
            or not isinstance(rows_raw, int)
            or isinstance(cols_raw, bool)
            or not isinstance(cols_raw, int)
        ):
            raise ProtocolError(f"Invalid ToF dimensions: rows={rows_raw!r}, cols={cols_raw!r}.")
        rows, cols = rows_raw, cols_raw
        if rows <= 0 or cols <= 0:
            raise ProtocolError(f"ToF dimensions must be positive, got {rows}x{cols}.")
        try:
            dist = np.asarray(payload["distance_mm"], dtype=np.int32).reshape(rows, cols)
            stat = np.asarray(payload["status"], dtype=np.int32).reshape(rows, cols)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ProtocolError(f"Malformed ToF frame payload: {exc}") from exc
        return cls(rows=rows, cols=cols, distance_mm=dist, status=stat)


class DuckBodyClient:
    """Synchronous newline-delimited JSON TCP client matching ``duck-body`` protocol 1."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7801, *, timeout_s: float = 2.0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._rfile: Any = None

    def connect(self) -> None:
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        self._sock = sock
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._rfile = sock.makefile("rb")
            resp = self.request({"op": "hello", "protocol": DUCK_BODY_PROTOCOL})
            proto = resp.get("protocol")
            if isinstance(proto, bool) or not isinstance(proto, int) or proto != DUCK_BODY_PROTOCOL:
                raise ProtocolError(
                    f"Protocol mismatch: expected {DUCK_BODY_PROTOCOL}, got {proto!r}"
                )
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except OSError:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._sock is None or self._rfile is None:
            raise ProtocolError("DuckBodyClient is not connected.")
        wire = (json.dumps(payload) + "\n").encode("utf-8")
        self._sock.sendall(wire)
        line = self._rfile.readline(MAX_LINE_BYTES + 1)
        if not line:
            self.close()
            raise ProtocolError("duck-body closed the connection unexpectedly.")
        if len(line) > MAX_LINE_BYTES:
            self.close()
            raise ProtocolError(f"duck-body response exceeded {MAX_LINE_BYTES} bytes.")
        if not line.endswith(b"\n"):
            self.close()
            raise ProtocolError("duck-body response missing trailing newline.")
        try:
            resp = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProtocolError(f"Malformed JSON response from duck-body: {exc}") from exc
        if not isinstance(resp, dict):
            raise ProtocolError(f"Expected JSON object from duck-body, got {type(resp).__name__}.")
        if "error" in resp:
            raise ProtocolError(f"duck-body error: {resp['error']}")
        return resp

    def read(self) -> SensorFrame:
        r = self.request({"op": "read"})
        try:
            imu = r["imu"]
            if not isinstance(imu, dict):
                raise TypeError(f"imu must be a JSON object, got {type(imu).__name__}")
            trunk_raw = r.get("trunk")
            trunk = None
            if trunk_raw is not None:
                if not isinstance(trunk_raw, (list, tuple)) or len(trunk_raw) != 3:
                    raise ValueError(f"trunk must be a 3-element list, got {trunk_raw!r}")
                trunk = (float(trunk_raw[0]), float(trunk_raw[1]), float(trunk_raw[2]))
            return SensorFrame(
                positions=np.asarray(r["positions"], dtype=np.float32),
                velocities=np.asarray(r["velocities"], dtype=np.float32),
                currents_ma=np.asarray(r["currents_ma"], dtype=np.float32),
                gyro=np.asarray(imu["gyro"], dtype=np.float32),
                gravity=np.asarray(imu["gravity"], dtype=np.float32),
                quat=np.asarray(imu["quat"], dtype=np.float32),
                sim_time=float(r.get("sim_time", 0.0)),
                trunk_z=float(r["trunk_z"]) if r.get("trunk_z") is not None else None,
                trunk=trunk,
            )
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            raise ProtocolError(f"Malformed read response from duck-body: {exc}") from exc

    def write(self, targets: Sequence[float] | np.ndarray) -> None:
        vals = [float(v) for v in targets]
        if len(vals) != N_JOINTS:
            raise ValueError(f"Expected {N_JOINTS} joint targets, got {len(vals)}.")
        self.request({"op": "write", "targets": vals})

    def set_gain(self, kp: int) -> None:
        self.request({"op": "gain", "kp": int(kp)})

    def set_torque(self, on: bool) -> None:
        self.request({"op": "torque", "on": bool(on)})

    def slow(self) -> dict[str, Any]:
        return self.request({"op": "slow"})

    def tof(self) -> TofFrame:
        return TofFrame.from_dict(self.request({"op": "tof"}))


def uyvy_to_rgb(raw: bytes, *, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT) -> np.ndarray:
    """Decode packed BT.601 UYVY (``U Y0 V Y1``) bytes from ``sim/camera.py`` to RGB uint8."""
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or width <= 0
        or height <= 0
        or width % 2 != 0
    ):
        raise ValueError(
            f"UYVY dimensions must be positive with even width, got {width!r}x{height!r}."
        )
    expected = width * height * 2
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} UYVY bytes for {width}x{height}, got {len(raw)}.")
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(height, width // 2, 4).astype(np.float32)
    u = packed[:, :, 0] - 128.0
    y0 = packed[:, :, 1]
    v = packed[:, :, 2] - 128.0
    y1 = packed[:, :, 3]

    rgb = np.empty((height, width, 3), dtype=np.uint8)
    for offset, y in ((0, y0), (1, y1)):
        r = y + 1.402 * v
        g = y - 0.344136 * u - 0.714136 * v
        b = y + 1.772 * u
        rgb[:, offset::2, 0] = np.clip(np.rint(r), 0, 255).astype(np.uint8)
        rgb[:, offset::2, 1] = np.clip(np.rint(g), 0, 255).astype(np.uint8)
        rgb[:, offset::2, 2] = np.clip(np.rint(b), 0, 255).astype(np.uint8)
    return rgb


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ProtocolError("Camera stream closed mid-frame.")
        buf.extend(chunk)
    return bytes(buf)


class CameraStreamClient:
    """Read length-prefixed UYVY frames from ``duck-body --cameras``."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7901,
        *,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        timeout_s: float = 2.0,
    ) -> None:
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or int(width) <= 0
            or int(height) <= 0
            or int(width) % 2 != 0
        ):
            raise ValueError(
                f"Camera dimensions must be positive with even width, got {width!r}x{height!r}."
            )
        self.host = host
        self.port = int(port)
        self.width = int(width)
        self.height = int(height)
        self.timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None

    def connect(self) -> None:
        self.close()
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        self._sock = sock
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read_rgb(self) -> np.ndarray:
        if self._sock is None:
            raise ProtocolError("CameraStreamClient is not connected.")
        expected = self.width * self.height * 2
        try:
            (length,) = struct.unpack("<I", _recv_exact(self._sock, 4))
            if length != expected:
                raise ProtocolError(
                    f"Unexpected camera frame length: expected {expected} bytes for "
                    f"{self.width}x{self.height}, got {length}."
                )
            payload = _recv_exact(self._sock, length)
        except ProtocolError:
            self.close()
            raise
        return uyvy_to_rgb(payload, width=self.width, height=self.height)
