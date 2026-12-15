"""Atomic local/GCS checkpointing, coordinated SIGTERM stop, and Tier-3 cache probe."""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

CHECKPOINT_VERSION = 1
LATEST_POINTER_NAME = "latest.json"
_GCLOUD_TIMEOUT_S = 300.0


def _is_gcs_uri(path: str | Path) -> bool:
    return str(path).startswith("gs://")


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    stripped = uri[len("gs://") :]
    parts = stripped.split("/", 1)
    bucket = parts[0]
    prefix = parts[1].rstrip("/") if len(parts) > 1 else ""
    if not bucket:
        raise ValueError(f"Invalid GCS URI (empty bucket): {uri!r}")
    return bucket, prefix


def _join_uri(base: str | Path, name: str) -> str:
    base_str = str(base).rstrip("/")
    return f"{base_str}/{name}"


def _parse_gcs_object_uri(uri: str) -> tuple[str, str]:
    bucket_name, blob_name = _parse_gcs_uri(uri)
    if not blob_name:
        raise ValueError(f"Invalid GCS object URI (empty blob name): {uri!r}")
    return bucket_name, blob_name


def _write_bytes_gcs(uri: str, data: bytes) -> None:
    bucket_name, blob_name = _parse_gcs_object_uri(uri)
    try:
        from google.cloud import storage

        client = storage.Client()
        blob = client.bucket(bucket_name).blob(blob_name)
        blob.upload_from_string(data)
        return
    except ImportError:
        pass

    try:
        import fsspec

        with fsspec.open(uri, "wb") as f:
            f.write(data)
        return
    except ImportError:
        pass

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(data)
        subprocess.run(
            ["gcloud", "storage", "cp", tmp_path, uri],
            check=True,
            capture_output=True,
            text=True,
            timeout=_GCLOUD_TIMEOUT_S,
        )
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _read_bytes_gcs(uri: str) -> bytes:
    bucket_name, blob_name = _parse_gcs_object_uri(uri)
    try:
        from google.cloud import storage

        client = storage.Client()
        blob = client.bucket(bucket_name).blob(blob_name)
        return blob.download_as_bytes()
    except ImportError:
        pass

    try:
        import fsspec

        with fsspec.open(uri, "rb") as f:
            return f.read()
    except ImportError:
        pass

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["gcloud", "storage", "cp", uri, tmp_path],
            check=True,
            capture_output=True,
            text=True,
            timeout=_GCLOUD_TIMEOUT_S,
        )
        return Path(tmp_path).read_bytes()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _delete_gcs(uri: str) -> None:
    bucket_name, blob_name = _parse_gcs_object_uri(uri)
    try:
        from google.cloud import storage

        client = storage.Client()
        blob = client.bucket(bucket_name).blob(blob_name)
        if blob.exists():
            blob.delete()
        return
    except ImportError:
        pass

    try:
        import fsspec

        fs, path = fsspec.core.url_to_fs(uri)
        if fs.exists(path):
            fs.rm(path)
        return
    except ImportError:
        pass

    subprocess.run(
        ["gcloud", "storage", "rm", uri],
        check=False,
        capture_output=True,
        text=True,
        timeout=_GCLOUD_TIMEOUT_S,
    )


def _write_bytes_atomic(uri: str | Path, data: bytes) -> None:
    if _is_gcs_uri(uri):
        _write_bytes_gcs(str(uri), data)
        return
    dst = Path(uri)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def _read_bytes(uri: str | Path) -> bytes:
    if _is_gcs_uri(uri):
        return _read_bytes_gcs(str(uri))
    return Path(uri).read_bytes()


def write_bytes_atomic(uri: str | Path, data: bytes) -> None:
    """Atomically write bytes to a local path or upload to a ``gs://`` URI."""
    _write_bytes_atomic(uri, data)


def _to_cpu_tree(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


def save_checkpoint(
    checkpoint_dir: str | Path,
    *,
    trainer_state: dict[str, Any],
    global_step: int,
    iteration: int,
    curriculum_elapsed: int,
    terrain_level: int = 0,
    env_cfg: EnvConfig | None = None,
    bridge_cfg: BridgeConfig | None = None,
    ppo_cfg: PPOConfig | None = None,
    obs_dim: int | None = None,
    priv_dim: int | None = None,
    action_dim: int | None = None,
    rank: int = 0,
    ddp_group: dist.ProcessGroup | None = None,
) -> str:
    """Rank-0 atomic checkpoint save (local FS or gs://) followed by DDP barrier."""
    import torch
    import torch.distributed as dist

    ckpt_name = f"ckpt_{int(global_step):012d}.pt"
    ckpt_uri = _join_uri(checkpoint_dir, ckpt_name)
    latest_uri = _join_uri(checkpoint_dir, LATEST_POINTER_NAME)

    if rank == 0:
        payload: dict[str, Any] = {
            "version": CHECKPOINT_VERSION,
            "global_step": int(global_step),
            "iteration": int(iteration),
            "curriculum_elapsed": int(curriculum_elapsed),
            "terrain_level": int(terrain_level),
            "trainer": _to_cpu_tree(trainer_state),
            "obs_dim": obs_dim,
            "priv_dim": priv_dim,
            "action_dim": action_dim,
            "env_config": asdict(env_cfg) if env_cfg is not None else None,
            "bridge_config": asdict(bridge_cfg) if bridge_cfg is not None else None,
            "ppo_config": asdict(ppo_cfg) if ppo_cfg is not None else None,
        }
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw_bytes = buf.getvalue()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        # Commit checkpoint blob FIRST, then atomically advance latest.json pointer.
        _write_bytes_atomic(ckpt_uri, raw_bytes)
        pointer = {
            "version": CHECKPOINT_VERSION,
            "checkpoint": ckpt_name,
            "global_step": int(global_step),
            "iteration": int(iteration),
            "curriculum_elapsed": int(curriculum_elapsed),
            "sha256": sha256,
        }
        _write_bytes_atomic(latest_uri, (json.dumps(pointer, indent=2) + "\n").encode("utf-8"))

    if ddp_group is not None or (dist.is_available() and dist.is_initialized()):
        dist.barrier(group=ddp_group)

    return ckpt_uri


def resolve_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    """Resolve latest checkpoint path from latest.json (returns None if directory has none)."""
    latest_uri = _join_uri(checkpoint_dir, LATEST_POINTER_NAME)
    try:
        raw = _read_bytes(latest_uri)
    except Exception:  # noqa: BLE001
        return None
    meta = json.loads(raw.decode("utf-8"))
    ckpt_name = meta.get("checkpoint")
    if not ckpt_name:
        return None
    return _join_uri(checkpoint_dir, ckpt_name)


def _is_not_found_error(exc: Exception) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    if isinstance(exc, subprocess.CalledProcessError):
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        ).lower()
        return "not found" in err or "matched no objects" in err or "nosuchkey" in err
    try:
        from google.api_core.exceptions import NotFound

        if isinstance(exc, NotFound):
            return True
    except ImportError:
        pass
    return False


def read_latest_checkpoint_sha256(checkpoint_dir: str | Path) -> str | None:
    """Read the committed checkpoint SHA-256 from ``latest.json`` (returns None if absent)."""
    latest_uri = _join_uri(checkpoint_dir, LATEST_POINTER_NAME)
    try:
        raw = _read_bytes(latest_uri)
    except Exception as exc:
        if _is_not_found_error(exc):
            return None
        raise
    meta = json.loads(raw.decode("utf-8"))
    sha = meta.get("sha256")
    return sha if isinstance(sha, str) and sha else None


def load_checkpoint(path_or_dir: str | Path) -> tuple[dict[str, Any], str]:
    """Load checkpoint payload (from explicit .pt path or directory via latest.json) + sha256."""
    import torch

    target = str(path_or_dir)
    if not target.endswith(".pt"):
        resolved = resolve_latest_checkpoint(target)
        if resolved is None:
            raise FileNotFoundError(f"No {LATEST_POINTER_NAME} checkpoint found in {target!r}.")
        target = resolved

    raw = _read_bytes(target)
    sha256 = hashlib.sha256(raw).hexdigest()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("version") != CHECKPOINT_VERSION:
        got = payload.get("version") if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"Unsupported checkpoint format at {target!r}: version={got!r}")
    return payload, sha256


class GracefulStopSignal:
    """Signal handler that coordinates clean step-boundary shutdown across DDP ranks."""

    def __init__(self) -> None:
        self._requested = False
        self._installed = False
        self._prev_handlers: dict[int, Any] = {}

    def install(self) -> None:
        if self._installed:
            return
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()
        self._installed = False

    def _handle(self, _signum: int, _frame: Any) -> None:
        # Never invoke collectives or I/O inside a signal handler.
        self._requested = True

    def request_stop(self) -> None:
        """Manually request a step-boundary stop (useful in tests)."""
        self._requested = True

    @property
    def local_requested(self) -> bool:
        return self._requested

    def should_stop(
        self,
        device: torch.device,
        *,
        ddp_group: dist.ProcessGroup | None = None,
    ) -> bool:
        """All-reduce local stop flag across DDP ranks so every rank exits at the same step."""
        import torch
        import torch.distributed as dist

        is_dist = ddp_group is not None or (dist.is_available() and dist.is_initialized())
        if not is_dist:
            return self._requested
        # Executed outside @spmd_safe / torch.compile and read on every rank so XLA never elides it.
        flag = torch.tensor([1 if self._requested else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=ddp_group)
        return bool(int(flag.cpu().item()) > 0)


def probe_tier3_cache_writable(cache_root: str | None = None) -> bool:
    """Probe write+delete access before enabling TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT.

    TorchTPU's EnsureTier3CacheDirExistsOnceOrDie aborts via ABSL_CHECK if the cache
    directory is unwritable. Call this in the launcher before importing torch so an
    unwritable bucket degrades gracefully instead of crashing the job.
    """
    root = cache_root if cache_root is not None else os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "")
    if not root:
        return False
    probe_uri = _join_uri(root, f".write_probe_{os.getpid()}")
    try:
        _write_bytes_atomic(probe_uri, b"ok")
        if _is_gcs_uri(probe_uri):
            _delete_gcs(probe_uri)
        else:
            Path(probe_uri).unlink(missing_ok=True)
        return True
    except Exception:  # noqa: BLE001
        return False
