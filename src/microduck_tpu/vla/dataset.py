"""LeRobot v3.0-compatible sharded dataset writer & streaming encoder.

Writes standard sharded Parquet telemetry + metadata (and either embedded JPEG
image structs via ``image_dtype="image"`` — readable with pure ``pyarrow`` +
``PIL`` without ``av`` or ``torchcodec`` on Python 3.14 TPU containers — or
MP4 shards via ``image_dtype="video"`` using PyAV).

Note: ``video_codec`` defaults to ``"libx264"`` (GPL-2.0+ in FFmpeg/PyAV builds).
Pass a BSD/MIT codec such as ``"libvpx-vp9"`` or ``"libsvtav1"`` if running on
an LGPL-only FFmpeg build.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from microduck_tpu.vla.contract import ACTION_DIM, SCHEMA_VERSION, STATE_DIM

ImageDtype = Literal["image", "video"]
_CHUNKS_SIZE = 1000


def _encode_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=int(quality)
    )
    return buf.getvalue()


@dataclass
class EpisodeRecord:
    frames: np.ndarray  # (T, H, W, 3) uint8
    states: np.ndarray  # (T, STATE_DIM) float32
    actions: np.ndarray  # (T, ACTION_DIM) float32
    timestamps: np.ndarray  # (T,) float32
    task: str  # natural-language prompt string
    episode_meta: dict[str, Any]


def subsample_indices(n_steps: int, *, src_fps: int = 50, dst_fps: int = 10) -> np.ndarray:
    """Return integer frame indices downsampling ``src_fps`` to ``dst_fps``."""
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError(f"n_steps must be an int >= 0, got {n_steps!r}.")
    if (
        isinstance(src_fps, bool)
        or isinstance(dst_fps, bool)
        or not isinstance(src_fps, int)
        or not isinstance(dst_fps, int)
        or src_fps <= 0
        or dst_fps <= 0
        or dst_fps > src_fps
    ):
        raise ValueError(f"Expected 0 < dst_fps <= src_fps, got src={src_fps}, dst={dst_fps}.")
    if src_fps % dst_fps != 0:
        raise ValueError(f"src_fps ({src_fps}) must be divisible by dst_fps ({dst_fps}).")
    stride = src_fps // dst_fps
    return np.arange(0, n_steps, stride, dtype=np.int64)


class _RunningStats:
    """Parallel Chan/Welford running mean/std/min/max over float64 batches."""

    def __init__(self, dim: int) -> None:
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.vmin = np.full(dim, np.inf, dtype=np.float64)
        self.vmax = np.full(dim, -np.inf, dtype=np.float64)

    def update(self, arr: np.ndarray) -> None:
        x = np.asarray(arr, dtype=np.float64)
        if x.shape[0] == 0:
            return
        if not np.isfinite(x).all():
            raise ValueError("Cannot compute normalization stats over non-finite values.")
        n_b = int(x.shape[0])
        mean_b = np.mean(x, axis=0)
        m2_b = np.sum((x - mean_b) ** 2, axis=0)
        if self.count == 0:
            self.mean = mean_b
            self.m2 = m2_b
            self.count = n_b
        else:
            delta = mean_b - self.mean
            total = self.count + n_b
            self.mean = self.mean + delta * (n_b / total)
            self.m2 = self.m2 + m2_b + (delta**2) * (self.count * n_b / total)
            self.count = total
        self.vmin = np.minimum(self.vmin, np.min(x, axis=0))
        self.vmax = np.maximum(self.vmax, np.max(x, axis=0))

    def finalize(self) -> dict[str, list[float]]:
        if self.count == 0:
            raise ValueError("Cannot compute normalization stats over 0 frames.")
        std = np.sqrt(self.m2 / float(self.count))
        std = np.where(std < 1e-6, 1.0, std)
        return {
            "mean": self.mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "min": self.vmin.astype(np.float32).tolist(),
            "max": self.vmax.astype(np.float32).tolist(),
        }


def compute_norm_stats(episodes: list[EpisodeRecord]) -> dict[str, dict[str, list[float]]]:
    """Compute per-dimension mean/std/min/max over state and action tensors."""
    if not episodes:
        raise ValueError("Cannot compute normalization stats over an empty episode list.")
    st = _RunningStats(STATE_DIM)
    ac = _RunningStats(ACTION_DIM)
    for ep in episodes:
        st.update(ep.states)
        ac.update(ep.actions)
    return {"observation.state": st.finalize(), "action": ac.finalize()}


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


class LeRobotV3Writer:
    """Bounded-RAM, crash-safe streaming LeRobot v3.0 dataset writer."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        fps: int = 10,
        producer: str = "mujoco_warp_replay",
        physics_backend: str = "mujoco_cpu_bam_m6",
        camera_fovy_deg: float = 70.0,
        image_dtype: ImageDtype = "image",
        jpeg_quality: int = 92,
        episodes_per_shard: int = 200,
        also_write_mp4: bool = False,
        video_codec: str = "libx264",
    ) -> None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive int, got {fps!r}.")
        if image_dtype not in ("image", "video"):
            raise ValueError(f"Unsupported image_dtype={image_dtype!r}.")
        if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int) or not (1 <= jpeg_quality <= 95):
            raise ValueError(f"jpeg_quality must be an int in [1, 95], got {jpeg_quality!r}.")
        if isinstance(episodes_per_shard, bool) or not isinstance(episodes_per_shard, int) or episodes_per_shard <= 0:
            raise ValueError(f"episodes_per_shard must be a positive int, got {episodes_per_shard!r}.")
        if isinstance(camera_fovy_deg, bool) or not math.isfinite(float(camera_fovy_deg)) or camera_fovy_deg <= 0:
            raise ValueError(f"camera_fovy_deg must be finite and positive, got {camera_fovy_deg!r}.")

        import pyarrow as pa
        import pyarrow.parquet as pq

        self._pa = pa
        self._pq = pq
        self.target = Path(out_dir)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.stage = self.target.parent / f".{self.target.name}.tmp.{os.getpid()}"
        if self.stage.exists():
            shutil.rmtree(self.stage)
        self.stage.mkdir(parents=True, exist_ok=True)
        (self.stage / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

        self.fps = int(fps)
        self.producer = str(producer)
        self.physics_backend = str(physics_backend)
        self.camera_fovy_deg = float(camera_fovy_deg)
        self.image_dtype = image_dtype
        self.jpeg_quality = int(jpeg_quality)
        self.episodes_per_shard = int(episodes_per_shard)
        self.also_write_mp4 = bool(also_write_mp4)
        self.video_codec = str(video_codec)

        self._hw: tuple[int, int] | None = None
        self._tasks_unique: list[str] = []
        self._task_to_idx: dict[str, int] = {}
        self._ep_rows: list[dict[str, Any]] = []
        self._st_stats = _RunningStats(STATE_DIM)
        self._ac_stats = _RunningStats(ACTION_DIM)
        self._ep_count = 0
        self._global_idx = 0
        self._total_frames = 0
        self._shard_idx = 0
        self._eps_in_shard = 0
        self._closed = False
        self._finalized = False
        self._reset_shard_buffers()

    def _reset_shard_buffers(self) -> None:
        self._col_index: list[int] = []
        self._col_ep_idx: list[int] = []
        self._col_frame_idx: list[int] = []
        self._col_ts: list[float] = []
        self._col_task_idx: list[int] = []
        self._col_state: list[list[float]] = []
        self._col_action: list[list[float]] = []
        self._col_img_bytes: list[bytes] = []
        self._col_img_path: list[str] = []
        self._eps_in_shard = 0

    def add_episode(self, ep: EpisodeRecord) -> None:
        if self._closed:
            raise RuntimeError("Cannot add_episode to a closed LeRobotV3Writer.")
        if ep.frames.ndim != 4 or ep.frames.shape[3] != 3:
            raise ValueError(f"Episode frames must have shape (T, H, W, 3), got {ep.frames.shape}.")
        t_len, h, w, _ = (int(x) for x in ep.frames.shape)
        if t_len == 0:
            raise ValueError(f"Episode {self._ep_count} contains 0 frames; skip or filter empty episodes.")
        if self._hw is None:
            if (self.image_dtype == "video" or self.also_write_mp4) and (h % 2 != 0 or w % 2 != 0):
                raise ValueError(f"MP4 yuv420p encoding requires even (H, W), got ({h}, {w}).")
            self._hw = (h, w)
        elif self._hw != (h, w):
            raise ValueError(f"Episode frame shape ({h}, {w}) mismatches dataset shape {self._hw}.")
        if ep.states.shape != (t_len, STATE_DIM) or ep.actions.shape != (t_len, ACTION_DIM):
            raise ValueError(
                f"Episode {self._ep_count} shape mismatch: frames={ep.frames.shape}, "
                f"states={ep.states.shape}, actions={ep.actions.shape}."
            )
        if ep.timestamps.shape != (t_len,):
            raise ValueError(
                f"Episode {self._ep_count} timestamps shape {ep.timestamps.shape} != ({t_len},)."
            )

        if ep.task not in self._task_to_idx:
            self._task_to_idx[ep.task] = len(self._tasks_unique)
            self._tasks_unique.append(ep.task)
        tidx = self._task_to_idx[ep.task]

        ep_idx = self._ep_count
        chunk_idx = self._shard_idx // _CHUNKS_SIZE
        file_idx = self._shard_idx % _CHUNKS_SIZE
        ep_from = self._global_idx

        self._st_stats.update(ep.states)
        self._ac_stats.update(ep.actions)

        for fi in range(t_len):
            self._col_index.append(self._global_idx)
            self._col_ep_idx.append(ep_idx)
            self._col_frame_idx.append(fi)
            self._col_ts.append(float(ep.timestamps[fi]))
            self._col_task_idx.append(tidx)
            self._col_state.append(ep.states[fi].astype(np.float32).tolist())
            self._col_action.append(ep.actions[fi].astype(np.float32).tolist())
            if self.image_dtype == "image":
                self._col_img_bytes.append(_encode_jpeg(ep.frames[fi], quality=self.jpeg_quality))
                self._col_img_path.append(f"ep_{ep_idx:06d}_f_{fi:04d}.jpg")
            self._global_idx += 1
        self._total_frames += t_len

        row: dict[str, Any] = {
            "episode_index": ep_idx,
            "tasks": [ep.task],
            "length": t_len,
            "data/chunk_index": chunk_idx,
            "data/file_index": file_idx,
            "dataset_from_index": ep_from,
            "dataset_to_index": self._global_idx,
            "meta_json": json.dumps(_sanitize_json_obj(ep.episode_meta), allow_nan=False),
        }
        if self.image_dtype == "video" or self.also_write_mp4:
            v_chunk = ep_idx // _CHUNKS_SIZE
            v_dir = self.stage / "videos" / "observation.images.head" / f"chunk-{v_chunk:03d}"
            v_dir.mkdir(parents=True, exist_ok=True)
            _write_mp4(
                v_dir / f"episode_{ep_idx:06d}.mp4",
                ep.frames,
                fps=self.fps,
                codec=self.video_codec,
            )
            if self.image_dtype == "video":
                row["videos/observation.images.head/chunk_index"] = v_chunk
                row["videos/observation.images.head/file_index"] = ep_idx % _CHUNKS_SIZE
                row["videos/observation.images.head/from_timestamp"] = 0.0
                row["videos/observation.images.head/to_timestamp"] = float(t_len) / float(self.fps)

        self._ep_rows.append(row)
        self._ep_count += 1
        self._eps_in_shard += 1
        if self._eps_in_shard >= self.episodes_per_shard:
            self._flush_shard()

    def _flush_shard(self) -> None:
        if self._eps_in_shard == 0:
            return
        pa, pq = self._pa, self._pq
        chunk_idx = self._shard_idx // _CHUNKS_SIZE
        file_idx = self._shard_idx % _CHUNKS_SIZE
        data_dir = self.stage / "data" / f"chunk-{chunk_idx:03d}"
        data_dir.mkdir(parents=True, exist_ok=True)
        cols: dict[str, Any] = {
            "index": pa.array(self._col_index, type=pa.int64()),
            "episode_index": pa.array(self._col_ep_idx, type=pa.int64()),
            "frame_index": pa.array(self._col_frame_idx, type=pa.int64()),
            "timestamp": pa.array(self._col_ts, type=pa.float32()),
            "task_index": pa.array(self._col_task_idx, type=pa.int64()),
            "observation.state": pa.array(self._col_state, type=pa.list_(pa.float32(), STATE_DIM)),
            "action": pa.array(self._col_action, type=pa.list_(pa.float32(), ACTION_DIM)),
        }
        if self.image_dtype == "image":
            cols["observation.images.head"] = pa.StructArray.from_arrays(
                [pa.array(self._col_img_bytes, type=pa.binary()), pa.array(self._col_img_path, type=pa.string())],
                names=["bytes", "path"],
            )
        pq.write_table(pa.table(cols), data_dir / f"file-{file_idx:03d}.parquet", compression="zstd")
        self._shard_idx += 1
        self._reset_shard_buffers()

    def finalize(
        self,
        *,
        camera_fovy_deg: float | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        if self._closed:
            raise RuntimeError("LeRobotV3Writer is already closed.")
        if self._ep_count == 0 or self._total_frames == 0 or self._hw is None:
            self.abort()
            raise ValueError("Cannot write an empty dataset.")
        if camera_fovy_deg is not None:
            self.camera_fovy_deg = float(camera_fovy_deg)

        pa, pq = self._pa, self._pq
        try:
            self._flush_shard()
            pq.write_table(
                pa.Table.from_pylist(self._ep_rows),
                self.stage / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
                compression="zstd",
            )
            pq.write_table(
                pa.table(
                    {
                        "task_index": pa.array(list(range(len(self._tasks_unique))), type=pa.int64()),
                        "task": pa.array(self._tasks_unique, type=pa.string()),
                    }
                ),
                self.stage / "meta" / "tasks.parquet",
            )
            stats = {
                "observation.state": self._st_stats.finalize(),
                "action": self._ac_stats.finalize(),
            }
            (self.stage / "meta" / "stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False))

            height, width = self._hw
            info = {
                "codebase_version": "v3.0",
                "schema_version": SCHEMA_VERSION,
                "robot_type": "microduck",
                "total_episodes": self._ep_count,
                "total_frames": self._total_frames,
                "total_tasks": len(self._tasks_unique),
                "chunks_size": _CHUNKS_SIZE,
                "fps": self.fps,
                "splits": {"train": f"0:{self._ep_count}"},
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/episode_{episode_index:06d}.mp4",
                "features": {
                    "observation.images.head": {
                        "dtype": self.image_dtype,
                        "shape": [height, width, 3],
                        "names": ["height", "width", "channel"],
                    },
                    "observation.state": {"dtype": "float32", "shape": [STATE_DIM]},
                    "action": {"dtype": "float32", "shape": [ACTION_DIM]},
                },
                "provenance": {
                    "producer": self.producer,
                    "physics_backend": self.physics_backend,
                    "camera_fovy_deg": self.camera_fovy_deg,
                    **_sanitize_json_obj(extra_meta or {}),
                },
            }
            (self.stage / "meta" / "info.json").write_text(json.dumps(info, indent=2, allow_nan=False))

            bak = self.target.parent / f".{self.target.name}.bak.{os.getpid()}"
            if bak.exists():
                shutil.rmtree(bak)
            moved_old = False
            try:
                if self.target.exists():
                    self.target.rename(bak)
                    moved_old = True
                self.stage.rename(self.target)
            except BaseException:
                if moved_old and bak.exists() and not self.target.exists():
                    bak.rename(self.target)
                raise
            else:
                if moved_old and bak.exists():
                    shutil.rmtree(bak, ignore_errors=True)
            self._finalized = True
            self._closed = True
            return self.target
        except BaseException:
            self.abort()
            raise

    def abort(self) -> None:
        if not self._finalized and self.stage.exists():
            shutil.rmtree(self.stage, ignore_errors=True)
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._finalized:
            self.abort()


def write_lerobot_v3_dataset(
    out_dir: str | Path,
    episodes: list[EpisodeRecord],
    *,
    fps: int = 10,
    producer: str = "mujoco_warp_replay",
    physics_backend: str = "mujoco_cpu_bam_m6",
    camera_fovy_deg: float = 70.0,
    image_dtype: ImageDtype = "image",
    jpeg_quality: int = 92,
    episodes_per_shard: int = 200,
    also_write_mp4: bool = False,
    video_codec: str = "libx264",
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write a LeRobot v3.0-shaped dataset directory with Parquet shards and metadata."""
    if not episodes:
        raise ValueError("Cannot write an empty dataset.")
    with LeRobotV3Writer(
        out_dir,
        fps=fps,
        producer=producer,
        physics_backend=physics_backend,
        camera_fovy_deg=camera_fovy_deg,
        image_dtype=image_dtype,
        jpeg_quality=jpeg_quality,
        episodes_per_shard=episodes_per_shard,
        also_write_mp4=also_write_mp4,
        video_codec=video_codec,
    ) as writer:
        for ep in episodes:
            writer.add_episode(ep)
        return writer.finalize(extra_meta=extra_meta)


def _write_mp4(path: Path, frames: np.ndarray, *, fps: int, codec: str = "libx264") -> None:
    import av

    try:
        container = av.open(str(path), mode="w")
        try:
            stream = container.add_stream(codec, rate=int(fps))
            stream.width = int(frames.shape[2])
            stream.height = int(frames.shape[1])
            stream.pix_fmt = "yuv420p"
            if codec == "libx264":
                stream.options = {"crf": "20", "preset": "fast"}
            for frame_rgb in frames:
                frame = av.VideoFrame.from_ndarray(np.asarray(frame_rgb, dtype=np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
