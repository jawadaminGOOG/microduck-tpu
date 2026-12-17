"""Unit tests for EpisodeArchive, subsample_indices, and LeRobot v3 writer."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from microduck_tpu.vla.collector import EpisodeArchive, EpisodeMetrics
from microduck_tpu.vla.contract import ACTION_DIM, STATE_DIM
from microduck_tpu.vla.dataset import EpisodeRecord, subsample_indices, write_lerobot_v3_dataset
from microduck_tpu.vla.scene import sample_ball_approach_scene


def test_subsample_indices() -> None:
    idx = subsample_indices(50, src_fps=50, dst_fps=10)
    assert idx.tolist() == list(range(0, 50, 5))
    with pytest.raises(ValueError, match="divisible"):
        subsample_indices(50, src_fps=50, dst_fps=12)


def test_archive_round_trip(tmp_path: Path) -> None:
    scene = sample_ball_approach_scene(11, num_balls=2)
    metrics = EpisodeMetrics(
        seed=11,
        task=scene.task,
        prompt=scene.prompt,
        target_color=scene.metadata["target_color"],
        success=True,
        fallen=False,
        final_dist_m=0.24,
        min_dist_m=0.24,
        max_tilt_deg=4.2,
        n_steps=20,
        duration_s=0.4,
        triggered_skill=None,
    )
    arch = EpisodeArchive(
        scene=scene,
        qpos=np.zeros((20, 22), dtype=np.float32),
        states=np.ones((20, STATE_DIM), dtype=np.float32),
        actions=np.full((20, ACTION_DIM), 0.5, dtype=np.float32),
        timestamps=np.arange(20, dtype=np.float32) * 0.02,
        metrics=metrics,
    )
    p = arch.save(tmp_path / "ep_000011")
    assert p.suffix == ".npz"
    loaded = EpisodeArchive.load(p)
    assert loaded.scene == scene
    assert loaded.metrics == metrics
    assert loaded.sim_fps == 50
    assert loaded.schema_version == arch.schema_version
    assert np.array_equal(loaded.qpos, arch.qpos)
    assert np.array_equal(loaded.states, arch.states)
    assert np.array_equal(loaded.actions, arch.actions)
    assert np.array_equal(loaded.timestamps, arch.timestamps)

    bad = EpisodeArchive(scene=scene, qpos=arch.qpos, states=arch.states, actions=arch.actions, timestamps=arch.timestamps, metrics=metrics, schema_version="bad")
    bp = bad.save(tmp_path / "bad.npz")
    with pytest.raises(ValueError, match="schema_version"):
        EpisodeArchive.load(bp)


def test_write_lerobot_v3_image_parquet(tmp_path: Path) -> None:
    pa_pq = pytest.importorskip("pyarrow.parquet")
    PIL_Image = pytest.importorskip("PIL.Image")

    rng = np.random.default_rng(0)
    eps = [
        EpisodeRecord(
            frames=rng.integers(0, 255, size=(6, 32, 40, 3), dtype=np.uint8),
            states=rng.standard_normal((6, STATE_DIM)).astype(np.float32),
            actions=rng.uniform(-1, 1, size=(6, ACTION_DIM)).astype(np.float32),
            timestamps=np.arange(6, dtype=np.float32) * 0.1,
            task="walk to the orange ball",
            episode_meta={"seed": i},
        )
        for i in range(2)
    ]
    root = write_lerobot_v3_dataset(tmp_path / "ds", eps, fps=10, image_dtype="image")
    info = json.loads((root / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert info["total_episodes"] == 2
    assert info["total_frames"] == 12
    assert info["fps"] == 10

    stats = json.loads((root / "meta" / "stats.json").read_text())
    assert len(stats["observation.state"]["mean"]) == STATE_DIM
    assert len(stats["action"]["std"]) == ACTION_DIM

    tbl = pa_pq.read_table(root / "data" / "chunk-000" / "file-000.parquet")
    assert tbl.num_rows == 12
    img_bytes = tbl["observation.images.head"][0].as_py()["bytes"]
    im = PIL_Image.open(io.BytesIO(img_bytes))
    assert im.size == (40, 32)

    with pytest.raises(ValueError, match="empty"):
        write_lerobot_v3_dataset(tmp_path / "empty", [])
    with pytest.raises(ValueError, match="image_dtype"):
        write_lerobot_v3_dataset(tmp_path / "bad_dt", eps, image_dtype="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="episodes_per_shard"):
        write_lerobot_v3_dataset(tmp_path / "bad_sh", eps, episodes_per_shard=0)
    with pytest.raises(ValueError, match="fps"):
        subsample_indices(10, src_fps=0, dst_fps=5)
