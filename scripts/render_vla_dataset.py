"""Kinematic replay renderer turning 50 Hz ``qpos`` archives into LeRobot v3 datasets.

Supports:
  - ``--backend warp`` (GPU MuJoCo Warp, default on CUDA render pool)
  - ``--backend cpu`` (CPU MuJoCo EGL/OSMesa fallback for unit tests / local dev)
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from microduck_tpu.vla.collector import EpisodeArchive
from microduck_tpu.vla.dataset import EpisodeRecord, LeRobotV3Writer, subsample_indices
from microduck_tpu.vla.scene import DEFAULT_HEAD_CAMERA_FOVY_DEG


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_dir", required=True, help="Directory of ep_*.npz archives.")
    p.add_argument("--out", dest="out_dir", required=True, help="Output LeRobot v3 directory.")
    p.add_argument("--backend", choices=["warp", "cpu"], default="warp")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--nworld", type=int, default=128)
    p.add_argument("--warp-backend", choices=["warp", "optix"], default="warp")
    p.add_argument("--image-dtype", choices=["image", "video"], default="image")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--also-write-mp4", action="store_true")
    p.add_argument("--render-depth", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--save-sample-pngs", type=int, default=4)
    args = p.parse_args()
    if args.render_depth:
        raise NotImplementedError(
            "--render-depth is not yet persisted to LeRobot v3 shards; omit --render-depth."
        )
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1.")

    os.environ.setdefault("MUJOCO_GL", "egl")
    archives = sorted(Path(args.in_dir).glob("ep_*.npz"))
    if args.limit is not None:
        archives = archives[: args.limit]
    if not archives:
        raise FileNotFoundError(f"No ep_*.npz archives found in {args.in_dir}.")

    warp_renderer: Any = None
    if args.backend == "warp":
        from microduck_tpu.vla.render_warp import WarpReplayRenderer

        warp_renderer = WarpReplayRenderer(
            width=args.width,
            height=args.height,
            nworld=args.nworld,
            render_depth=False,
            backend=args.warp_backend,
            assets_dir=args.assets_dir,
        )
    else:
        from microduck_tpu.vla.render_cpu import render_episode_cpu

    t0 = time.monotonic()
    total_frames = 0
    total_episodes = 0
    sample_pngs: list[tuple[str, Any]] = []
    if args.save_sample_pngs > 0:
        from PIL import Image

    try:
        with LeRobotV3Writer(
            args.out_dir,
            fps=args.fps,
            producer=f"mujoco_{args.backend}_replay",
            physics_backend="mujoco_cpu_bam_m6",
            image_dtype=args.image_dtype,
            jpeg_quality=args.jpeg_quality,
            also_write_mp4=args.also_write_mp4,
        ) as writer:
            for idx, path in enumerate(archives, 1):
                arch = EpisodeArchive.load(path)
                if arch.qpos.shape[0] == 0:
                    continue
                keep = subsample_indices(arch.qpos.shape[0], src_fps=arch.sim_fps, dst_fps=args.fps)
                if keep.size == 0:
                    continue
                q_sub = arch.qpos[keep]
                s_sub = arch.states[keep]
                a_sub = arch.actions[keep]
                t_sub = arch.timestamps[keep]

                if warp_renderer is not None:
                    frames = warp_renderer.render_episode(arch.scene, q_sub).rgb
                else:
                    frames = render_episode_cpu(
                        arch.scene,
                        q_sub,
                        width=args.width,
                        height=args.height,
                        assets_dir=args.assets_dir,
                    )

                if idx <= args.save_sample_pngs and frames.shape[0] > 0:
                    sample_pngs.append((f"ep{idx:03d}_start.png", Image.fromarray(frames[0].copy())))
                    sample_pngs.append(
                        (f"ep{idx:03d}_mid.png", Image.fromarray(frames[frames.shape[0] // 2].copy()))
                    )
                    sample_pngs.append((f"ep{idx:03d}_end.png", Image.fromarray(frames[-1].copy())))

                writer.add_episode(
                    EpisodeRecord(
                        frames=frames,
                        states=s_sub,
                        actions=a_sub,
                        timestamps=t_sub,
                        task=arch.scene.prompt,
                        episode_meta=asdict(arch.metrics),
                    )
                )
                total_frames += int(frames.shape[0])
                total_episodes += 1
                if idx % max(1, len(archives) // 10) == 0 or idx == len(archives):
                    el = time.monotonic() - t0
                    print(
                        f"[{idx}/{len(archives)}] frames={total_frames} elapsed={el:.1f}s "
                        f"fps={total_frames / max(el, 1e-6):.1f}",
                        flush=True,
                    )

            render_s = time.monotonic() - t0
            fovy_deg = (
                float(warp_renderer.fovy_deg)
                if warp_renderer is not None
                else float(DEFAULT_HEAD_CAMERA_FOVY_DEG)
            )
            t_w = time.monotonic()
            writer.finalize(
                camera_fovy_deg=fovy_deg,
                extra_meta={
                    "render_wall_s": round(render_s, 2),
                    "render_fps": round(total_frames / max(render_s, 1e-6), 2),
                },
            )
            write_s = time.monotonic() - t_w
    finally:
        if warp_renderer is not None:
            warp_renderer.close()

    if sample_pngs:
        sample_dir = Path(args.out_dir) / "_samples"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for fname, im in sample_pngs:
            im.save(sample_dir / fname)

    print(
        f"Wrote LeRobot v3 dataset to {args.out_dir}: episodes={total_episodes} "
        f"frames={total_frames} render={render_s:.1f}s ({total_frames / max(render_s, 1e-6):.1f} fps) "
        f"finalize={write_s:.1f}s"
    )


if __name__ == "__main__":
    main()
