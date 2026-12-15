"""Render the standardized Microduck simulation GIF/MP4 showcase gallery.

Generates:
  - Looping studio GIFs + ``replay.mp4`` for each trained skill (walk, turn,
    look-around, push recovery, greeting bow, hot-swap sequence, and optional
    Slice 5 trick-factory policies).
  - 3-panel training-progression reels (early / mid / final milestone ONNXs).
  - 2x2 or 2x3 synchronized multi-skill flock grid GIF.
  - Static PNG contact sheets for quick visual inspection.
  - ``GALLERY.md`` and standalone ``index.html`` + ``showcase_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from microduck_tpu.eval.sim2sim import CameraSpec, CommandSegment


def _render_one(
    policies: Any,
    segments: list[CommandSegment],
    *,
    cam: CameraSpec,
    variant: str = "groundcontact",
    assets_dir: str | None = None,
    seed: int = 0,
):
    from microduck_tpu.eval.sim2sim import run_sim2sim

    return run_sim2sim(
        policies,
        segments,
        variant=variant,
        collision_mode="mesh",
        assets_dir=assets_dir,
        seed=seed,
        camera=cam,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Microduck headless MuJoCo GIF/MP4 showcase gallery.")
    p.add_argument("--out-dir", required=True, help="Output gallery directory.")
    p.add_argument("--walk-onnx", default="", help="Final prod_velocity policy.onnx.")
    p.add_argument("--walk-milestones", nargs="*", default=[], help="label=path.onnx entries for walk progression reel.")
    p.add_argument("--bow-onnx", default="", help="Final greeting_bow policy.onnx.")
    p.add_argument("--bow-milestones", nargs="*", default=[], help="label=path.onnx entries for bow progression reel.")
    p.add_argument("--trick", action="append", default=[], help="Extra held-pose trick as label=path.onnx (repeatable).")
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--fps", type=int, default=25)
    return p.parse_args(argv)


def _parse_kv(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise ValueError(f"Expected label=path.onnx, got {item!r}")
    k, v = item.split("=", 1)
    return k.strip(), v.strip()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    # Must be set BEFORE importing mujoco (via sim2sim), which selects its GL backend at import time.
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    from microduck_tpu.eval.showcase import (
        GalleryEntry,
        annotate_clip,
        compose_grid,
        compose_progression_reel,
        save_contact_sheet,
        save_gif,
        save_mp4,
        write_gallery_index,
    )
    from microduck_tpu.eval.sim2sim import (
        CameraSpec,
        CommandSegment,
        default_bow_script,
        default_hotswap_script,
    )

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    entries: list[GalleryEntry] = []
    metrics: dict[str, Any] = {}
    grid_clips: list[list[Any]] = []
    grid_labels: list[str] = []

    cam_walk = CameraSpec(width=560, height=420, distance=0.64, elevation=-16.0, azimuth_offset_deg=135.0, fps=args.fps)
    cam_close = CameraSpec(width=560, height=420, distance=0.50, elevation=-12.0, azimuth_offset_deg=125.0, fps=args.fps)
    cam_tile = CameraSpec(width=360, height=270, distance=0.56, elevation=-14.0, azimuth_offset_deg=130.0, fps=args.fps)

    if args.walk_onnx:
        # 1. Forward walk loop
        t_fwd, f_fwd = _render_one(
            args.walk_onnx,
            [
                CommandSegment(0.8, twist=(0.0, 0.0, 0.0), label="Stand"),
                CommandSegment(3.6, twist=(0.22, 0.0, 0.0), label="Walk forward (+0.22 m/s)"),
                CommandSegment(0.8, twist=(0.0, 0.0, 0.0), label="Stop"),
            ],
            cam=cam_walk, assets_dir=args.assets_dir,
        )
        ann_fwd = annotate_clip(f_fwd, title="Forward Walk", frame_labels=t_fwd.frame_labels)
        save_gif(ann_fwd, out / "walk_forward.gif", fps=args.fps, input_fps=t_fwd.actual_fps)
        save_mp4(ann_fwd, out / "walk_replay.mp4", fps=args.fps, input_fps=t_fwd.actual_fps)
        save_contact_sheet(f_fwd, out / "walk_forward_sheet.png", title="Forward Walk Keyframes")
        metrics["walk_forward"] = t_fwd.to_dict()
        entries.append(GalleryEntry(
            "Forward Walk", "walk_forward.gif",
            "Production 65→15 walking policy in full-mesh CPU MuJoCo with mixed 5 MG + 10 PG BAM M6.",
            category="M1 · Core Mobility",
            metrics_line=f"survived={t_fwd.survived} · disp={t_fwd.displacement_xy_m:.2f} m · max_tilt={t_fwd.max_tilt_deg:.1f}°",
        ))
        grid_clips.append(f_fwd)
        grid_labels.append("Walk Forward")

        # 2. Turn in place
        t_turn, f_turn = _render_one(
            args.walk_onnx,
            [
                CommandSegment(0.6, twist=(0.0, 0.0, 0.0), label="Stand"),
                CommandSegment(2.2, twist=(0.0, 0.0, 0.85), label="Turn left (+0.85 rad/s)"),
                CommandSegment(2.2, twist=(0.0, 0.0, -0.85), label="Turn right (-0.85 rad/s)"),
            ],
            cam=cam_walk, assets_dir=args.assets_dir,
        )
        save_gif(
            annotate_clip(f_turn, title="Turn in Place", frame_labels=t_turn.frame_labels),
            out / "walk_turn.gif",
            fps=args.fps,
            input_fps=t_turn.actual_fps,
        )
        metrics["walk_turn"] = t_turn.to_dict()
        entries.append(GalleryEntry(
            "Turn in Place", "walk_turn.gif",
            "Bidirectional yaw-rate tracking on flat ground.",
            category="M1 · Core Mobility",
            metrics_line=f"survived={t_turn.survived} · wz_rmse={t_turn.wz_rmse:.2f} rad/s · max_tilt={t_turn.max_tilt_deg:.1f}°",
        ))
        grid_clips.append(f_turn)
        grid_labels.append("Turn in Place")

        # 3. Look around + lip-sync (mouth="robot")
        t_look, f_look = _render_one(
            args.walk_onnx,
            [
                CommandSegment(4.5, twist=(0.0, 0.0, 0.0), head_yaw_amp=1.2, head_pitch_amp=0.25, mouth_talk_amp=0.30, label="Head scan + robot-owned mouth"),
            ],
            cam=cam_close, assets_dir=args.assets_dir,
        )
        save_gif(
            annotate_clip(f_look, title="Head Scan & Lip-Sync", frame_labels=t_look.frame_labels),
            out / "walk_look_around.gif",
            fps=args.fps,
            input_fps=t_look.actual_fps,
        )
        metrics["walk_look_around"] = t_look.to_dict()
        entries.append(GalleryEntry(
            "Head Scan & Lip-Sync", "walk_look_around.gif",
            "Wide head-yaw sweep while keeping balance and robot-owned beak motion (mouth='robot').",
            category="M1 · Core Mobility",
            metrics_line=f"survived={t_look.survived} · max_|yaw|={t_look.max_abs_head_yaw_rad:.2f} rad",
        ))
        grid_clips.append(f_look)
        grid_labels.append("Head Scan")

        # 4. Push recovery
        t_push, f_push = _render_one(
            args.walk_onnx,
            [
                CommandSegment(1.0, twist=(0.0, 0.0, 0.0), label="Stand"),
                CommandSegment(2.0, twist=(0.0, 0.0, 0.0), push_xy=(0.25, 0.15), push_at_s=0.3, label="Push (+0.25, +0.15) m/s"),
                CommandSegment(2.0, twist=(0.0, 0.0, 0.0), push_xy=(-0.22, -0.15), push_at_s=0.3, label="Push (-0.22, -0.15) m/s"),
            ],
            cam=cam_walk, assets_dir=args.assets_dir,
        )
        save_gif(
            annotate_clip(f_push, title="Push Recovery", frame_labels=t_push.frame_labels),
            out / "walk_push_recovery.gif",
            fps=args.fps,
            input_fps=t_push.actual_fps,
        )
        metrics["walk_push_recovery"] = t_push.to_dict()
        entries.append(GalleryEntry(
            "Push Recovery", "walk_push_recovery.gif",
            "Reactive balance recovery under two lateral/sagittal velocity impulses.",
            category="M1 · Core Mobility",
            metrics_line=f"survived={t_push.survived} · max_tilt={t_push.max_tilt_deg:.1f}°",
        ))
        grid_clips.append(f_push)
        grid_labels.append("Push Recovery")

    if args.bow_onnx:
        t_bow, f_bow = _render_one(
            args.bow_onnx,
            default_bow_script(hold_s=2.6, unwind_s=1.5),
            cam=cam_close, assets_dir=args.assets_dir,
        )
        ann_bow = annotate_clip(f_bow, title="Greeting Bow", frame_labels=t_bow.frame_labels)
        save_gif(ann_bow, out / "greeting_bow.gif", fps=args.fps, input_fps=t_bow.actual_fps)
        save_mp4(ann_bow, out / "greeting_bow_replay.mp4", fps=args.fps, input_fps=t_bow.actual_fps)
        save_contact_sheet(f_bow, out / "greeting_bow_sheet.png", title="Greeting Bow Keyframes")
        metrics["greeting_bow"] = t_bow.to_dict()
        entries.append(GalleryEntry(
            "Greeting Bow + Head Tilt", "greeting_bow.gif",
            "Perpetual held-pose skill (twist=[1,0,0] hold, 1.5 s unwind at [0,0,0]).",
            category="M2 · Skill Bank",
            metrics_line=f"survived={t_bow.survived} · max_pitch={t_bow.max_trunk_pitch_rad:.2f} rad · min_mouth_z={t_bow.min_mouth_z*100:.1f} cm",
        ))
        grid_clips.append(f_bow)
        grid_labels.append("Greeting Bow")

    if args.walk_onnx and args.bow_onnx:
        t_hs, f_hs = _render_one(
            {"walk": args.walk_onnx, "greeting_bow": args.bow_onnx},
            default_hotswap_script(),
            cam=cam_walk, assets_dir=args.assets_dir,
        )
        save_gif(
            annotate_clip(f_hs, title="Skill Hot-Swap", frame_labels=t_hs.frame_labels),
            out / "hotswap_walk_bow.gif",
            fps=args.fps,
            input_fps=t_hs.actual_fps,
        )
        save_contact_sheet(f_hs, out / "hotswap_sheet.png", title="Hot-Swap: Walk → Bow → Walk")
        metrics["hotswap_walk_bow"] = t_hs.to_dict()
        entries.append(GalleryEntry(
            "Multi-Policy Hot-Swap (Walk → Bow → Walk)", "hotswap_walk_bow.gif",
            "Live 50 Hz ONNX session swap: approach, stop, bow & hold, unwind, and resume walking.",
            category="M2 · Skill Bank",
            metrics_line=f"survived={t_hs.survived} · switches={t_hs.policy_switches} · max_tilt={t_hs.max_tilt_deg:.1f}°",
        ))
        grid_clips.append(f_hs)
        grid_labels.append("Walk → Bow → Walk")

    for item in args.trick:
        label, path = _parse_kv(item)
        slug = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in label.lower())
        t_tr, f_tr = _render_one(
            path,
            [
                CommandSegment(0.8, twist=(0.0, 0.0, 0.0), label="Stand"),
                CommandSegment(2.6, twist=(1.0, 0.0, 0.0), label=f"{label} (hold)"),
                CommandSegment(1.4, twist=(0.0, 0.0, 0.0), label="Unwind -> Stand"),
            ],
            cam=cam_close, assets_dir=args.assets_dir,
        )
        fname = f"trick_{slug}.gif"
        save_gif(
            annotate_clip(f_tr, title=label, frame_labels=t_tr.frame_labels),
            out / fname,
            fps=args.fps,
            input_fps=t_tr.actual_fps,
        )
        metrics[f"trick_{slug}"] = t_tr.to_dict()
        entries.append(GalleryEntry(
            f"Trick: {label}", fname,
            "Declarative Trick Factory candidate evaluated in full-mesh CPU MuJoCo.",
            category="M3 · Skill Factory",
            metrics_line=f"survived={t_tr.survived} · max_tilt={t_tr.max_tilt_deg:.1f}° · peak_|az|={t_tr.peak_abs_az_mps2:.1f} m/s²",
        ))
        if len(grid_clips) < 6:
            grid_clips.append(f_tr)
            grid_labels.append(label)

    # 3-panel training progression reels.
    if args.walk_milestones:
        p_clips, p_labels = [], []
        for item in args.walk_milestones:
            lbl, path = _parse_kv(item)
            _, fr = _render_one(
                path,
                [CommandSegment(0.5, twist=(0.0, 0.0, 0.0)), CommandSegment(3.0, twist=(0.20, 0.0, 0.0))],
                cam=cam_tile, assets_dir=args.assets_dir,
            )
            p_clips.append(fr)
            p_labels.append(lbl)
        reel = compose_progression_reel(p_clips, p_labels, title="Walk Training Progression · TPU v7x (TorchTPU)")
        save_gif(reel, out / "walk_progression.gif", fps=args.fps, input_fps=cam_tile.actual_fps())
        save_contact_sheet(reel, out / "walk_progression_sheet.png", num_samples=3, cols=1, tile_size=(960, 290))
        entries.insert(0, GalleryEntry(
            "Walk Training Progression", "walk_progression.gif",
            "Side-by-side milestone checkpoints trained on 8-core TPU v7x DDP.",
            category="Progression Reel",
            metrics_line=" | ".join(p_labels),
        ))

    if args.bow_milestones:
        p_clips, p_labels = [], []
        for item in args.bow_milestones:
            lbl, path = _parse_kv(item)
            _, fr = _render_one(
                path,
                default_bow_script(hold_s=2.0, unwind_s=1.0),
                cam=cam_tile, assets_dir=args.assets_dir,
            )
            p_clips.append(fr)
            p_labels.append(lbl)
        reel = compose_progression_reel(p_clips, p_labels, title="Greeting Bow Progression · TPU v7x (TorchTPU)")
        save_gif(reel, out / "bow_progression.gif", fps=args.fps, input_fps=cam_tile.actual_fps())
        entries.insert(0, GalleryEntry(
            "Greeting Bow Training Progression", "bow_progression.gif",
            "Side-by-side milestone checkpoints from initial random policy to balanced held bow.",
            category="Progression Reel",
            metrics_line=" | ".join(p_labels),
        ))

    # Synchronized 2x2 or 2x3 multi-skill flock grid.
    if len(grid_clips) >= 2:
        chosen_clips = grid_clips[:6]
        chosen_labels = grid_labels[:6]
        cols = 3 if len(chosen_clips) > 4 else 2
        rows = 2 if len(chosen_clips) > 2 else 1
        grid = compose_grid(
            chosen_clips,
            chosen_labels,
            rows=rows,
            cols=cols,
            tile_size=(320, 240),
            title="Microduck Skill Flock · Cloud TPU v7x + TorchTPU (Full-Mesh MuJoCo)",
        )
        save_gif(grid, out / "skill_flock_grid.gif", fps=15, input_fps=cam_walk.actual_fps())
        save_contact_sheet(grid, out / "skill_flock_grid_sheet.png", num_samples=2, cols=1, tile_size=(cols * 320, rows * 240 + 36))
        entries.insert(0, GalleryEntry(
            f"Multi-Skill Flock Grid ({rows}×{cols})", "skill_flock_grid.gif",
            "Synchronized showcase of trained Microduck behaviors in full-mesh CPU MuJoCo.",
            category="Hero Grid",
            metrics_line=f"{len(chosen_clips)} clips",
        ))

    write_gallery_index(out, entries)
    (out / "showcase_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[showcase] wrote {len(entries)} gallery entries -> {out}", flush=True)
    return {"out_dir": str(out), "entries": [e.filename for e in entries]}


if __name__ == "__main__":
    main()
