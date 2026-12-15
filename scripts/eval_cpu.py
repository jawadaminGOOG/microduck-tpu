"""CLI for headless full-mesh CPU MuJoCo sim-to-sim validation and manifest checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run headless CPU MuJoCo sim-to-sim gate on exported ONNX.")
    p.add_argument("--mode", choices=["walk", "bow", "hotswap"], required=True)
    p.add_argument("--onnx", type=str, required=True, help="Primary policy.onnx (walk or bow).")
    p.add_argument("--bow-onnx", type=str, default="", help="Secondary greeting-bow policy.onnx for hotswap.")
    p.add_argument("--manifest", type=str, default="", help="Optional manifest.json to validate.")
    p.add_argument(
        "--variant",
        default="groundcontact",
        choices=["groundcontact", "walk", "walk_backlash", "allcollisions", "allcollisions_backlash"],
    )
    p.add_argument("--collision-mode", default="mesh", choices=["mesh", "primitive"])
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--microduck-rl-dir", default="", help="Optional local microduck_rl checkout for upstream checks.")
    p.add_argument("--use-upstream-bam", action="store_true", help="Delegate stepping to bam.mujoco.MujocoController.")
    p.add_argument("--vin", type=float, default=7.5)
    p.add_argument("--vin-drop-gain", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render-gif", default="", help="Optional output GIF path.")
    p.add_argument("--render-mp4", default="", help="Optional output MP4 path (e.g. replay.mp4).")
    p.add_argument("--contact-sheet", default="", help="Optional PNG keyframe contact sheet path.")
    p.add_argument("--title", default="", help="Optional HUD title on rendered media.")
    p.add_argument("--out-json", default="", help="Optional JSON report path.")
    p.add_argument("--fail-on-fall", action="store_true", help="Exit non-zero if the rollout falls or produces NaN.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    want_render = bool(args.render_gif or args.render_mp4 or args.contact_sheet)
    # Must be set BEFORE importing mujoco (via sim2sim), which selects its GL backend at import time.
    if want_render and sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")

    from microduck_tpu.eval.showcase import (
        annotate_clip,
        save_contact_sheet,
        save_gif,
        save_mp4,
    )
    from microduck_tpu.eval.sim2sim import (
        CameraSpec,
        default_bow_script,
        default_hotswap_script,
        default_walk_script,
        run_sim2sim,
        run_upstream_policy_inference_smoke,
        validate_against_upstream_manifest,
    )

    if args.mode == "walk":
        policies: Any = args.onnx
        segments = default_walk_script()
        title = args.title or "Microduck Walk (65→15)"
        cam = CameraSpec(width=640, height=480, distance=0.68, elevation=-16.0, azimuth_offset_deg=135.0, fps=25)
    elif args.mode == "bow":
        policies = args.onnx
        segments = default_bow_script()
        title = args.title or "Greeting Bow + Head Tilt"
        cam = CameraSpec(width=640, height=480, distance=0.52, elevation=-12.0, azimuth_offset_deg=125.0, fps=25)
    else:
        if not args.bow_onnx:
            raise ValueError("--mode hotswap requires --bow-onnx.")
        policies = {"walk": args.onnx, "greeting_bow": args.bow_onnx}
        segments = default_hotswap_script()
        title = args.title or "Hot-Swap: Walk → Bow → Walk"
        cam = CameraSpec(width=640, height=480, distance=0.64, elevation=-15.0, azimuth_offset_deg=130.0, fps=25)

    # Validate manifest eagerly (and fail loudly if mjlab_microduck is missing).
    upstream_manifest = None
    if args.manifest:
        upstream_manifest = validate_against_upstream_manifest(
            args.onnx,
            args.manifest,
            microduck_rl_dir=args.microduck_rl_dir or None,
        )

    telemetry, frames = run_sim2sim(
        policies,
        segments,
        variant=args.variant,
        collision_mode=args.collision_mode,
        assets_dir=args.assets_dir,
        vin=args.vin,
        vin_drop_gain=args.vin_drop_gain,
        seed=args.seed,
        use_upstream_bam=args.use_upstream_bam,
        camera=cam if want_render else None,
    )

    report: dict[str, Any] = {"mode": args.mode, "telemetry": telemetry.to_dict()}
    if upstream_manifest is not None:
        report["upstream_manifest"] = upstream_manifest

    if args.microduck_rl_dir and args.mode in ("walk", "bow"):
        twist = (0.15, 0.0, 0.0) if args.mode == "walk" else (1.0, 0.0, 0.0)
        report["upstream_policy_inference"] = run_upstream_policy_inference_smoke(
            args.onnx, microduck_rl_dir=args.microduck_rl_dir, steps=150, twist=twist, seed=args.seed
        )

    if want_render and frames:
        in_fps = telemetry.actual_fps if telemetry.actual_fps is not None else float(cam.fps)
        annotated = annotate_clip(frames, title=title, frame_labels=telemetry.frame_labels)
        if args.render_mp4:
            save_mp4(annotated, args.render_mp4, fps=in_fps, input_fps=in_fps)
        if args.render_gif:
            save_gif(annotated, args.render_gif, fps=20, input_fps=in_fps, max_width=560)
        if args.contact_sheet:
            save_contact_sheet(annotated, args.contact_sheet, num_samples=6, cols=3, title=title)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    print("EVAL_RESULT_JSON=" + json.dumps(report), flush=True)
    if args.fail_on_fall and (not telemetry.survived or telemetry.has_nan):
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
