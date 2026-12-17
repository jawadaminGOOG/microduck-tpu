"""Collect physics-only 50 Hz Microduck VLA rollout archives on CPU in parallel.

Example:
  python3 scripts/collect_vla_rollouts.py \
    --walk-onnx runs/walk/policy.onnx --bow-onnx runs/bow/policy.onnx \
    --num-episodes 200 --workers 16 --out runs/vla_raw/ball_v1
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import atexit
import concurrent.futures
import json
import multiprocessing
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from microduck_tpu.relay.sim_daemon import BamDuckBodyServer
from microduck_tpu.vla.collector import collect_ball_episode
from microduck_tpu.vla.scene import (
    apply_scene_spec,
    sample_ball_approach_scene,
    swap_scene_target,
)

_WORKER_BODY: BamDuckBodyServer | None = None


def _close_worker() -> None:
    global _WORKER_BODY
    if _WORKER_BODY is not None:
        _WORKER_BODY.close()
        _WORKER_BODY = None


def _init_worker(assets_dir: str | None, num_balls: int) -> None:
    global _WORKER_BODY
    tmpl = sample_ball_approach_scene(0, num_balls=num_balls, randomize_visuals=False)
    _WORKER_BODY = BamDuckBodyServer(
        variant="groundcontact",
        assets_dir=assets_dir,
        seed=0,
        spec_hook=lambda sp: apply_scene_spec(sp, tmpl),
    )
    atexit.register(_close_worker)


def _run_one(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        seed,
        walk_onnx,
        bow_onnx,
        num_balls,
        dist_range,
        yaw_deg,
        min_sep,
        bow_prob,
        paired_cf,
        max_steps,
        stop_radius_m,
        success_radius_m,
        randomize_visuals,
        out_dir,
        keep_failed,
    ) = args
    base_scene = sample_ball_approach_scene(
        seed,
        num_balls=num_balls,
        dist_range_m=dist_range,
        yaw_range_deg=(-yaw_deg, yaw_deg),
        min_separation_m=min_sep,
        randomize_visuals=randomize_visuals,
        follow_up_bow_prob=bow_prob if bow_onnx else 0.0,
    )
    variants = [(f"ep_{seed:06d}.npz", base_scene, 0)]
    if paired_cf and len(base_scene.props) >= 2:
        orig_c = str(base_scene.metadata.get("target_color", ""))
        alts = [p.color_name for p in base_scene.props if p.color_name != orig_c]
        if alts:
            alt_c = alts[seed % len(alts)]
            variants.append((f"ep_{seed:06d}_cf.npz", swap_scene_target(base_scene, alt_c), 100_000))

    out_recs: list[dict[str, Any]] = []
    for fname, scene, s_off in variants:
        arch = collect_ball_episode(
            scene,
            walk_onnx=walk_onnx,
            bow_onnx=bow_onnx,
            max_steps=max_steps,
            stop_radius_m=stop_radius_m,
            success_radius_m=success_radius_m,
            seed_offset=s_off,
            reusable_body=_WORKER_BODY,
        )
        saved = False
        if arch.metrics.success or keep_failed:
            arch.save(Path(out_dir) / fname)
            saved = True
        rec = asdict(arch.metrics)
        rec["saved"] = saved
        rec["file"] = fname
        out_recs.append(rec)
    return out_recs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--walk-onnx", required=True)
    p.add_argument("--bow-onnx", default=None)
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--num-episodes", type=int, default=200)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--num-balls", type=int, default=3)
    p.add_argument("--dist-min", type=float, default=0.55)
    p.add_argument("--dist-max", type=float, default=1.30)
    p.add_argument("--yaw-deg", type=float, default=22.0)
    p.add_argument("--min-sep", type=float, default=0.22)
    p.add_argument("--bow-prob", type=float, default=0.25)
    p.add_argument(
        "--paired-counterfactuals",
        action="store_true",
        help="Collect a second episode per scene with an alternate target color (2x episodes).",
    )
    p.add_argument("--max-steps", type=int, default=700)
    p.add_argument("--stop-radius-m", type=float, default=0.26)
    p.add_argument("--success-radius-m", type=float, default=0.30)
    p.add_argument("--no-randomize-visuals", action="store_true")
    p.add_argument("--keep-failed", action="store_true")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    jobs = [
        (
            args.seed_start + i,
            args.walk_onnx,
            args.bow_onnx,
            args.num_balls,
            (args.dist_min, args.dist_max),
            args.yaw_deg,
            args.min_sep,
            args.bow_prob,
            args.paired_counterfactuals,
            args.max_steps,
            args.stop_radius_m,
            args.success_radius_m,
            not args.no_randomize_visuals,
            str(out_dir),
            args.keep_failed,
        )
        for i in range(args.num_episodes)
    ]

    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        _init_worker(args.assets_dir, args.num_balls)
        try:
            for idx, j in enumerate(jobs, 1):
                results.extend(_run_one(j))
                if idx % max(1, args.num_episodes // 10) == 0 or idx == args.num_episodes:
                    ok = sum(r["success"] for r in results)
                    print(
                        f"[{idx}/{args.num_episodes} seeds] success={ok}/{len(results)} "
                        f"({100 * ok / max(len(results), 1):.1f}%)",
                        flush=True,
                    )
        finally:
            _close_worker()
    else:
        methods = multiprocessing.get_all_start_methods()
        mp_ctx = multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp_ctx,
            initializer=_init_worker,
            initargs=(args.assets_dir, args.num_balls),
        ) as ex:
            for idx, recs in enumerate(ex.map(_run_one, jobs), 1):
                results.extend(recs)
                if idx % max(1, args.num_episodes // 10) == 0 or idx == args.num_episodes:
                    ok = sum(r["success"] for r in results)
                    print(
                        f"[{idx}/{args.num_episodes} seeds] success={ok}/{len(results)} "
                        f"({100 * ok / max(len(results), 1):.1f}%)",
                        flush=True,
                    )

    dt = time.monotonic() - t0
    ok_n = sum(r["success"] for r in results)
    saved_n = sum(r["saved"] for r in results)
    falls = sum(r["fallen"] for r in results)
    bows = sum(1 for r in results if r["triggered_skill"] == "greeting-bow")
    total_steps = sum(r["n_steps"] for r in results)
    summary = {
        "num_seeds": args.num_episodes,
        "paired_counterfactuals": bool(args.paired_counterfactuals),
        "num_requested": len(results),
        "num_success": ok_n,
        "num_saved": saved_n,
        "num_fallen": falls,
        "num_bow_triggered": bows,
        "total_sim_steps": total_steps,
        "wall_s": round(dt, 2),
        "steps_per_s": round(total_steps / max(dt, 1e-6), 1),
        "episodes": results,
    }
    (out_dir / "collection_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(
        f"Done in {dt:.1f}s: success={ok_n}/{len(results)} saved={saved_n} "
        f"falls={falls} bows={bows} steps={total_steps} ({summary['steps_per_s']} steps/s)"
    )


if __name__ == "__main__":
    main()
