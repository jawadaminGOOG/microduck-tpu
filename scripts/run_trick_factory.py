"""CLI for the Slice 5 sandboxed DrEureka-style Trick Factory.

Subcommands:
  sweep      Run up to 8x1 concurrent single-core TPU v7x (or CPU) training runs
             from built-in seed specs, a directory of TrickSpec JSONs, or mutated
             variants of a base spec.
  evaluate   Run the full-mesh ``scene_allcollisions.xml`` safety gate, render
             preview GIF / MP4 / contact sheet, score each candidate, and write
             ``candidate_report.json`` (status = ``pending_human_review``).
  approve    Record mandatory human video-review approval for a candidate.
  promote    Copy an approved, SHA-verified candidate into a skill-bank directory.
  dump-seeds Write the 8 built-in seed TrickSpec JSONs to a directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from microduck_tpu.factory.approval import (
    approve_candidate,
    promote_candidate,
    write_candidate_report,
)
from microduck_tpu.factory.proposer import built_in_seed_specs, mutate_trick_spec
from microduck_tpu.factory.runner import run_parallel_sweep
from microduck_tpu.factory.schema import TrickSpec, load_trick_spec, save_trick_spec


def _parse_core_ids(raw: str) -> list[int] | None:
    if not raw or not raw.strip():
        return None
    parts = [tok.strip() for tok in raw.split(",")]
    if any(not tok for tok in parts):
        raise ValueError(f"Invalid --core-ids {raw!r}: empty entry in comma-separated list.")
    try:
        return [int(tok) for tok in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid --core-ids {raw!r}: expected comma-separated integers.") from exc


def _load_penalty_metrics(metrics_path: Path) -> dict[str, float]:
    """Extract ``penalty/*`` entries from a candidate's ``metrics.json`` (worst/max per key)."""
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse {metrics_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {metrics_path}, got {type(data).__name__}.")  # noqa: TRY004

    sources: list[dict[str, Any]] = [data]
    for key in ("summary", "metrics"):
        sub = data.get(key)
        if isinstance(sub, dict):
            sources.append(sub)
    hist = data.get("history")
    if isinstance(hist, list):
        sources.extend(item for item in hist if isinstance(item, dict))

    penalties: dict[str, float] = {}
    for src in sources:
        for k, v in src.items():
            if not (isinstance(k, str) and k.startswith("penalty/")):
                continue
            if isinstance(v, bool):
                fv = float("nan")
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError, OverflowError):
                    fv = float("nan")
            prev = penalties.get(k)
            if prev is None or not math.isfinite(fv) or (math.isfinite(prev) and fv > prev):
                penalties[k] = fv
    return penalties


def _describe_sweep_grid(in_root: Path, num_clips: int) -> tuple[str, str]:
    label = f"{num_clips}-Candidate Sweep"
    caption = f"{num_clips} candidate(s) evaluated and filtered on full-mesh scene_allcollisions.xml."
    summary_p = in_root / "sweep_summary.json"
    if not summary_p.is_file():
        return label, caption
    try:
        meta = json.loads(summary_p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return label, caption
    if not isinstance(meta, dict):
        return label, caption
    device = meta.get("device")
    raw_results = meta.get("results")
    cores = (
        {
            r["core_id"]
            for r in raw_results
            if isinstance(r, dict)
            and isinstance(r.get("core_id"), int)
            and not isinstance(r.get("core_id"), bool)
        }
        if isinstance(raw_results, list)
        else set()
    )
    if device == "tpu" and cores:
        return (
            f"{num_clips}-Candidate TPU Sweep ({len(cores)}×1)",
            (
                f"{num_clips} candidate(s) from a {len(cores)}-core TPU sweep "
                "filtered on full-mesh scene_allcollisions.xml."
            ),
        )
    if device == "cpu":
        return (
            f"{num_clips}-Candidate CPU Sweep",
            (
                f"{num_clips} candidate(s) from a CPU sweep "
                "filtered on full-mesh scene_allcollisions.xml."
            ),
        )
    return label, caption


def _cmd_sweep(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_candidates < 1:
        raise ValueError(f"--num-candidates must be >= 1, got {args.num_candidates}.")
    core_ids = _parse_core_ids(args.core_ids)

    specs: list[TrickSpec] = []
    if args.specs_dir:
        sdir = Path(args.specs_dir)
        if not sdir.is_dir():
            raise FileNotFoundError(f"--specs-dir does not exist or is not a directory: {sdir}")
        spec_files = sorted(sdir.glob("*.json"))
        if not spec_files:
            raise ValueError(f"--specs-dir contains no *.json TrickSpec files: {sdir}")
        for p in spec_files:
            specs.append(load_trick_spec(p))
    elif args.mutate_from:
        base = load_trick_spec(args.mutate_from)
        specs = [base] + [
            mutate_trick_spec(base, name=f"{base.name}-v{i}", seed=args.seed + i)
            for i in range(1, args.num_candidates)
        ]
    else:
        specs = built_in_seed_specs()[: args.num_candidates]

    results = run_parallel_sweep(
        specs,
        work_dir=args.work_dir,
        export_root=args.export_root,
        device=args.device,
        num_cores=args.num_cores,
        core_ids=core_ids,
        num_envs=args.num_envs,
        max_iters=args.max_iters,
        episode_length=args.episode_length,
        jax_precision=args.jax_precision,
        mjx_jacobian=args.mjx_jacobian,
        timeout_s=args.timeout_s,
        max_wall_s=args.max_wall_s,
        log_every=args.log_every,
        export_every_iters=args.export_every_iters,
        init_from_ckpt=args.init_from_ckpt,
        init_noise_std=args.init_noise_std,
        seed_base=args.seed,
        assets_dir=args.assets_dir,
    )
    summary = {
        "device": args.device,
        "core_ids": sorted(core_ids) if core_ids is not None else list(range(args.num_cores)),
        "num_candidates": len(specs),
        "succeeded": sum(1 for r in results if r.returncode == 0 and not r.timed_out),
        "timed_out": sum(1 for r in results if r.timed_out),
        "results": [r.to_dict() for r in results],
    }
    from microduck_tpu.rl.checkpoint import write_bytes_atomic

    # Also upload/write each validated spec alongside its export bundle for provenance.
    for sp in specs:
        write_bytes_atomic(
            f"{args.export_root.rstrip('/')}/{sp.name}/trick_spec.json",
            (json.dumps(sp.to_dict(), indent=2) + "\n").encode("utf-8"),
        )
    write_bytes_atomic(
        f"{args.export_root.rstrip('/')}/sweep_summary.json",
        (json.dumps(summary, indent=2) + "\n").encode("utf-8"),
    )

    print("FACTORY_SWEEP_JSON=" + json.dumps(summary), flush=True)
    return summary


def _cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.scorer == "gemini" and not args.render:
        raise ValueError("--scorer gemini requires --render to produce a video or contact sheet.")
    if args.render:
        os.environ.setdefault("MUJOCO_GL", "egl")

    from microduck_tpu.eval.showcase import (
        GalleryEntry,
        annotate_clip,
        compose_grid,
        save_contact_sheet,
        save_gif,
        save_mp4,
        write_gallery_index,
    )
    from microduck_tpu.eval.sim2sim import CameraSpec
    from microduck_tpu.factory.safety_filter import run_allcollisions_safety_gate
    from microduck_tpu.factory.scorer import GeminiVLMScorer, KinematicRubricScorer

    in_root = Path(args.candidates_dir)
    out_root = Path(args.out_dir or args.candidates_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    scorer = (
        GeminiVLMScorer(model=args.vlm_model, vertexai=args.vertexai, project=args.gcp_project or None)
        if args.scorer == "gemini"
        else KinematicRubricScorer()
    )
    cam = CameraSpec(width=480, height=360, distance=0.52, elevation=-12.0, azimuth_offset_deg=125.0, fps=20) if args.render else None

    queue_rows: list[dict[str, Any]] = []
    gallery_entries: list[GalleryEntry] = []
    grid_clips: list[list[Any]] = []
    grid_labels: list[str] = []

    seen_names: set[str] = set()
    for cdir in sorted(p for p in in_root.iterdir() if p.is_dir()):
        onnx_p = cdir / "policy.onnx"
        man_p = cdir / "manifest.json"
        spec_p = cdir / "trick_spec.json"
        missing = [p.name for p in (onnx_p, man_p, spec_p) if not p.is_file()]
        if missing:
            print(
                f"[factory:eval] WARNING: skipping incomplete candidate dir {cdir.name!r} "
                f"(missing: {', '.join(missing)})",
                file=sys.stderr,
                flush=True,
            )
            continue
        spec = load_trick_spec(spec_p)
        if spec.name in seen_names:
            raise ValueError(f"Duplicate spec.name {spec.name!r} in {in_root} (at {cdir}).")
        seen_names.add(spec.name)
        metrics_p = cdir / "metrics.json"
        logged_metrics = _load_penalty_metrics(metrics_p) if metrics_p.is_file() else None
        verdict, tel, frames = run_allcollisions_safety_gate(
            onnx_p,
            hold_s=2.4,
            unwind_s=spec.unwind_s,
            assets_dir=args.assets_dir,
            logged_metrics=logged_metrics,
            camera=cam,
            seed=args.seed,
        )
        dst = out_root / spec.name
        dst.mkdir(parents=True, exist_ok=True)
        gif_p = mp4_p = sheet_p = ""
        if frames:
            badge = "SAFE · REVIEW" if verdict.passed else "SAFETY FAIL"
            ann = annotate_clip(frames, title=spec.name, frame_labels=tel.frame_labels, badge=badge)
            gif_file = save_gif(ann, dst / "preview.gif", fps=18, max_width=440)
            mp4_file = save_mp4(ann, dst / "replay.mp4", fps=20)
            sheet_file = save_contact_sheet(ann, dst / "contact_sheet.png", num_samples=6, cols=3, title=spec.name)
            gif_p, mp4_p, sheet_p = str(gif_file), str(mp4_file), str(sheet_file)
            grid_clips.append(frames)
            grid_labels.append(f"{spec.name} ({'PASS' if verdict.passed else 'FAIL'})")

        score = scorer.score(
            spec,
            tel,
            verdict,
            contact_sheet_path=Path(sheet_p) if sheet_p else None,
            video_path=Path(mp4_p) if mp4_p else None,
        )
        report_p = write_candidate_report(
            dst,
            candidate_id=spec.name,
            spec_dict=spec.to_dict(),
            spec_sha256=spec.sha256(),
            onnx_path=onnx_p,
            manifest_path=man_p,
            safety=verdict.to_dict(),
            score=score.to_dict(),
            telemetry=tel.to_dict(),
            preview_gif=gif_p,
            replay_mp4=mp4_p,
            contact_sheet=sheet_p,
        )
        row = {
            "candidate_id": spec.name,
            "status": "pending_human_review" if verdict.passed else "rejected_safety",
            "safety_passed": verdict.passed,
            "safety_reasons": verdict.reasons,
            "score_0_100": score.score_0_100,
            "scorer": score.scorer,
            "servo_floor_contacts": tel.servo_floor_contacts,
            "peak_abs_az_mps2": round(tel.peak_abs_az_mps2, 2),
            "report": str(report_p),
        }
        queue_rows.append(row)
        if gif_p:
            gallery_entries.append(
                GalleryEntry(
                    title=f"{spec.name} — {score.score_0_100:.1f}/100",
                    filename=f"{spec.name}/preview.gif",
                    caption=spec.description,
                    category=row["status"],
                    metrics_line=(
                        f"servo_hits={tel.servo_floor_contacts} · peak_|az|={tel.peak_abs_az_mps2:.1f} m/s² "
                        f"· tilt={tel.max_tilt_deg:.1f}° · {score.scorer}"
                    ),
                )
            )
        print(
            f"[factory:eval] {spec.name:16s} status={row['status']:20s} "
            f"score={score.score_0_100:5.1f} servo_hits={tel.servo_floor_contacts} "
            f"peak_|az|={tel.peak_abs_az_mps2:5.1f} reasons={verdict.reasons}",
            flush=True,
        )

    queue_rows.sort(key=lambda r: (r["safety_passed"], r["score_0_100"]), reverse=True)
    if len(grid_clips) >= 2:
        cols = 4 if len(grid_clips) >= 7 else (3 if len(grid_clips) >= 5 else 2)
        rows = (len(grid_clips) + cols - 1) // cols
        sweep_label, sweep_caption = _describe_sweep_grid(in_root, len(grid_clips))
        grid = compose_grid(
            grid_clips, grid_labels, rows=rows, cols=cols, tile_size=(280, 210),
            title=f"Slice 5 Trick Factory · {sweep_label} (allcollisions)",
        )
        save_gif(grid, out_root / "factory_sweep_grid.gif", fps=14)
        save_contact_sheet(grid, out_root / "factory_sweep_sheet.png", num_samples=2, cols=1, tile_size=(cols * 280, rows * 210 + 36))
        gallery_entries.insert(0, GalleryEntry(
            f"Trick Factory {sweep_label}",
            "factory_sweep_grid.gif",
            sweep_caption,
            category=sweep_label,
            metrics_line=f"{sum(1 for r in queue_rows if r['safety_passed'])}/{len(queue_rows)} passed safety (pending human review)",
        ))
    if gallery_entries:
        write_gallery_index(out_root, gallery_entries, title="Microduck Trick Factory — Human Review Queue")

    summary = {
        "total": len(queue_rows),
        "pending_human_review": sum(1 for r in queue_rows if r["status"] == "pending_human_review"),
        "rejected_safety": sum(1 for r in queue_rows if r["status"] == "rejected_safety"),
        "candidates": queue_rows,
    }
    (out_root / "review_queue.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("FACTORY_EVAL_JSON=" + json.dumps(summary), flush=True)
    return summary


def main(argv: list[str] | None = None) -> Any:
    p = argparse.ArgumentParser(description="Sandboxed Microduck Trick Factory CLI.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sw = sub.add_parser("sweep", help="Run parallel 1-core training sweep.")
    sw.add_argument("--work-dir", default="/tmp/trick_factory_work")
    sw.add_argument("--export-root", required=True, help="Local dir or gs:// URI.")
    spec_src = sw.add_mutually_exclusive_group()
    spec_src.add_argument("--specs-dir", default="")
    spec_src.add_argument("--mutate-from", default="")
    sw.add_argument("--num-candidates", type=int, default=8)
    sw.add_argument("--num-cores", type=int, default=8)
    sw.add_argument(
        "--core-ids",
        default="",
        help="Optional comma-separated core IDs (e.g. '0,2,4,6' for 1-per-chip 4x1 sweeps).",
    )
    sw.add_argument("--device", choices=["tpu", "cpu"], default="tpu")
    sw.add_argument("--num-envs", type=int, default=512)
    sw.add_argument("--max-iters", type=int, default=600)
    sw.add_argument("--episode-length", type=int, default=500)
    sw.add_argument("--jax-precision", choices=["default", "high", "highest"], default="highest")
    sw.add_argument("--mjx-jacobian", choices=["sparse", "dense", "auto"], default="sparse")
    sw.add_argument("--timeout-s", type=float, default=1800.0)
    sw.add_argument("--max-wall-s", type=float, default=0.0)
    sw.add_argument("--log-every", type=int, default=50)
    sw.add_argument("--export-every-iters", type=int, default=0)
    sw.add_argument("--init-from-ckpt", default="")
    sw.add_argument("--init-noise-std", type=float, default=None)
    sw.add_argument("--seed", type=int, default=100)
    sw.add_argument("--assets-dir", default=None)

    ev = sub.add_parser("evaluate", help="Run allcollisions safety gate, render, and score.")
    ev.add_argument("--candidates-dir", required=True)
    ev.add_argument("--out-dir", default="")
    ev.add_argument("--assets-dir", default=None)
    ev.add_argument("--render", action="store_true")
    ev.add_argument("--scorer", choices=["kinematic", "gemini"], default="kinematic")
    ev.add_argument("--vlm-model", default="gemini-2.5-flash")
    ev.add_argument("--vertexai", action="store_true")
    ev.add_argument("--gcp-project", default="")
    ev.add_argument("--seed", type=int, default=0)

    ap = sub.add_parser("approve", help="Approve a candidate after watching its rollout video.")
    ap.add_argument("--report", required=True)
    ap.add_argument("--reviewer", required=True)
    ap.add_argument("--watched-video", action="store_true")
    ap.add_argument("--notes", default="")

    pr = sub.add_parser("promote", help="Promote an approved candidate into the skill bank.")
    pr.add_argument("--report", required=True)
    pr.add_argument("--skill-bank", required=True)

    du = sub.add_parser("dump-seeds", help="Write built-in 8 seed TrickSpec JSONs to a directory.")
    du.add_argument("--out-dir", required=True)

    args = p.parse_args(argv)
    if args.cmd == "sweep":
        return _cmd_sweep(args)
    if args.cmd == "evaluate":
        return _cmd_evaluate(args)
    if args.cmd == "approve":
        res = approve_candidate(args.report, reviewer=args.reviewer, watched_video=args.watched_video, notes=args.notes)
        print(json.dumps(res["approval"], indent=2))
        return res
    if args.cmd == "promote":
        dst = promote_candidate(args.report, args.skill_bank)
        print(f"[factory] promoted -> {dst}")
        return dst
    if args.cmd == "dump-seeds":
        out = Path(args.out_dir)
        for sp in built_in_seed_specs():
            save_trick_spec(sp, out / f"{sp.name}.json")
        print(f"[factory] dumped {len(built_in_seed_specs())} specs -> {out}")
        return out
    raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
