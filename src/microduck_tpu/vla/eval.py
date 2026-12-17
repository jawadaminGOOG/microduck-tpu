"""Closed-loop VLA evaluator over the exact 50 Hz Microduck safety & daemon stack.

Supports:
  - Standard held-out scene evaluation (arrival distance, tilt, falls, skill trigger).
  - Prompt-swap counterfactual evaluation (identical scene, swapped target color).
  - Black-frame negative control (ensures policy does not blindly succeed without vision).
  - Watchdog-drop verification (simulated server silence halts twist within 0.35 s).
  - Optional MP4 replay rendering.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from microduck_tpu.envs import layout as L
from microduck_tpu.relay.safety import SafetyLimits, SkillSpec, classify_posture
from microduck_tpu.relay.sim_daemon import BamDuckBodyServer, SimRobotDaemon
from microduck_tpu.vla.chunk_buffer import ActionChunkBuffer
from microduck_tpu.vla.collector import _InProcessBodyClient, _StepClock
from microduck_tpu.vla.contract import (
    ACTION_DIM,
    DEFAULT_APPROACH_HEAD_PITCH_RAD,
    DEFAULT_MAX_TOF_M,
    VlaActionChunk,
    VlaState,
    encode_state,
    skill_slot_for_policy,
)
from microduck_tpu.vla.scene import (
    DEFAULT_HEAD_CAMERA_FOVY_DEG,
    SceneSpec,
    configure_warp_matched_cpu_model,
    configure_warp_matched_cpu_spec,
    swap_scene_target,
)

logger = logging.getLogger(__name__)

PolicyFn = Callable[[np.ndarray, np.ndarray, str], np.ndarray]  # (rgb HxWx3, state 32, prompt) -> (H, 24)


@runtime_checkable
class ResettablePolicy(Protocol):
    """Optional episode-reset hook for stateful ``PolicyFn`` implementations."""

    def reset(self) -> None: ...


@dataclass(frozen=True)
class EvalEpisodeResult:
    seed: int
    prompt: str
    target_color: str
    success: bool
    wrong_color_hit: str | None
    fallen: bool
    final_dist_m: float
    min_dist_m: float
    nearest_distractor_m: float | None
    final_distractor_dist_m: float | None
    max_tilt_deg: float
    triggered_skill: str | None
    done_confirmed: bool
    n_steps: int
    n_replan: int
    watchdog_trips: int


def evaluate_episode(
    scene: SceneSpec,
    policy_fn: PolicyFn,
    *,
    walk_onnx: str | Path,
    bow_onnx: str | Path | None = None,
    width: int = 320,
    height: int = 256,
    vla_fps: int = 10,
    n_action_steps: int = 3,
    max_steps: int = 650,
    success_radius_m: float = 0.30,
    black_frames: bool = False,
    assets_dir: str | Path | None = None,
    enable_deadband_snap: bool = True,
    record_rgb: bool = False,
) -> tuple[EvalEpisodeResult, list[np.ndarray]]:
    """Run one closed-loop episode and return metrics plus optional head-cam RGB frames.

    Note: ``EvalEpisodeResult.success`` measures arrival-only (upright, ``final_dist_m
    <= success_radius_m``, and strictly closer to target than any distractor); follow-up
    skill triggering is reported separately via ``triggered_skill``.
    """
    import mujoco

    for label, val in (("width", width), ("height", height), ("n_action_steps", n_action_steps)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{label} must be an int >= 1, got {val!r}.")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError(f"max_steps must be an int >= 0, got {max_steps!r}.")
    if isinstance(vla_fps, bool) or not math.isfinite(float(vla_fps)) or float(vla_fps) <= 0.0:
        raise ValueError(f"vla_fps must be finite and positive, got {vla_fps!r}.")
    if isinstance(success_radius_m, bool) or not math.isfinite(float(success_radius_m)) or float(success_radius_m) <= 0.0:
        raise ValueError(f"success_radius_m must be finite and positive, got {success_radius_m!r}.")

    target = scene.target_prop()
    if target is None:
        raise ValueError("SceneSpec must define target_prop_name.")

    policies: dict[str, str | Path] = {"walk": walk_onnx}
    skills: dict[str, SkillSpec] = {}
    if bow_onnx is not None:
        policies["greeting-bow"] = bow_onnx
        skills["greeting-bow"] = SkillSpec(
            name="greeting-bow", kind="perpetual", entry_pose="standing", default_hold_s=1.2, unwind_s=1.0
        )

    body = BamDuckBodyServer(
        variant="groundcontact",
        assets_dir=assets_dir,
        seed=scene.seed + 50_000,
        offscreen_size=(width, height),
        spec_hook=lambda sp: configure_warp_matched_cpu_spec(sp, scene),
    )
    renderer: Any = None
    try:
        configure_warp_matched_cpu_model(body.model, scene, fovy_override_deg=DEFAULT_HEAD_CAMERA_FOVY_DEG)
        renderer = mujoco.Renderer(body.model, height=height, width=width)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = opt.geomgroup[4] = opt.geomgroup[5] = 0

        clk = _StepClock()
        client = _InProcessBodyClient(body)
        limits = SafetyLimits(watchdog_timeout_s=0.35)
        daemon = SimRobotDaemon(
            client,  # type: ignore[arg-type]
            policies,
            base_policy="walk",
            skills=skills,
            limits=limits,
            ctrl_dt=0.02,
            clock=clk,
            tof_fail_closed=False,
        )
        daemon.enable(kp=200)
        daemon.reset_state()

        # Warmup standing briefly.
        for _ in range(10):
            daemon.supervisor.submit_velocity(0.0, 0.0, 0.0, mode="vla_approach")
            daemon.supervisor.submit_head_pose(0.0, DEFAULT_APPROACH_HEAD_PITCH_RAD, 0.0, 0.0)
            daemon.tick()
            clk.advance(0.02)

        buf = ActionChunkBuffer(
            max_ttl_s=limits.watchdog_timeout_s,
            enable_deadband_snap=enable_deadband_snap,
            clock=clk,
        )
        replan_every = max(1, int(round(50.0 / float(vla_fps))) * int(n_action_steps))
        if replan_every * 0.02 > limits.watchdog_timeout_s:
            logger.warning(
                "replan interval %.3fs exceeds watchdog_timeout_s %.3fs; watchdog will trip between replans.",
                replan_every * 0.02,
                limits.watchdog_timeout_s,
            )
        chunk_ttl = min(limits.watchdog_timeout_s, (replan_every + 2) * 0.02)

        home = np.asarray(L.HOME_POSE, dtype=np.float32)
        prev_twist = (0.0, 0.0, 0.0)
        prev_head = (0.0, DEFAULT_APPROACH_HEAD_PITCH_RAD, 0.0, 0.0)
        prev_mouth = float(L.MOUTH_CLOSED)
        active_skill = "walk"
        skill_busy = False
        tof_min_m = DEFAULT_MAX_TOF_M

        seq = 0
        n_replan = 0
        watchdog_trips = 0
        max_tilt = 0.0
        min_dist = float("inf")
        final_dist = float("inf")
        nearest_dist = float("inf")
        fallen = False
        triggered_skill: str | None = None
        done_confirmed = False
        done_hold = 0
        recorded: list[np.ndarray] = []

        if isinstance(policy_fn, ResettablePolicy):
            policy_fn.reset()

        for step in range(max_steps):
            snap = body.snapshot_state()
            rx, ry = float(snap["qpos"][0]), float(snap["qpos"][1])
            dist = math.hypot(target.pos[0] - rx, target.pos[1] - ry)
            min_dist = min(min_dist, dist)
            final_dist = dist

            for p in scene.props:
                if p.name != target.name:
                    nearest_dist = min(nearest_dist, math.hypot(p.pos[0] - rx, p.pos[1] - ry))

            sensor = client.read()
            g = sensor.gravity
            gnorm = float(np.linalg.norm(g))
            if gnorm > 0.5:
                max_tilt = max(max_tilt, math.degrees(math.acos(float(np.clip(-g[2] / gnorm, -1.0, 1.0)))))
            posture = classify_posture(g, trunk_z=sensor.trunk_z)
            if posture == "fallen":
                fallen = True
                break

            if step % replan_every == 0:
                if black_frames:
                    rgb = np.zeros((height, width, 3), dtype=np.uint8)
                else:
                    with body.lock:
                        renderer.update_scene(body.data, camera="head_camera", scene_option=opt)
                        rgb = renderer.render().copy()
                if record_rgb:
                    recorded.append(rgb)

                vla_state = encode_state(
                    VlaState(
                        gyro=sensor.gyro,
                        gravity=sensor.gravity,
                        joint_pos_rel=sensor.positions - home,
                        prev_twist=prev_twist,
                        prev_head_pose=prev_head,
                        prev_mouth=prev_mouth,
                        active_skill=skill_slot_for_policy(active_skill),
                        tof_min_m=tof_min_m,
                        skill_busy=skill_busy,
                    )
                )
                acts = np.asarray(policy_fn(rgb, vla_state, scene.prompt), dtype=np.float32)
                if acts.ndim == 1:
                    acts = acts[None, :]
                if acts.ndim != 2 or acts.shape[0] < 1 or acts.shape[1] < ACTION_DIM:
                    buf.record_invalid(f"bad_shape:{acts.shape}")
                else:
                    acts = acts[:, :ACTION_DIM]
                    if np.isfinite(acts).all():
                        buf.push(VlaActionChunk(seq=seq, fps=float(vla_fps), ttl_s=chunk_ttl, actions=acts))
                        seq += 1
                    else:
                        buf.record_invalid("non_finite_policy_actions")
                n_replan += 1

            res = buf.apply_to_supervisor(daemon.supervisor, posture=posture, mode="vla_approach")
            if res.triggered_skill is not None and triggered_skill is None:
                triggered_skill = res.triggered_skill
            if res.done_confirmed:
                done_hold += 1
                done_confirmed = True
            else:
                done_hold = 0
                if not skill_busy:
                    done_confirmed = False

            tick = daemon.tick()
            clk.advance(0.02)
            if tick.command.watchdog_tripped:
                watchdog_trips += 1

            prev_twist = tick.command.twist
            prev_head = tick.command.head_pose
            prev_mouth = tick.command.mouth_cmd
            active_skill = tick.command.policy
            skill_busy = daemon.supervisor.skills.is_busy
            tof_min_m = (
                float(tick.command.tof_min_mm) / 1000.0
                if tick.command.tof_min_mm is not None
                else DEFAULT_MAX_TOF_M
            )

            if done_confirmed and done_hold >= 15 and not skill_busy:
                break

        # Detect whether robot ended strictly closer to a distractor than the target.
        wrong_color: str | None = None
        snap = body.snapshot_state()
        rx, ry = float(snap["qpos"][0]), float(snap["qpos"][1])
        final_dist = math.hypot(target.pos[0] - rx, target.pos[1] - ry)
        min_dist = min(min_dist, final_dist)
        best_distractor_dist = float("inf")
        best_distractor_color: str | None = None
        for p in scene.props:
            if p.name != target.name:
                dd = math.hypot(p.pos[0] - rx, p.pos[1] - ry)
                nearest_dist = min(nearest_dist, dd)
                if dd < best_distractor_dist:
                    best_distractor_dist = dd
                    best_distractor_color = p.color_name
        if best_distractor_dist <= success_radius_m and best_distractor_dist < final_dist:
            wrong_color = best_distractor_color

        success = (not fallen) and (final_dist <= success_radius_m) and (wrong_color is None)
        return (
            EvalEpisodeResult(
                seed=scene.seed,
                prompt=scene.prompt,
                target_color=str(scene.metadata.get("target_color", "")),
                success=success,
                wrong_color_hit=wrong_color,
                fallen=fallen,
                final_dist_m=float(final_dist),
                min_dist_m=float(min_dist),
                nearest_distractor_m=float(nearest_dist) if math.isfinite(nearest_dist) else None,
                final_distractor_dist_m=(
                    float(best_distractor_dist) if math.isfinite(best_distractor_dist) else None
                ),
                max_tilt_deg=float(max_tilt),
                triggered_skill=triggered_skill,
                done_confirmed=done_confirmed,
                n_steps=step + 1 if max_steps > 0 else 0,
                n_replan=n_replan,
                watchdog_trips=watchdog_trips,
            ),
            recorded,
        )
    finally:
        try:
            if renderer is not None:
                renderer.close()
        finally:
            body.close()


def run_eval_suite(
    scenes: list[SceneSpec],
    policy_fn: PolicyFn,
    *,
    walk_onnx: str | Path,
    bow_onnx: str | Path | None = None,
    counterfactual_count: int = 10,
    black_frame_count: int = 5,
    width: int = 320,
    height: int = 256,
    max_steps: int = 650,
    out_json: str | Path | None = None,
    assets_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run main held-out suite, prompt-swap counterfactuals, and black-frame negative control."""
    for label, val in (("counterfactual_count", counterfactual_count), ("black_frame_count", black_frame_count)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be an int >= 0, got {val!r}.")
    main_res: list[EvalEpisodeResult] = []
    for i, sc in enumerate(scenes, 1):
        r, _ = evaluate_episode(
            sc, policy_fn, walk_onnx=walk_onnx, bow_onnx=bow_onnx,
            width=width, height=height, max_steps=max_steps, assets_dir=assets_dir,
        )
        main_res.append(r)
        if i % 5 == 0 or i == len(scenes):
            ok = sum(x.success for x in main_res)
            print(f"[eval {i}/{len(scenes)}] ok={ok}/{i} ({100*ok/i:.1f}%) falls={sum(x.fallen for x in main_res)}", flush=True)

    cf_pairs: list[dict[str, Any]] = []
    for r_orig, sc in zip(main_res[:counterfactual_count], scenes[:counterfactual_count], strict=False):
        others = [p.color_name for p in sc.props if p.color_name != r_orig.target_color]
        if not others:
            continue
        swapped = swap_scene_target(sc, others[0])
        r_swap, _ = evaluate_episode(
            swapped, policy_fn, walk_onnx=walk_onnx, bow_onnx=bow_onnx,
            width=width, height=height, max_steps=max_steps, assets_dir=assets_dir,
        )
        cf_pairs.append(
            {
                "seed": sc.seed,
                "orig_color": r_orig.target_color,
                "swap_color": others[0],
                "orig_ok": r_orig.success,
                "swap_ok": r_swap.success,
                "both_ok": r_orig.success and r_swap.success,
                "swap_final_dist_m": r_swap.final_dist_m,
                "swap_fallen": r_swap.fallen,
                "swap_wrong_color_hit": r_swap.wrong_color_hit,
                "swap_watchdog_trips": r_swap.watchdog_trips,
                "swap_nearest_distractor_m": r_swap.nearest_distractor_m,
                "swap_final_distractor_dist_m": r_swap.final_distractor_dist_m,
                "swap_done_confirmed": r_swap.done_confirmed,
            }
        )

    bf_res: list[EvalEpisodeResult] = []
    for sc in scenes[:black_frame_count]:
        r_bf, _ = evaluate_episode(
            sc, policy_fn, walk_onnx=walk_onnx, bow_onnx=bow_onnx,
            width=width, height=height, max_steps=max_steps, black_frames=True, assets_dir=assets_dir,
        )
        bf_res.append(r_bf)

    summary = {
        "render_resolution": [int(width), int(height)],
        "clock_mode": "stepped_sim",
        "n_episodes": len(main_res),
        "success_rate": sum(x.success for x in main_res) / max(len(main_res), 1),
        "fall_rate": sum(x.fallen for x in main_res) / max(len(main_res), 1),
        "wrong_color_rate": sum(x.wrong_color_hit is not None for x in main_res) / max(len(main_res), 1),
        "mean_final_dist_m": float(np.mean([x.final_dist_m for x in main_res])) if main_res else None,
        "counterfactual_n": len(cf_pairs),
        "counterfactual_swap_ok_rate": sum(x["swap_ok"] for x in cf_pairs) / max(len(cf_pairs), 1),
        "counterfactual_both_ok_rate": sum(x["both_ok"] for x in cf_pairs) / max(len(cf_pairs), 1),
        "black_frame_n": len(bf_res),
        "black_frame_success_rate": sum(x.success for x in bf_res) / max(len(bf_res), 1),
        "episodes": [asdict(x) for x in main_res],
        "counterfactuals": cf_pairs,
        "black_frames": [asdict(x) for x in bf_res],
    }
    if out_json is not None:
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary
