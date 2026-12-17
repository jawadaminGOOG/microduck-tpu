"""Closed-loop VLA evaluation CLI over the exact 50 Hz Microduck safety stack."""

from __future__ import annotations

import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from microduck_tpu.vla.contract import ACTION_DIM
from microduck_tpu.vla.eval import PolicyFn, run_eval_suite
from microduck_tpu.vla.scene import sample_ball_approach_scene


def _make_smolvla_policy_fn(
    ckpt_dir: str | Path,
    *,
    base_config_source: str | Path | None = None,
    vlm_local_dir: str | Path | None = None,
    device_str: str = "cpu",
    max_text_tokens: int = 48,
    resize_hw: tuple[int, int] | None = None,
    use_bf16: bool = True,
    expected_fps: int | None = None,
) -> PolicyFn:
    import torch
    from transformers import AutoTokenizer

    from microduck_tpu.vla.trainer import (
        apply_state_mask,
        format_smolvla_prompt,
        load_smolvla_checkpoint,
    )

    device = torch.device(device_str)
    policy, meta, stats = load_smolvla_checkpoint(
        ckpt_dir,
        base_config_source=base_config_source,
        vlm_local_dir=vlm_local_dir,
        device=device,
        expected_fps=expected_fps,
    )
    policy.eval()
    target_hw = (
        tuple(int(x) for x in resize_hw)
        if resize_hw is not None
        else (int(meta["image_hw"][0]), int(meta["image_hw"][1]))
    )
    vlm_name = str(vlm_local_dir) if vlm_local_dir is not None else str(meta["vlm_model_name"])
    tok = AutoTokenizer.from_pretrained(vlm_name)
    token_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

    st_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
    st_std = np.asarray(stats["observation.state"]["std"], dtype=np.float32)
    act_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
    act_std = np.asarray(stats["action"]["std"], dtype=np.float32)
    for label, arr in (("st_mean", st_mean), ("st_std", st_std), ("act_mean", act_mean), ("act_std", act_std)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Checkpoint norm stat {label} contains non-finite values.")
    if not (st_std > 0.0).all() or not (act_std > 0.0).all():
        raise ValueError("Checkpoint norm std must be strictly positive in every dimension.")
    normalize = bool(meta.get("normalize_state_action", True))
    mask_prev_cmd = bool(meta.get("mask_prev_cmd", False))
    raw_keep = meta.get("state_keep_dims", None)
    state_keep_dims = tuple(int(d) for d in raw_keep) if raw_keep is not None else None
    add_newline = bool(meta.get("add_newline", False))
    img_key = str(meta.get("image_key", "observation.images.head"))
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type in ("tpu", "cuda")) else torch.float32
    print(
        f"Loaded SmolVLA ckpt step={meta.get('step')} normalize={normalize} "
        f"mask_prev_cmd={mask_prev_cmd} state_keep_dims={state_keep_dims} add_newline={add_newline}",
        flush=True,
    )

    def _fn(rgb: np.ndarray, state: np.ndarray, prompt: str) -> np.ndarray:
        if prompt not in token_cache:
            enc = tok(
                [format_smolvla_prompt(prompt, add_newline=add_newline)],
                padding="max_length",
                max_length=max_text_tokens,
                truncation=True,
                return_tensors="pt",
            )
            token_cache[prompt] = (
                enc["input_ids"].to(device),
                enc["attention_mask"].bool().to(device),
            )
            while len(token_cache) > 256:
                token_cache.popitem(last=False)
        else:
            token_cache.move_to_end(prompt)
        ids, mask = token_cache[prompt]
        img = np.asarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
        if tuple(img_t.shape[-2:]) != target_hw:
            img_t = torch.nn.functional.interpolate(img_t, size=target_hw, mode="bilinear", align_corners=False)

        st = np.asarray(state, dtype=np.float32).copy()
        if normalize:
            st = (st - st_mean) / st_std
        apply_state_mask(st, mask_prev_cmd=mask_prev_cmd, state_keep_dims=state_keep_dims)
        st_t = torch.from_numpy(st).unsqueeze(0).to(device)

        obs: dict[str, Any] = {
            img_key: img_t,
            "observation.state": st_t,
            "observation.language.tokens": ids,
            "observation.language.attention_mask": mask,
        }
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            chunk = policy.predict_action_chunk(obs)
        arr = chunk[0, :, :ACTION_DIM].detach().float().cpu().numpy()
        if normalize:
            arr = arr * act_std[None, :] + act_mean[None, :]
        return arr

    return _fn


def _make_pointing_policy_fn(
    model_id: str,
    *,
    device_str: str = "tpu",
    vlm_width: int = 640,
    vlm_height: int = 512,
    adapter_dir: str | None = None,
    stop_radius_m: float = 0.28,
    use_cache: bool = True,
    use_bf16: bool = True,
) -> tuple[PolicyFn, Any]:
    from microduck_tpu.vla.pointing import PointingServoPolicy
    from microduck_tpu.vla.qwen_grounder import QwenVLGrounder

    grounder = QwenVLGrounder(
        model_id,
        device=device_str,
        vlm_width=vlm_width,
        vlm_height=vlm_height,
        adapter_dir=adapter_dir,
        use_cache=use_cache,
        use_bf16=use_bf16,
    )
    policy = PointingServoPolicy(grounder, stop_radius_m=stop_radius_m)
    print(
        f"Loaded QwenVLGrounder model={model_id!r} adapter={adapter_dir!r} "
        f"vlm={vlm_width}x{vlm_height} stop_radius_m={stop_radius_m} use_cache={use_cache}",
        flush=True,
    )
    return policy, grounder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["smolvla", "pointing"], default="smolvla")
    p.add_argument("--checkpoint", default=None, help="Trained SmolVLA checkpoint directory (--backend smolvla).")
    p.add_argument("--model-id", default=None, help="HF repo ID or local dir for VLM grounder (--backend pointing).")
    p.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter dir (--backend pointing).")
    p.add_argument("--vlm-width", type=int, default=640, help="Static VLM input width (multiple of 32).")
    p.add_argument("--vlm-height", type=int, default=512, help="Static VLM input height (multiple of 32).")
    p.add_argument("--stop-radius", type=float, default=0.28, help="Arrival stop radius in meters (--backend pointing).")
    p.add_argument("--no-kv-cache", action="store_true", help="Disable KV cache during VLM generate (--backend pointing).")
    p.add_argument("--base-config", default=None, help="Optional local/HF base config dir.")
    p.add_argument("--vlm-local-dir", default=None, help="Optional local VLM dir (offline tokenizer/config).")
    p.add_argument("--walk-onnx", required=True)
    p.add_argument("--bow-onnx", default=None)
    p.add_argument("--device", choices=["tpu", "cuda", "cpu"], default="cpu")
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--num-balls", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=10000)
    p.add_argument("--counterfactuals", type=int, default=10)
    p.add_argument("--black-frames", type=int, default=5)
    p.add_argument("--bow-prob", type=float, default=0.0)
    p.add_argument("--dist-min", type=float, default=0.55)
    p.add_argument("--dist-max", type=float, default=1.30)
    p.add_argument("--yaw-deg", type=float, default=22.0)
    p.add_argument("--min-sep", type=float, default=0.22)
    p.add_argument("--max-steps", type=int, default=650)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--out-json", required=True)
    p.add_argument("--assets-dir", default=None)
    args = p.parse_args()
    if args.backend == "smolvla" and not args.checkpoint:
        p.error("--checkpoint is required when --backend=smolvla.")
    if args.backend == "pointing" and not args.model_id:
        p.error("--model-id is required when --backend=pointing.")
    if args.bow_prob > 0.0 and not args.bow_onnx:
        p.error("--bow-onnx is required when --bow-prob > 0.")

    os.environ.setdefault("MUJOCO_GL", "egl")
    scenes = [
        sample_ball_approach_scene(
            args.seed_start + i,
            num_balls=args.num_balls,
            dist_range_m=(args.dist_min, args.dist_max),
            yaw_range_deg=(-args.yaw_deg, args.yaw_deg),
            min_separation_m=args.min_sep,
            randomize_visuals=True,
            follow_up_bow_prob=args.bow_prob,
        )
        for i in range(args.num_episodes)
    ]
    grounder: Any = None
    if args.backend == "smolvla":
        fn = _make_smolvla_policy_fn(
            args.checkpoint,
            base_config_source=args.base_config,
            vlm_local_dir=args.vlm_local_dir,
            device_str=args.device,
        )
    else:
        fn, grounder = _make_pointing_policy_fn(
            args.model_id,
            device_str=args.device,
            vlm_width=args.vlm_width,
            vlm_height=args.vlm_height,
            adapter_dir=args.adapter_dir,
            stop_radius_m=args.stop_radius,
            use_cache=not args.no_kv_cache,
        )
    summary = run_eval_suite(
        scenes,
        fn,
        walk_onnx=args.walk_onnx,
        bow_onnx=args.bow_onnx,
        counterfactual_count=args.counterfactuals,
        black_frame_count=args.black_frames,
        width=args.width,
        height=args.height,
        max_steps=args.max_steps,
        out_json=args.out_json,
        assets_dir=args.assets_dir,
    )
    summary["backend"] = args.backend
    if args.backend == "pointing":
        summary["model_id"] = args.model_id
        summary["vlm_resolution"] = [int(args.vlm_width), int(args.vlm_height)]
        summary["stop_radius_m"] = float(args.stop_radius)
    if grounder is not None and grounder.locate_latencies_s:
        lats = np.asarray(grounder.locate_latencies_s, dtype=np.float64)
        warm = lats[2:] if len(lats) > 2 else lats
        summary["vlm_locate_calls"] = int(grounder.n_locate_calls)
        summary["vlm_median_latency_s"] = float(np.median(warm))
        summary["vlm_p90_latency_s"] = float(np.percentile(warm, 90))
    Path(args.out_json).write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("episodes", "counterfactuals", "black_frames")},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
