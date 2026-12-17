"""TorchTPU / CPU fine-tuning script for Microduck SmolVLA (1-core or 8-core DDP).

Example (8-core TPU v7x):
  export JAX_PLATFORMS=cpu
  export TORCH_TPU_TOPOLOGY="2,2,1,2"
  export TORCH_TPU_DEVICES_PER_HOST=8
  eval "$(python3 -m torch.tpu.distributed | sed 's/^/export /')"
  torchrun --nproc_per_node=8 scripts/train_vla.py \
    --device tpu --dataset /tmp/ball_v1_warp --out-dir /tmp/vla_ckpt \
    --batch-size 8 --max-steps 2000 --save-every 500
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from microduck_tpu.config import VlaConfig
from microduck_tpu.rl.checkpoint import (
    GracefulStopSignal,
    _parse_gcs_uri,
    probe_tier3_cache_writable,
)

_GCS_UPLOAD_TIMEOUT_S = 300.0


def _validate_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.log_every < 1:
        p.error("--log-every must be >= 1.")
    if args.save_every < 0:
        p.error("--save-every must be >= 0 (0 disables periodic saves).")
    if args.num_workers < 0:
        p.error("--num-workers must be >= 0.")
    if args.state_noise_std < 0.0 or not math.isfinite(args.state_noise_std):
        p.error("--state-noise-std must be finite and >= 0.")
    if args.vlm_lr is not None and (args.vlm_lr <= 0.0 or not math.isfinite(args.vlm_lr)):
        p.error("--vlm-lr must be finite and positive.")
    try:
        VlaConfig(
            chunk_size=args.chunk_size,
            n_action_steps=min(3, args.chunk_size),
            image_height=args.image_height,
            image_width=args.image_width,
            max_text_tokens=args.max_text_tokens,
            batch_size=args.batch_size,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
        )
    except ValueError as exc:
        p.error(str(exc))
    if args.state_keep_dims is not None:
        try:
            _ = [int(x.strip()) for x in args.state_keep_dims.split(",") if x.strip() != ""]
        except ValueError as exc:
            p.error(f"--state-keep-dims must be comma-separated ints: {exc}")
    if args.gcs_upload_dir is not None:
        uri = args.gcs_upload_dir.rstrip("/")
        if not uri.startswith("gs://"):
            p.error(f"--gcs-upload-dir must start with 'gs://', got {args.gcs_upload_dir!r}.")
        try:
            _parse_gcs_uri(uri)
        except ValueError as exc:
            p.error(str(exc))


def _prepare_tier3_cache_before_torch_import() -> None:
    root = os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "")
    if root and not probe_tier3_cache_writable(root):
        print(
            f"WARNING: TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT={root!r} is not writable; disabling.",
            flush=True,
        )
        os.environ.pop("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", None)


def _init_gcs_client(gcs_upload_dir: str | None) -> tuple[Any, str, str] | None:
    if not gcs_upload_dir:
        return None
    uri = gcs_upload_dir.rstrip("/")
    bucket_name, prefix = _parse_gcs_uri(uri)
    try:
        from google.cloud import storage
    except ImportError as exc:
        raise RuntimeError(
            "google-cloud-storage is required when --gcs-upload-dir is set "
            "(pip install 'microduck-on-tpu[cloud]')."
        ) from exc
    return storage.Client(), bucket_name, prefix


def _upload_dir_to_gcs(
    gcs: tuple[Any, str, str] | None,
    local_dir: Path,
    name: str,
    *,
    is_main: bool,
) -> None:
    if gcs is None or not is_main:
        return
    client, bucket_name, prefix = gcs
    bucket = client.bucket(bucket_name)
    files = sorted(
        (fp for fp in local_dir.rglob("*") if fp.is_file()),
        key=lambda fp: (0 if fp.suffix == ".safetensors" else 1, fp.as_posix()),
    )
    for fp in files:
        rel = fp.relative_to(local_dir).as_posix()
        blob_name = f"{prefix}/{name}/{rel}" if prefix else f"{name}/{rel}"
        bucket.blob(blob_name).upload_from_filename(str(fp), timeout=_GCS_UPLOAD_TIMEOUT_S)
    print(f"Uploaded {local_dir} -> gs://{bucket_name}/{prefix}/{name}/", flush=True)


def _upload_file_to_gcs(
    gcs: tuple[Any, str, str] | None,
    local_file: Path,
    rel_name: str,
    *,
    is_main: bool,
) -> None:
    if gcs is None or not is_main:
        return
    client, bucket_name, prefix = gcs
    blob_name = f"{prefix}/{rel_name}" if prefix else rel_name
    client.bucket(bucket_name).blob(blob_name).upload_from_filename(
        str(local_file), timeout=_GCS_UPLOAD_TIMEOUT_S
    )


def main() -> None:
    defaults = VlaConfig()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["tpu", "cpu", "cuda"], default="tpu")
    p.add_argument("--pretrained", default="lerobot/smolvla_base")
    p.add_argument("--vlm-local-dir", default=None)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--gcs-upload-dir", default=None, help="Optional gs:// prefix to mirror checkpoints.")
    p.add_argument("--chunk-size", type=int, default=defaults.chunk_size)
    p.add_argument("--image-height", type=int, default=defaults.image_height)
    p.add_argument("--image-width", type=int, default=defaults.image_width)
    p.add_argument("--max-text-tokens", type=int, default=defaults.max_text_tokens)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Per-core batch size.")
    p.add_argument("--max-steps", type=int, default=defaults.max_steps)
    p.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    p.add_argument("--lr", type=float, default=defaults.learning_rate)
    p.add_argument("--vlm-lr", type=float, default=None, help="Optional lower LR for unfrozen VLM/vision params.")
    p.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    p.add_argument("--max-grad-norm", type=float, default=defaults.max_grad_norm)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--unfreeze-vlm", action="store_true")
    p.add_argument("--unfreeze-vision", action="store_true")
    p.add_argument("--mask-prev-cmd", action="store_true", help="Zero observation.state[21:29] (prev commands).")
    p.add_argument("--state-keep-dims", default=None, help="Optional comma-separated state dim indices to retain.")
    p.add_argument("--weighted-active-loss", action="store_true", help="Weight active action dims in sync-free flow loss.")
    p.add_argument("--state-noise-std", type=float, default=0.0, help="Gaussian noise added to normalized proprioception.")
    p.add_argument("--no-add-newline", action="store_true", help="Disable SmolVLA trailing newline on tokenized prompts.")
    p.add_argument("--no-bf16", action="store_true")
    args = p.parse_args()
    _validate_args(p, args)

    env_rank = int(os.environ.get("RANK", "0"))
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.device == "tpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        _prepare_tier3_cache_before_torch_import()

    # Validate GCS client import up front on rank 0 before spending compute.
    gcs: tuple[Any, str, str] | None = None
    is_dist = env_world_size > 1
    dist_mod: Any = None
    stop_sig = GracefulStopSignal()
    try:
        gcs = _init_gcs_client(args.gcs_upload_dir) if env_rank == 0 else None

        import torch
        import torch.distributed as dist
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler
        from transformers import AutoTokenizer

        from microduck_tpu.vla.trainer import (
            LeRobotImageChunkDataset,
            cosine_lr,
            load_smolvla_config_and_policy,
            save_smolvla_checkpoint,
            write_latest_pointer,
        )

        dist_mod = dist
        if is_dist:
            backend = "tpu_dist" if args.device == "tpu" else ("nccl" if args.device == "cuda" else "gloo")
            dist.init_process_group(backend=backend)
        rank = dist.get_rank() if is_dist else 0
        world_size = dist.get_world_size() if is_dist else 1
        is_main = rank == 0
        device = torch.device("tpu" if args.device == "tpu" else args.device)
        if device.type == "tpu" and hasattr(torch.compiler, "config") and hasattr(torch.compiler.config, "cache_key_tag"):
            topo = os.environ.get("TORCH_TPU_TOPOLOGY", "")
            vis = os.environ.get("TPU_VISIBLE_DEVICES", "") if world_size == 1 else ""
            tag = f"vla_ws={world_size}_topo={topo}_vis={vis}"
            existing = str(torch.compiler.config.cache_key_tag or "")
            torch.compiler.config.cache_key_tag = f"{existing}:{tag}" if existing else tag

        torch.manual_seed(args.seed + rank)
        if is_main:
            print(
                f"Starting SmolVLA training: device={device} world_size={world_size} "
                f"batch/core={args.batch_size} global_batch={args.batch_size * world_size}",
                flush=True,
            )

        add_newline = not args.no_add_newline
        state_keep_dims = (
            tuple(int(x.strip()) for x in args.state_keep_dims.split(",") if x.strip() != "")
            if args.state_keep_dims is not None
            else None
        )
        policy, meta = load_smolvla_config_and_policy(
            args.pretrained,
            chunk_size=args.chunk_size,
            n_action_steps=args.chunk_size,
            image_hw=(args.image_height, args.image_width),
            freeze_vision_encoder=not args.unfreeze_vision,
            train_expert_only=not args.unfreeze_vlm,
            vlm_local_dir=args.vlm_local_dir,
        )
        tok = AutoTokenizer.from_pretrained(args.vlm_local_dir or meta["vlm_model_name"])
        ds = LeRobotImageChunkDataset(
            args.dataset,
            tokenizer=tok,
            chunk_size=args.chunk_size,
            max_text_tokens=args.max_text_tokens,
            image_hw=(args.image_height, args.image_width),
            mask_prev_cmd=args.mask_prev_cmd,
            state_keep_dims=state_keep_dims,
            state_noise_std=args.state_noise_std,
            add_newline=add_newline,
        )
        dataset_fps = int(ds.info.get("fps", defaults.fps))
        if is_main:
            n_tot = sum(p_.numel() for p_ in policy.parameters())
            n_tr = sum(p_.numel() for p_ in policy.parameters() if p_.requires_grad)
            print(
                f"Dataset: frames={len(ds)} episodes={len(ds.episodes_states)} fps={dataset_fps} | "
                f"params total={n_tot / 1e6:.1f}M trainable={n_tr / 1e6:.1f}M",
                flush=True,
            )

        sampler = (
            DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
            if world_size > 1
            else None
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
            drop_last=True,
            pin_memory=False,
        )
        if len(loader) == 0:
            raise ValueError(
                f"DataLoader yields 0 batches with drop_last=True "
                f"(frames={len(ds)}, batch_size={args.batch_size}, world_size={world_size})."
            )

        policy = policy.to(device)
        policy.train()
        vlm_lr = args.vlm_lr if args.vlm_lr is not None else args.lr
        vlm_params: list[torch.nn.Parameter] = []
        other_params: list[torch.nn.Parameter] = []
        for name, p_ in policy.named_parameters():
            if not p_.requires_grad:
                continue
            if "vlm_with_expert.vlm." in name and args.vlm_lr is not None:
                vlm_params.append(p_)
            else:
                other_params.append(p_)
        trainable_params = other_params + vlm_params
        param_groups: list[dict[str, object]] = [
            {"params": other_params, "lr": args.lr, "base_lr": args.lr},
        ]
        if vlm_params:
            param_groups.append({"params": vlm_params, "lr": vlm_lr, "base_lr": vlm_lr})
            if is_main:
                nv = sum(p_.numel() for p_ in vlm_params) / 1e6
                no = sum(p_.numel() for p_ in other_params) / 1e6
                print(f"Differential LR: other={no:.1f}M@{args.lr:.1e}, vlm={nv:.1f}M@{vlm_lr:.1e}", flush=True)
        optimizer = torch.optim.AdamW(
            param_groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay
        )

        stop_sig.install()
        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        use_bf16 = (not args.no_bf16) and device.type in ("tpu", "cuda")
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

        dim_weights_t: torch.Tensor | None = None
        dim_weights_sum = 1.0
        if args.weighted_active_loss:
            act_min = ds.stats["action"]["min"]
            act_max = ds.stats["action"]["max"]
            w_list: list[float] = []
            active_dims: list[int] = []
            for i, (lo_i, hi_i) in enumerate(zip(act_min, act_max, strict=True)):
                if abs(float(hi_i) - float(lo_i)) > 1e-6:
                    active_dims.append(i)
                    if i == 2:
                        w_list.append(2.0)
                    elif i == 14:
                        w_list.append(1.5)
                    else:
                        w_list.append(1.0)
                else:
                    w_list.append(0.05)
            dim_weights_t = torch.tensor(w_list, dtype=torch.float32, device=device).view(1, 1, -1)
            dim_weights_sum = float(sum(w_list))
            if is_main:
                print(
                    f"Weighted active loss enabled: active_dims={active_dims} "
                    f"weights_sum={dim_weights_sum:.2f} state_keep_dims={state_keep_dims}",
                    flush=True,
                )

        def _make_tmeta() -> dict[str, Any]:
            return {
                "fps": dataset_fps,
                "world_size": world_size,
                "batch_size_per_core": args.batch_size,
                "lr": args.lr,
                "vlm_lr": vlm_lr,
                "mask_prev_cmd": bool(args.mask_prev_cmd),
                "state_keep_dims": list(state_keep_dims) if state_keep_dims is not None else None,
                "weighted_active_loss": bool(args.weighted_active_loss),
                "state_noise_std": float(args.state_noise_std),
                "add_newline": bool(add_newline),
            }

        def _save_and_advance(cur_step: int) -> None:
            if not is_main:
                return
            ckpt_name = f"step_{cur_step:06d}"
            saved = save_smolvla_checkpoint(
                out_root / ckpt_name,
                policy,
                meta,
                ds.stats,
                step=cur_step,
                fps=dataset_fps,
                train_meta=_make_tmeta(),
            )
            _upload_dir_to_gcs(gcs, saved, ckpt_name, is_main=is_main)
            ptr = write_latest_pointer(out_root, ckpt_name, step=cur_step)
            _upload_file_to_gcs(gcs, ptr, "latest.json", is_main=is_main)

        history: list[dict[str, float]] = []
        step = 0
        epoch = 0
        t_start = time.monotonic()
        t_window = t_start
        win_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        win_steps = 0
        stopped = False

        while step < args.max_steps and not stopped:
            if sampler is not None:
                sampler.set_epoch(epoch)
            for batch in loader:
                if step >= args.max_steps or stop_sig.should_stop(device):
                    stopped = True
                    break
                lr = cosine_lr(step, base_lr=args.lr, warmup_steps=args.warmup_steps, max_steps=args.max_steps)
                for pg in optimizer.param_groups:
                    base_g = float(pg["base_lr"])
                    pg["lr"] = cosine_lr(step, base_lr=base_g, warmup_steps=args.warmup_steps, max_steps=args.max_steps)

                batch_dev = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_bf16):
                    if dim_weights_t is not None:
                        imgs_b, im_b = policy.prepare_images(batch_dev)
                        ls = policy.model.forward(
                            imgs_b,
                            im_b,
                            batch_dev["observation.language.tokens"],
                            batch_dev["observation.language.attention_mask"],
                            policy.prepare_state(batch_dev),
                            policy.prepare_action(batch_dev),
                        )
                        act_dim = dim_weights_t.shape[-1]
                        ls_act = ls[:, :, :act_dim].float()
                        pad_mask = (~batch_dev["action_is_pad"]).unsqueeze(-1).float()
                        loss = (ls_act * dim_weights_t * pad_mask).sum() / (
                            pad_mask.sum() * dim_weights_sum
                        ).clamp_min(1.0)
                    else:
                        loss, _ = policy.forward(batch_dev)
                loss.backward()

                if world_size > 1:
                    for p_ in trainable_params:
                        if p_.grad is not None:
                            if device.type == "tpu":
                                dist.all_reduce(p_.grad, op=dist.ReduceOp.AVG)
                            else:
                                dist.all_reduce(p_.grad, op=dist.ReduceOp.SUM)
                                p_.grad.div_(float(world_size))

                grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                optimizer.step()

                step += 1
                if is_main:
                    win_steps += 1
                    win_loss_t = win_loss_t + loss.detach().float()
                    if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                        avg_l = float(win_loss_t.cpu()) / max(win_steps, 1)
                        grad_norm = float(grad_norm_t.detach().float().cpu())
                        now = time.monotonic()
                        sps = win_steps / max(now - t_window, 1e-6)
                        samples_s = sps * args.batch_size * world_size
                        print(
                            f"step={step}/{args.max_steps} ep={epoch} loss={avg_l:.4f} "
                            f"gn={grad_norm:.3f} lr={lr:.2e} {sps:.2f} steps/s ({samples_s:.1f} samples/s) "
                            f"elapsed={now - t_start:.1f}s",
                            flush=True,
                        )
                        history.append(
                            {
                                "step": float(step),
                                "loss": avg_l,
                                "grad_norm": grad_norm,
                                "lr": lr,
                                "samples_per_s": samples_s,
                            }
                        )
                        win_loss_t.zero_()
                        win_steps = 0
                        t_window = now

                should_save = (args.save_every > 0 and step % args.save_every == 0) or step == args.max_steps
                if should_save:
                    _save_and_advance(step)
            epoch += 1

        if is_main:
            if stopped and 0 < step < args.max_steps and not (args.save_every > 0 and step % args.save_every == 0):
                _save_and_advance(step)
            clean_hist = [
                {k: (v if not isinstance(v, float) or math.isfinite(v) else None) for k, v in row.items()}
                for row in history
            ]
            hist_path = out_root / "train_history.json"
            hist_path.write_text(json.dumps(clean_hist, indent=2, allow_nan=False))
            _upload_file_to_gcs(gcs, hist_path, "train_history.json", is_main=is_main)
            print(f"Training finished at step={step} in {time.monotonic() - t_start:.1f}s.", flush=True)

        if is_dist and dist.is_initialized():
            dist.barrier()
    finally:
        stop_sig.uninstall()
        if gcs is not None:
            gcs[0].close()
        if is_dist and dist_mod is not None and dist_mod.is_initialized():
            dist_mod.destroy_process_group()


if __name__ == "__main__":
    main()
