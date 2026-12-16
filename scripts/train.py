"""TorchTPU asymmetric PPO trainer (1-core and 8-core tpu_dist DDP) with atomic checkpoint/resume.

Launch examples:
  # 1-core TPU v7x:
  JAX_PLATFORMS=cpu TPU_VISIBLE_DEVICES=0 TORCH_TPU_TOPOLOGY="1,1,1,1" \
    python3 scripts/train.py --device tpu --num-envs 512 --max-iters 10 --checkpoint-dir /tmp/ckpt

  # 8-core TPU v7x DDP (4-chip 2x2x1 host):
  export JAX_PLATFORMS=cpu
  export TORCH_TPU_TOPOLOGY="2,2,1,2"
  eval "$(python3 -m torch.tpu.distributed | sed 's/^/export /')"
  torchrun --nproc_per_node=8 scripts/train.py --device tpu --num-envs 512 --max-iters 10 --checkpoint-dir gs://<bucket>/run1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _git_metadata() -> tuple[str, bool]:
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=10
            )
            .decode()
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, timeout=10
            )
            .decode()
            .strip()
        )
        return commit, dirty
    except Exception:  # noqa: BLE001
        return "", False


def _compute_env_cache_digest(assets_dir: str | None) -> str:
    """Short SHA-256 over resolved assets (path, XMLs, SOURCE.json) and envs/bridge/factory sources."""
    import microduck_tpu

    h = hashlib.sha256()
    env_assets = os.environ.get("MICRODUCK_ASSETS_DIR", "")
    raw_assets = assets_dir if (assets_dir and assets_dir.strip()) else env_assets
    try:
        from microduck_tpu.envs.prod_model import resolve_assets_dir

        resolved_assets = str(resolve_assets_dir(assets_dir).resolve())
    except FileNotFoundError:
        resolved_assets = str(Path(raw_assets).resolve()) if raw_assets else ""
    h.update(f"assets_dir={resolved_assets}\n".encode())
    h.update(f"MICRODUCK_ASSETS_DIR={env_assets}\n".encode())

    if resolved_assets:
        assets_path = Path(resolved_assets)
        if assets_path.is_dir():
            xml_files = sorted(
                (p for p in assets_path.rglob("*.xml") if p.is_file()),
                key=lambda x: x.relative_to(assets_path).as_posix(),
            )
            for p in xml_files:
                rel = p.relative_to(assets_path).as_posix()
                h.update(f"asset:{rel}\0".encode())
                h.update(p.read_bytes())
                h.update(b"\0")
            for label, src_json in (
                ("SOURCE.json", assets_path / "SOURCE.json"),
                ("../../SOURCE.json", assets_path.parent.parent / "SOURCE.json"),
            ):
                if src_json.is_file():
                    h.update(f"meta:{label}\0".encode())
                    h.update(src_json.read_bytes())
                    h.update(b"\0")

    pkg_root = Path(microduck_tpu.__file__).resolve().parent
    files: list[Path] = []
    for sub in ("envs", "bridge", "factory"):
        sub_dir = pkg_root / sub
        if sub_dir.is_dir():
            for p in sub_dir.rglob("*"):
                if p.is_file() and p.suffix in (".py", ".json"):
                    files.append(p)
    for p in sorted(files, key=lambda x: x.relative_to(pkg_root).as_posix()):
        rel = p.relative_to(pkg_root).as_posix()
        h.update(f"file:{rel}\0".encode())
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:12]


def _is_same_or_nested(child: str, parent: str) -> bool:
    if child == parent or child.startswith(f"{parent}/"):
        return True
    if not child.startswith("gs://") and not parent.startswith("gs://"):
        return Path(child).resolve().is_relative_to(Path(parent).resolve())
    return False


def _resolve_output_dirs(
    checkpoint_dir: str,
    export_dir: str,
    milestone_dir: str,
) -> tuple[str, str, str]:
    """Validate checkpoint/export/milestone directories and default milestones to a sibling dir."""
    ckpt_root = checkpoint_dir.rstrip("/")
    export_root = export_dir.rstrip("/")
    milestone_root = milestone_dir.rstrip("/")

    if export_root and ckpt_root and _is_same_or_nested(ckpt_root, export_root):
        raise ValueError(
            f"--checkpoint-dir ({checkpoint_dir!r}) and --export-dir ({export_dir!r}) must be "
            "distinct and --checkpoint-dir must not be nested inside --export-dir; "
            "never mix .pt checkpoints into an ONNX policy bundle directory."
        )

    if not milestone_root and export_root:
        if export_root.startswith("gs://") and "/" not in export_root[5:]:
            raise ValueError(
                f"Cannot derive default --milestone-dir from GCS bucket root {export_dir!r}; "
                "use a non-root prefix or pass --milestone-dir explicitly."
            )
        milestone_root = f"{export_root}_milestones"

    if export_root and milestone_root and _is_same_or_nested(milestone_root, export_root):
        raise ValueError(
            f"--milestone-dir ({milestone_dir!r}) must not equal or be nested inside "
            f"--export-dir ({export_dir!r}); a policy bundle may contain only one .onnx."
        )

    return ckpt_root, export_root, milestone_root


def _compute_target_iters(
    iteration: int,
    global_step: int,
    steps_per_iter: int,
    *,
    total_steps: int,
    max_iters: int,
) -> int:
    """Compute target iteration count, handling cross-topology resume via remaining steps."""
    if total_steps > 0:
        remaining = max(0, total_steps - global_step)
        return iteration + (remaining + steps_per_iter - 1) // steps_per_iter
    return iteration + max_iters


def _prepare_tier3_cache_before_torch_import() -> bool:
    from microduck_tpu.rl.checkpoint import probe_tier3_cache_writable

    cache_root = os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "")
    if not cache_root:
        return False
    if probe_tier3_cache_writable(cache_root):
        return True
    print(
        f"[train] WARNING: TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT={cache_root!r} is not writable; "
        "disabling Tier-3 cache to avoid TorchTPU startup abort.",
        file=sys.stderr,
        flush=True,
    )
    os.environ.pop("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", None)
    return False


def _build_rollout_runner(
    wrapper: Any,
    spec: Any,
    bridge_cfg: Any,
    *,
    device: Any,
    compile_rollout: bool,
):
    import jax
    import jax.numpy as jnp
    import torch

    from microduck_tpu.bridge.fused_rollout import (
        RolloutBatch,
        make_jax_reset_fn,
        make_jax_rollout_fn,
        register_torch_tpu_ops,
    )
    from microduck_tpu.bridge.state_codec import (
        assert_no_aliased_storage,
        prepare_torch_donated_leaves,
    )

    if device.type == "tpu":
        reset_op, rollout_op = register_torch_tpu_ops(wrapper, spec, bridge_cfg)
        if compile_rollout:
            @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
            def compiled_rollout(s_leaves, a_params, o_mean, o_std, a_rngs):
                return rollout_op(s_leaves, a_params, o_mean, o_std, a_rngs)

            rollout_call = compiled_rollout
        else:
            rollout_call = rollout_op

        def reset_fn(env_rngs_np: np.ndarray, initial_elapsed: int):
            env_rngs = torch.from_numpy(np.array(env_rngs_np, dtype=np.uint32, copy=True)).to(device)
            init_el = torch.tensor(int(initial_elapsed), dtype=torch.int32, device=device)
            with torch.no_grad():
                leaves = reset_op(env_rngs, init_el)
            torch.accelerator.synchronize()
            leaves = prepare_torch_donated_leaves(leaves)
            assert_no_aliased_storage(leaves)
            torch.accelerator.synchronize()
            return leaves

        def step_fn(state_leaves, actor_params, obs_mean, obs_std, actor_rngs):
            with torch.no_grad():
                out = rollout_call(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
            next_leaves, next_rngs = out[0], out[1]
            batch = RolloutBatch(
                obs=out[2],
                priv_obs=out[3],
                terminal_priv_obs=out[4],
                actions=out[5],
                log_probs=out[6],
                rewards=out[7],
                dones=out[8],
                truncations=out[9],
                final_priv_obs=out[10],
            )
            return next_leaves, next_rngs, batch

        return reset_fn, step_fn

    # CPU fallback using compiled JAX CPU scan so train.py can be smoke-tested end-to-end on CPU.
    jax_reset = jax.jit(make_jax_reset_fn(wrapper, spec))
    jax_rollout = jax.jit(make_jax_rollout_fn(wrapper, spec))

    def cpu_reset_fn(env_rngs_np: np.ndarray, initial_elapsed: int):
        leaves = jax_reset(
            jnp.asarray(env_rngs_np, dtype=jnp.uint32),
            jnp.asarray(initial_elapsed, dtype=jnp.int32),
        )
        return [torch.from_numpy(np.array(leaf, copy=True)) for leaf in leaves]

    def cpu_step_fn(state_leaves, actor_params, obs_mean, obs_std, actor_rngs):
        out = jax_rollout(
            [jnp.asarray(t.detach().cpu().numpy()) for t in state_leaves],
            [jnp.asarray(p.detach().cpu().numpy()) for p in actor_params],
            jnp.asarray(obs_mean.detach().cpu().numpy()),
            jnp.asarray(obs_std.detach().cpu().numpy()),
            jnp.asarray(actor_rngs.detach().cpu().numpy(), dtype=jnp.uint32),
        )
        next_leaves = [torch.from_numpy(np.array(x, copy=True)) for x in out[0]]
        next_rngs = torch.from_numpy(np.array(out[1], dtype=np.uint32, copy=True))
        batch = RolloutBatch(
            obs=torch.from_numpy(np.array(out[2], copy=True)),
            priv_obs=torch.from_numpy(np.array(out[3], copy=True)),
            terminal_priv_obs=torch.from_numpy(np.array(out[4], copy=True)),
            actions=torch.from_numpy(np.array(out[5], copy=True)),
            log_probs=torch.from_numpy(np.array(out[6], copy=True)),
            rewards=torch.from_numpy(np.array(out[7], copy=True)),
            dones=torch.from_numpy(np.array(out[8], copy=True)),
            truncations=torch.from_numpy(np.array(out[9], copy=True)),
            final_priv_obs=torch.from_numpy(np.array(out[10], copy=True)),
        )
        return next_leaves, next_rngs, batch

    return cpu_reset_fn, cpu_step_fn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from microduck_tpu.envs.registry import SUPPORTED_TASKS

    parser = argparse.ArgumentParser(description="Train Microduck policy via TorchTPU asymmetric PPO.")
    parser.add_argument("--device", choices=["tpu", "cpu"], default="tpu")
    parser.add_argument("--task", choices=SUPPORTED_TASKS, default="velocity")
    parser.add_argument("--variant", default="walk")
    parser.add_argument("--num-envs", type=int, default=512, help="Per-core parallel environments.")
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--unroll-length", type=int, default=24)
    parser.add_argument("--jax-precision", choices=["default", "high", "highest"], default="highest")
    parser.add_argument("--mjx-jacobian", choices=["sparse", "dense", "auto"], default="sparse")
    parser.add_argument("--collision-mode", choices=["primitive", "mesh"], default="primitive")
    parser.add_argument("--assets-dir", type=str, default=None, help="Override Dec-2026 robot/microduck dir.")
    parser.add_argument("--trick-spec", type=str, default=None, help="JSON TrickSpec path for declarative_trick.")
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    # Training horizon
    parser.add_argument("--total-steps", type=int, default=0, help="Global env steps (0 = use --max-iters).")
    parser.add_argument("--max-iters", type=int, default=20, help="Max PPO iterations when --total-steps=0.")
    parser.add_argument("--max-wall-s", type=float, default=0.0, help="Graceful stop after N seconds (0 = unlimited).")

    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--desired-kl", type=float, default=0.01)
    parser.add_argument("--entropy-cost", type=float, default=0.01)
    parser.add_argument("--init-noise-std", type=float, default=1.0)
    parser.add_argument("--updates-per-batch", type=int, default=5)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile for debugging.")

    # Checkpointing & export
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit .pt path.")
    parser.add_argument(
        "--init-from-ckpt",
        type=str,
        default="",
        help=(
            "Optional local or gs:// .pt file or checkpoint directory (with latest.json) "
            "to warm-start actor weights + obs_norm (critic/optimizer stay fresh)."
        ),
    )
    parser.add_argument("--checkpoint-interval-s", type=float, default=600.0)
    parser.add_argument("--checkpoint-every-iters", type=int, default=0)
    parser.add_argument("--export-dir", type=str, default="", help="Local dir or gs:// URI for final ONNX bundle.")
    parser.add_argument(
        "--milestone-dir",
        type=str,
        default="",
        help="Local dir or gs:// URI for milestone ONNX exports (default: <export-dir>_milestones).",
    )
    parser.add_argument(
        "--export-every-iters",
        type=int,
        default=0,
        help="Save milestone ONNX under <milestone-dir>/iter_XXXXXX (never inside --export-dir).",
    )
    parser.add_argument("--export-name", type=str, default="", help="Optional manifest policy name override.")
    parser.add_argument("--save-metrics-json", type=str, default="", help="Optional local or gs:// path for training history JSON.")
    parser.add_argument("--log-every", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    run_start_time = time.monotonic()
    args = parse_args(argv)

    from microduck_tpu.config import (
        JAX_TO_TORCH_PRECISION,
        BridgeConfig,
        EnvConfig,
        PPOConfig,
        assert_jax_cpu_backend,
    )
    from microduck_tpu.envs.registry import default_export_metadata

    # Fail-fast CLI and config validation BEFORE initializing TPU/distributed state.
    if args.log_every < 1:
        raise ValueError(f"--log-every must be >= 1, got {args.log_every}.")
    if args.total_steps < 0 or args.max_iters < 0:
        raise ValueError("--total-steps and --max-iters must be non-negative.")
    if args.export_every_iters < 0 or args.checkpoint_every_iters < 0:
        raise ValueError("--export-every-iters and --checkpoint-every-iters must be non-negative.")
    if args.export_name and (
        "/" in args.export_name or args.export_name != args.export_name.strip()
    ):
        raise ValueError(f"--export-name must be a bare word without '/', got {args.export_name!r}.")
    if args.init_from_ckpt and not args.init_from_ckpt.strip():
        raise ValueError("--init-from-ckpt must not be whitespace-only.")

    ckpt_root, export_root, milestone_root = _resolve_output_dirs(
        args.checkpoint_dir, args.export_dir, args.milestone_dir
    )
    # Legacy stock microdux 'velocity' always uses unmodified mesh collisions.
    effective_collision_mode = "mesh" if args.task == "velocity" else args.collision_mode

    trick_hash = ""
    if args.trick_spec:
        trick_hash = hashlib.sha256(Path(args.trick_spec).read_bytes()).hexdigest()[:12]

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world_size < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {env_world_size}.")
    torch_prec = JAX_TO_TORCH_PRECISION[args.jax_precision]

    env_cfg = EnvConfig(
        task=args.task,
        variant=args.variant,
        num_envs=args.num_envs,
        global_num_envs=args.num_envs * env_world_size,
        episode_length=args.episode_length,
        nominal=args.nominal,
        mjx_jacobian=args.mjx_jacobian,
        collision_mode=effective_collision_mode,
        assets_dir=args.assets_dir,
        trick_spec_path=args.trick_spec,
    )
    bridge_cfg = BridgeConfig(
        unroll_length=args.unroll_length,
        jax_matmul_precision=args.jax_precision,
        torch_matmul_precision=torch_prec,
    )
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        desired_kl=args.desired_kl,
        entropy_cost=args.entropy_cost,
        init_noise_std=args.init_noise_std,
        updates_per_batch=args.updates_per_batch,
        num_minibatches=args.num_minibatches,
    )
    if args.device == "tpu":
        # Must check BEFORE importing jax, microdux, or torch (or any submodule that might).
        assert_jax_cpu_backend(check_env_only=True)
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    # Also validates declarative_trick's JSON TrickSpec before process-group init.
    export_defaults = default_export_metadata(env_cfg)

    if args.device == "tpu":
        _prepare_tier3_cache_before_torch_import()

    import jax
    import torch
    import torch.distributed as dist

    jax.config.update("jax_default_matmul_precision", args.jax_precision)
    torch.set_float32_matmul_precision(torch_prec)
    if args.device == "tpu":
        assert_jax_cpu_backend(check_env_only=False)

    # Distributed initialization (auto-detected via WORLD_SIZE > 1 from torchrun).
    is_distributed = env_world_size > 1
    if is_distributed:
        backend = "tpu_dist" if args.device == "tpu" else "gloo"
        dist.init_process_group(backend=backend)
    try:
        rank = dist.get_rank() if is_distributed else 0
        world_size = dist.get_world_size() if is_distributed else 1
        if world_size != env_world_size:
            env_cfg = EnvConfig(
                task=args.task,
                variant=args.variant,
                num_envs=args.num_envs,
                global_num_envs=args.num_envs * world_size,
                episode_length=args.episode_length,
                nominal=args.nominal,
                mjx_jacobian=args.mjx_jacobian,
                collision_mode=effective_collision_mode,
                assets_dir=args.assets_dir,
                trick_spec_path=args.trick_spec,
            )
        return _run_training(
            args,
            env_cfg=env_cfg,
            bridge_cfg=bridge_cfg,
            ppo_cfg=ppo_cfg,
            export_defaults=export_defaults,
            ckpt_root=ckpt_root,
            export_root=export_root,
            milestone_root=milestone_root,
            trick_hash=trick_hash,
            rank=rank,
            world_size=world_size,
            is_distributed=is_distributed,
            run_start_time=run_start_time,
        )
    finally:
        if is_distributed and dist.is_initialized():
            dist.destroy_process_group()


def _run_training(
    args: argparse.Namespace,
    *,
    env_cfg: Any,
    bridge_cfg: Any,
    ppo_cfg: Any,
    export_defaults: Any,
    ckpt_root: str,
    export_root: str,
    milestone_root: str,
    trick_hash: str,
    rank: int,
    world_size: int,
    is_distributed: bool,
    run_start_time: float,
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    from microduck_tpu.config import ExportConfig

    device = torch.device("tpu" if args.device == "tpu" else "cpu")
    torch.manual_seed(args.seed + rank)

    if device.type == "tpu":
        # Scope PyTorch AOTAutogradCache keys by TPU topology, world_size, and MJX bridge config.
        # Without this, running 1-core and 8-core jobs on the same host (or switching task/precision)
        # can reuse a pickled 1-device TorchTpuCompiledExecutable under an 8-core tpu_dist runtime.
        topo = os.environ.get("TORCH_TPU_TOPOLOGY", "")
        vis = os.environ.get("TPU_VISIBLE_DEVICES", "") if world_size == 1 else ""
        src_hash = _compute_env_cache_digest(args.assets_dir)
        cache_tag = (
            f"mduck_ws={world_size}_topo={topo}_vis={vis}"
            f"_task={args.task}_var={args.variant}_col={env_cfg.collision_mode}_nom={int(args.nominal)}"
            f"_n={args.num_envs}_ep={args.episode_length}_u={args.unroll_length}"
            f"_jac={args.mjx_jacobian}_jprec={args.jax_precision}_ts={trick_hash}_src={src_hash}"
        )
        if hasattr(torch.compiler, "config") and hasattr(torch.compiler.config, "cache_key_tag"):
            existing = str(torch.compiler.config.cache_key_tag or "")
            torch.compiler.config.cache_key_tag = f"{existing}:{cache_tag}" if existing else cache_tag

    from microduck_tpu.bridge.fused_rollout import build_bridge_spec
    from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
    from microduck_tpu.envs.registry import create_env
    from microduck_tpu.export.onnx_bundle import export_policy_bundle
    from microduck_tpu.rl.checkpoint import (
        GracefulStopSignal,
        load_checkpoint,
        read_latest_checkpoint_sha256,
        resolve_latest_checkpoint,
        save_checkpoint,
        write_bytes_atomic,
    )
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.normalizer import RunningNormalizer
    from microduck_tpu.rl.ppo import PPOTrainer

    env = create_env(env_cfg)
    wrapper = RolloutResetWrapper(
        env,
        num_envs=env_cfg.num_envs,
        episode_length=env_cfg.episode_length,
        global_num_envs=env_cfg.resolved_global_num_envs,
    )
    spec = build_bridge_spec(wrapper, bridge_cfg=bridge_cfg, ppo_cfg=ppo_cfg)

    model = ActorCritic(
        spec.obs_dim,
        spec.priv_dim,
        spec.action_dim,
        hidden_sizes=ppo_cfg.hidden_sizes,
        init_noise_std=ppo_cfg.init_noise_std,
        std_min=ppo_cfg.std_min,
        obs_norm_eps=ppo_cfg.obs_norm_eps,
    )
    obs_norm = RunningNormalizer(spec.obs_dim, eps=ppo_cfg.obs_norm_eps)
    priv_norm = RunningNormalizer(spec.priv_dim, eps=ppo_cfg.obs_norm_eps)
    trainer = PPOTrainer(
        model,
        obs_norm,
        priv_norm,
        ppo_cfg,
        device=device,
        compile_ppo=not args.no_compile,
        seed=args.seed + rank * 7919,
    )

    global_step = 0
    iteration = 0
    curriculum_elapsed = 0
    resumed_from: str | None = None
    warm_started_from: str | None = None

    # Resume logic (all ranks load the same committed checkpoint).
    resume_target: str | None = None
    if args.resume != "none":
        if args.resume == "auto" and args.checkpoint_dir:
            resume_target = resolve_latest_checkpoint(args.checkpoint_dir)
        elif args.resume != "auto":
            resume_target = args.resume

    if resume_target is not None:
        payload, _ = load_checkpoint(resume_target)
        trainer.load_state_dict(payload["trainer"])
        global_step = int(payload["global_step"])
        iteration = int(payload["iteration"])
        # Derive per-core PRESERVE counter so `elapsed * num_envs == global_step` across any world_size.
        curriculum_elapsed = min(global_step // env_cfg.num_envs, wrapper.max_elapsed)
        resumed_from = resume_target
        if rank == 0:
            print(
                f"[train] resumed from {resume_target} "
                f"(iter={iteration}, global_step={global_step}, curriculum_elapsed={curriculum_elapsed}, "
                f"lr={trainer.current_lr:.3e})",
                flush=True,
            )
    elif args.init_from_ckpt:
        init_uri = args.init_from_ckpt.strip()
        payload, _ = load_checkpoint(init_uri)
        ckpt_obs = payload.get("obs_dim")
        ckpt_act = payload.get("action_dim")
        if ckpt_obs is not None and int(ckpt_obs) != spec.obs_dim:
            raise ValueError(
                f"--init-from-ckpt obs_dim mismatch: checkpoint={ckpt_obs}, task={spec.obs_dim}."
            )
        if ckpt_act is not None and int(ckpt_act) != spec.action_dim:
            raise ValueError(
                f"--init-from-ckpt action_dim mismatch: checkpoint={ckpt_act}, task={spec.action_dim}."
            )
        trainer.warm_start_actor_from_state_dict(
            payload["trainer"],
            reset_noise_std=ppo_cfg.init_noise_std,
        )
        trainer.sync_initial_state(src_rank=0)
        warm_started_from = init_uri
        if rank == 0:
            print(
                f"[train] warm-started actor + obs_norm from {init_uri} "
                f"(reset_noise_std={ppo_cfg.init_noise_std:.3f}, fresh critic/optimizer)",
                flush=True,
            )
    else:
        trainer.sync_initial_state(src_rank=0)

    reset_fn, step_fn = _build_rollout_runner(
        wrapper,
        spec,
        bridge_cfg,
        device=device,
        compile_rollout=not args.no_compile,
    )

    # Rank-unique legacy uint32 RNG streams seeded deterministically from (seed, rank, iteration).
    env_seed = args.seed + rank * 100003 + iteration * 997
    actor_seed = args.seed + 500009 + rank * 100003 + iteration * 997
    env_rngs_np = np.array(make_legacy_rngs(env_seed, env_cfg.num_envs), dtype=np.uint32, copy=True)
    actor_rngs_np = np.array(make_legacy_rngs(actor_seed, env_cfg.num_envs), dtype=np.uint32, copy=True)
    actor_rngs = torch.from_numpy(actor_rngs_np).to(device)

    t_init = time.perf_counter()
    state_leaves = reset_fn(env_rngs_np, curriculum_elapsed)
    reset_s = time.perf_counter() - t_init

    if rank == 0:
        print(
            f"[train] ready: device={device} world_size={world_size} "
            f"local_envs={env_cfg.num_envs} global_envs={env_cfg.resolved_global_num_envs} "
            f"obs={spec.obs_dim} priv={spec.priv_dim} act={spec.action_dim} "
            f"col={env_cfg.collision_mode} jac={env_cfg.mjx_jacobian} "
            f"prec={args.jax_precision} reset_s={reset_s:.2f}s",
            flush=True,
        )

    stop_signal = GracefulStopSignal()
    stop_signal.install()

    steps_per_iter = bridge_cfg.unroll_length * env_cfg.resolved_global_num_envs
    target_iters = _compute_target_iters(
        iteration,
        global_step,
        steps_per_iter,
        total_steps=args.total_steps,
        max_iters=args.max_iters,
    )

    last_ckpt_time = time.monotonic()
    last_ckpt_uri: str | None = None
    stopped_by_signal = False
    stopped_by_wall = False
    iter_times: list[float] = []
    history: list[dict[str, Any]] = []
    last_metrics = None
    commit, dirty = _git_metadata()

    def _make_export_cfg() -> ExportConfig:
        return ExportConfig(
            obs_dim=spec.obs_dim,
            action_dim=spec.action_dim,
            layout="mouth-v1" if (spec.obs_dim, spec.action_dim) == (65, 15) else None,
            task_id=export_defaults.task_id,
            kind=export_defaults.kind,
            slot=export_defaults.slot,
            duration_s=export_defaults.duration_s,
            unwind_s=export_defaults.unwind_s,
            name=args.export_name or export_defaults.name,
        )

    def _export_snapshot(dest_dir: str, *, ckpt_sha: str = "") -> str:
        onnx_path, _ = export_policy_bundle(
            trainer.model.actor,
            trainer.obs_norm.mean,
            trainer.obs_norm.std,
            _make_export_cfg(),
            dest_dir,
            description=export_defaults.description,
            checkpoint_sha256=ckpt_sha,
            checkpoint_step=global_step,
            export_commit=commit,
            export_dirty=dirty,
            twist_help=export_defaults.twist_help,
            head_help=export_defaults.head_help,
        )
        return str(onnx_path)

    try:
        while iteration < target_iters:
            t_iter = time.perf_counter()
            obs_mean, obs_std = trainer.obs_norm.frozen_stats()
            actor_params = trainer.model.actor.flat_params()

            state_leaves, actor_rngs, batch = step_fn(
                state_leaves, actor_params, obs_mean, obs_std, actor_rngs
            )
            metrics = trainer.update(batch, obs_mean, obs_std)

            if device.type == "tpu":
                torch.accelerator.synchronize()

            dt = time.perf_counter() - t_iter
            iter_times.append(dt)
            iteration += 1
            global_step += steps_per_iter
            # Matches RolloutResetWrapper, which advances PRESERVE by world_size per step so
            # `elapsed * env_cfg.num_envs == global_step` (clamped to avoid int32 overflow).
            curriculum_elapsed = min(global_step // env_cfg.num_envs, wrapper.max_elapsed)
            last_metrics = metrics

            if rank == 0 and (iteration % args.log_every == 0 or iteration == target_iters or iteration == 1):
                hbm_str = ""
                hbm_mb = 0.0
                if device.type == "tpu":
                    hbm_mb = torch.accelerator.memory_allocated() / (1024**2)
                    hbm_str = f" hbm={hbm_mb:.1f}MiB"
                sps = steps_per_iter / dt
                history.append(
                    {
                        "iter": iteration,
                        "global_step": global_step,
                        "dt_s": round(dt, 4),
                        "sps": round(sps, 1),
                        "mean_reward": round(metrics.mean_reward, 6),
                        "done_fraction": round(metrics.done_fraction, 5),
                        "truncation_fraction": round(metrics.truncation_fraction, 5),
                        "loss": round(metrics.loss, 5),
                        "entropy": round(metrics.entropy, 4),
                        "approx_kl": round(metrics.approx_kl, 6),
                        "epoch0_kl": metrics.epoch0_kl,
                        "lr": metrics.learning_rate,
                        "grad_norm": round(metrics.grad_norm, 4),
                        "hbm_mib": round(hbm_mb, 1),
                    }
                )
                print(
                    f"[train] iter={iteration}/{target_iters} step={global_step:,} "
                    f"sps={sps:,.1f} dt={dt:.2f}s "
                    f"rew={metrics.mean_reward:.4f} done={metrics.done_fraction:.3f} "
                    f"ent={metrics.entropy:.2f} loss={metrics.loss:.4f} kl={metrics.approx_kl:.5f} "
                    f"ep0_kl={metrics.epoch0_kl:.2e} lr={metrics.learning_rate:.2e} "
                    f"gn={metrics.grad_norm:.3f}{hbm_str}",
                    flush=True,
                )

            if milestone_root and args.export_every_iters > 0 and (
                iteration == 1 or iteration % args.export_every_iters == 0
            ):
                if rank == 0:
                    ms_dir = f"{milestone_root}/iter_{iteration:06d}"
                    ms_uri = _export_snapshot(ms_dir)
                    print(f"[train] exported milestone -> {ms_uri}", flush=True)
                if is_distributed:
                    dist.barrier()

            # Coordinated SIGTERM check at clean step boundary (zero mid-collective deadlocks).
            if stop_signal.should_stop(device):
                stopped_by_signal = True
                if rank == 0:
                    print(f"[train] SIGTERM/SIGINT received at iter={iteration}; saving final checkpoint.", flush=True)
                if args.checkpoint_dir:
                    last_ckpt_uri = save_checkpoint(
                        args.checkpoint_dir,
                        trainer_state=trainer.state_dict(),
                        global_step=global_step,
                        iteration=iteration,
                        curriculum_elapsed=curriculum_elapsed,
                        env_cfg=env_cfg,
                        bridge_cfg=bridge_cfg,
                        ppo_cfg=ppo_cfg,
                        obs_dim=spec.obs_dim,
                        priv_dim=spec.priv_dim,
                        action_dim=spec.action_dim,
                        rank=rank,
                    )
                break

            # Coordinated wall-clock budget check (prevents hard Kueue timeout mid-step).
            if args.max_wall_s > 0:
                wall_hit = rank == 0 and (time.monotonic() - run_start_time) >= args.max_wall_s
                wflag = torch.tensor([1 if wall_hit else 0], dtype=torch.int32, device=device)
                if is_distributed:
                    dist.all_reduce(wflag, op=dist.ReduceOp.MAX)
                if int(wflag.cpu().item()) > 0:
                    stopped_by_wall = True
                    if rank == 0:
                        print(f"[train] max_wall_s={args.max_wall_s:.0f}s reached at iter={iteration}; stopping cleanly.", flush=True)
                    break

            # Periodic atomic checkpoint (rank 0 writes, all ranks sync on wall-clock/iter condition).
            need_ckpt = False
            if args.checkpoint_dir:
                if args.checkpoint_every_iters > 0 and iteration % args.checkpoint_every_iters == 0:
                    need_ckpt = True
                elif args.checkpoint_interval_s > 0:
                    elapsed_since = time.monotonic() - last_ckpt_time
                    flag = torch.tensor(
                        [1 if (rank == 0 and elapsed_since >= args.checkpoint_interval_s) else 0],
                        dtype=torch.int32,
                        device=device,
                    )
                    if is_distributed:
                        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    need_ckpt = bool(int(flag.cpu().item()) > 0)

            if need_ckpt and args.checkpoint_dir:
                last_ckpt_uri = save_checkpoint(
                    args.checkpoint_dir,
                    trainer_state=trainer.state_dict(),
                    global_step=global_step,
                    iteration=iteration,
                    curriculum_elapsed=curriculum_elapsed,
                    env_cfg=env_cfg,
                    bridge_cfg=bridge_cfg,
                    ppo_cfg=ppo_cfg,
                    obs_dim=spec.obs_dim,
                    priv_dim=spec.priv_dim,
                    action_dim=spec.action_dim,
                    rank=rank,
                )
                last_ckpt_time = time.monotonic()
                if rank == 0:
                    print(f"[train] saved checkpoint -> {last_ckpt_uri}", flush=True)

        # Save final checkpoint at end of run if not already saved on this step.
        if args.checkpoint_dir and not stopped_by_signal:
            last_ckpt_uri = save_checkpoint(
                args.checkpoint_dir,
                trainer_state=trainer.state_dict(),
                global_step=global_step,
                iteration=iteration,
                curriculum_elapsed=curriculum_elapsed,
                env_cfg=env_cfg,
                bridge_cfg=bridge_cfg,
                ppo_cfg=ppo_cfg,
                obs_dim=spec.obs_dim,
                priv_dim=spec.priv_dim,
                action_dim=spec.action_dim,
                rank=rank,
            )

        # Optional rank-0 ONNX + manifest-v2 bundle export (local or gs://).
        exported_onnx = ""
        if export_root:
            if rank == 0:
                ckpt_sha = ""
                if last_ckpt_uri:
                    if str(last_ckpt_uri).startswith("gs://"):
                        ckpt_sha = read_latest_checkpoint_sha256(ckpt_root) or ""
                    else:
                        ckpt_sha = hashlib.sha256(Path(last_ckpt_uri).read_bytes()).hexdigest()
                exported_onnx = _export_snapshot(export_root, ckpt_sha=ckpt_sha)
                print(f"[train] exported final bundle -> {exported_onnx}", flush=True)
            if is_distributed:
                dist.barrier()

        steady_times = iter_times[1:] if len(iter_times) > 1 else iter_times
        steady_sps = (
            steps_per_iter / (sum(steady_times) / len(steady_times))
            if steady_times
            else 0.0
        )

        # Verify DDP parameter & normalizer agreement across ranks (max abs diff across ranks).
        ddp_max_param_diff = 0.0
        if is_distributed:
            with torch.no_grad():
                flat_p = torch.cat([p.detach().reshape(-1) for p in trainer.model.parameters()])
                flat_n = torch.cat(
                    [
                        trainer.obs_norm.mean.reshape(-1),
                        trainer.obs_norm.m2.reshape(-1),
                        trainer.obs_norm.count.reshape(-1),
                    ]
                )
                probe = torch.cat([flat_p, flat_n])
                p_min = probe.clone()
                p_max = probe.clone()
                dist.all_reduce(p_min, op=dist.ReduceOp.MIN)
                dist.all_reduce(p_max, op=dist.ReduceOp.MAX)
                ddp_max_param_diff = float((p_max - p_min).abs().max().cpu().item())

        result = {
            "device": str(device),
            "world_size": world_size,
            "local_envs": env_cfg.num_envs,
            "global_envs": env_cfg.resolved_global_num_envs,
            "iterations": iteration,
            "global_step": global_step,
            "curriculum_elapsed": curriculum_elapsed,
            "resumed_from": resumed_from,
            "warm_started_from": warm_started_from,
            "last_checkpoint": last_ckpt_uri,
            "exported_onnx": exported_onnx,
            "stopped_by_signal": stopped_by_signal,
            "stopped_by_wall": stopped_by_wall,
            "task": env_cfg.task,
            "variant": env_cfg.variant,
            "collision_mode": env_cfg.collision_mode,
            "iter0_s": round(iter_times[0], 3) if iter_times else 0.0,
            "steady_iter_s": round(sum(steady_times) / len(steady_times), 3) if steady_times else 0.0,
            "steady_steps_per_s": round(steady_sps, 1),
            "final_lr": trainer.current_lr,
            "final_mean_reward": round(last_metrics.mean_reward, 5) if last_metrics else 0.0,
            "final_epoch0_kl": last_metrics.epoch0_kl if last_metrics else 0.0,
            "ddp_max_param_diff": ddp_max_param_diff,
        }
        if rank == 0:
            if args.save_metrics_json:
                write_bytes_atomic(
                    args.save_metrics_json,
                    (json.dumps({"summary": result, "history": history}, indent=2) + "\n").encode("utf-8"),
                )
            print("TRAIN_RESULT_JSON=" + json.dumps(result), flush=True)
        if is_distributed:
            dist.barrier()
        return result
    finally:
        stop_signal.uninstall()


if __name__ == "__main__":
    main()
