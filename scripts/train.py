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
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
        return commit, dirty
    except Exception:  # noqa: BLE001
        return "", False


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
    parser = argparse.ArgumentParser(description="Train Microduck policy via TorchTPU asymmetric PPO.")
    parser.add_argument("--device", choices=["tpu", "cpu"], default="tpu")
    parser.add_argument("--task", default="velocity")
    parser.add_argument("--variant", default="walk")
    parser.add_argument("--num-envs", type=int, default=512, help="Per-core parallel environments.")
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--unroll-length", type=int, default=24)
    parser.add_argument("--jax-precision", choices=["default", "high", "highest"], default="highest")
    parser.add_argument("--mjx-jacobian", choices=["sparse", "dense", "auto"], default="sparse")
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    # Training horizon
    parser.add_argument("--total-steps", type=int, default=0, help="Global env steps (0 = use --max-iters).")
    parser.add_argument("--max-iters", type=int, default=20, help="Max PPO iterations when --total-steps=0.")

    # PPO hyperparameters
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--desired-kl", type=float, default=0.01)
    parser.add_argument("--updates-per-batch", type=int, default=5)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile for debugging.")

    # Checkpointing & export
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--resume", type=str, default="auto", help="'auto', 'none', or explicit .pt path.")
    parser.add_argument("--checkpoint-interval-s", type=float, default=600.0)
    parser.add_argument("--checkpoint-every-iters", type=int, default=0)
    parser.add_argument("--export-dir", type=str, default="")
    parser.add_argument("--log-every", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)

    from microduck_tpu.config import (
        BridgeConfig,
        EnvConfig,
        ExportConfig,
        JAX_TO_TORCH_PRECISION,
        PPOConfig,
        assert_jax_cpu_backend,
    )

    if args.device == "tpu":
        # Must check BEFORE importing jax, microdux, or torch.
        assert_jax_cpu_backend(check_env_only=True)
        _prepare_tier3_cache_before_torch_import()
    else:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import torch
    import torch.distributed as dist

    torch_prec = JAX_TO_TORCH_PRECISION[args.jax_precision]
    jax.config.update("jax_default_matmul_precision", args.jax_precision)
    torch.set_float32_matmul_precision(torch_prec)
    if args.device == "tpu":
        assert_jax_cpu_backend(check_env_only=False)

    # Distributed initialization (auto-detected via WORLD_SIZE > 1 from torchrun).
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = env_world_size > 1
    if is_distributed:
        backend = "tpu_dist" if args.device == "tpu" else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1

    device = torch.device("tpu" if args.device == "tpu" else "cpu")
    torch.manual_seed(args.seed + rank)

    if device.type == "tpu":
        # Scope PyTorch AOTAutogradCache keys by TPU topology, world_size, and MJX bridge config.
        # Without this, running 1-core and 8-core jobs on the same host (or switching task/precision)
        # can reuse a pickled 1-device TorchTpuCompiledExecutable under an 8-core tpu_dist runtime.
        topo = os.environ.get("TORCH_TPU_TOPOLOGY", "")
        vis = os.environ.get("TPU_VISIBLE_DEVICES", "") if world_size == 1 else ""
        cache_tag = (
            f"mduck_ws={world_size}_topo={topo}_vis={vis}"
            f"_task={args.task}_var={args.variant}_nom={int(args.nominal)}"
            f"_ep={args.episode_length}_u={args.unroll_length}"
            f"_jac={args.mjx_jacobian}_jprec={args.jax_precision}"
        )
        if hasattr(torch.compiler, "config") and hasattr(torch.compiler.config, "cache_key_tag"):
            existing = str(torch.compiler.config.cache_key_tag or "")
            torch.compiler.config.cache_key_tag = f"{existing}:{cache_tag}" if existing else cache_tag

    from microduck_tpu.bridge.fused_rollout import build_bridge_spec, create_microdux_env
    from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
    from microduck_tpu.export.onnx_bundle import export_policy_bundle
    from microduck_tpu.rl.checkpoint import (
        GracefulStopSignal,
        load_checkpoint,
        resolve_latest_checkpoint,
        save_checkpoint,
    )
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.normalizer import RunningNormalizer
    from microduck_tpu.rl.ppo import PPOTrainer

    env_cfg = EnvConfig(
        task=args.task,
        variant=args.variant,
        num_envs=args.num_envs,
        global_num_envs=args.num_envs * world_size,
        episode_length=args.episode_length,
        nominal=args.nominal,
        mjx_jacobian=args.mjx_jacobian,
    )
    bridge_cfg = BridgeConfig(
        unroll_length=args.unroll_length,
        jax_matmul_precision=args.jax_precision,
        torch_matmul_precision=torch_prec,
    )
    ppo_cfg = PPOConfig(
        learning_rate=args.lr,
        desired_kl=args.desired_kl,
        updates_per_batch=args.updates_per_batch,
        num_minibatches=args.num_minibatches,
    )

    env = create_microdux_env(env_cfg)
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
        curriculum_elapsed = int(payload["curriculum_elapsed"])
        resumed_from = resume_target
        if rank == 0:
            print(
                f"[train] resumed from {resume_target} "
                f"(iter={iteration}, global_step={global_step}, curriculum_elapsed={curriculum_elapsed}, "
                f"lr={trainer.current_lr:.3e})",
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
            f"jac={env_cfg.mjx_jacobian} prec={args.jax_precision} reset_s={reset_s:.2f}s",
            flush=True,
        )

    stop_signal = GracefulStopSignal()
    stop_signal.install()

    steps_per_iter = bridge_cfg.unroll_length * env_cfg.resolved_global_num_envs
    target_iters = (
        max(1, (args.total_steps + steps_per_iter - 1) // steps_per_iter)
        if args.total_steps > 0
        else iteration + args.max_iters
    )

    last_ckpt_time = time.monotonic()
    last_ckpt_uri: str | None = None
    stopped_by_signal = False
    iter_times: list[float] = []
    last_metrics = None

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
            curriculum_elapsed = global_step // env_cfg.resolved_global_num_envs
            last_metrics = metrics

            if rank == 0 and (iteration % args.log_every == 0 or iteration == target_iters):
                hbm_str = ""
                if device.type == "tpu":
                    hbm_mb = torch.accelerator.memory_allocated() / (1024**2)
                    hbm_str = f" hbm={hbm_mb:.1f}MiB"
                print(
                    f"[train] iter={iteration}/{target_iters} step={global_step:,} "
                    f"sps={steps_per_iter / dt:,.1f} dt={dt:.2f}s "
                    f"rew={metrics.mean_reward:.4f} done={metrics.done_fraction:.3f} "
                    f"loss={metrics.loss:.4f} kl={metrics.approx_kl:.5f} "
                    f"ep0_kl={metrics.epoch0_kl:.2e} lr={metrics.learning_rate:.2e} "
                    f"gn={metrics.grad_norm:.3f}{hbm_str}",
                    flush=True,
                )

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

        # Optional rank-0 ONNX + manifest-v2 bundle export.
        exported_onnx = ""
        if args.export_dir and rank == 0:
            commit, dirty = _git_metadata()
            ckpt_sha = ""
            if last_ckpt_uri and not str(last_ckpt_uri).startswith("gs://"):
                import hashlib

                ckpt_sha = hashlib.sha256(Path(last_ckpt_uri).read_bytes()).hexdigest()
            export_cfg = ExportConfig(
                obs_dim=spec.obs_dim,
                action_dim=spec.action_dim,
                layout="mouth-v1" if (spec.obs_dim, spec.action_dim) == (65, 15) else None,
            )
            onnx_path, _ = export_policy_bundle(
                trainer.model.actor,
                trainer.obs_norm.mean,
                trainer.obs_norm.std,
                export_cfg,
                args.export_dir,
                checkpoint_sha256=ckpt_sha,
                export_commit=commit,
                export_dirty=dirty,
            )
            exported_onnx = str(onnx_path)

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
            "last_checkpoint": last_ckpt_uri,
            "exported_onnx": exported_onnx,
            "stopped_by_signal": stopped_by_signal,
            "iter0_s": round(iter_times[0], 3) if iter_times else 0.0,
            "steady_iter_s": round(sum(steady_times) / len(steady_times), 3) if steady_times else 0.0,
            "steady_steps_per_s": round(steady_sps, 1),
            "final_lr": trainer.current_lr,
            "final_mean_reward": round(last_metrics.mean_reward, 5) if last_metrics else 0.0,
            "final_epoch0_kl": last_metrics.epoch0_kl if last_metrics else 0.0,
            "ddp_max_param_diff": ddp_max_param_diff,
        }
        if rank == 0:
            print("TRAIN_RESULT_JSON=" + json.dumps(result), flush=True)
        return result
    finally:
        stop_signal.uninstall()
        if is_distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
