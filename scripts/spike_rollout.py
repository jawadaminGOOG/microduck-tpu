"""Slice 1 TPU v7x spike: fused 24-step jax_op parity, donation, throughput, and concurrency test.

Run modes (always invoke each mode in its own fresh process so JAX/TorchTPU env vars lock cleanly):
  1. Pure-JAX 1-core TPU baseline:
       TPU_VISIBLE_CHIPS=0 TPU_HOST_BOUNDS=1,1,1,1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1,1 \
       TPU_PROCESS_BOUNDS=1,1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1,1 \
       ALLOW_MULTIPLE_LIBTPU_LOAD=1 JAX_PLATFORMS=tpu \
       python3 scripts/spike_rollout.py --mode jax-baseline --num-envs 4096 --out-ref /tmp/jax_ref.npz

  2. Hybrid TorchTPU 1-core fused-rollout parity + throughput + donation check:
       JAX_PLATFORMS=cpu TPU_VISIBLE_DEVICES=0 TORCH_TPU_TOPOLOGY="1,1,1,1" \
       python3 scripts/spike_rollout.py --mode torchtpu --num-envs 4096 --ref /tmp/jax_ref.npz

  3. Concurrent same-chip / 8x1-core smoke test:
       python3 scripts/spike_rollout.py --mode concurrent --num-procs 8
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _make_deterministic_actor_params_np(
    obs_dim: int,
    action_dim: int,
    hidden_sizes: tuple[int, ...] = (512, 256, 128),
    seed: int = 123,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    dims = (obs_dim, *hidden_sizes, action_dim)
    params: list[np.ndarray] = []
    for i in range(len(dims) - 1):
        in_d, out_d = dims[i], dims[i + 1]
        scale = np.float32(np.sqrt(2.0 / in_d) * (0.01 if i == len(dims) - 2 else 1.0))
        w = (rng.standard_normal((out_d, in_d)).astype(np.float32)) * scale
        b = np.zeros((out_d,), dtype=np.float32)
        params.extend([w, b])
    params.append(np.ones((action_dim,), dtype=np.float32))
    return params


def _run_jax_baseline(args: argparse.Namespace) -> dict:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", args.jax_precision)
    print(f"[jax-baseline] backend={jax.default_backend()} devices={jax.devices()} prec={args.jax_precision}", flush=True)

    from microduck_tpu.bridge.fused_rollout import (
        build_bridge_spec,
        create_microdux_env,
        make_jax_reset_fn,
        make_jax_rollout_fn,
    )
    from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
    from microduck_tpu.config import BridgeConfig, EnvConfig, PPOConfig, JAX_TO_TORCH_PRECISION

    env_cfg = EnvConfig(
        num_envs=args.num_envs,
        episode_length=args.episode_length,
        nominal=args.nominal,
        mjx_jacobian=args.mjx_jacobian,
    )
    bridge_cfg = BridgeConfig(
        unroll_length=args.unroll_length,
        jax_matmul_precision=args.jax_precision,
        torch_matmul_precision=JAX_TO_TORCH_PRECISION[args.jax_precision],
    )
    ppo_cfg = PPOConfig()

    env = create_microdux_env(env_cfg)
    wrapper = RolloutResetWrapper(
        env, num_envs=env_cfg.num_envs, episode_length=env_cfg.episode_length
    )
    spec = build_bridge_spec(wrapper, bridge_cfg=bridge_cfg, ppo_cfg=ppo_cfg)

    reset_fn = jax.jit(make_jax_reset_fn(wrapper, spec))
    rollout_fn = jax.jit(make_jax_rollout_fn(wrapper, spec), donate_argnums=(0,))

    env_rngs = make_legacy_rngs(args.seed, env_cfg.num_envs)
    actor_rngs = make_legacy_rngs(args.seed + 1000, env_cfg.num_envs)
    actor_params = [
        jnp.asarray(p)
        for p in _make_deterministic_actor_params_np(spec.obs_dim, spec.action_dim, ppo_cfg.hidden_sizes)
    ]
    obs_mean = jnp.zeros((spec.obs_dim,), dtype=jnp.float32)
    obs_std = jnp.ones((spec.obs_dim,), dtype=jnp.float32)

    t0 = time.perf_counter()
    state_leaves = reset_fn(env_rngs, jnp.asarray(0, dtype=jnp.int32))
    jax.block_until_ready(state_leaves)
    reset_compile_s = time.perf_counter() - t0
    print(f"[jax-baseline] reset_compile_s={reset_compile_s:.2f}s", flush=True)

    # First rollout call pays XLA compilation.
    t1 = time.perf_counter()
    out = rollout_fn(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
    jax.block_until_ready(out[2])
    rollout_compile_s = time.perf_counter() - t1
    print(f"[jax-baseline] rollout_compile_s={rollout_compile_s:.2f}s", flush=True)

    state_leaves, actor_rngs = out[0], out[1]
    parity_obs = [np.asarray(out[2][:, :16])]
    parity_act = [np.asarray(out[5][:, :16])]
    parity_logp = [np.asarray(out[6][:, :16])]
    parity_rew = [np.asarray(out[7][:, :16])]
    parity_done = [np.asarray(out[8][:, :16])]
    parity_trunc = [np.asarray(out[9][:, :16])]

    # Complete parity_scans fused scans (e.g., 5 * 24 = 120 control steps) for parity reference.
    for scan_i in range(1, args.parity_scans):
        ts = time.perf_counter()
        out = rollout_fn(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
        jax.block_until_ready(out[2])
        dt = time.perf_counter() - ts
        print(
            f"[jax-baseline] parity scan {scan_i + 1}/{args.parity_scans}: {dt:.3f}s "
            f"({args.unroll_length * args.num_envs / dt:,.1f} steps/s)",
            flush=True,
        )
        state_leaves, actor_rngs = out[0], out[1]
        parity_obs.append(np.asarray(out[2][:, :16]))
        parity_act.append(np.asarray(out[5][:, :16]))
        parity_logp.append(np.asarray(out[6][:, :16]))
        parity_rew.append(np.asarray(out[7][:, :16]))
        parity_done.append(np.asarray(out[8][:, :16]))
        parity_trunc.append(np.asarray(out[9][:, :16]))

    if args.out_ref:
        np.savez(
            args.out_ref,
            obs=np.concatenate(parity_obs, axis=0),
            actions=np.concatenate(parity_act, axis=0),
            log_probs=np.concatenate(parity_logp, axis=0),
            rewards=np.concatenate(parity_rew, axis=0),
            dones=np.concatenate(parity_done, axis=0),
            truncations=np.concatenate(parity_trunc, axis=0),
        )
        print(f"[jax-baseline] saved {args.parity_scans * args.unroll_length}-step parity ref to {args.out_ref}", flush=True)

    # Steady-state benchmark.
    jax.block_until_ready(state_leaves)
    t_bench = time.perf_counter()
    for it in range(args.bench_iters):
        out = rollout_fn(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
        state_leaves, actor_rngs = out[0], out[1]
        if args.bench_iters <= 10 or (it + 1) % 100 == 0:
            jax.block_until_ready(out[2])
            so_far = time.perf_counter() - t_bench
            print(
                f"[jax-baseline] bench {it + 1}/{args.bench_iters}: "
                f"{(it + 1) * args.unroll_length * args.num_envs / so_far:,.1f} steps/s",
                flush=True,
            )
    jax.block_until_ready(out[2])
    elapsed = time.perf_counter() - t_bench
    total_ctrl_steps = args.bench_iters * args.unroll_length * args.num_envs
    steps_per_s = total_ctrl_steps / elapsed

    result = {
        "mode": "jax-baseline",
        "num_envs": args.num_envs,
        "unroll_length": args.unroll_length,
        "jax_precision": args.jax_precision,
        "mjx_jacobian": args.mjx_jacobian,
        "num_donated_leaves": spec.codec.num_donated,
        "num_empty_leaves": spec.codec.num_empty,
        "reset_compile_s": round(reset_compile_s, 3),
        "rollout_compile_s": round(rollout_compile_s, 3),
        "bench_iters": args.bench_iters,
        "bench_elapsed_s": round(elapsed, 3),
        "control_steps_per_s": round(steps_per_s, 1),
    }
    print("RESULT_JSON=" + json.dumps(result), flush=True)
    return result


def _run_torchtpu(args: argparse.Namespace) -> dict:
    from microduck_tpu.config import (
        BridgeConfig,
        EnvConfig,
        JAX_TO_TORCH_PRECISION,
        PPOConfig,
        assert_jax_cpu_backend,
    )

    # MUST check before importing jax or microdux!
    assert_jax_cpu_backend(check_env_only=True)

    import jax
    import jax.export
    import torch

    torch_prec = JAX_TO_TORCH_PRECISION[args.jax_precision]
    jax.config.update("jax_default_matmul_precision", args.jax_precision)
    torch.set_float32_matmul_precision(torch_prec)
    assert_jax_cpu_backend(check_env_only=False)

    device = torch.device("tpu")
    print(
        f"[torchtpu] jax_backend={jax.default_backend()} torch_device={device} "
        f"props={torch.tpu.get_device_properties().name} jax_prec={args.jax_precision} "
        f"torch_prec={torch.get_float32_matmul_precision()}",
        flush=True,
    )

    from microduck_tpu.bridge.fused_rollout import (
        build_bridge_spec,
        create_microdux_env,
        make_jax_rollout_fn,
        register_torch_tpu_ops,
    )
    from microduck_tpu.bridge.reset_wrapper import RolloutResetWrapper, make_legacy_rngs
    from microduck_tpu.bridge.state_codec import (
        assert_no_aliased_storage,
        prepare_torch_donated_leaves,
    )
    from microduck_tpu.rl.networks import Actor

    env_cfg = EnvConfig(
        num_envs=args.num_envs,
        episode_length=args.episode_length,
        nominal=args.nominal,
        mjx_jacobian=args.mjx_jacobian,
    )
    bridge_cfg = BridgeConfig(
        unroll_length=args.unroll_length,
        jax_matmul_precision=args.jax_precision,
        torch_matmul_precision=torch_prec,
    )
    ppo_cfg = PPOConfig()

    env = create_microdux_env(env_cfg)
    wrapper = RolloutResetWrapper(
        env, num_envs=env_cfg.num_envs, episode_length=env_cfg.episode_length
    )
    spec = build_bridge_spec(wrapper, bridge_cfg=bridge_cfg, ppo_cfg=ppo_cfg)
    print(
        f"[torchtpu] spec: num_envs={spec.num_envs} obs={spec.obs_dim} priv={spec.priv_dim} "
        f"act={spec.action_dim} donated_leaves={spec.codec.num_donated} empty_leaves={spec.codec.num_empty}",
        flush=True,
    )

    # Measure raw jax.export trace time and MLIR bytecode size for rollout_fn.
    t_exp = time.perf_counter()
    rollout_jax_fn = make_jax_rollout_fn(wrapper, spec)
    actor_np = _make_deterministic_actor_params_np(spec.obs_dim, spec.action_dim, ppo_cfg.hidden_sizes)
    with jax._src.config.export_ignore_forward_compatibility(True):
        exported = jax.export.export(
            jax.jit(rollout_jax_fn, donate_argnums=(0,)),
            platforms=["tpu"],
            disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")],
        )(
            [jax.ShapeDtypeStruct(s, d) for s, d in zip(spec.codec.donated_shapes, spec.codec.donated_dtypes)],
            [jax.ShapeDtypeStruct(p.shape, p.dtype) for p in actor_np],
            jax.ShapeDtypeStruct((spec.obs_dim,), np.float32),
            jax.ShapeDtypeStruct((spec.obs_dim,), np.float32),
            jax.ShapeDtypeStruct((spec.num_envs, 2), np.uint32),
        )
    export_time_s = time.perf_counter() - t_exp
    mlir_bytes = len(exported.mlir_module_serialized)
    print(f"[torchtpu] jax.export time={export_time_s:.2f}s mlir_serialized={mlir_bytes / 1e6:.2f} MB", flush=True)

    reset_op, rollout_op = register_torch_tpu_ops(wrapper, spec, bridge_cfg)

    # Optional static verification via torch.tpu.pallas.verifier (if exposed in this build).
    verifier_status = "unavailable"
    verifier_mod = getattr(torch.tpu.pallas, "verifier", None)
    if verifier_mod is not None:
        try:
            mode = getattr(verifier_mod.VerificationMode, "STATIC", None)
            report = verifier_mod.verify(
                rollout_op,
                (
                    [torch.empty(s, dtype=torch.float32) if d == np.float32 else torch.zeros(s, dtype=torch.uint32) if d == np.uint32 else torch.zeros(s, dtype=torch.int32) if d == np.int32 else torch.zeros(s, dtype=torch.bool) for s, d in zip(spec.codec.donated_shapes, spec.codec.donated_dtypes)],
                    [torch.from_numpy(p) for p in actor_np],
                    torch.zeros((spec.obs_dim,), dtype=torch.float32),
                    torch.ones((spec.obs_dim,), dtype=torch.float32),
                    torch.zeros((spec.num_envs, 2), dtype=torch.uint32),
                ),
                mode=mode,
            )
            verifier_status = f"passed:{report}"
        except Exception as exc:  # noqa: BLE001
            verifier_status = f"note:{type(exc).__name__}:{exc}"
    print(f"[torchtpu] pallas.verifier={verifier_status}", flush=True)

    # Build PyTorch Actor on TPU with identical deterministic weights.
    actor = Actor(
        spec.obs_dim,
        spec.action_dim,
        hidden_sizes=ppo_cfg.hidden_sizes,
        init_noise_std=ppo_cfg.init_noise_std,
        std_min=ppo_cfg.std_min,
        obs_norm_eps=ppo_cfg.obs_norm_eps,
    ).to(device)
    with torch.no_grad():
        for i, layer in enumerate(actor.layers):
            layer.weight.copy_(torch.from_numpy(actor_np[2 * i]).to(device))
            layer.bias.copy_(torch.from_numpy(actor_np[2 * i + 1]).to(device))
        actor.std.copy_(torch.from_numpy(actor_np[-1]).to(device))
    actor_params = [p.detach() for p in actor.flat_params()]

    obs_mean = torch.zeros((spec.obs_dim,), dtype=torch.float32, device=device)
    obs_std = torch.ones((spec.obs_dim,), dtype=torch.float32, device=device)

    env_rngs_np = np.array(make_legacy_rngs(args.seed, env_cfg.num_envs), dtype=np.uint32, copy=True)
    actor_rngs_np = np.array(make_legacy_rngs(args.seed + 1000, env_cfg.num_envs), dtype=np.uint32, copy=True)
    env_rngs = torch.from_numpy(env_rngs_np).to(device)
    actor_rngs = torch.from_numpy(actor_rngs_np).to(device)
    init_elapsed = torch.zeros((), dtype=torch.int32, device=device)

    if args.exec_mode == "compiled":
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def rollout_call(s_leaves, a_params, o_mean, o_std, a_rngs):
            return rollout_op(s_leaves, a_params, o_mean, o_std, a_rngs)
    else:
        rollout_call = rollout_op

    free_b, total_b = torch.accelerator.get_memory_info()
    leaf_total_mb = sum(
        int(np.prod(s)) * np.dtype(d).itemsize
        for s, d in zip(spec.codec.donated_shapes, spec.codec.donated_dtypes)
    ) / (1024**2)
    print(
        f"[torchtpu] exec_mode={args.exec_mode} HBM free={free_b / 1024**3:.2f}/{total_b / 1024**3:.2f} GiB "
        f"state_leaves_logical={leaf_total_mb:.1f} MiB",
        flush=True,
    )

    torch.accelerator.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        state_leaves = reset_op(env_rngs, init_elapsed)
    torch.accelerator.synchronize()
    reset_compile_s = time.perf_counter() - t0
    state_leaves = prepare_torch_donated_leaves(state_leaves)
    assert_no_aliased_storage(state_leaves)
    torch.accelerator.synchronize()
    print(
        f"[torchtpu] reset_compile_s={reset_compile_s:.2f}s "
        f"hbm_after_reset={torch.accelerator.memory_allocated() / 1024**2:.1f} MiB",
        flush=True,
    )

    t1 = time.perf_counter()
    with torch.no_grad():
        out = rollout_call(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
    torch.accelerator.synchronize()
    rollout_compile_s = time.perf_counter() - t1
    print(
        f"[torchtpu] rollout_compile_s={rollout_compile_s:.2f}s "
        f"hbm_after_rollout={torch.accelerator.memory_allocated() / 1024**2:.1f} MiB",
        flush=True,
    )

    # Epoch-0 TPU actor parity check: compare TorchTPU Actor vs jax_op rollout log_probs.
    with torch.no_grad():
        torch_logp, _, _ = actor.evaluate_actions(out[2], out[5], obs_mean, obs_std)
        diff_logp = (torch_logp - out[6]).abs()
        max_logp_diff = float(diff_logp.max().cpu().item())
        approx_kl = float((out[6] - torch_logp).mean().abs().cpu().item())
    print(f"[torchtpu] epoch-0 TPU actor parity: max|logp_diff|={max_logp_diff:.3e} approx_kl={approx_kl:.3e}", flush=True)

    state_leaves, actor_rngs = out[0], out[1]
    parity_obs = [out[2][:, :16].cpu().numpy()]
    parity_act = [out[5][:, :16].cpu().numpy()]
    parity_logp = [out[6][:, :16].cpu().numpy()]
    parity_rew = [out[7][:, :16].cpu().numpy()]
    parity_done = [out[8][:, :16].cpu().numpy()]
    parity_trunc = [out[9][:, :16].cpu().numpy()]

    for scan_i in range(1, args.parity_scans):
        ts = time.perf_counter()
        with torch.no_grad():
            out = rollout_call(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
        torch.accelerator.synchronize()
        dt = time.perf_counter() - ts
        print(
            f"[torchtpu] parity scan {scan_i + 1}/{args.parity_scans}: {dt:.3f}s "
            f"({args.unroll_length * args.num_envs / dt:,.1f} steps/s)",
            flush=True,
        )
        state_leaves, actor_rngs = out[0], out[1]
        parity_obs.append(out[2][:, :16].cpu().numpy())
        parity_act.append(out[5][:, :16].cpu().numpy())
        parity_logp.append(out[6][:, :16].cpu().numpy())
        parity_rew.append(out[7][:, :16].cpu().numpy())
        parity_done.append(out[8][:, :16].cpu().numpy())
        parity_trunc.append(out[9][:, :16].cpu().numpy())

    parity_diffs: dict[str, float] = {}
    if args.ref and Path(args.ref).exists():
        ref = np.load(args.ref)
        cur = {
            "obs": np.concatenate(parity_obs, axis=0),
            "actions": np.concatenate(parity_act, axis=0),
            "log_probs": np.concatenate(parity_logp, axis=0),
            "rewards": np.concatenate(parity_rew, axis=0),
            "dones": np.concatenate(parity_done, axis=0),
            "truncations": np.concatenate(parity_trunc, axis=0),
        }
        for k, v in cur.items():
            parity_diffs[k] = float(np.max(np.abs(v - ref[k])))
        print(f"[torchtpu] 120-step parity vs pure-JAX TPU: {parity_diffs}", flush=True)

    # Donation stability + steady-state throughput benchmark.
    torch.accelerator.synchronize()
    hbm_before_mb = torch.accelerator.memory_allocated() / (1024**2)
    hbm_iter10_mb = hbm_before_mb
    t_bench = time.perf_counter()
    with torch.no_grad():
        for i in range(args.bench_iters):
            out = rollout_call(state_leaves, actor_params, obs_mean, obs_std, actor_rngs)
            state_leaves, actor_rngs = out[0], out[1]
            if i == 9:
                torch.accelerator.synchronize()
                hbm_iter10_mb = torch.accelerator.memory_allocated() / (1024**2)
            if args.bench_iters <= 10 or (i + 1) % 100 == 0:
                torch.accelerator.synchronize()
                so_far = time.perf_counter() - t_bench
                cur_hbm = torch.accelerator.memory_allocated() / (1024**2)
                print(
                    f"[torchtpu] bench {i + 1}/{args.bench_iters}: "
                    f"{(i + 1) * args.unroll_length * args.num_envs / so_far:,.1f} steps/s "
                    f"hbm={cur_hbm:.1f} MiB",
                    flush=True,
                )
    torch.accelerator.synchronize()
    elapsed = time.perf_counter() - t_bench
    hbm_after_mb = torch.accelerator.memory_allocated() / (1024**2)
    hbm_peak_mb = torch.accelerator.max_memory_allocated() / (1024**2)
    total_ctrl_steps = args.bench_iters * args.unroll_length * args.num_envs
    steps_per_s = total_ctrl_steps / elapsed

    result = {
        "mode": "torchtpu",
        "exec_mode": args.exec_mode,
        "num_envs": args.num_envs,
        "unroll_length": args.unroll_length,
        "jax_precision": args.jax_precision,
        "torch_precision": torch_prec,
        "mjx_jacobian": args.mjx_jacobian,
        "num_donated_leaves": spec.codec.num_donated,
        "num_empty_leaves": spec.codec.num_empty,
        "jax_export_s": round(export_time_s, 3),
        "mlir_serialized_mb": round(mlir_bytes / 1e6, 3),
        "reset_compile_s": round(reset_compile_s, 3),
        "rollout_compile_s": round(rollout_compile_s, 3),
        "epoch0_max_logp_diff": max_logp_diff,
        "epoch0_approx_kl": approx_kl,
        "parity_120step_max_abs_diff": parity_diffs,
        "bench_iters": args.bench_iters,
        "bench_elapsed_s": round(elapsed, 3),
        "control_steps_per_s": round(steps_per_s, 1),
        "hbm_before_mb": round(hbm_before_mb, 1),
        "hbm_iter10_mb": round(hbm_iter10_mb if args.bench_iters > 9 else hbm_after_mb, 1),
        "hbm_after_mb": round(hbm_after_mb, 1),
        "hbm_peak_mb": round(hbm_peak_mb, 1),
    }
    print("RESULT_JSON=" + json.dumps(result), flush=True)
    return result


def _run_concurrent_smoke(args: argparse.Namespace) -> dict:
    """Verify whether 2 processes can share a single v7x chip (and 8x1-core across 4 chips)."""
    worker_code = (
        "import os, time, torch; "
        "dev = torch.device('tpu'); "
        "a = torch.randn((512, 512), device=dev); "
        "b = torch.matmul(a, a); "
        "torch.accelerator.synchronize(); "
        "time.sleep(2.0); "
        "c = (b.sum() / 512.0).cpu().item(); "
        "print(f'OK rank={os.environ[\"TPU_VISIBLE_DEVICES\"]} sum={c:.3f}', flush=True)"
    )
    results = {}
    for label, dev_ids in [
        ("same_chip_2x1", ["0", "1"]),
        ("four_chips_4x1", ["0", "2", "4", "6"]),
        ("all_cores_8x1", [str(i) for i in range(args.num_procs)]),
    ]:
        procs = []
        t0 = time.perf_counter()
        for dev_id in dev_ids:
            env = dict(os.environ)
            env["JAX_PLATFORMS"] = "cpu"
            env["TPU_VISIBLE_DEVICES"] = dev_id
            env["TORCH_TPU_TOPOLOGY"] = "1,1,1,1"
            procs.append(
                (
                    dev_id,
                    subprocess.Popen(
                        [sys.executable, "-c", worker_code],
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ),
                )
            )
        ok = True
        logs = {}
        for dev_id, p in procs:
            out, err = p.communicate(timeout=180)
            logs[dev_id] = {"rc": p.returncode, "out": out.strip(), "err": err.strip()[-400:]}
            if p.returncode != 0:
                ok = False
        results[label] = {
            "ok": ok,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "logs": logs,
        }
        print(f"[concurrent] {label}: ok={ok} elapsed={results[label]['elapsed_s']}s", flush=True)
    print("RESULT_JSON=" + json.dumps({"mode": "concurrent", "results": results}), flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["jax-baseline", "torchtpu", "concurrent"], required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--unroll-length", type=int, default=24)
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--jax-precision", choices=["default", "high", "highest"], default="highest")
    parser.add_argument("--mjx-jacobian", choices=["auto", "dense", "sparse"], default="sparse")
    parser.add_argument("--exec-mode", choices=["compiled", "eager"], default="compiled")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--parity-scans", type=int, default=5)
    parser.add_argument("--bench-iters", type=int, default=50)
    parser.add_argument("--out-ref", type=str, default="")
    parser.add_argument("--ref", type=str, default="")
    parser.add_argument("--num-procs", type=int, default=8)
    args = parser.parse_args()

    if args.mode == "jax-baseline":
        _run_jax_baseline(args)
    elif args.mode == "torchtpu":
        _run_torchtpu(args)
    else:
        _run_concurrent_smoke(args)


if __name__ == "__main__":
    main()
