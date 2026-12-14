"""Export a saved training checkpoint (local or gs://) to validated policy.onnx + manifest.json."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from microduck_tpu.config import ExportConfig, PPOConfig
from microduck_tpu.export.onnx_bundle import export_policy_bundle
from microduck_tpu.rl.checkpoint import load_checkpoint
from microduck_tpu.rl.networks import ActorCritic
from microduck_tpu.rl.normalizer import RunningNormalizer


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Microduck checkpoint to static ONNX + manifest v2.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pt path or directory with latest.json.")
    parser.add_argument("--out-dir", required=True, help="Output directory for policy.onnx + manifest.json.")
    parser.add_argument("--task-id", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--description", default="")
    parser.add_argument("--kind", choices=["perpetual", "episodic"], default="perpetual")
    parser.add_argument("--slot", default="walk", help="Slot name for perpetual policies ('none' for held-pose tricks).")
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--unwind-s", type=float, default=None)
    parser.add_argument("--twist-help", default=None)
    parser.add_argument("--mouth", choices=["robot", "policy"], default="robot")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> tuple[Path, Path]:
    args = parse_args(argv)
    payload, ckpt_sha256 = load_checkpoint(args.checkpoint)

    obs_dim = int(payload["obs_dim"])
    priv_dim = int(payload["priv_dim"])
    action_dim = int(payload["action_dim"])
    ppo_raw = payload.get("ppo_config") or {}
    ppo_cfg = PPOConfig(
        hidden_sizes=tuple(ppo_raw.get("hidden_sizes", (512, 256, 128))),
        init_noise_std=float(ppo_raw.get("init_noise_std", 1.0)),
        std_min=float(ppo_raw.get("std_min", 1e-4)),
        obs_norm_eps=float(ppo_raw.get("obs_norm_eps", 1e-2)),
    )

    model = ActorCritic(
        obs_dim,
        priv_dim,
        action_dim,
        hidden_sizes=ppo_cfg.hidden_sizes,
        init_noise_std=ppo_cfg.init_noise_std,
        std_min=ppo_cfg.std_min,
        obs_norm_eps=ppo_cfg.obs_norm_eps,
    )
    obs_norm = RunningNormalizer(obs_dim, eps=ppo_cfg.obs_norm_eps)
    model.load_state_dict(payload["trainer"]["model"])
    obs_norm.load_state_dict(payload["trainer"]["obs_norm"])

    slot = None if (args.slot is None or args.slot.lower() == "none") else args.slot
    export_cfg = ExportConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        mouth=args.mouth,
        layout="mouth-v1" if (obs_dim, action_dim) == (65, 15) else None,
        task_id=args.task_id,
        kind=args.kind,
        slot=slot,
        duration_s=args.duration_s,
        unwind_s=args.unwind_s,
    )

    commit, dirty = _git_metadata()
    onnx_path, manifest_path = export_policy_bundle(
        model.actor,
        obs_norm.mean,
        obs_norm.std,
        export_cfg,
        args.out_dir,
        description=args.description,
        checkpoint_sha256=ckpt_sha256,
        export_commit=commit,
        export_dirty=dirty,
        twist_help=args.twist_help,
    )
    print(
        "EXPORT_RESULT_JSON="
        + json.dumps(
            {
                "onnx": str(onnx_path),
                "manifest": str(manifest_path),
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "model_api": export_cfg.model_api,
                "checkpoint_sha256": ckpt_sha256,
                "global_step": int(payload["global_step"]),
            }
        ),
        flush=True,
    )
    return onnx_path, manifest_path


if __name__ == "__main__":
    main()
