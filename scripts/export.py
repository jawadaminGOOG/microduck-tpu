"""Export a saved training checkpoint (local or gs://) to validated policy.onnx + manifest.json."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from microduck_tpu.config import EnvConfig, ExportConfig, PPOConfig
from microduck_tpu.envs.registry import SUPPORTED_TASKS, default_export_metadata
from microduck_tpu.export.onnx_bundle import export_policy_bundle
from microduck_tpu.rl.checkpoint import load_checkpoint
from microduck_tpu.rl.networks import ActorCritic
from microduck_tpu.rl.normalizer import RunningNormalizer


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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Microduck checkpoint to static ONNX + manifest v2.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pt path or directory with latest.json.")
    parser.add_argument("--out-dir", required=True, help="Output directory for policy.onnx + manifest.json.")
    parser.add_argument("--task-id", default="Mjlab-Velocity-Flat-MicroDuck")
    parser.add_argument("--name", default="policy", help="Bare policy name in schema-2 manifest.")
    parser.add_argument("--entry-pose", default="standing")
    parser.add_argument("--description", default="")
    parser.add_argument("--kind", choices=["perpetual", "episodic"], default="perpetual")
    parser.add_argument(
        "--slot",
        default=None,
        help="Slot name (defaults to 'walk' only for perpetual policies without --unwind-s; 'none' to leave unset).",
    )
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--unwind-s", type=float, default=None)
    parser.add_argument("--twist-help", default=None)
    parser.add_argument("--head-help", default=None, help="Optional prose for manifest command.head.")
    parser.add_argument("--mouth", choices=["robot", "policy"], default="robot")
    return parser.parse_args(argv)


def _validate_out_dir(checkpoint: str, out_dir: str) -> None:
    """Reject ``--out-dir`` equal to, containing, or nested inside the checkpoint directory."""
    if not checkpoint or not out_dir:
        return
    ckpt_str = checkpoint.rstrip("/") or "/"
    if ckpt_str.endswith(".pt"):
        ckpt_dir = (ckpt_str.rsplit("/", 1)[0] or "/") if "/" in ckpt_str else "."
    else:
        ckpt_dir = ckpt_str
    out_root = out_dir.rstrip("/") or "/"
    ckpt_is_gcs = ckpt_dir.startswith("gs://")
    out_is_gcs = out_root.startswith("gs://")
    if ckpt_is_gcs != out_is_gcs:
        return
    if ckpt_is_gcs:
        overlap = (
            out_root == ckpt_dir
            or out_root.startswith(f"{ckpt_dir}/")
            or ckpt_dir.startswith(f"{out_root}/")
        )
    else:
        out_p = Path(out_root).resolve()
        ckpt_p = Path(ckpt_dir).resolve()
        overlap = out_p == ckpt_p or out_p.is_relative_to(ckpt_p) or ckpt_p.is_relative_to(out_p)
    if overlap:
        raise ValueError(
            f"--out-dir ({out_dir!r}) must not equal, contain, or be nested inside "
            f"checkpoint directory ({ckpt_dir!r}); never mix .pt checkpoints with an ONNX bundle."
        )


def main(argv: list[str] | None = None) -> tuple[Path | str, Path | str]:
    args = parse_args(argv)
    _validate_out_dir(args.checkpoint, args.out_dir)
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

    slot_kwargs: dict[str, str | None] = {}
    if args.slot is not None:
        slot_kwargs["slot"] = None if args.slot.lower() == "none" else args.slot

    twist_help = args.twist_help
    head_help = args.head_help
    if twist_help is None or head_help is None:
        env_raw = payload.get("env_config") or {}
        task = env_raw.get("task")
        if task in SUPPORTED_TASKS and task != "declarative_trick":
            defaults = default_export_metadata(EnvConfig(task=task))
            if twist_help is None:
                twist_help = defaults.twist_help
            if head_help is None:
                head_help = defaults.head_help

    export_cfg = ExportConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        mouth=args.mouth,
        layout="mouth-v1" if (obs_dim, action_dim) == (65, 15) else None,
        task_id=args.task_id,
        kind=args.kind,
        duration_s=args.duration_s,
        unwind_s=args.unwind_s,
        name=args.name,
        entry_pose=args.entry_pose,
        **slot_kwargs,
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
        checkpoint_step=int(payload["global_step"]),
        export_commit=commit,
        export_dirty=dirty,
        twist_help=twist_help,
        head_help=head_help,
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
