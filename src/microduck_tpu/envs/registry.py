"""Unified environment registry for legacy microdux and Dec-2026 production tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from microduck_tpu.config import EnvConfig

SUPPORTED_TASKS: tuple[str, ...] = (
    "velocity",          # Legacy stock microdux@c486b89 (61 -> 14, model_api=1)
    "prod_velocity",     # Dec-2026 production walk (65 -> 15, mouth-v1, model_api=3)
    "greeting_bow",      # Dec-2026 perpetual held-pose bow + head tilt (65 -> 15)
    "declarative_trick", # Slice 5 sandboxed JSON TrickSpec task (65 -> 15)
)


@dataclass(frozen=True)
class TaskExportDefaults:
    name: str
    task_id: str
    kind: str
    slot: str | None
    duration_s: float | None
    unwind_s: float | None
    twist_help: str
    description: str
    head_help: str | None = None


def default_export_metadata(env_cfg: EnvConfig) -> TaskExportDefaults:
    """Return schema-2 manifest defaults matching ``env_cfg.task``."""
    if env_cfg.task == "velocity":
        return TaskExportDefaults(
            name="walk-legacy",
            task_id="Mjlab-Velocity-Flat-MicroDuck",
            kind="perpetual",
            slot="walk",
            duration_s=None,
            unwind_s=None,
            twist_help="[vx, vy, wz] in m/s and rad/s",
            description="Legacy 61->14 Microduck walking policy trained on Cloud TPU with TorchTPU.",
        )
    if env_cfg.task == "prod_velocity":
        return TaskExportDefaults(
            name="walk",
            task_id="Mjlab-Velocity-Flat-MicroDuck",
            kind="perpetual",
            slot="walk",
            duration_s=None,
            unwind_s=None,
            twist_help="[vx, vy, wz] in m/s and rad/s",
            head_help=(
                "[neck_pitch, head_pitch, head_yaw, head_roll] in rad from HOME "
                "(head_yaw up to +-2.96 rad)"
            ),
            description=(
                "Dec-2026 65->15 (mouth-v1, 5 MG + 10 PG BAM M6) Microduck walking "
                "policy trained on Cloud TPU v7x with TorchTPU."
            ),
        )
    if env_cfg.task == "greeting_bow":
        return TaskExportDefaults(
            name="greeting-bow",
            task_id="MicroduckTPU-GreetingBow-Flat-MicroDuck",
            kind="perpetual",
            slot=None,
            duration_s=None,
            unwind_s=1.5,
            twist_help="[bow_flag, 0, 0] (1=bow+tilt, 0=return to stand)",
            description=(
                "Polite forward greeting bow with playful head tilt (held pose, "
                "mouth-v1) trained on Cloud TPU v7x with TorchTPU."
            ),
        )
    if env_cfg.task == "declarative_trick":
        from microduck_tpu.factory.schema import load_trick_spec

        if not env_cfg.trick_spec_path:
            raise ValueError("task='declarative_trick' requires EnvConfig.trick_spec_path.")
        spec = load_trick_spec(env_cfg.trick_spec_path)
        return TaskExportDefaults(
            name=spec.name,
            task_id=f"MicroduckTPU-Trick-{spec.name}",
            kind="perpetual",
            slot=None,
            duration_s=None,
            unwind_s=spec.unwind_s,
            twist_help=spec.twist_help,
            description=spec.description,
        )
    raise ValueError(f"Unknown task {env_cfg.task!r}; expected one of {SUPPORTED_TASKS}.")


def create_env(env_cfg: EnvConfig) -> Any:
    """Instantiate an MJX environment from ``EnvConfig`` without importing ``microdux.train``."""
    if env_cfg.task == "velocity":
        from microduck_tpu.bridge.fused_rollout import create_microdux_env

        return create_microdux_env(env_cfg)

    from microdux.delay import Noise
    from microdux.randomize import Spec

    if env_cfg.task == "prod_velocity":
        from microduck_tpu.envs.prod_velocity import ProdVelocity

        return ProdVelocity(
            variant=env_cfg.variant,
            collision_mode=env_cfg.collision_mode,
            assets_dir=env_cfg.assets_dir,
            episode_length=env_cfg.episode_length,
            envs=env_cfg.num_envs,
            impl=env_cfg.impl,
            mjx_jacobian=env_cfg.mjx_jacobian,
            spec=None if env_cfg.nominal else Spec(),
            noise=None if env_cfg.nominal else Noise(),
        )

    if env_cfg.task == "greeting_bow":
        from microduck_tpu.envs.tricks.greeting_bow import (
            GreetingBow,
            default_bow_dr_spec,
        )

        return GreetingBow(
            variant=env_cfg.variant,
            collision_mode=env_cfg.collision_mode,
            assets_dir=env_cfg.assets_dir,
            episode_length=env_cfg.episode_length,
            envs=env_cfg.num_envs,
            impl=env_cfg.impl,
            mjx_jacobian=env_cfg.mjx_jacobian,
            spec=None if env_cfg.nominal else default_bow_dr_spec(),
            noise=None if env_cfg.nominal else Noise(),
        )

    if env_cfg.task == "declarative_trick":
        from microduck_tpu.factory.env import DeclarativeTrickEnv
        from microduck_tpu.factory.schema import load_trick_spec

        if not env_cfg.trick_spec_path:
            raise ValueError("task='declarative_trick' requires EnvConfig.trick_spec_path.")
        trick_spec = load_trick_spec(env_cfg.trick_spec_path)
        return DeclarativeTrickEnv(
            trick_spec=trick_spec,
            variant=env_cfg.variant,
            collision_mode=env_cfg.collision_mode,
            assets_dir=env_cfg.assets_dir,
            episode_length=env_cfg.episode_length,
            envs=env_cfg.num_envs,
            impl=env_cfg.impl,
            mjx_jacobian=env_cfg.mjx_jacobian,
            nominal=env_cfg.nominal,
        )

    raise ValueError(f"Unknown task {env_cfg.task!r}; expected one of {SUPPORTED_TASKS}.")
