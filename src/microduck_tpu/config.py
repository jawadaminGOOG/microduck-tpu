"""Typed configuration dataclasses with fail-fast validation."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

from microduck_tpu.envs.layout import MANIFEST_SLOTS

SUPPORTED_CONTRACTS: frozenset[tuple[int, int]] = frozenset({(61, 14), (65, 15)})
_UNSET_SLOT: Any = object()

# PyTorch float32 matmul precision <-> JAX default_matmul_precision mapping.
TORCH_TO_JAX_PRECISION: dict[str, str] = {
    "medium": "default",
    "high": "high",
    "highest": "highest",
}
JAX_TO_TORCH_PRECISION: dict[str, str] = {v: k for k, v in TORCH_TO_JAX_PRECISION.items()}


def assert_jax_cpu_backend(*, check_env_only: bool = False) -> None:
    """Ensure JAX is pinned to CPU before importing microdux or initializing TorchTPU."""
    platforms = os.environ.get("JAX_PLATFORMS", "")
    if platforms.strip().lower() != "cpu":
        raise RuntimeError(
            "JAX_PLATFORMS must be set to 'cpu' before importing jax or microdux "
            f"in Hybrid TorchTPU mode (got JAX_PLATFORMS={platforms!r})."
        )
    if check_env_only:
        return
    import jax

    backend = jax.default_backend()
    if backend != "cpu":
        raise RuntimeError(
            f"Expected JAX default backend 'cpu' in Hybrid TorchTPU mode, got {backend!r}."
        )


@dataclass(frozen=True)
class EnvConfig:
    task: str = "velocity"
    variant: str = "walk"
    impl: str = "jax"
    num_envs: int = 4096
    global_num_envs: int | None = None
    episode_length: int = 1000
    nominal: bool = False
    mjx_jacobian: str = "sparse"
    collision_mode: str = "primitive"
    assets_dir: str | None = None
    trick_spec_path: str | None = None

    def __post_init__(self) -> None:
        if self.impl != "jax":
            raise ValueError(
                f"Unsupported MJX backend impl={self.impl!r} on TPU; "
                "impl='warp' is CUDA-only. Use impl='jax'."
            )
        if self.mjx_jacobian not in ("sparse", "dense", "auto"):
            raise ValueError(
                f"Unsupported mjx_jacobian={self.mjx_jacobian!r}; expected 'sparse', 'dense', or 'auto'."
            )
        if self.collision_mode not in ("primitive", "mesh"):
            raise ValueError(
                f"Unsupported collision_mode={self.collision_mode!r}; expected 'primitive' or 'mesh'."
            )
        if self.task == "declarative_trick" and not self.trick_spec_path:
            raise ValueError("task='declarative_trick' requires trick_spec_path.")
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {self.num_envs}.")
        if self.episode_length <= 0:
            raise ValueError(f"episode_length must be positive, got {self.episode_length}.")
        g_envs = self.num_envs if self.global_num_envs is None else self.global_num_envs
        if g_envs < self.num_envs or g_envs % self.num_envs != 0:
            raise ValueError(
                f"global_num_envs ({g_envs}) must be a positive multiple of "
                f"num_envs ({self.num_envs})."
            )

    @property
    def resolved_global_num_envs(self) -> int:
        return self.num_envs if self.global_num_envs is None else self.global_num_envs

    @property
    def world_size(self) -> int:
        return self.resolved_global_num_envs // self.num_envs


@dataclass(frozen=True)
class BridgeConfig:
    unroll_length: int = 24
    jax_matmul_precision: str = "highest"
    torch_matmul_precision: str = "highest"
    op_namespace: str = "microduck"
    op_suffix: str | None = None

    def __post_init__(self) -> None:
        if self.unroll_length <= 0:
            raise ValueError(f"unroll_length must be positive, got {self.unroll_length}.")
        if self.jax_matmul_precision not in JAX_TO_TORCH_PRECISION:
            raise ValueError(
                f"Unsupported jax_matmul_precision={self.jax_matmul_precision!r}; "
                f"expected one of {sorted(JAX_TO_TORCH_PRECISION)}."
            )
        if self.torch_matmul_precision not in TORCH_TO_JAX_PRECISION:
            raise ValueError(
                f"Unsupported torch_matmul_precision={self.torch_matmul_precision!r}; "
                f"expected one of {sorted(TORCH_TO_JAX_PRECISION)}."
            )
        expected_jax = TORCH_TO_JAX_PRECISION[self.torch_matmul_precision]
        if self.jax_matmul_precision != expected_jax:
            raise ValueError(
                f"Mismatched matmul precision between TorchTPU ({self.torch_matmul_precision!r}) "
                f"and JAX ({self.jax_matmul_precision!r}); expected JAX {expected_jax!r}."
            )
        if not self.op_namespace or "::" in self.op_namespace:
            raise ValueError(
                f"op_namespace must be a non-empty identifier without '::', got {self.op_namespace!r}."
            )

    def op_name(self, base: str) -> str:
        if "::" in base:
            raise ValueError(f"base op name must not contain '::', got {base!r}.")
        suffix = self.op_suffix or f"{self.jax_matmul_precision}_u{self.unroll_length}"
        return f"{self.op_namespace}::{base}_{suffix}"


@dataclass(frozen=True)
class PPOConfig:
    hidden_sizes: tuple[int, ...] = (512, 256, 128)
    init_noise_std: float = 1.0
    std_min: float = 1e-4
    obs_norm_eps: float = 1e-2
    discounting: float = 0.99
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.2
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    entropy_cost: float = 0.01
    max_grad_norm: float = 1.0
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-2
    desired_kl: float = 0.01
    weight_decay: float = 0.0
    num_minibatches: int = 4
    updates_per_batch: int = 5

    def __post_init__(self) -> None:
        if not self.hidden_sizes or any(h <= 0 for h in self.hidden_sizes):
            raise ValueError(f"hidden_sizes must be positive ints, got {self.hidden_sizes}.")
        if (
            not math.isfinite(self.init_noise_std)
            or not math.isfinite(self.std_min)
            or self.init_noise_std <= 0.0
            or self.std_min <= 0.0
            or self.init_noise_std < self.std_min
        ):
            raise ValueError("init_noise_std and std_min must be finite, positive, and init_noise_std >= std_min.")
        if self.obs_norm_eps <= 0.0:
            raise ValueError(f"obs_norm_eps must be positive, got {self.obs_norm_eps}.")
        if self.num_minibatches <= 0 or self.updates_per_batch <= 0:
            raise ValueError("num_minibatches and updates_per_batch must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}.")


@dataclass(frozen=True)
class ExportConfig:
    obs_dim: int = 61
    action_dim: int = 14
    input_name: str = "obs"
    output_name: str = "actions"
    opset_version: int = 17
    ir_version: int = 8
    mouth: str = "robot"
    layout: str | None = None
    task_id: str = "Mjlab-Velocity-Flat-MicroDuck"
    training_repo: str = "microduck-on-tpu"
    kind: str = "perpetual"
    slot: str | None = _UNSET_SLOT
    duration_s: float | None = None
    unwind_s: float | None = None
    name: str = "policy"
    entry_pose: str = "standing"
    idle_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.slot is _UNSET_SLOT:
            resolved_slot = "walk" if (self.kind == "perpetual" and self.unwind_s is None) else None
            object.__setattr__(self, "slot", resolved_slot)
        pair = (self.obs_dim, self.action_dim)
        if pair not in SUPPORTED_CONTRACTS:
            raise ValueError(
                f"Unsupported policy contract ({self.obs_dim}, {self.action_dim}); "
                f"expected one of {sorted(SUPPORTED_CONTRACTS)}."
            )
        if self.mouth not in ("robot", "policy"):
            raise ValueError(f"mouth must be 'robot' or 'policy', got {self.mouth!r}.")
        if not self.name or "/" in self.name or self.name != self.name.strip():
            raise ValueError(f"name must be a bare word without '/', got {self.name!r}.")
        if len(self.idle_twist) != 3:
            raise ValueError(f"idle_twist must be a 3-tuple, got {self.idle_twist!r}.")
        if pair == (61, 14):
            if self.layout is not None:
                raise ValueError(
                    f"layout={self.layout!r} is forbidden on legacy 61 -> 14 policies."
                )
            if self.mouth == "policy":
                raise ValueError("mouth='policy' is forbidden on legacy 61 -> 14 policies.")
        if pair == (65, 15) and self.layout != "mouth-v1":
            raise ValueError(
                f"Production 65 -> 15 policies require layout='mouth-v1', got {self.layout!r}."
            )
        if self.kind not in ("episodic", "perpetual"):
            raise ValueError(f"kind must be 'episodic' or 'perpetual', got {self.kind!r}.")
        if self.slot is not None and self.slot not in MANIFEST_SLOTS:
            raise ValueError(f"slot must be one of {MANIFEST_SLOTS}, got {self.slot!r}.")
        if self.kind == "episodic" and self.slot == "walk":
            raise ValueError("episodic policies must not use slot='walk'.")
        if self.duration_s is not None and (
            not math.isfinite(self.duration_s) or self.duration_s <= 0.0
        ):
            raise ValueError(f"duration_s must be finite and positive, got {self.duration_s!r}.")
        if self.unwind_s is not None and (
            not math.isfinite(self.unwind_s) or self.unwind_s <= 0.0
        ):
            raise ValueError(f"unwind_s must be finite and positive, got {self.unwind_s!r}.")
        if self.kind == "episodic" and self.duration_s is None:
            raise ValueError("episodic policies require positive duration_s.")
        if self.kind == "perpetual" and self.slot is None and self.unwind_s is None:
            raise ValueError("perpetual held-pose policies require positive unwind_s when slot is None.")
        if self.kind == "perpetual" and self.duration_s is not None:
            raise ValueError("perpetual policies must leave duration_s unset (None).")
        if self.kind == "episodic" and self.unwind_s is not None:
            raise ValueError("episodic policies must leave unwind_s unset (None).")

    @property
    def model_api(self) -> int:
        return 3 if (self.obs_dim, self.action_dim) == (65, 15) else 1


@dataclass(frozen=True)
class VlaConfig:
    """Typed configuration for hierarchical SmolVLA training and evaluation."""

    schema_version: str = "microduck-vla-v1"
    fps: int = 10
    chunk_size: int = 15
    n_action_steps: int = 3
    image_height: int = 256
    image_width: int = 320
    camera_fovy_deg: float = 70.0
    max_text_tokens: int = 48
    max_ttl_s: float = 0.35
    skill_threshold: float = 0.70
    done_threshold: float = 0.70
    confirm_chunks: int = 2
    batch_size: int = 8
    max_steps: int = 2000
    learning_rate: float = 1e-4
    weight_decay: float = 1e-10
    warmup_steps: int = 100
    max_grad_norm: float = 10.0
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.schema_version != "microduck-vla-v1":
            raise ValueError(f"Unsupported schema_version={self.schema_version!r}.")
        for name in ("fps", "chunk_size", "n_action_steps", "image_height", "image_width", "max_text_tokens", "confirm_chunks", "batch_size", "max_steps"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"VlaConfig.{name} must be a positive int, got {val!r}.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot exceed chunk_size ({self.chunk_size})."
            )
        for name in ("warmup_steps", "seed"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"VlaConfig.{name} must be a non-negative int, got {val!r}.")
        if isinstance(self.camera_fovy_deg, bool) or not (10.0 < float(self.camera_fovy_deg) < 170.0):
            raise ValueError(f"VlaConfig.camera_fovy_deg must be in (10, 170), got {self.camera_fovy_deg!r}.")
        if isinstance(self.max_ttl_s, bool) or not math.isfinite(float(self.max_ttl_s)) or not (0.0 < float(self.max_ttl_s) <= 1.0):
            raise ValueError(f"max_ttl_s must be in (0, 1.0], got {self.max_ttl_s!r}.")
        for name in ("skill_threshold", "done_threshold"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 < float(val) <= 1.0):
                raise ValueError(f"VlaConfig.{name} must be in (0, 1.0], got {val!r}.")
        for name in ("learning_rate", "max_grad_norm"):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"VlaConfig.{name} must be finite and positive, got {val!r}.")
        if isinstance(self.weight_decay, bool) or not math.isfinite(float(self.weight_decay)) or float(self.weight_decay) < 0.0:
            raise ValueError(f"VlaConfig.weight_decay must be finite and non-negative, got {self.weight_decay!r}.")

