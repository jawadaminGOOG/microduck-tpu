"""Deterministic pytree <-> flat-tensor codec for TorchTPU jax_op donation safety.

TorchTPU's C++ custom-kernel donation path (DeviceBufferList::CreateDeferred)
bypasses 0-element and storage-aliasing checks for kCustomKernel. This codec:
  1. Rejects typed JAX PRNG keys (absent from TorchTPU's dtype map).
  2. Excludes 0-element leaves from donated arguments and reconstructs them
     in-graph from static (shape, dtype) specs.
  3. Deduplicates storage-aliased or non-contiguous PyTorch tensors before
     handing donated buffers to jax_op.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np


def _is_typed_prng_key(dtype: Any) -> bool:
    try:
        return bool(jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key))
    except TypeError:
        return False


def _validate_array_leaf(leaf: Any, idx: int) -> tuple[tuple[int, ...], np.dtype]:
    if not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
        raise TypeError(
            f"State leaf {idx} has non-array type {type(leaf).__name__}; "
            "only JAX/NumPy array leaves are supported across jax_op."
        )
    if _is_typed_prng_key(leaf.dtype):
        raise TypeError(
            f"State leaf {idx} has typed JAX PRNG key dtype {leaf.dtype}; "
            "use legacy uint32 (N, 2) PRNGKey arrays across jax_op."
        )
    shape = tuple(int(d) for d in leaf.shape)
    return shape, np.dtype(leaf.dtype)


@dataclass(frozen=True)
class StateCodec:
    """Maps an arbitrary MJX/wrapper State pytree to/from non-empty donated leaves."""

    treedef: Any
    num_total_leaves: int
    donated_indices: tuple[int, ...]
    donated_shapes: tuple[tuple[int, ...], ...]
    donated_dtypes: tuple[np.dtype, ...]
    empty_specs: tuple[tuple[int, tuple[int, ...], np.dtype], ...]

    @classmethod
    def from_sample(cls, state: Any) -> "StateCodec":
        leaves, treedef = jax.tree_util.tree_flatten(state)
        donated_indices: list[int] = []
        donated_shapes: list[tuple[int, ...]] = []
        donated_dtypes: list[np.dtype] = []
        empty_specs: list[tuple[int, tuple[int, ...], np.dtype]] = []

        for idx, leaf in enumerate(leaves):
            shape, dtype = _validate_array_leaf(leaf, idx)
            size = int(np.prod(shape)) if shape else 1
            if size == 0:
                empty_specs.append((idx, shape, dtype))
            else:
                donated_indices.append(idx)
                donated_shapes.append(shape)
                donated_dtypes.append(dtype)

        return cls(
            treedef=treedef,
            num_total_leaves=len(leaves),
            donated_indices=tuple(donated_indices),
            donated_shapes=tuple(donated_shapes),
            donated_dtypes=tuple(donated_dtypes),
            empty_specs=tuple(empty_specs),
        )

    @property
    def num_donated(self) -> int:
        return len(self.donated_indices)

    @property
    def num_empty(self) -> int:
        return len(self.empty_specs)

    def flatten_jax(self, state: Any) -> list[jax.Array]:
        leaves, treedef = jax.tree_util.tree_flatten(state)
        if treedef != self.treedef:
            raise ValueError(
                f"State pytree structure mismatch: expected {self.treedef}, got {treedef}."
            )
        out: list[jax.Array] = []
        for idx, expected_shape, expected_dtype in zip(
            self.donated_indices, self.donated_shapes, self.donated_dtypes, strict=True
        ):
            leaf = leaves[idx]
            shape, dtype = _validate_array_leaf(leaf, idx)
            if shape != expected_shape or dtype != expected_dtype:
                raise ValueError(
                    f"Donated leaf {idx} mismatch: expected {expected_shape}/{expected_dtype}, "
                    f"got {shape}/{dtype}."
                )
            out.append(jnp.asarray(leaf))
        return out

    def unflatten_jax(self, donated_leaves: Sequence[jax.Array]) -> Any:
        if len(donated_leaves) != self.num_donated:
            raise ValueError(
                f"Expected {self.num_donated} donated leaves, got {len(donated_leaves)}."
            )
        rebuilt: list[Any] = [None] * self.num_total_leaves
        for leaf_pos, orig_idx in enumerate(self.donated_indices):
            rebuilt[orig_idx] = donated_leaves[leaf_pos]
        for orig_idx, shape, dtype in self.empty_specs:
            rebuilt[orig_idx] = jnp.zeros(shape, dtype=dtype)
        return jax.tree_util.tree_unflatten(self.treedef, rebuilt)


def _storage_identity(t: Any) -> tuple[str, int, int]:
    """Return a storage key that works on CPU/CUDA (data_ptr) and PrivateUse1/TorchTPU (_cdata)."""
    storage = t.untyped_storage()
    ptr = int(storage.data_ptr())
    if ptr != 0:
        return (str(t.device), 0, ptr)
    # TorchTPU deferred DeviceBuffer tensors have data_ptr() == 0; use storage object identity.
    return (str(t.device), 1, int(storage._cdata))


def prepare_torch_donated_leaves(tensors: Sequence[Any]) -> list[Any]:
    """Ensure every donated PyTorch tensor is contiguous, non-empty, and storage-unique."""
    import torch

    seen_keys: set[tuple[str, int, int]] = set()
    prepared: list[torch.Tensor] = []
    for idx, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Donated leaf {idx} is not a torch.Tensor: {type(t).__name__}")
        if t.numel() == 0:
            raise ValueError(
                f"Donated leaf {idx} has 0 elements (shape={tuple(t.shape)}); "
                "0-element tensors must be filtered by StateCodec before donation."
            )
        if not t.is_contiguous():
            t = t.contiguous()
        key = _storage_identity(t)
        if key in seen_keys:
            t = t.clone()
            key = _storage_identity(t)
        seen_keys.add(key)
        prepared.append(t)
    return prepared


def assert_no_aliased_storage(tensors: Sequence[Any]) -> None:
    """Fail-fast guard asserting all donated PyTorch tensors have unique storage and numel > 0."""
    import torch

    seen_keys: dict[tuple[str, int, int], int] = {}
    for idx, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"Donated leaf {idx} is not a torch.Tensor: {type(t).__name__}")
        if t.numel() == 0:
            raise ValueError(f"Donated leaf {idx} is 0-element (shape={tuple(t.shape)}).")
        if not t.is_contiguous():
            raise ValueError(f"Donated leaf {idx} is not contiguous (strides={t.stride()}).")
        key = _storage_identity(t)
        if key in seen_keys:
            raise ValueError(
                f"Donated leaves {seen_keys[key]} and {idx} alias the same storage pointer."
            )
        seen_keys[key] = idx
