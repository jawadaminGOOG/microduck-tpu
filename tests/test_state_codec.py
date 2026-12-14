"""Tests for StateCodec (0-element reconstruction, None leaves, uint32 keys, aliasing guards)."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from microduck_tpu.bridge.state_codec import (
    StateCodec,
    assert_no_aliased_storage,
    prepare_torch_donated_leaves,
)


def test_state_codec_round_trip_with_empty_none_uint32_bool_scalar():
    sample = {
        "qpos": jnp.ones((4, 21), dtype=jnp.float32),
        "empty_act": jnp.zeros((4, 0), dtype=jnp.float32),
        "empty_mocap": jnp.zeros((4, 0, 3), dtype=jnp.float32),
        "rng": jax.random.split(jax.random.PRNGKey(7), 4).astype(jnp.uint32),
        "flag": jnp.array([True, False, True, False], dtype=jnp.bool_),
        "step_scalar": jnp.asarray(3, dtype=jnp.int32),
        "draw": None,
    }
    codec = StateCodec.from_sample(sample)
    assert codec.num_empty == 2
    assert codec.num_donated == 4  # qpos, rng, flag, step_scalar (draw=None is not a leaf)

    donated = codec.flatten_jax(sample)
    assert len(donated) == 4
    assert all(leaf.size > 0 for leaf in donated)

    rebuilt = codec.unflatten_jax(donated)
    assert rebuilt["draw"] is None
    assert rebuilt["empty_act"].shape == (4, 0)
    assert rebuilt["empty_mocap"].shape == (4, 0, 3)
    np.testing.assert_array_equal(np.asarray(rebuilt["qpos"]), np.asarray(sample["qpos"]))
    np.testing.assert_array_equal(np.asarray(rebuilt["rng"]), np.asarray(sample["rng"]))
    np.testing.assert_array_equal(np.asarray(rebuilt["flag"]), np.asarray(sample["flag"]))
    assert int(rebuilt["step_scalar"]) == 3


def test_state_codec_rejects_typed_prng_keys_and_non_arrays():
    typed_sample = {"rng": jax.random.key(0), "x": jnp.ones((2,))}
    with pytest.raises(TypeError, match="typed JAX PRNG key"):
        StateCodec.from_sample(typed_sample)

    bad_sample = {"x": "not_an_array"}
    with pytest.raises(TypeError, match="non-array"):
        StateCodec.from_sample(bad_sample)


def test_prepare_torch_donated_leaves_clones_aliases_and_rejects_empty():
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    alias_view = base.view(3, 4)
    non_contig = base.t()
    leaves = [base, alias_view, non_contig]

    # Raw list fails strict guard due to storage aliasing and non-contiguity.
    with pytest.raises(ValueError, match="alias"):
        assert_no_aliased_storage([base, alias_view])
    with pytest.raises(ValueError, match="not contiguous"):
        assert_no_aliased_storage([non_contig])

    prepared = prepare_torch_donated_leaves(leaves)
    assert_no_aliased_storage(prepared)
    assert torch.equal(prepared[0], base)
    assert torch.equal(prepared[1], base)
    assert torch.equal(prepared[2], base.t())

    # 0-element tensors must be rejected directly.
    with pytest.raises(ValueError, match="0 elements"):
        prepare_torch_donated_leaves([torch.empty((4, 0), dtype=torch.float32)])
    with pytest.raises(ValueError, match="0-element"):
        assert_no_aliased_storage([torch.empty((4, 0), dtype=torch.float32)])


def test_storage_identity_handles_zero_data_ptr_deferred_buffers(monkeypatch):
    """Simulate TorchTPU deferred DeviceBuffer tensors where untyped_storage().data_ptr() == 0."""
    t1 = torch.arange(8, dtype=torch.float32)
    t2 = torch.arange(8, dtype=torch.float32)
    t1_alias = t1.view(2, 4)

    monkeypatch.setattr(torch.UntypedStorage, "data_ptr", lambda self: 0)

    # Distinct tensors with data_ptr()==0 must NOT be falsely treated as aliased or cloned.
    assert_no_aliased_storage([t1, t2])
    prepared_distinct = prepare_torch_donated_leaves([t1, t2])
    assert prepared_distinct[0] is t1
    assert prepared_distinct[1] is t2

    # True view aliasing the same storage must still be detected and cloned.
    with pytest.raises(ValueError, match="alias"):
        assert_no_aliased_storage([t1, t1_alias])
    prepared_aliased = prepare_torch_donated_leaves([t1, t1_alias])
    assert_no_aliased_storage(prepared_aliased)
    assert prepared_aliased[0] is t1
    assert prepared_aliased[1] is not t1_alias
    assert torch.equal(prepared_aliased[1], t1_alias)
