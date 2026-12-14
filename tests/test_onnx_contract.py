"""Positive and negative-control tests for ONNX + schema-2 manifest export."""

from __future__ import annotations

import json

import onnx
from onnx import TensorProto, helper
import pytest
import torch

from microduck_tpu.config import ExportConfig
from microduck_tpu.export.onnx_bundle import (
    build_actor_onnx,
    export_policy_bundle,
    validate_onnx_policy,
)
from microduck_tpu.rl.networks import Actor


def test_export_bundle_manifest_v2_and_no_pt_files(tmp_path):
    torch.manual_seed(0)
    actor = Actor(65, 15)
    cfg = ExportConfig(
        obs_dim=65,
        action_dim=15,
        layout="mouth-v1",
        mouth="robot",
        kind="perpetual",
        slot=None,
        unwind_s=1.5,
    )
    onnx_file, manifest_file = export_policy_bundle(
        actor,
        torch.zeros(65),
        torch.ones(65),
        cfg,
        tmp_path / "greeting_bow",
        description="Polite greeting bow + head tilt.",
        twist_help="[bow_flag, 0, 0]",
    )
    # Never place .pt checkpoints inside a policy repo.
    assert list((tmp_path / "greeting_bow").glob("*.pt")) == []

    model = onnx.load(str(onnx_file))
    assert model.ir_version == 8
    assert model.opset_import[0].version == 17
    meta = {p.key: p.value for p in model.metadata_props}
    assert meta["layout"] == "mouth-v1"
    assert meta["mouth"] == "robot"
    assert meta["training_repo"] == "microduck-on-tpu"

    manifest = json.loads(manifest_file.read_text())
    assert manifest["schema_version"] == 2
    assert manifest["model_api"] == 3
    assert manifest["kind"] == "perpetual"
    assert manifest["unwind_s"] == 1.5
    assert manifest["training"]["repo"] == "microduck-on-tpu"
    assert manifest["policy"]["layout"] == "mouth-v1"


def test_export_rejects_nan_constant_and_dynamic_batch(tmp_path):
    cfg = ExportConfig(obs_dim=61, action_dim=14)

    # 1. NaN weights rejected at build time.
    nan_actor = Actor(61, 14)
    with torch.no_grad():
        nan_actor.layers[0].weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite weights"):
        build_actor_onnx(nan_actor, torch.zeros(61), torch.ones(61), cfg)

    # 2. Constant-output actor rejected by validator.
    const_actor = Actor(61, 14)
    with torch.no_grad():
        for layer in const_actor.layers:
            layer.weight.zero_()
            layer.bias.zero_()
    with pytest.raises(ValueError, match="appears constant"):
        export_policy_bundle(const_actor, torch.zeros(61), torch.ones(61), cfg, tmp_path / "const")

    # 3. Dynamic-batch ONNX rejected by validator.
    dyn_in = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", 61])]
    dyn_out = [helper.make_tensor_value_info("actions", TensorProto.FLOAT, ["batch", 14])]
    w = onnx.numpy_helper.from_array(torch.randn(14, 61).numpy(), "w")
    b = onnx.numpy_helper.from_array(torch.zeros(14).numpy(), "b")
    node = helper.make_node("Gemm", ["obs", "w", "b"], ["actions"], transB=1)
    dyn_model = helper.make_model(
        helper.make_graph([node], "dyn", dyn_in, dyn_out, [w, b]),
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    dyn_path = tmp_path / "dyn.onnx"
    onnx.save(dyn_model, str(dyn_path))
    with pytest.raises(ValueError, match="Static shape mismatch"):
        validate_onnx_policy(dyn_path, cfg)
