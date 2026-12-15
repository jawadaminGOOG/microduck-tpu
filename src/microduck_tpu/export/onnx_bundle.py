"""Static [1, obs_dim] -> [1, action_dim] ONNX and schema-2 manifest exporter."""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from microduck_tpu.config import ExportConfig
from microduck_tpu.envs.layout import ROBOT_METADATA

if TYPE_CHECKING:
    import torch

    from microduck_tpu.rl.networks import Actor


def build_actor_onnx(
    actor: Actor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    cfg: ExportConfig,
    *,
    checkpoint_sha256: str = "",
    export_commit: str = "",
    export_dirty: bool = False,
) -> onnx.ModelProto:
    """Build a static [1, obs_dim] -> [1, action_dim] ONNX graph with explicit Sub/Div normalizer."""
    if actor.obs_dim != cfg.obs_dim or actor.action_dim != cfg.action_dim:
        raise ValueError(
            f"Actor shape ({actor.obs_dim}, {actor.action_dim}) does not match "
            f"ExportConfig ({cfg.obs_dim}, {cfg.action_dim})."
        )
    mean_np = obs_mean.detach().cpu().numpy().astype(np.float32)
    std_np = obs_std.detach().cpu().numpy().astype(np.float32)
    if mean_np.shape != (cfg.obs_dim,) or std_np.shape != (cfg.obs_dim,):
        raise ValueError(
            f"Normalizer stats shape mismatch: expected ({cfg.obs_dim},), "
            f"got mean={mean_np.shape}, std={std_np.shape}."
        )
    if not np.isfinite(mean_np).all() or not np.isfinite(std_np).all():
        raise ValueError("Non-finite values in observation normalizer statistics.")

    denom_np = (std_np + np.float32(actor.obs_norm_eps)).astype(np.float32)
    if np.any(denom_np <= 0.0):
        raise ValueError("Observation normalizer denominator must be strictly positive.")

    initializers: list[onnx.TensorProto] = [
        numpy_helper.from_array(mean_np.reshape(1, cfg.obs_dim), "obs_mean"),
        numpy_helper.from_array(denom_np.reshape(1, cfg.obs_dim), "obs_denom"),
    ]
    nodes: list[onnx.NodeProto] = [
        helper.make_node("Sub", [cfg.input_name, "obs_mean"], ["obs_centered"]),
        helper.make_node("Div", ["obs_centered", "obs_denom"], ["obs_normalized"]),
    ]

    x = "obs_normalized"
    num_layers = len(actor.layers)
    for idx, layer in enumerate(actor.layers):
        w_np = layer.weight.detach().cpu().numpy().astype(np.float32)
        b_np = layer.bias.detach().cpu().numpy().astype(np.float32)
        if not np.isfinite(w_np).all() or not np.isfinite(b_np).all():
            raise ValueError(f"Non-finite weights/bias in actor layer {idx}.")
        w_name, b_name = f"layer_{idx}_weight", f"layer_{idx}_bias"
        initializers.append(numpy_helper.from_array(w_np, w_name))
        initializers.append(numpy_helper.from_array(b_np, b_name))

        is_last = idx == num_layers - 1
        y = cfg.output_name if is_last else f"linear_{idx}"
        # PyTorch nn.Linear computes x @ W^T + b -> Gemm with transB=1.
        nodes.append(
            helper.make_node("Gemm", [x, w_name, b_name], [y], alpha=1.0, beta=1.0, transB=1)
        )
        if not is_last:
            z = f"elu_{idx}"
            nodes.append(helper.make_node("Elu", [y], [z], alpha=1.0))
            x = z

    inputs = [
        helper.make_tensor_value_info(cfg.input_name, TensorProto.FLOAT, [1, cfg.obs_dim])
    ]
    outputs = [
        helper.make_tensor_value_info(cfg.output_name, TensorProto.FLOAT, [1, cfg.action_dim])
    ]
    graph = helper.make_graph(nodes, "microduck_tpu_policy", inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        ir_version=cfg.ir_version,
        opset_imports=[helper.make_opsetid("", cfg.opset_version)],
    )

    metadata: dict[str, str] = {
        "task_id": cfg.task_id,
        "mouth": cfg.mouth,
        "obs_norm_eps": str(actor.obs_norm_eps),
        "checkpoint_sha256": checkpoint_sha256,
        "export_commit": export_commit,
        "export_dirty": str(bool(export_dirty)).lower(),
        "training_repo": cfg.training_repo,
    }
    if cfg.layout is not None:
        metadata["layout"] = cfg.layout

    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value

    onnx.checker.check_model(model)
    return model


def validate_onnx_policy(
    onnx_path: str | Path,
    cfg: ExportConfig,
    *,
    num_probes: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Fail-fast validation of exported ONNX shapes, metadata, finiteness, and non-constancy."""
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output tensor, got "
            f"{len(model.graph.input)} inputs and {len(model.graph.output)} outputs."
        )
    inp = model.graph.input[0]
    out = model.graph.output[0]
    if inp.name != cfg.input_name or out.name != cfg.output_name:
        raise ValueError(
            f"Tensor names mismatch: expected ({cfg.input_name!r}, {cfg.output_name!r}), "
            f"got ({inp.name!r}, {out.name!r})."
        )
    inp_dims = [d.dim_value if not d.dim_param else d.dim_param for d in inp.type.tensor_type.shape.dim]
    out_dims = [d.dim_value if not d.dim_param else d.dim_param for d in out.type.tensor_type.shape.dim]
    if inp_dims != [1, cfg.obs_dim] or out_dims != [1, cfg.action_dim]:
        raise ValueError(
            f"Static shape mismatch: expected [1, {cfg.obs_dim}] -> [1, {cfg.action_dim}], "
            f"got {inp_dims} -> {out_dims}."
        )

    meta = {p.key: p.value for p in model.metadata_props}
    if (cfg.obs_dim, cfg.action_dim) == (61, 14) and meta.get("layout") == "mouth-v1":
        raise ValueError("Legacy 61 -> 14 ONNX must not declare layout='mouth-v1'.")
    if (cfg.obs_dim, cfg.action_dim) == (65, 15) and meta.get("layout") != "mouth-v1":
        raise ValueError("Production 65 -> 15 ONNX must declare layout='mouth-v1'.")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    probes = rng.normal(0.0, 0.5, size=(num_probes, 1, cfg.obs_dim)).astype(np.float32)
    # Include an all-zero probe (e.g., zero-padded command slots).
    probes[0] = 0.0
    outputs = []
    for i in range(num_probes):
        (y,) = sess.run([cfg.output_name], {cfg.input_name: probes[i]})
        if y.shape != (1, cfg.action_dim):
            raise ValueError(f"Runtime output shape {y.shape} != (1, {cfg.action_dim}).")
        if not np.isfinite(y).all():
            raise ValueError("Exported ONNX produced NaN or Inf output.")
        outputs.append(y)
    stacked = np.concatenate(outputs, axis=0)
    spread = float(np.max(np.abs(stacked - stacked[0:1])))
    if spread <= 1e-6:
        raise ValueError(f"Exported ONNX appears constant across distinct inputs (spread={spread}).")

    return {"shape_in": inp_dims, "shape_out": out_dims, "output_spread": spread, "metadata": meta}


def build_manifest_v2(
    cfg: ExportConfig,
    onnx_path: str | Path,
    *,
    description: str = "",
    commit: str = "",
    dirty: bool = False,
    twist_help: str | None = None,
    head_help: str | None = None,
    body_help: str | None = None,
    eval_metrics: dict[str, Any] | None = None,
    checkpoint_step: int | None = None,
) -> dict[str, Any]:
    """Construct schema-2 microduck policy manifest.json matching upstream ``publish/manifest.py``.

    Note: the ``"policy"`` dictionary (``file``, ``sha256``, tensor names/dims,
    ``mouth``, and optional ``layout``) is a non-upstream checksum and integrity
    extension emitted by this repository. Upstream ``validate_manifest`` ignores
    unknown top-level keys, while local validation cross-checks ``policy.sha256``
    against ``policy.onnx``.
    """
    onnx_bytes = Path(onnx_path).read_bytes()
    sha256 = hashlib.sha256(onnx_bytes).hexdigest()

    command: dict[str, Any] = {
        "encoding": "constant",
        "idle": [float(v) for v in cfg.idle_twist],
        "twist": twist_help if twist_help is not None else "unused (zeros)",
        "head": head_help if head_help is not None else "unused (zeros)",
        "body": body_help if body_help is not None else "unused (zeros)",
    }
    if cfg.obs_dim == 65:
        command["mouth"] = (
            "mouth angle [rad from HOME, -0.087 closed .. 0.524 open], last observation column"
        )

    training: dict[str, Any] = {
        "task_id": cfg.task_id,
        "repo": cfg.training_repo,
        "dirty": bool(dirty),
        "exported": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    if commit:
        training["commit"] = commit
    if checkpoint_step is not None:
        training["checkpoint"] = int(checkpoint_step)

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "model_api": cfg.model_api,
        "obs_len": cfg.obs_dim,
        "action_len": cfg.action_dim,
        "robot": dict(ROBOT_METADATA),
        "name": cfg.name,
        "kind": cfg.kind,
        "entry_pose": cfg.entry_pose,
        "description": description,
        "command": command,
        "mouth": cfg.mouth,
        "policy": {
            "file": Path(onnx_path).name,
            "sha256": sha256,
            "obs_dim": cfg.obs_dim,
            "action_dim": cfg.action_dim,
            "input_name": cfg.input_name,
            "output_name": cfg.output_name,
            "mouth": cfg.mouth,
        },
        "training": training,
    }
    if cfg.layout is not None:
        manifest["policy"]["layout"] = cfg.layout
    if cfg.kind == "episodic":
        manifest["duration_s"] = float(cfg.duration_s)  # type: ignore[arg-type]
        manifest["chain"] = False
    else:
        manifest["duration_s"] = None
        if cfg.unwind_s is not None:
            manifest["unwind_s"] = float(cfg.unwind_s)
    if cfg.slot is not None:
        manifest["slot"] = cfg.slot
    if eval_metrics:
        manifest["eval"] = dict(eval_metrics)
    return manifest


def export_policy_bundle(
    actor: Actor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    cfg: ExportConfig,
    out_dir: str | Path,
    *,
    description: str = "",
    checkpoint_sha256: str = "",
    checkpoint_step: int | None = None,
    export_commit: str = "",
    export_dirty: bool = False,
    twist_help: str | None = None,
    head_help: str | None = None,
    body_help: str | None = None,
    eval_metrics: dict[str, Any] | None = None,
) -> tuple[Path | str, Path | str]:
    """Export and validate policy.onnx + manifest.json (local dir or gs://; never emits .pt)."""
    out_str = str(out_dir).rstrip("/")
    is_gcs = out_str.startswith("gs://")

    def _write_local(target_dir: Path) -> tuple[Path, Path]:
        target_dir.mkdir(parents=True, exist_ok=True)
        onnx_file = target_dir / "policy.onnx"
        manifest_file = target_dir / "manifest.json"

        model = build_actor_onnx(
            actor,
            obs_mean,
            obs_std,
            cfg,
            checkpoint_sha256=checkpoint_sha256,
            export_commit=export_commit,
            export_dirty=export_dirty,
        )
        onnx.save(model, str(onnx_file))
        validate_onnx_policy(onnx_file, cfg)

        manifest = build_manifest_v2(
            cfg,
            onnx_file,
            description=description,
            commit=export_commit,
            dirty=export_dirty,
            twist_help=twist_help,
            head_help=head_help,
            body_help=body_help,
            eval_metrics=eval_metrics,
            checkpoint_step=checkpoint_step,
        )
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
        return onnx_file, manifest_file

    from microduck_tpu.rl.checkpoint import write_bytes_atomic

    with tempfile.TemporaryDirectory() as tmp:
        onnx_local, manifest_local = _write_local(Path(tmp))
        onnx_bytes = onnx_local.read_bytes()
        manifest_bytes = manifest_local.read_bytes()
        if is_gcs:
            onnx_uri = f"{out_str}/policy.onnx"
            manifest_uri = f"{out_str}/manifest.json"
            write_bytes_atomic(onnx_uri, onnx_bytes)
            write_bytes_atomic(manifest_uri, manifest_bytes)
            return onnx_uri, manifest_uri

        target_dir = Path(out_dir)
        onnx_dst = target_dir / "policy.onnx"
        manifest_dst = target_dir / "manifest.json"
        write_bytes_atomic(onnx_dst, onnx_bytes)
        write_bytes_atomic(manifest_dst, manifest_bytes)
        return onnx_dst, manifest_dst
