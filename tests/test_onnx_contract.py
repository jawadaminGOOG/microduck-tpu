"""Positive and negative-control tests for ONNX + schema-2 manifest export, checkpoint helpers, and CLIs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import onnx
import pytest
import torch
from onnx import TensorProto, helper

from microduck_tpu.config import EnvConfig, ExportConfig, PPOConfig
from microduck_tpu.envs.registry import default_export_metadata
from microduck_tpu.export.onnx_bundle import (
    build_actor_onnx,
    export_policy_bundle,
    validate_onnx_policy,
)
from microduck_tpu.rl import checkpoint as ckpt_mod
from microduck_tpu.rl.checkpoint import (
    _GCLOUD_TIMEOUT_S,
    _delete_gcs,
    _read_bytes_gcs,
    _write_bytes_atomic,
    _write_bytes_gcs,
    load_checkpoint,
    read_latest_checkpoint_sha256,
    save_checkpoint,
)
from microduck_tpu.rl.networks import Actor, ActorCritic
from microduck_tpu.rl.normalizer import RunningNormalizer
from microduck_tpu.rl.ppo import PPOTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_onnx_bundle_does_not_import_torch_at_module_level():
    code = (
        "import sys; "
        "import microduck_tpu.export.onnx_bundle as ob; "
        "assert 'torch' not in sys.modules, 'torch imported at module level'; "
        "assert 'jax' not in sys.modules, 'jax imported at module level'; "
        "assert hasattr(ob, 'build_manifest_v2'); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "OK" in proc.stdout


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
        head_help="custom head help",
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
    assert manifest["duration_s"] is None
    assert manifest["unwind_s"] == 1.5
    assert "slot" not in manifest
    assert manifest["command"]["head"] == "custom head help"
    assert manifest["training"]["repo"] == "microduck-on-tpu"
    assert manifest["policy"]["layout"] == "mouth-v1"

    # Episodic bundle omits slot by default and sets duration_s + chain=False.
    ep_cfg = ExportConfig(
        obs_dim=65, action_dim=15, layout="mouth-v1", kind="episodic", duration_s=2.5, name="hop"
    )
    _, ep_manifest_file = export_policy_bundle(
        actor, torch.zeros(65), torch.ones(65), ep_cfg, tmp_path / "hop"
    )
    ep_manifest = json.loads(ep_manifest_file.read_text())
    assert ep_manifest["kind"] == "episodic"
    assert ep_manifest["duration_s"] == 2.5
    assert ep_manifest["chain"] is False
    assert "slot" not in ep_manifest
    assert "unwind_s" not in ep_manifest


def test_export_rejects_nan_constant_dynamic_and_bad_metadata(tmp_path):
    cfg = ExportConfig(obs_dim=61, action_dim=14)

    # 0. Shape / normalizer guards.
    with pytest.raises(ValueError, match="Actor shape"):
        build_actor_onnx(Actor(65, 15), torch.zeros(61), torch.ones(61), cfg)
    with pytest.raises(ValueError, match="Normalizer stats shape"):
        build_actor_onnx(Actor(61, 14), torch.zeros(10), torch.ones(61), cfg)
    bad_mean = torch.zeros(61)
    bad_mean[0] = float("inf")
    with pytest.raises(ValueError, match="Non-finite values"):
        build_actor_onnx(Actor(61, 14), bad_mean, torch.ones(61), cfg)
    with pytest.raises(ValueError, match="strictly positive"):
        build_actor_onnx(Actor(61, 14), torch.zeros(61), torch.full((61,), -1.0), cfg)

    # 1. NaN weights rejected at build time.
    nan_actor = Actor(61, 14)
    with torch.no_grad():
        nan_actor.layers[0].weight[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite weights"):
        build_actor_onnx(nan_actor, torch.zeros(61), torch.ones(61), cfg)

    # 2. Constant-output actor rejected by validator AND leaves no partial files behind.
    const_actor = Actor(61, 14)
    with torch.no_grad():
        for layer in const_actor.layers:
            layer.weight.zero_()
            layer.bias.zero_()
    const_dir = tmp_path / "const"
    with pytest.raises(ValueError, match="appears constant"):
        export_policy_bundle(const_actor, torch.zeros(61), torch.ones(61), cfg, const_dir)
    assert not (const_dir / "policy.onnx").exists()
    assert not (const_dir / "manifest.json").exists()

    # Pre-existing valid file is preserved when a subsequent export fails validation.
    const_dir.mkdir(parents=True, exist_ok=True)
    sentinel = const_dir / "policy.onnx"
    sentinel.write_bytes(b"keep-me")
    with pytest.raises(ValueError, match="appears constant"):
        export_policy_bundle(const_actor, torch.zeros(61), torch.ones(61), cfg, const_dir)
    assert sentinel.read_bytes() == b"keep-me"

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

    # 4. Wrong tensor names and layout metadata mismatches.
    bad_names = helper.make_model(
        helper.make_graph(
            [helper.make_node("Gemm", ["x", "w", "b"], ["y"], transB=1)],
            "bad_names",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 61])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 14])],
            [w, b],
        ),
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    bad_names_path = tmp_path / "bad_names.onnx"
    onnx.save(bad_names, str(bad_names_path))
    with pytest.raises(ValueError, match="Tensor names mismatch"):
        validate_onnx_policy(bad_names_path, cfg)

    legacy_model = build_actor_onnx(Actor(61, 14), torch.zeros(61), torch.ones(61), cfg)
    entry = legacy_model.metadata_props.add()
    entry.key, entry.value = "layout", "mouth-v1"
    bad_legacy_path = tmp_path / "bad_legacy.onnx"
    onnx.save(legacy_model, str(bad_legacy_path))
    with pytest.raises(ValueError, match="must not declare layout='mouth-v1'"):
        validate_onnx_policy(bad_legacy_path, cfg)

    prod_cfg = ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1")
    prod_model = build_actor_onnx(Actor(65, 15), torch.zeros(65), torch.ones(65), prod_cfg)
    del prod_model.metadata_props[:]
    bad_prod_path = tmp_path / "bad_prod.onnx"
    onnx.save(prod_model, str(bad_prod_path))
    with pytest.raises(ValueError, match="must declare layout='mouth-v1'"):
        validate_onnx_policy(bad_prod_path, prod_cfg)


def test_checkpoint_sha256_atomic_cleanup_and_gcs_guard(tmp_path, monkeypatch):
    assert read_latest_checkpoint_sha256(tmp_path / "missing") is None

    for fn in (
        lambda u: _write_bytes_gcs(u, b"data"),
        _read_bytes_gcs,
        _delete_gcs,
    ):
        with pytest.raises(ValueError, match="empty blob name"):
            fn("gs://example-bucket")
        with pytest.raises(ValueError, match="empty blob name"):
            fn("gs://example-bucket/")

    # Non-dict checkpoint payload raises ValueError (not AttributeError).
    bad_pt = tmp_path / "bad.pt"
    torch.save([1, 2, 3], bad_pt)
    with pytest.raises(ValueError, match="Unsupported checkpoint format.*'list'"):
        load_checkpoint(bad_pt)

    # read_latest_checkpoint_sha256 swallows missing-object errors, propagates transient errors.
    def _raise_not_found(_uri):
        raise subprocess.CalledProcessError(1, ["gcloud"], stderr="ERROR: matched no objects")

    monkeypatch.setattr(ckpt_mod, "_read_bytes", _raise_not_found)
    assert read_latest_checkpoint_sha256("gs://example-bucket/run") is None

    def _raise_perm(_uri):
        raise PermissionError("access denied")

    monkeypatch.setattr(ckpt_mod, "_read_bytes", _raise_perm)
    with pytest.raises(PermissionError, match="access denied"):
        read_latest_checkpoint_sha256("gs://example-bucket/run")
    monkeypatch.undo()

    # Non-ImportError from fsspec propagates instead of falling through to gcloud.
    monkeypatch.setitem(sys.modules, "google.cloud", None)
    monkeypatch.setitem(sys.modules, "google.cloud.storage", None)
    fake_fsspec = types.ModuleType("fsspec")

    def _fsspec_boom(*_a, **_kw):
        raise PermissionError("gcs 403")

    fake_fsspec.open = _fsspec_boom
    fake_fsspec.core = types.SimpleNamespace(url_to_fs=_fsspec_boom)
    monkeypatch.setitem(sys.modules, "fsspec", fake_fsspec)
    with pytest.raises(PermissionError, match="gcs 403"):
        _write_bytes_gcs("gs://example-bucket/a.bin", b"x")
    with pytest.raises(PermissionError, match="gcs 403"):
        _read_bytes_gcs("gs://example-bucket/a.bin")
    with pytest.raises(PermissionError, match="gcs 403"):
        _delete_gcs("gs://example-bucket/a.bin")

    # gcloud fallback passes timeout=_GCLOUD_TIMEOUT_S and cleans up temp files.
    monkeypatch.setitem(sys.modules, "fsspec", None)
    seen_calls: list[tuple[list[str], float | None]] = []

    def _fake_run(cmd, **kwargs):
        seen_calls.append((list(cmd), kwargs.get("timeout")))
        if cmd[:3] == ["gcloud", "storage", "cp"] and str(cmd[3]).startswith("gs://"):
            Path(cmd[4]).write_bytes(b"hello")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    _write_bytes_gcs("gs://example-bucket/a.bin", b"payload")
    assert not Path(seen_calls[-1][0][3]).exists()
    assert _read_bytes_gcs("gs://example-bucket/a.bin") == b"hello"
    assert not Path(seen_calls[-1][0][4]).exists()
    _delete_gcs("gs://example-bucket/a.bin")
    assert [t for _, t in seen_calls] == [_GCLOUD_TIMEOUT_S] * 3

    # _write_bytes_gcs also unlinks its temp file when gcloud fails.
    def _failing_run(cmd, **kwargs):
        seen_calls.append((list(cmd), kwargs.get("timeout")))
        raise subprocess.CalledProcessError(1, cmd, stderr="boom")

    monkeypatch.setattr(subprocess, "run", _failing_run)
    with pytest.raises(subprocess.CalledProcessError):
        _write_bytes_gcs("gs://example-bucket/a.bin", b"payload")
    assert not Path(seen_calls[-1][0][3]).exists()

    # _write_bytes_atomic unlinks its NamedTemporaryFile when os.replace fails.
    dst = tmp_path / "atomic" / "out.bin"

    def _boom(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        _write_bytes_atomic(dst, b"payload")
    assert not dst.exists()
    assert list(dst.parent.glob("*.tmp")) == []
    assert list(dst.parent.glob(".*.tmp")) == []


def test_export_cli_slot_defaults_and_head_help(tmp_path):
    ppo_cfg = PPOConfig(hidden_sizes=(16, 8), num_minibatches=2, updates_per_batch=1)
    env_cfg = EnvConfig(task="prod_velocity", num_envs=4, global_num_envs=4)
    model = ActorCritic(65, 80, 15, hidden_sizes=ppo_cfg.hidden_sizes)
    obs_norm = RunningNormalizer(65, eps=ppo_cfg.obs_norm_eps)
    priv_norm = RunningNormalizer(80, eps=ppo_cfg.obs_norm_eps)
    trainer = PPOTrainer(model, obs_norm, priv_norm, ppo_cfg, device=torch.device("cpu"), compile_ppo=False)

    ckpt_dir = tmp_path / "ckpt"
    saved_uri = save_checkpoint(
        ckpt_dir,
        trainer_state=trainer.state_dict(),
        global_step=96,
        iteration=1,
        curriculum_elapsed=24,
        env_cfg=env_cfg,
        ppo_cfg=ppo_cfg,
        obs_dim=65,
        priv_dim=80,
        action_dim=15,
    )
    sha = read_latest_checkpoint_sha256(ckpt_dir)
    assert sha == hashlib.sha256(Path(saved_uri).read_bytes()).hexdigest()

    export_mod = _load_script("export")

    # Reject --out-dir equal to, containing, or nested inside checkpoint dir (local & gs://).
    for ckpt_arg, out_arg in (
        (str(ckpt_dir), str(ckpt_dir)),
        (str(ckpt_dir), str(ckpt_dir / "sub")),
        (str(ckpt_dir), str(tmp_path)),
        (saved_uri, str(ckpt_dir)),
        (saved_uri, str(ckpt_dir / "sub")),
        ("gs://bucket/run/ckpt", "gs://bucket/run/ckpt/"),
        ("gs://bucket/run/ckpt/ckpt_0.pt", "gs://bucket/run/ckpt"),
        ("gs://bucket/run/ckpt", "gs://bucket/run"),
        ("gs://bucket/run/ckpt", "gs://bucket/run/ckpt/export"),
    ):
        with pytest.raises(ValueError, match="must not equal, contain, or be nested"):
            export_mod._validate_out_dir(ckpt_arg, out_arg)
    # Sibling and cross-scheme paths are allowed.
    export_mod._validate_out_dir("gs://bucket/run/ckpt", "gs://bucket/run/export")
    export_mod._validate_out_dir("gs://bucket/run/ckpt", str(tmp_path / "local_out"))

    # Default perpetual -> slot="walk" and prod_velocity twist_help/head_help auto-populated.
    _, m_walk = export_mod.main(["--checkpoint", str(ckpt_dir), "--out-dir", str(tmp_path / "walk")])
    d_walk = json.loads(Path(m_walk).read_text())
    defaults = default_export_metadata(env_cfg)
    assert d_walk["slot"] == "walk"
    assert d_walk["command"]["twist"] == defaults.twist_help
    assert d_walk["command"]["head"] == defaults.head_help
    assert "2.96" in d_walk["command"]["head"]

    # Explicit --slot none without --unwind-s on perpetual fails via ExportConfig.
    with pytest.raises(ValueError, match="unwind_s"):
        export_mod.main([
            "--checkpoint", str(ckpt_dir),
            "--out-dir", str(tmp_path / "bad_none"),
            "--slot", "none",
        ])

    # Explicit --head-help overrides task default; --unwind-s omits slot.
    _, m_held = export_mod.main([
        "--checkpoint", str(ckpt_dir),
        "--out-dir", str(tmp_path / "held"),
        "--kind", "perpetual",
        "--unwind-s", "1.5",
        "--head-help", "override",
    ])
    d_held = json.loads(Path(m_held).read_text())
    assert "slot" not in d_held
    assert d_held["unwind_s"] == 1.5
    assert d_held["command"]["head"] == "override"

    # Episodic omits slot by default.
    _, m_ep = export_mod.main([
        "--checkpoint", str(ckpt_dir),
        "--out-dir", str(tmp_path / "ep"),
        "--kind", "episodic",
        "--duration-s", "2.0",
    ])
    d_ep = json.loads(Path(m_ep).read_text())
    assert "slot" not in d_ep
    assert d_ep["duration_s"] == 2.0


def test_train_cli_helpers_and_guards(tmp_path, monkeypatch):
    train_mod = _load_script("train")

    with pytest.raises(SystemExit):
        train_mod.parse_args(["--task", "nonexistent_task"])

    # Sibling milestone dir (never nested inside export_dir).
    ckpt, exp, ms = train_mod._resolve_output_dirs(
        "gs://bucket/run/ckpt/", "gs://bucket/run/export/", ""
    )
    assert (ckpt, exp, ms) == (
        "gs://bucket/run/ckpt",
        "gs://bucket/run/export",
        "gs://bucket/run/export_milestones",
    )
    with pytest.raises(ValueError, match="must be distinct"):
        train_mod._resolve_output_dirs("gs://bucket/run/out/", "gs://bucket/run/out", "")
    with pytest.raises(ValueError, match="must be distinct"):
        train_mod._resolve_output_dirs(str(tmp_path / "same"), str(tmp_path / "same" / "."), "")
    # Checkpoint dir nested inside export dir (gs:// and local) is rejected (SF-2).
    with pytest.raises(ValueError, match="nested inside"):
        train_mod._resolve_output_dirs("gs://bucket/run/export/ckpt", "gs://bucket/run/export", "")
    with pytest.raises(ValueError, match="nested inside"):
        train_mod._resolve_output_dirs(str(tmp_path / "exp" / "ckpt"), str(tmp_path / "exp"), "")
    # Bare GCS bucket root rejected for default milestone_dir, allowed with explicit --milestone-dir.
    for bare in ("gs://bucket", "gs://bucket/"):
        with pytest.raises(ValueError, match="bucket root"):
            train_mod._resolve_output_dirs("", bare, "")
    assert train_mod._resolve_output_dirs("", "gs://bucket", "gs://other/ms") == (
        "",
        "gs://bucket",
        "gs://other/ms",
    )
    with pytest.raises(ValueError, match="nested inside"):
        train_mod._resolve_output_dirs(
            "", "gs://bucket/run/export", "gs://bucket/run/export/milestones"
        )
    with pytest.raises(ValueError, match="nested inside"):
        train_mod._resolve_output_dirs(
            "", str(tmp_path / "exp"), str(tmp_path / "exp" / "milestones")
        )

    # Cross-topology resume target_iters uses remaining steps.
    assert train_mod._compute_target_iters(100, 1000, 500, total_steps=2200, max_iters=5) == 103
    assert train_mod._compute_target_iters(100, 2500, 500, total_steps=2200, max_iters=5) == 100
    assert train_mod._compute_target_iters(10, 0, 500, total_steps=0, max_iters=7) == 17

    # Cache digest reacts to assets_dir, MICRODUCK_ASSETS_DIR, XML bytes, SOURCE.json, and factory/.
    monkeypatch.delenv("MICRODUCK_ASSETS_DIR", raising=False)
    d1 = train_mod._compute_env_cache_digest(str(tmp_path / "a"))
    d2 = train_mod._compute_env_cache_digest(str(tmp_path / "b"))
    assert len(d1) == 12 and d1 != d2
    monkeypatch.setenv("MICRODUCK_ASSETS_DIR", str(tmp_path / "env_a"))
    d3 = train_mod._compute_env_cache_digest(str(tmp_path / "a"))
    assert d3 != d1
    monkeypatch.delenv("MICRODUCK_ASSETS_DIR", raising=False)

    assets = tmp_path / "cache" / "robot" / "microduck"
    assets.mkdir(parents=True)
    xml = assets / "scene_walk.xml"
    xml.write_text("<mujoco model='v1'/>")
    dx1 = train_mod._compute_env_cache_digest(str(assets))
    xml.write_text("<mujoco model='v2'/>")
    dx2 = train_mod._compute_env_cache_digest(str(assets))
    assert dx1 != dx2
    (assets.parent.parent / "SOURCE.json").write_text('{"commit": "abc"}')
    dx3 = train_mod._compute_env_cache_digest(str(assets))
    assert dx3 != dx2
    (assets / "SOURCE.json").write_text('{"commit": "def"}')
    dx4 = train_mod._compute_env_cache_digest(str(assets))
    assert dx4 != dx3

    import microduck_tpu

    fake_pkg = tmp_path / "fake_pkg"
    (fake_pkg / "factory").mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("")
    f_file = fake_pkg / "factory" / "env.py"
    f_file.write_text("X = 1\n")
    monkeypatch.setattr(microduck_tpu, "__file__", str(fake_pkg / "__init__.py"))
    df1 = train_mod._compute_env_cache_digest(str(assets))
    f_file.write_text("X = 2\n")
    df2 = train_mod._compute_env_cache_digest(str(assets))
    assert df1 != df2


def test_train_main_pre_init_validation_velocity_mesh_and_cleanup(monkeypatch):
    import torch.distributed as dist

    train_mod = _load_script("train")
    init_calls = 0

    def _forbid_init(**_kw):
        nonlocal init_calls
        init_calls += 1
        raise AssertionError("init_process_group called before validation")

    monkeypatch.setattr(dist, "init_process_group", _forbid_init)
    monkeypatch.setenv("WORLD_SIZE", "2")
    for bad_argv, pat in (
        (["--device", "cpu", "--log-every", "0"], "log-every"),
        (["--device", "cpu", "--total-steps", "-1"], "non-negative"),
        (["--device", "cpu", "--max-iters", "-1"], "non-negative"),
        (["--device", "cpu", "--export-every-iters", "-1"], "non-negative"),
        (["--device", "cpu", "--checkpoint-every-iters", "-1"], "non-negative"),
        (["--device", "cpu", "--export-name", "bad/name"], "export-name"),
        (["--device", "cpu", "--export-name", " padded "], "export-name"),
    ):
        with pytest.raises(ValueError, match=pat):
            train_mod.main(bad_argv)

    monkeypatch.setenv("WORLD_SIZE", "0")
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        train_mod.main(["--device", "cpu"])
    assert init_calls == 0

    # Legacy --task velocity reports effective collision_mode="mesh" even with default "primitive".
    monkeypatch.setenv("WORLD_SIZE", "1")
    captured = {}

    def _capture_run(_args, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(train_mod, "_run_training", _capture_run)
    assert train_mod.main(["--device", "cpu", "--task", "velocity", "--collision-mode", "primitive"]) == {
        "ok": True
    }
    assert captured["env_cfg"].collision_mode == "mesh"

    # Post-init failure always calls dist.destroy_process_group().
    state = {"init": False, "destroyed": 0}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "init_process_group", lambda **_kw: state.__setitem__("init", True))
    monkeypatch.setattr(dist, "is_initialized", lambda: state["init"])
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        dist,
        "destroy_process_group",
        lambda: state.update(init=False, destroyed=state["destroyed"] + 1),
    )

    def _boom_run(_args, **_kw):
        raise RuntimeError("training boom")

    monkeypatch.setattr(train_mod, "_run_training", _boom_run)
    with pytest.raises(RuntimeError, match="training boom"):
        train_mod.main(["--device", "cpu", "--task", "velocity"])
    assert state["destroyed"] == 1
