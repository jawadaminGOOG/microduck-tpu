"""Tests for full-mesh CPU MuJoCo sim2sim gate, upstream manifest parity, and showcase GIF pipeline.

Intentionally free of ``torch`` and ``jax`` imports so it runs inside ``.venv-eval``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from microduck_tpu.config import ExportConfig
from microduck_tpu.envs.prod_model import resolve_assets_dir
from microduck_tpu.eval import showcase, sim2sim
from microduck_tpu.eval.showcase import (
    GalleryEntry,
    annotate_clip,
    compose_grid,
    compose_progression_reel,
    save_contact_sheet,
    save_gif,
    save_mp4,
    write_gallery_index,
)
from microduck_tpu.eval.sim2sim import (
    CameraSpec,
    CommandSegment,
    OnnxPolicySession,
    run_sim2sim,
    run_upstream_policy_inference_smoke,
    validate_against_upstream_manifest,
)
from microduck_tpu.export.onnx_bundle import build_manifest_v2, validate_onnx_policy

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    _ASSETS = resolve_assets_dir()
except FileNotFoundError:
    _ASSETS = None

requires_assets = pytest.mark.skipif(_ASSETS is None, reason="Run scripts/fetch_assets.py first")


def _make_raw_onnx(
    path: Path,
    *,
    in_name: str = "obs",
    out_name: str = "actions",
    in_shape: list[int | str] | None = None,
    out_shape: list[int | str] | None = None,
    obs_dim: int = 65,
    action_dim: int = 15,
    seed: int = 0,
    scale: float = 0.01,
    metadata: dict[str, str] | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((action_dim, obs_dim)) * scale).astype(np.float32)
    b = np.zeros((action_dim,), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gemm", [in_name, "w", "b"], [out_name], transB=1)],
        "tiny_policy",
        [helper.make_tensor_value_info(in_name, TensorProto.FLOAT, in_shape or [1, obs_dim])],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape or [1, action_dim])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)])
    for k, v in (metadata or {}).items():
        entry = model.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _export_tiny_policy(
    out_dir: Path, *, seed: int, name: str, slot: str | None, unwind_s: float | None
) -> tuple[Path, Path]:
    cfg = ExportConfig(
        obs_dim=65,
        action_dim=15,
        layout="mouth-v1",
        mouth="robot",
        kind="perpetual",
        slot=slot,
        unwind_s=unwind_s,
        name=name,
    )
    onnx_path = _make_raw_onnx(
        out_dir / "policy.onnx",
        seed=seed,
        scale=0.01,
        metadata={"layout": "mouth-v1", "mouth": "robot", "task_id": cfg.task_id},
    )
    validate_onnx_policy(onnx_path, cfg)
    manifest = build_manifest_v2(
        cfg,
        onnx_path,
        description=f"Smoke policy {name}",
        twist_help="[vx, vy, wz]" if slot == "walk" else "[bow_flag, 0, 0]",
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return onnx_path, manifest_path


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_onnx_policy_session_strict_contract_and_empty_mouth(tmp_path: Path):
    empty_mouth = _make_raw_onnx(tmp_path / "empty_mouth.onnx", metadata={"mouth": ""})
    sess = OnnxPolicySession(empty_mouth)
    assert sess.mouth_owner == "robot"
    act = sess.act(np.zeros(65, dtype=np.float32), mouth_cmd=0.25)
    assert np.isclose(act[9], 0.25)

    bad_mouth = _make_raw_onnx(tmp_path / "bad_mouth.onnx", metadata={"mouth": "nobody"})
    with pytest.raises(ValueError, match="invalid mouth owner"):
        OnnxPolicySession(bad_mouth)

    bad_names = _make_raw_onnx(tmp_path / "bad_names.onnx", in_name="x", out_name="y")
    with pytest.raises(ValueError, match="tensor names"):
        OnnxPolicySession(bad_names)

    dyn = _make_raw_onnx(tmp_path / "dyn.onnx", in_shape=["batch", 65], out_shape=["batch", 15])
    with pytest.raises(ValueError, match="static shape"):
        OnnxPolicySession(dyn)

    b2 = _make_raw_onnx(tmp_path / "b2.onnx", in_shape=[2, 65], out_shape=[2, 15])
    with pytest.raises(ValueError, match="static shape"):
        OnnxPolicySession(b2)

    legacy = _make_raw_onnx(tmp_path / "legacy.onnx", obs_dim=61, action_dim=14)
    with pytest.raises(ValueError, match="static shape"):
        OnnxPolicySession(legacy)


def test_camera_spec_validation_and_actual_fps():
    cam = CameraSpec()
    assert cam.shadowsize == 1024
    assert cam.offsamples == 0
    assert cam.actual_fps(0.02) == pytest.approx(25.0)
    # 50 Hz ctrl_dt with requested 20 fps rounds stride to 2 -> 25.0 Hz actual capture rate.
    assert CameraSpec(fps=20).actual_fps(0.02) == pytest.approx(25.0)
    assert CameraSpec(fps=10).actual_fps(0.02) == pytest.approx(10.0)

    with pytest.raises(ValueError, match="fps"):
        CameraSpec(fps=0)
    with pytest.raises(ValueError, match="fps"):
        CameraSpec(fps=-5)
    with pytest.raises(ValueError, match="dimensions"):
        CameraSpec(width=0)
    with pytest.raises(ValueError, match="shadowsize"):
        CameraSpec(shadowsize=0)
    with pytest.raises(ValueError, match="offsamples"):
        CameraSpec(offsamples=-1)
    for bad_dt in (0.0, -0.02):
        with pytest.raises(ValueError, match="ctrl_dt"):
            cam.render_stride(bad_dt)


def test_validate_manifest_errors_and_crosschecks(tmp_path: Path, monkeypatch):
    onnx_p, man_p = _export_tiny_policy(tmp_path / "walk", seed=10, name="walk", slot="walk", unwind_s=None)

    with pytest.raises(FileNotFoundError, match="src"):
        validate_against_upstream_manifest(onnx_p, man_p, microduck_rl_dir=tmp_path / "missing_rl")
    with pytest.raises(FileNotFoundError, match="src"):
        run_upstream_policy_inference_smoke(onnx_p, microduck_rl_dir=tmp_path / "missing_rl")
    only_src = tmp_path / "only_src"
    (only_src / "src").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="scripts"):
        run_upstream_policy_inference_smoke(onnx_p, microduck_rl_dir=only_src)

    # Missing mjlab_microduck without --microduck-rl-dir fails loudly.
    monkeypatch.setitem(sys.modules, "mjlab_microduck", None)
    monkeypatch.setitem(sys.modules, "mjlab_microduck.publish", None)
    with pytest.raises(ImportError, match="mjlab_microduck"):
        validate_against_upstream_manifest(onnx_p, man_p)

    # Install a minimal fake upstream manifest module to exercise cross-checks offline.
    fake_pkg = types.ModuleType("mjlab_microduck")
    fake_pub = types.ModuleType("mjlab_microduck.publish")
    fake_man = types.ModuleType("mjlab_microduck.publish.manifest")
    fake_man.check_onnx = lambda _p: types.SimpleNamespace(obs_len=65, action_len=15, mouth="robot")
    fake_man.smoke_run_onnx = lambda _p: None
    fake_man.validate_manifest = lambda _d: None
    fake_man.install_commands = lambda d, repo: f"policy load {d.get('slot', '')} {repo}"
    fake_pub.manifest = fake_man
    fake_pkg.publish = fake_pub
    monkeypatch.setitem(sys.modules, "mjlab_microduck", fake_pkg)
    monkeypatch.setitem(sys.modules, "mjlab_microduck.publish", fake_pub)
    monkeypatch.setitem(sys.modules, "mjlab_microduck.publish.manifest", fake_man)

    assert validate_against_upstream_manifest(onnx_p, man_p)["valid"] is True

    base = json.loads(man_p.read_text())
    for field, bad_val, pat in (
        ("obs_len", 61, "obs_len"),
        ("action_len", 14, "action_len"),
        ("mouth", "policy", "mouth"),
    ):
        bad = dict(base)
        bad[field] = bad_val
        bp = tmp_path / f"bad_{field}.json"
        bp.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=pat):
            validate_against_upstream_manifest(onnx_p, bp)

    bad_sha = json.loads(man_p.read_text())
    bad_sha["policy"]["sha256"] = "0" * 64
    bp_sha = tmp_path / "bad_sha.json"
    bp_sha.write_text(json.dumps(bad_sha))
    with pytest.raises(ValueError, match="sha256"):
        validate_against_upstream_manifest(onnx_p, bp_sha)


def test_upstream_bam_controller_only_defaults_current_limit(monkeypatch):
    class _Param:
        def __init__(self, v):
            self.value = v

    class _FakeModel:
        def __init__(self, params):
            self._params = params
            self.actuator = types.SimpleNamespace(kp=0.0, vin=0.0, max_current=1.0)

        def get_parameters(self):
            return self._params

    def _load_model(*, motor_name, model):
        if motor_name == "xl330m288t-MG":
            return _FakeModel({"kt": _Param(0.5), "current_limit": _Param(1.0), "R": _Param(2.0)})
        # Missing 'R' (not current_limit!) must raise ValueError, not silently become 1e6.
        return _FakeModel({"kt": _Param(0.4)})

    fake_bam = types.ModuleType("bam")
    fake_bam_model = types.ModuleType("bam.model")
    fake_bam_model.load_model = _load_model
    fake_bam_mj = types.ModuleType("bam.mujoco")
    fake_bam_mj.MujocoController = lambda *a, **kw: ("ok", a, kw)
    monkeypatch.setitem(sys.modules, "bam", fake_bam)
    monkeypatch.setitem(sys.modules, "bam.model", fake_bam_model)
    monkeypatch.setitem(sys.modules, "bam.mujoco", fake_bam_mj)

    layout = types.SimpleNamespace(actuators=["left_knee", "left_ankle"])
    with pytest.raises(ValueError, match="parameter 'R' missing"):
        sim2sim._make_upstream_bam_controller(
            None, None, layout, vin=7.5, vin_drop_gain=0.08, vin_min=6.0, kp_fw=200.0  # type: ignore[arg-type]
        )


def test_showcase_validation_label_pos_and_pillow_fallback(tmp_path: Path, monkeypatch):
    f1 = np.full((60, 120, 3), 200, dtype=np.uint8)
    f2 = np.full((64, 120, 3), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="empty"):
        save_gif([], tmp_path / "empty.gif")
    with pytest.raises(ValueError, match="shape"):
        save_gif([np.zeros((60, 120), dtype=np.uint8)], tmp_path / "gray.gif")
    with pytest.raises(ValueError, match="does not match"):
        save_mp4([f1, f2], tmp_path / "mismatch.mp4")
    with pytest.raises(ValueError, match="fps"):
        save_gif([f1], tmp_path / "badfps.gif", fps=0)
    with pytest.raises(ValueError, match="input_fps"):
        save_gif([f1], tmp_path / "badinfps.gif", fps=10, input_fps=-1)
    for bad_w in (0, -10):
        with pytest.raises(ValueError, match="max_width"):
            save_gif([f1], tmp_path / "badw.gif", fps=10, max_width=bad_w)
    with pytest.raises(ValueError, match="label_pos"):
        compose_grid([[f1]], ["a"], rows=1, cols=1, label_pos="center")  # type: ignore[arg-type]

    # Contact sheet places "frame 0" at bottom-right, leaving top-left untouched.
    sheet_p = save_contact_sheet([f1], tmp_path / "sheet.png", num_samples=1, cols=1, tile_size=(120, 60))
    arr = np.asarray(Image.open(sheet_p))
    tile = arr[4:64, 4:124]
    assert np.all(tile[:25, :50] == 200)
    assert np.any(tile[30:, 40:] != 200)

    # Missing ffmpeg: save_mp4 fails loudly; save_gif falls back to Pillow, warns, resizes, and resamples.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        save_mp4([f1], tmp_path / "no_ff.mp4", fps=10)

    distinct = [np.full((60, 120, 3), i * 40, dtype=np.uint8) for i in range(6)]
    with pytest.warns(RuntimeWarning, match="Pillow"):
        gif_p = save_gif(distinct, tmp_path / "fallback.gif", fps=10, input_fps=20, max_width=60)
    with Image.open(gif_p) as im:
        assert im.size == (60, 30)
        assert im.n_frames == 3
        assert im.info["duration"] == 100

    # Failing ffmpeg binary raises RuntimeError containing stderr (and handles BrokenPipeError).
    fake_ff = tmp_path / "fake_ffmpeg.sh"
    fake_ff.write_text("#!/bin/sh\necho 'boom stderr' >&2\nexit 2\n")
    fake_ff.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _name: str(fake_ff))
    with pytest.raises(RuntimeError, match="boom stderr"):
        showcase.save_mp4([f1] * 4, tmp_path / "fail.mp4", fps=10)

    # Hanging ffmpeg that ignores stdin is killed by the watchdog timer during write/wait (SF-7a).
    hang_ff = tmp_path / "hang_ffmpeg.sh"
    hang_ff.write_text("#!/bin/sh\necho 'stalled' >&2\nexec sleep 10\n")
    hang_ff.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda _name: str(hang_ff))
    big = np.zeros((256, 256, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="timed out.*stalled"):
        showcase.save_mp4([big] * 4, tmp_path / "hang.mp4", fps=10, timeout_s=0.3)

    # _run_ffmpeg_step surfaces CalledProcessError stderr and decodes bytes TimeoutExpired stderr (SF-7b).
    def _raise_cpe(cmd, **_kw):
        raise subprocess.CalledProcessError(3, cmd, stderr="palette boom")

    monkeypatch.setattr(subprocess, "run", _raise_cpe)
    with pytest.raises(RuntimeError, match="palettegen failed.*palette boom"):
        showcase._run_ffmpeg_step(["ffmpeg"], stage="palettegen", timeout_s=1.0)

    def _raise_timeout(cmd, **_kw):
        raise subprocess.TimeoutExpired(cmd, 0.2, stderr=b"gif\xfferr")

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    with pytest.raises(RuntimeError, match="paletteuse timed out.*gif\ufffderr"):
        showcase._run_ffmpeg_step(["ffmpeg"], stage="paletteuse", timeout_s=0.2)


def test_eval_cpu_and_render_showcase_cli_flags_and_lazy_mujoco(tmp_path: Path, monkeypatch):
    # Importing either CLI script must NOT import mujoco before MUJOCO_GL can be set.
    for script in ("eval_cpu", "render_showcase"):
        code = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('m', {str(REPO_ROOT / 'scripts' / (script + '.py'))!r}); "
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
            "assert 'mujoco' not in sys.modules, 'mujoco imported eagerly'; "
            "print('OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
        assert "OK" in proc.stdout

    # On Linux, both CLIs must set MUJOCO_GL=egl BEFORE mujoco is imported.
    if sys.platform.startswith("linux"):
        env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
        cases = (
            ("eval_cpu", ["--mode", "bow", "--onnx", "p.onnx", "--render-gif", str(tmp_path / "x.gif")], "egl"),
            ("eval_cpu", ["--mode", "bow", "--onnx", "p.onnx"], "None"),
            ("render_showcase", ["--out-dir", str(tmp_path / "rs_out")], "egl"),
        )
        for script, argv, expected in cases:
            code = (
                "import importlib.abc, importlib.util, os, sys\n"
                "class _Spy(importlib.abc.MetaPathFinder):\n"
                "    def find_spec(self, fullname, path, target=None):\n"
                "        if fullname == 'mujoco':\n"
                "            print('SEEN=' + str(os.environ.get('MUJOCO_GL')))\n"
                "            raise SystemExit(0)\n"
                "        return None\n"
                "sys.meta_path.insert(0, _Spy())\n"
                f"sp = importlib.util.spec_from_file_location('m', {str(REPO_ROOT / 'scripts' / (script + '.py'))!r})\n"
                "m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)\n"
                f"m.main({argv!r})\n"
            )
            proc = subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)
            assert f"SEEN={expected}" in proc.stdout

    eval_mod = _load_script("eval_cpu")
    args = eval_mod.parse_args([
        "--mode", "bow", "--onnx", "p.onnx",
        "--variant", "allcollisions_backlash", "--fail-on-fall",
    ])
    assert args.variant == "allcollisions_backlash"
    assert args.fail_on_fall is True

    # eval_cpu.main: hotswap requires --bow-onnx.
    with pytest.raises(ValueError, match="--bow-onnx"):
        eval_mod.main(["--mode", "hotswap", "--onnx", "w.onnx"])

    # eval_cpu.main: --manifest without --microduck-rl-dir still invokes validation (and fails loudly).
    seen_manifest_calls = []

    def _fake_validate(onnx_p, man_p, *, microduck_rl_dir=None):
        seen_manifest_calls.append((onnx_p, man_p, microduck_rl_dir))
        raise ImportError("mjlab_microduck missing")

    monkeypatch.setattr(sim2sim, "validate_against_upstream_manifest", _fake_validate)
    with pytest.raises(ImportError, match="mjlab_microduck missing"):
        eval_mod.main(["--mode", "bow", "--onnx", "p.onnx", "--manifest", "m.json"])
    assert seen_manifest_calls == [("p.onnx", "m.json", None)]

    # eval_cpu.main: --fail-on-fall exits 1 on fall or NaN (after writing --out-json).
    def _fake_tel(*, survived: bool, has_nan: bool):
        return types.SimpleNamespace(
            survived=survived,
            has_nan=has_nan,
            actual_fps=None,
            frame_labels=[],
            to_dict=lambda: {"survived": survived, "has_nan": has_nan},
        )

    for survived, has_nan in ((False, False), (True, True)):
        monkeypatch.setattr(sim2sim, "run_sim2sim", lambda *a, _s=survived, _n=has_nan, **kw: (_fake_tel(survived=_s, has_nan=_n), []))
        out_json = tmp_path / f"rep_{survived}_{has_nan}.json"
        with pytest.raises(SystemExit) as exc_info:
            eval_mod.main(["--mode", "bow", "--onnx", "p.onnx", "--fail-on-fall", "--out-json", str(out_json)])
        assert exc_info.value.code == 1
        assert json.loads(out_json.read_text())["telemetry"]["survived"] is survived

    monkeypatch.setattr(sim2sim, "run_sim2sim", lambda *a, **kw: (_fake_tel(survived=True, has_nan=False), []))
    rep = eval_mod.main(["--mode", "bow", "--onnx", "p.onnx", "--fail-on-fall"])
    assert rep["telemetry"]["survived"] is True

    rs_mod = _load_script("render_showcase")
    assert rs_mod.parse_args(["--out-dir", "out"]).fps == 25


@requires_assets
def test_sim2sim_hotswap_allcollisions_and_mg_current_cap(tmp_path: Path):
    walk_onnx, _ = _export_tiny_policy(tmp_path / "walk", seed=1, name="walk", slot="walk", unwind_s=None)
    bow_onnx, _ = _export_tiny_policy(tmp_path / "bow", seed=2, name="greeting-bow", slot=None, unwind_s=1.5)

    with pytest.raises(ValueError, match="At least one"):
        run_sim2sim({}, [CommandSegment(0.1)])
    with pytest.raises(ValueError, match="ctrl_dt and sim_dt"):
        run_sim2sim(walk_onnx, [CommandSegment(0.1)], ctrl_dt=0.0)
    with pytest.raises(ValueError, match="ctrl_dt and sim_dt"):
        run_sim2sim(walk_onnx, [CommandSegment(0.1)], sim_dt=-0.005)
    with pytest.raises(ValueError, match="backlash"):
        run_sim2sim(walk_onnx, [CommandSegment(0.1)], variant="walk_backlash", use_upstream_bam=True)
    with pytest.raises(KeyError, match="unknown policy"):
        run_sim2sim({"walk": walk_onnx}, [CommandSegment(0.1, policy="missing")])

    segs = [
        CommandSegment(0.2, policy="walk", twist=(0.1, 0.0, 0.0), label="walk"),
        CommandSegment(0.2, policy="bow", twist=(1.0, 0.0, 0.0), mouth_talk_amp=0.2, label="bow"),
        CommandSegment(0.1, policy="walk", twist=(0.0, 0.0, 0.0), label="resume"),
    ]
    tel, frames = run_sim2sim(
        {"walk": walk_onnx, "bow": bow_onnx},
        segs,
        variant="allcollisions",
        collision_mode="mesh",
        seed=0,
    )
    assert frames == []
    assert tel.actual_fps is None
    assert not tel.has_nan
    assert tel.steps == 25
    assert tel.policy_switches == 2
    assert len(tel.segments) == 3
    # Metal-gear 1 A supply-current limit must hold on every substep.
    assert tel.peak_mg_supply_current_a <= 1.0 + 1e-6
    assert tel.self_collision_steps == 0

    # Forced non-floor leg-to-leg contact in mid-air increments self_collision_steps.
    import mujoco

    def _force_leg_overlap(step, model, data, _label):
        if step == 0:
            data.qpos[2] = 0.5
            lh = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hip_roll")]
            rh = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_hip_roll")]
            data.qpos[lh] = -0.6
            data.qpos[rh] = 0.6

    tel_hit, _ = run_sim2sim(
        walk_onnx,
        [CommandSegment(0.04, twist=(0.0, 0.0, 0.0))],
        variant="allcollisions",
        collision_mode="mesh",
        seed=0,
        on_step=_force_leg_overlap,
    )
    assert tel_hit.self_collision_steps >= 1


@requires_assets
def test_sim2sim_upstream_manifest_and_policy_inference_if_available(tmp_path: Path):
    rl_dir = os.environ.get("MICRODUCK_RL_DIR")
    bam_dir = os.environ.get("BAM_REPO_DIR")
    if not rl_dir or not Path(rl_dir).is_dir():
        pytest.skip("Set MICRODUCK_RL_DIR to run upstream microduck_rl checks")
    if bam_dir and Path(bam_dir).is_dir() and bam_dir not in sys.path:
        sys.path.insert(0, bam_dir)

    bow_onnx, bow_manifest = _export_tiny_policy(
        tmp_path / "bow", seed=3, name="greeting-bow", slot=None, unwind_s=1.5
    )
    res = validate_against_upstream_manifest(bow_onnx, bow_manifest, microduck_rl_dir=rl_dir)
    assert res["valid"] is True
    assert (res["obs_len"], res["action_len"], res["model_api"]) == (65, 15, 3)
    assert "--hold" in res["install_commands"]

    walk_onnx, walk_manifest = _export_tiny_policy(
        tmp_path / "walk", seed=4, name="walk", slot="walk", unwind_s=None
    )
    res_w = validate_against_upstream_manifest(walk_onnx, walk_manifest, microduck_rl_dir=rl_dir)
    assert "policy load walk" in res_w["install_commands"]

    try:
        import bam  # noqa: F401
    except ImportError:
        pytest.skip("Rhoban/bam not available")
    smoke = run_upstream_policy_inference_smoke(walk_onnx, microduck_rl_dir=rl_dir, steps=15)
    assert smoke["steps"] == 15
    assert smoke["has_nan"] is False
    assert np.isfinite(smoke["final_trunk_z"])

    seg = [CommandSegment(0.2, twist=(0.0, 0.0, 0.0))]
    t_ours, _ = run_sim2sim(walk_onnx, seg, variant="groundcontact", seed=9, use_upstream_bam=False)
    t_up, _ = run_sim2sim(walk_onnx, seg, variant="groundcontact", seed=9, use_upstream_bam=True)
    assert abs(t_ours.final_trunk_z - t_up.final_trunk_z) < 5e-4


@requires_assets
def test_showcase_egl_render_gif_mp4_grid_and_gallery(tmp_path: Path):
    walk_onnx, _ = _export_tiny_policy(tmp_path / "walk", seed=5, name="walk", slot="walk", unwind_s=None)
    cam = CameraSpec(width=160, height=120, fps=10)
    tel, frames = run_sim2sim(
        walk_onnx,
        [CommandSegment(0.4, twist=(0.0, 0.0, 0.0), label="Stand")],
        variant="groundcontact",
        camera=cam,
    )
    assert len(frames) == 4
    assert tel.actual_fps == pytest.approx(10.0)
    assert frames[0].shape == (120, 160, 3)

    ann = annotate_clip(frames, title="Smoke", frame_labels=tel.frame_labels)
    gif_p = save_gif(ann, tmp_path / "clip.gif", fps=10, input_fps=tel.actual_fps)
    mp4_p = save_mp4(ann, tmp_path / "replay.mp4", fps=10, input_fps=tel.actual_fps)
    sheet_p = save_contact_sheet(ann, tmp_path / "sheet.png", num_samples=4, cols=2, tile_size=(120, 90))
    grid = compose_grid([frames, frames], ["A", "B"], rows=1, cols=2, tile_size=(120, 90), title="Grid")
    reel = compose_progression_reel([frames, frames, frames], ["Early", "Mid", "Final"], tile_size=(100, 80))
    assert gif_p.stat().st_size > 100
    assert mp4_p.stat().st_size > 100
    assert sheet_p.stat().st_size > 100
    assert len(grid) == 4 and len(reel) == 4

    md_p, html_p = write_gallery_index(
        tmp_path,
        [GalleryEntry("Smoke", "clip.gif", "Test clip", metrics_line="ok")],
    )
    assert "clip.gif" in md_p.read_text()
    assert "clip.gif" in html_p.read_text()
