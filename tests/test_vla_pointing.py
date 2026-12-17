"""Unit and gated-MuJoCo tests for grounded 2D-pointing VLA policy."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from microduck_tpu.vla.contract import ACTION_DIM, DEFAULT_CHUNK_SIZE, STATE_DIM, decode_command
from microduck_tpu.vla.eval import ResettablePolicy
from microduck_tpu.vla.pointing import (
    CameraExtrinsics,
    ParsedInstruction,
    PointingDetection,
    PointingServoPolicy,
    head_camera_rotation_body,
    normalize_skill_slot,
    parse_bbox_or_point_json,
    parse_instruction_json,
    project_ground_contact,
)


def _make_state(
    *,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
    head_qrel: tuple[float, float, float, float] = (0.0, 0.28, 0.0, 0.0),
    skill_busy: bool = False,
) -> np.ndarray:
    st = np.zeros(STATE_DIM, dtype=np.float32)
    st[3:6] = gravity
    st[11:15] = head_qrel
    st[31] = 1.0 if skill_busy else 0.0
    return st


class _FakeGrounder:
    def __init__(self, detections: list[PointingDetection | None], follow_up: str | None = None) -> None:
        self._detections = list(detections)
        self._follow_up = follow_up
        self.parse_calls = 0
        self.locate_calls = 0
        self.last_target: str | None = None

    def parse_instruction(self, prompt: str) -> ParsedInstruction:
        self.parse_calls += 1
        return ParsedInstruction(target="red ball", follow_up_skill=self._follow_up)

    def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
        self.locate_calls += 1
        self.last_target = target
        if not self._detections:
            return None
        return self._detections.pop(0) if len(self._detections) > 1 else self._detections[0]


def _u_v_for_ground_xy(
    x_m: float,
    y_m: float,
    *,
    head_pitch: float = 0.28,
    ext: CameraExtrinsics | None = None,
    hw: tuple[int, int] = (256, 320),
) -> tuple[float, float]:
    e = ext or CameraExtrinsics()
    h, w = hw
    fy = (0.5 * h) / math.tan(math.radians(0.5 * e.fovy_deg))
    r_bc = head_camera_rotation_body(np.array([0.0, head_pitch, 0.0, 0.0]))
    pw = np.array([x_m - e.cam_forward_m, y_m, -e.cam_height_m], dtype=np.float64)
    pc = r_bc.T @ pw
    assert pc[2] < 0.0
    u = 0.5 + (pc[0] / -pc[2]) * fy / w
    v = 0.5 - (pc[1] / -pc[2]) * fy / h
    assert 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0, f"({x_m}, {y_m}) projected out of FOV: ({u:.3f}, {v:.3f})"
    return float(u), float(v)


def test_parse_bbox_and_point_json() -> None:
    d = parse_bbox_or_point_json('```json\n[{"bbox_2d": [400, 500, 500, 620], "label": "red ball"}]\n```')
    assert d is not None
    assert math.isclose(d.u_norm, 0.45, abs_tol=1e-6)
    assert math.isclose(d.v_bot_norm, 0.62, abs_tol=1e-6)

    # Multiple boxes -> pick largest valid box.
    d2 = parse_bbox_or_point_json('[{"bbox_2d": [10, 10, 20, 20]}, {"bbox_2d": [300, 400, 500, 600]}]')
    assert d2 is not None and d2.bbox_1000 == (300.0, 400.0, 500.0, 600.0)

    # box_2d alias + point_2d fallback (including skipping invalid earlier point).
    db = parse_bbox_or_point_json('[{"box_2d": [200, 300, 400, 500]}]')
    assert db is not None and math.isclose(db.u_norm, 0.30) and math.isclose(db.v_bot_norm, 0.50)
    dp = parse_bbox_or_point_json('[{"point_2d": [1200, 500]}, {"point_2d": [250, 750]}]')
    assert dp is not None and math.isclose(dp.u_norm, 0.25) and math.isclose(dp.v_bot_norm, 0.75)

    # Empty / absent / invalid / inverted / out-of-range / degenerate full-frame boxes.
    for bad in (
        "",
        "[]",
        "No red ball visible.",
        '[{"bbox_2d": [600, 400, 400, 500]}]',
        '[{"bbox_2d": [-5, 100, 200, 300]}]',
        '[{"bbox_2d": [100, 100, 1005, 300]}]',
        '[{"bbox_2d": [0, 0, 1000, 1000]}]',
        '[{"point_2d": [1200, 500]}]',
    ):
        assert parse_bbox_or_point_json(bad) is None, f"Should reject {bad!r}"


def test_parse_instruction_and_skill_normalization() -> None:
    assert normalize_skill_slot("greeting-bow") == "greeting-bow"
    assert normalize_skill_slot("greeting_bow") == "greeting-bow"
    assert normalize_skill_slot("kick-left") == "kick_left"
    assert normalize_skill_slot("none") is None
    assert normalize_skill_slot("walk") is None
    assert normalize_skill_slot("backflip") is None

    p1 = parse_instruction_json('{"target": "red ball", "skill": "greeting_bow"}', fallback_prompt="x")
    assert p1 == ParsedInstruction(target="red ball", follow_up_skill="greeting-bow")

    p2 = parse_instruction_json('{"target": "blue ball", "skill": "none"}', fallback_prompt="x")
    assert p2 == ParsedInstruction(target="blue ball", follow_up_skill=None)

    p3 = parse_instruction_json("not json", fallback_prompt="walk to the green ball")
    assert p3 == ParsedInstruction(target="walk to the green ball", follow_up_skill=None)

    p4 = parse_instruction_json('{"target": null, "skill": "none"}', fallback_prompt="walk to the orange ball")
    assert p4 == ParsedInstruction(target="walk to the orange ball", follow_up_skill=None)


def test_project_ground_contact_roundtrip_and_guards() -> None:
    ext = CameraExtrinsics()
    for tx, ty in ((0.80, 0.0), (0.95, 0.30), (0.70, -0.25), (0.28, 0.0)):
        u, v = _u_v_for_ground_xy(tx, ty, head_pitch=0.28, ext=ext)
        res = project_ground_contact(
            u, v, image_hw=(256, 320), gravity=np.array([0.0, 0.0, -1.0]), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]), extrinsics=ext
        )
        assert res is not None
        dist, bearing = res
        assert math.isclose(dist, math.hypot(tx, ty), abs_tol=1e-6)
        assert math.isclose(bearing, math.atan2(ty, tx), abs_tol=1e-6)

    # Left pixel (u < 0.5) -> positive bearing (robot +yaw).
    res_l = project_ground_contact(
        0.2, 0.7, image_hw=(256, 320), gravity=np.array([0.0, 0.0, -1.0]), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]), extrinsics=ext
    )
    assert res_l is not None and res_l[1] > 0.0

    # Above horizon -> None.
    assert (
        project_ground_contact(
            0.5, 0.05, image_hw=(256, 320), gravity=np.array([0.0, 0.0, -1.0]), head_qrel=np.array([0.0, 0.0, 0.0, 0.0]), extrinsics=ext
        )
        is None
    )
    # Degenerate gravity -> None.
    assert (
        project_ground_contact(
            0.5, 0.7, image_hw=(256, 320), gravity=np.zeros(3), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]), extrinsics=ext
        )
        is None
    )
    # Out-of-bounds normalized coords -> None.
    assert (
        project_ground_contact(
            1.2, 0.7, image_hw=(256, 320), gravity=np.array([0.0, 0.0, -1.0]), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]), extrinsics=ext
        )
        is None
    )


def test_pointing_servo_steering_hysteresis_black_frame_and_bow() -> None:
    rgb = np.zeros((256, 320, 3), dtype=np.uint8)
    st = _make_state()

    # 1. Absent detection (black frame) -> safe stop, done=0, never bows.
    g_none = _FakeGrounder([None], follow_up="greeting-bow")
    pol = PointingServoPolicy(g_none)
    assert isinstance(pol, ResettablePolicy)
    chunk = pol(rgb, st, "go to the red ball and bow")
    assert chunk.shape == (DEFAULT_CHUNK_SIZE, ACTION_DIM)
    cmd = decode_command(chunk[0])
    assert cmd.twist == (0.0, 0.0, 0.0) and cmd.done == 0.0 and cmd.top_skill[0] == "walk"

    # 2. Far left -> walk + positive wz; extreme right -> turn in place (vx=0, wz<0).
    ul, vl = _u_v_for_ground_xy(0.90, 0.25)
    ur, vr = _u_v_for_ground_xy(0.80, -0.56)  # |bearing| = 0.61 rad (inside 41 deg HFOV, > 0.55 rad)
    assert 0.0 <= ur <= 1.0 and 0.0 <= vr <= 1.0
    g_steer = _FakeGrounder([PointingDetection(ul, vl), PointingDetection(ur, vr)])
    ps = PointingServoPolicy(g_steer)
    cl = decode_command(ps(rgb, st, "walk to the red ball")[0])
    cr = decode_command(ps(rgb, st, "walk to the red ball")[0])
    assert cl.twist[0] > 0.0 and cl.twist[2] > 0.0 and cl.done == 0.0
    assert cr.twist[0] == 0.0 and cr.twist[2] < 0.0 and cr.done == 0.0
    assert g_steer.parse_calls == 1  # cached across replans
    assert g_steer.last_target == "red ball"

    # 3. Single noisy close hit pauses (done=0); far hit resets streak; 2 close hits latch done=1.
    uc, vc = _u_v_for_ground_xy(0.275, 0.0)
    uf, vf = _u_v_for_ground_xy(0.75, 0.0)
    g_hyst = _FakeGrounder(
        [PointingDetection(uc, vc), PointingDetection(uf, vf), PointingDetection(uc, vc), PointingDetection(uc, vc)]
    )
    ph = PointingServoPolicy(g_hyst, close_confirm_hits=2)
    assert decode_command(ph(rgb, st, "walk to the red ball")[0]).done == 0.0  # pause
    assert decode_command(ph(rgb, st, "walk to the red ball")[0]).twist[0] > 0.0  # streak reset
    assert decode_command(ph(rgb, st, "walk to the red ball")[0]).done == 0.0  # hit 1
    assert decode_command(ph(rgb, st, "walk to the red ball")[0]).done == 1.0  # hit 2 latches
    calls_at_latch = g_hyst.locate_calls
    assert decode_command(ph(rgb, st, "walk to the red ball")[0]).done == 1.0
    assert g_hyst.locate_calls == calls_at_latch  # VLM skipped after arrival

    # Reset clears arrival while preserving prompt parse cache.
    ph.reset()
    c_after = decode_command(ph(rgb, st, "walk to the red ball")[0])
    assert c_after.done == 0.0
    assert g_hyst.locate_calls == calls_at_latch + 1
    assert g_hyst.parse_calls == 1

    # Prompt change also clears arrival/streak without explicit reset().
    g_sw = _FakeGrounder([PointingDetection(uc, vc)])
    psw = PointingServoPolicy(g_sw, close_confirm_hits=1)
    assert decode_command(psw(rgb, st, "prompt A")[0]).done == 1.0
    g_sw._detections = [PointingDetection(uf, vf)]
    assert decode_command(psw(rgb, st, "prompt B")[0]).done == 0.0

    # 4. Close-range chin-slip (was <= 0.40 m & v_bot >= 0.80, then None) latches arrival.
    g_slip = _FakeGrounder([PointingDetection(0.5, 0.85), None])
    pslip = PointingServoPolicy(g_slip)
    c_pre = decode_command(pslip(rgb, st, "walk to the red ball")[0])
    assert c_pre.done == 0.0
    c_slip = decode_command(pslip(rgb, st, "walk to the red ball")[0])
    assert c_slip.done == 1.0

    # Invalid projection between close hit and None clears chin-slip memory.
    g_inv = _FakeGrounder([PointingDetection(0.5, 0.85), PointingDetection(0.5, 0.01), None])
    pinv = PointingServoPolicy(g_inv)
    assert decode_command(pinv(rgb, st, "walk to the red ball")[0]).done == 0.0
    assert decode_command(pinv(rgb, _make_state(head_qrel=(0, 0, 0, 0)), "walk to the red ball")[0]).done == 0.0
    assert decode_command(pinv(rgb, st, "walk to the red ball")[0]).done == 0.0

    # 5. Follow-up bow lifecycle: trigger greeting-bow -> skill_busy=True (done=0) -> False (done=1).
    g_bow = _FakeGrounder([PointingDetection(uc, vc)], follow_up="greeting-bow")
    pb = PointingServoPolicy(g_bow, close_confirm_hits=1)
    cb1 = decode_command(pb(rgb, st, "go to the red ball and bow")[0])
    assert cb1.top_skill[0] == "greeting-bow" and cb1.done == 0.0
    cb2 = decode_command(pb(rgb, _make_state(skill_busy=True), "go to the red ball and bow")[0])
    assert cb2.done == 0.0
    cb3 = decode_command(pb(rgb, _make_state(skill_busy=False), "go to the red ball and bow")[0])
    assert cb3.done == 1.0

    # Missing skill ONNX guard: if skill_busy never rises, emit done=1 after max_skill_wait_chunks.
    g_nb = _FakeGrounder([PointingDetection(uc, vc)], follow_up="greeting-bow")
    pnb = PointingServoPolicy(g_nb, close_confirm_hits=1, max_skill_wait_chunks=2)
    assert decode_command(pnb(rgb, st, "bow")[0]).done == 0.0
    assert decode_command(pnb(rgb, st, "bow")[0]).done == 0.0
    assert decode_command(pnb(rgb, st, "bow")[0]).done == 1.0


def test_pointing_fail_fast_validation() -> None:
    for kw in (
        {"fovy_deg": 5.0},
        {"fovy_deg": 175.0},
        {"fovy_deg": True},
        {"cam_height_m": 0.0},
        {"cam_forward_m": float("nan")},
        {"cam_forward_m": True},
        {"min_ray_down": 0.0},
        {"max_dist_m": -1.0},
    ):
        with pytest.raises(ValueError):
            CameraExtrinsics(**kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="image_hw"):
        project_ground_contact(0.5, 0.5, image_hw=(0, 320), gravity=np.array([0, 0, -1]), head_qrel=np.zeros(4))
    with pytest.raises(ValueError, match="max_area_frac"):
        parse_bbox_or_point_json("[]", max_area_frac=0.0)
    # Tilted gravity stays finite and shifts projected distance vs level.
    r_lvl = project_ground_contact(0.5, 0.7, image_hw=(256, 320), gravity=np.array([0.0, 0.0, -9.81]), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]))
    r_tilt = project_ground_contact(0.5, 0.7, image_hw=(256, 320), gravity=np.array([1.2, 0.0, -9.73]), head_qrel=np.array([0.0, 0.28, 0.0, 0.0]))
    assert r_lvl is not None and r_tilt is not None and abs(r_lvl[0] - r_tilt[0]) > 0.02

    for kw in (
        {"chunk_size": 0},
        {"stop_radius_m": 0.0},
        {"walk_vx": -0.1},
        {"kp_wz": 0.0},
        {"turn_in_place_rad": 0.0},
        {"max_wz": 0.0},
        {"walk_max_wz": 0.0},
        {"head_pitch_rad": float("nan")},
        {"head_pitch_rad": True},
        {"close_confirm_hits": 0},
        {"chin_slip_dist_m": 0.0},
        {"chin_slip_v_bot": 0.0},
        {"chin_slip_v_bot": True},
        {"max_skill_wait_chunks": 0},
    ):
        with pytest.raises(ValueError):
            PointingServoPolicy(_FakeGrounder([]), **kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected state"):
        PointingServoPolicy(_FakeGrounder([]))(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros(4), "hi")
    with pytest.raises(ValueError, match="Expected RGB image"):
        PointingServoPolicy(_FakeGrounder([]))(np.zeros((8, 8), dtype=np.uint8), _make_state(), "hi")

    # QwenVLGrounder pre-import constructor guards (zero ML deps needed).
    from microduck_tpu.vla.qwen_grounder import QwenVLGrounder

    for kw in ({"vlm_width": 300}, {"vlm_width": 0}, {"vlm_height": 250}, {"max_new_tokens": 4}, {"max_area_frac": 0.0}, {"max_area_frac": True}):
        with pytest.raises(ValueError):
            QwenVLGrounder("unused-model", **kw)  # type: ignore[arg-type]


def test_eval_vla_cli_fail_fast() -> None:
    repo = Path(__file__).resolve().parents[1]
    script = str(repo / "scripts" / "eval_vla.py")
    base = [sys.executable, script, "--walk-onnx", "w.onnx", "--out-json", "o.json"]
    for extra, msg in (
        (["--backend", "smolvla"], "--checkpoint is required"),
        (["--backend", "pointing"], "--model-id is required"),
        (["--backend", "pointing", "--model-id", "m", "--bow-prob", "0.5"], "--bow-onnx is required"),
    ):
        r = subprocess.run(base + extra, capture_output=True, text=True, check=False)
        assert r.returncode == 2 and msg in r.stderr


def test_head_camera_fk_matches_mujoco() -> None:
    mujoco: Any = pytest.importorskip("mujoco")
    from microduck_tpu.envs import layout as L
    from microduck_tpu.envs.prod_model import build_prod_model, resolve_assets_dir
    from microduck_tpu.vla.scene import apply_scene_spec, sample_ball_approach_scene

    try:
        assets = resolve_assets_dir()
    except FileNotFoundError:
        pytest.skip("Upstream microduck assets_cache not present.")

    sc = sample_ball_approach_scene(0, num_balls=1, randomize_visuals=False)
    m, _, _, _ = build_prod_model(
        variant="groundcontact",
        collision_mode="mesh",
        assets_dir=assets,
        offscreen_size=(320, 256),
        spec_hook=lambda sp: apply_scene_spec(sp, sc),
    )
    d = mujoco.MjData(m)
    cid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera"))
    qrel = np.array([0.15, 0.28, -0.25, 0.10], dtype=np.float64)
    d.qpos[7 : 7 + L.N_JOINTS] = L.HOME_POSE
    d.qpos[7 + 5 : 7 + 9] = np.asarray(L.HOME_POSE[5:9]) + qrel
    mujoco.mj_forward(m, d)
    diff = float(np.abs(head_camera_rotation_body(qrel) - d.cam_xmat[cid].reshape(3, 3)).max())
    assert diff < 1e-6
