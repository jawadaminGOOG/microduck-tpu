"""Unit tests for microduck_tpu.vla.scene and head_camera orientation."""

from __future__ import annotations

import numpy as np
import pytest

from microduck_tpu.envs.prod_model import resolve_assets_dir
from microduck_tpu.vla.scene import (
    DEFAULT_HEAD_CAMERA_FOVY_DEG,
    PropSpec,
    SceneSpec,
    apply_scene_spec,
    sample_ball_approach_scene,
    swap_scene_target,
)


def test_sample_scene_deterministic_and_unique_colors() -> None:
    s1 = sample_ball_approach_scene(42, num_balls=3)
    s2 = sample_ball_approach_scene(42, num_balls=3)
    assert s1 == s2
    colors = [p.color_name for p in s1.props]
    assert len(set(colors)) == 3
    assert s1.target_prop() is not None
    assert s1.metadata["target_color"] in s1.prompt

    # Verify minimum pairwise separation.
    for i in range(len(s1.props)):
        for j in range(i + 1, len(s1.props)):
            d = np.hypot(s1.props[i].pos[0] - s1.props[j].pos[0], s1.props[i].pos[1] - s1.props[j].pos[1])
            assert d >= 0.22 - 1e-6


def test_swap_scene_target_preserves_geometry() -> None:
    s1 = sample_ball_approach_scene(7, num_balls=3, randomize_visuals=False)
    orig = s1.metadata["target_color"]
    other = next(p.color_name for p in s1.props if p.color_name != orig)
    s2 = swap_scene_target(s1, other)
    assert [p.pos for p in s1.props] == [p.pos for p in s2.props]
    assert [p.rgba for p in s1.props] == [p.rgba for p in s2.props]
    assert s2.metadata["target_color"] == other
    assert other in s2.prompt
    assert orig not in s2.prompt
    assert s2.prompt == s1.prompt.replace(orig, other, 1)
    assert s2.target_prop() is not None and s2.target_prop().color_name == other


def test_apply_scene_spec_fixes_head_camera_orientation() -> None:
    mujoco = pytest.importorskip("mujoco")
    try:
        resolve_assets_dir()
    except FileNotFoundError:
        pytest.skip("Dec-2026 Microduck assets not fetched.")

    from microduck_tpu.envs.prod_model import build_prod_model

    scene = sample_ball_approach_scene(0, randomize_visuals=False)
    model, layout, _, _ = build_prod_model(
        variant="groundcontact",
        collision_mode="mesh",
        spec_hook=lambda sp: apply_scene_spec(sp, scene),
    )
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[layout.keyframes["STAND"]]
    mujoco.mj_forward(model, data)

    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    assert cid >= 0
    assert float(model.cam_fovy[cid]) == pytest.approx(DEFAULT_HEAD_CAMERA_FOVY_DEG, abs=1e-4)
    # In MuJoCo, camera looks along -Z (column 2 of cam_xmat). Verify it points +X forward.
    cam_mat = data.cam_xmat[cid].reshape(3, 3)
    fwd = -cam_mat[:, 2]
    up = cam_mat[:, 1]
    assert fwd[0] > 0.99
    assert up[2] > 0.99
    # Verify all 3 balls exist.
    for prop in scene.props:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, prop.name) >= 0


def test_scene_validation_and_word_boundary_swap() -> None:
    p = PropSpec(name="b0", shape="sphere", size=(0.035, 0.0, 0.0), pos=(0.5, 0.0, 0.035), rgba=(1, 0, 0, 1), color_name="red")
    with pytest.raises(ValueError, match="non-empty"):
        PropSpec(name="", shape="sphere", size=(0.035, 0, 0), pos=(0, 0, 0), rgba=(1, 1, 1, 1))
    with pytest.raises(ValueError, match="shape"):
        PropSpec(name="x", shape="cone", size=(0.035, 0, 0), pos=(0, 0, 0), rgba=(1, 1, 1, 1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="size invalid"):
        PropSpec(name="x", shape="box", size=(0.035, 0.0, 0.035), pos=(0, 0, 0), rgba=(1, 1, 1, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        SceneSpec(task="t", prompt="go", seed=0, props=(p, p))
    with pytest.raises(ValueError, match="camera_fovy_deg"):
        SceneSpec(task="t", prompt="go", seed=0, camera_fovy_deg=5.0)
    with pytest.raises(ValueError, match="target_prop_name"):
        SceneSpec(task="t", prompt="go", seed=0, props=(p,), target_prop_name="missing")
    # Word boundary: "fred" must not be replaced when swapping "red" -> "blue".
    p2 = PropSpec(name="b1", shape="sphere", size=(0.035, 0, 0), pos=(0.8, 0.2, 0.035), rgba=(0, 0, 1, 1), color_name="blue")
    sc = SceneSpec(task="t", prompt="fred go to the red ball", seed=0, props=(p, p2), target_prop_name="b0", metadata={"target_color": "red"})
    assert swap_scene_target(sc, "blue").prompt == "fred go to the blue ball"
    # Extreme fovy with randomize_visuals clamps into [15, 140].
    sc_ext = sample_ball_approach_scene(0, num_balls=1, camera_fovy_deg=140.0, randomize_visuals=True)
    assert 15.0 <= sc_ext.camera_fovy_deg <= 140.0
