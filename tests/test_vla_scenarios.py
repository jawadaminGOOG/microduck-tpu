"""Unit tests for curated VLA demo scenarios and MuJoCo prop pooling."""

from __future__ import annotations

import json
import math

import pytest

from microduck_tpu.vla.scenarios import (
    DEFAULT_VLA_SCENARIO_ID,
    MAX_PROPS_PER_SHAPE,
    POOL_SHAPES,
    SCENARIOS,
    DemoPrompt,
    DemoScenario,
    apply_scenario_to_model,
    get_scenario,
    prop_pool_spec_hook,
    resolve_prop_pool_ids,
    scenarios_payload,
)
from microduck_tpu.vla.scene import PropSpec


def test_scenarios_valid_fov_and_separation() -> None:
    assert len(SCENARIOS) >= 5
    ids = [s.id for s in SCENARIOS]
    assert len(ids) == len(set(ids))
    assert DEFAULT_VLA_SCENARIO_ID in ids

    for sc in SCENARIOS:
        assert get_scenario(sc.id) is sc
        counts = {sh: 0 for sh in POOL_SHAPES}
        for p in sc.props:
            counts[p.shape] += 1
            x, y, z = p.pos
            assert x >= 0.65
            assert z > 0.0
            yaw_deg = abs(math.degrees(math.atan2(y, x)))
            assert yaw_deg <= 26.0, f"{sc.id}/{p.name} yaw={yaw_deg:.1f} deg too wide for head_camera"
            assert not p.collides
        assert all(c <= MAX_PROPS_PER_SHAPE for c in counts.values())

        for i, a in enumerate(sc.props):
            for b in sc.props[i + 1 :]:
                sep = math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1])
                assert sep >= 0.30, f"{sc.id}: {a.name} and {b.name} too close ({sep:.3f} m)"
            # Stop point along the ray from origin stays strictly closer to target than any distractor.
            if len(sc.props) > 1:
                d0 = math.hypot(a.pos[0], a.pos[1])
                rs = sc.default_stop_radius_m + 0.02
                sx, sy = a.pos[0] * (1.0 - rs / d0), a.pos[1] * (1.0 - rs / d0)
                dt = math.hypot(sx - a.pos[0], sy - a.pos[1])
                nearest = min(
                    math.hypot(sx - b.pos[0], sy - b.pos[1]) for j, b in enumerate(sc.props) if j != i
                )
                assert nearest - dt >= 0.10, (
                    f"{sc.id}/{a.name}: stop-point margin {nearest - dt:.3f} m < 0.10 m"
                )

    payload = scenarios_payload()
    encoded = json.dumps(payload, allow_nan=False)
    assert len(json.loads(encoded)) == len(SCENARIOS)


def test_scenario_validation_guards() -> None:
    with pytest.raises(ValueError):
        get_scenario("does_not_exist")
    with pytest.raises(ValueError):
        DemoPrompt(label="", text="hello")
    with pytest.raises(ValueError):
        DemoPrompt(label="ok", text="   ")
    with pytest.raises(ValueError):
        DemoScenario(id="x", title="X", subtitle="sub", default_stop_radius_m=0.0)
    with pytest.raises(ValueError):
        DemoScenario(
            id="x",
            title="X",
            subtitle="sub",
            prompts=(DemoPrompt(label="p", text="go", target_prop="missing"),),
        )
    too_many = tuple(
        PropSpec(name=f"b{i}", shape="sphere", size=(0.03, 0, 0), pos=(1.0, 0.0, 0.03), rgba=(1, 0, 0, 1))
        for i in range(MAX_PROPS_PER_SHAPE + 1)
    )
    with pytest.raises(ValueError, match="MAX_PROPS_PER_SHAPE"):
        DemoScenario(id="x", title="X", subtitle="sub", props=too_many)


def test_prop_pool_spec_hook_and_apply() -> None:
    mujoco = pytest.importorskip("mujoco")
    xml = """
    <mujoco>
      <visual>
        <headlight diffuse="0.3 0.3 0.3" ambient="0.15 0.15 0.15"/>
      </visual>
      <asset>
        <texture name="groundplane" type="2d" builtin="checker" rgb1="0.1 0.2 0.3" rgb2="0.2 0.3 0.4" width="64" height="64"/>
        <material name="groundplane" texture="groundplane" reflectance="0.2"/>
      </asset>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1" material="groundplane"/>
        <body name="head" pos="0 0 0.22">
          <camera name="head_camera" pos="0 0 0" quat="0 0 -1 0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(xml)
    prop_pool_spec_hook(spec)
    # Preserve default checkerboard floor and headlight so MJPEG fallback never washes out.
    gp_tex = next(t for t in spec.textures if t.name == "groundplane")
    assert list(gp_tex.rgb1) == pytest.approx([0.1, 0.2, 0.3])
    assert list(spec.visual.headlight.diffuse) == pytest.approx([0.3, 0.3, 0.3])
    model = spec.compile()
    assert int(model.geom_matid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")]) >= 0
    data = mujoco.MjData(model)
    pool = resolve_prop_pool_ids(model)
    for sh in POOL_SHAPES:
        assert len(pool[sh]) == MAX_PROPS_PER_SHAPE

    sc = get_scenario("shape_studio")
    ser = apply_scenario_to_model(model, data, pool, sc.props)
    assert len(ser) == 3
    # Active sphere placed above floor; unused sphere parked at z = -5.0.
    assert model.geom_pos[pool["sphere"][0]][2] > 0.0
    assert model.geom_pos[pool["sphere"][1]][2] == pytest.approx(-5.0)
