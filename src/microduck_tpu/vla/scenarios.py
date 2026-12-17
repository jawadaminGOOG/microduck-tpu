"""Curated interactive VLA demo scenarios and runtime MuJoCo prop pooling.

MuJoCo cannot change ``geom_type`` at runtime without recompiling ``MjModel``,
so ``prop_pool_spec_hook`` pre-allocates ``MAX_PROPS_PER_SHAPE`` hidden
non-colliding worldbody geoms for each supported shape (``sphere``, ``box``,
``cylinder``) parked at ``z = -5.0``. Switching scenarios updates ``geom_pos``,
``geom_size``, and ``geom_rgba`` in place in sub-millisecond time while leaving
Three.js mesh IDs untouched.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from microduck_tpu.vla.scene import (
    COLOR_PALETTE_RGBA,
    DEFAULT_HEAD_CAMERA_FOVY_DEG,
    DEFAULT_WARP_SKYBOX_RGB,
    PropShape,
    PropSpec,
    configure_head_camera,
)

MAX_PROPS_PER_SHAPE: int = 4
POOL_SHAPES: tuple[PropShape, ...] = ("sphere", "box", "cylinder")
DEFAULT_VLA_SCENARIO_ID: str = "color_balls"
_PARKED_Z_M: float = -5.0


def pool_geom_name(shape: PropShape, index: int) -> str:
    return f"vla_pool_{shape}_{index}"


@dataclass(frozen=True)
class DemoPrompt:
    """One clickable demo prompt paired with a scenario."""

    label: str
    text: str
    target_prop: str | None = None
    expected_skill: str | None = None
    uses_vla: bool = True

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("DemoPrompt.label must be non-empty.")
        if not self.text.strip():
            raise ValueError("DemoPrompt.text must be non-empty.")


@dataclass(frozen=True)
class DemoScenario:
    """Static prop layout plus curated prompts for the live Microduck UI."""

    id: str
    title: str
    subtitle: str
    props: tuple[PropSpec, ...] = ()
    prompts: tuple[DemoPrompt, ...] = ()
    default_stop_radius_m: float = 0.28
    hide_obstacle: bool = True

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("DemoScenario.id must be non-empty.")
        if not self.title.strip():
            raise ValueError("DemoScenario.title must be non-empty.")
        if (
            isinstance(self.default_stop_radius_m, bool)
            or not math.isfinite(float(self.default_stop_radius_m))
            or float(self.default_stop_radius_m) <= 0.0
        ):
            raise ValueError(
                f"default_stop_radius_m must be finite and positive, got {self.default_stop_radius_m!r}."
            )
        seen: set[str] = set()
        counts: dict[PropShape, int] = {s: 0 for s in POOL_SHAPES}
        for p in self.props:
            if p.name in seen:
                raise ValueError(f"Duplicate prop name {p.name!r} in scenario {self.id!r}.")
            seen.add(p.name)
            counts[p.shape] += 1
            if counts[p.shape] > MAX_PROPS_PER_SHAPE:
                raise ValueError(
                    f"Scenario {self.id!r} exceeds MAX_PROPS_PER_SHAPE={MAX_PROPS_PER_SHAPE} "
                    f"for shape {p.shape!r}."
                )
        for pr in self.prompts:
            if pr.target_prop is not None and pr.target_prop not in seen:
                raise ValueError(
                    f"Prompt {pr.label!r} in scenario {self.id!r} references missing prop {pr.target_prop!r}."
                )


def _ball(name: str, color: str, x: float, y: float, r: float = 0.038) -> PropSpec:
    return PropSpec(
        name=name,
        shape="sphere",
        size=(r, 0.0, 0.0),
        pos=(x, y, r),
        rgba=COLOR_PALETTE_RGBA[color],
        color_name=color,
        collides=False,
    )


def _box(name: str, color: str, x: float, y: float, half: float = 0.048) -> PropSpec:
    return PropSpec(
        name=name,
        shape="box",
        size=(half, half, half),
        pos=(x, y, half),
        rgba=COLOR_PALETTE_RGBA[color],
        color_name=color,
        collides=False,
    )


def _cylinder(
    name: str, color: str, x: float, y: float, radius: float = 0.038, half_h: float = 0.070
) -> PropSpec:
    return PropSpec(
        name=name,
        shape="cylinder",
        size=(radius, half_h, 0.0),
        pos=(x, y, half_h),
        rgba=COLOR_PALETTE_RGBA[color],
        color_name=color,
        collides=False,
    )


SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        id="color_balls",
        title="Color Balls",
        subtitle="Pick a target by color and chain a skill.",
        props=(
            _ball("orange_ball", "orange", 0.95, 0.44, r=0.038),
            _ball("green_ball", "green", 1.05, 0.0, r=0.038),
            _ball("blue_ball", "blue", 0.95, -0.44, r=0.038),
        ),
        prompts=(
            DemoPrompt(
                label="Orange + deep bow",
                text="Walk to the orange ball and take a deep bow",
                target_prop="orange_ball",
                expected_skill="deep-bow",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Green + curious tilt",
                text="Go to the green ball and do a curious tilt",
                target_prop="green_ball",
                expected_skill="curious-tilt",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Blue + proud duck",
                text="Approach the blue ball and pose like a proud duck",
                target_prop="blue_ball",
                expected_skill="proud-duck",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Moonwalk (direct)",
                text="Do a moonwalk right here",
                target_prop=None,
                expected_skill="moonwalk",
                uses_vla=False,
            ),
        ),
        default_stop_radius_m=0.28,
        hide_obstacle=True,
    ),
    DemoScenario(
        id="shape_studio",
        title="Shape Studio",
        subtitle="Mixed cube, sphere, and cylinder props.",
        props=(
            _box("red_cube", "red", 1.01, 0.47, half=0.048),
            _ball("blue_ball", "blue", 1.12, 0.0, r=0.040),
            _cylinder("yellow_cylinder", "yellow", 1.01, -0.47, radius=0.038, half_h=0.070),
        ),
        prompts=(
            DemoPrompt(
                label="Red cube + crouch",
                text="Walk to the red cube and do a happy crouch",
                target_prop="red_cube",
                expected_skill="happy-crouch",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Yellow cylinder + stargaze",
                text="Go to the yellow cylinder and stargaze",
                target_prop="yellow_cylinder",
                expected_skill="stargaze",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Blue ball + squat",
                text="Head to the blue ball and do a squat",
                target_prop="blue_ball",
                expected_skill="squat",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Owl look (direct)",
                text="Look around with an owl look",
                target_prop=None,
                expected_skill="owl-look",
                uses_vla=False,
            ),
        ),
        default_stop_radius_m=0.30,
        hide_obstacle=True,
    ),
    DemoScenario(
        id="same_color_shapes",
        title="Same Color, New Shapes",
        subtitle="Three red objects — grounds shape, not color.",
        props=(
            _ball("red_ball", "red", 1.01, 0.47, r=0.042),
            _box("red_box", "red", 1.12, 0.0, half=0.050),
            _cylinder("red_pillar", "red", 1.01, -0.47, radius=0.036, half_h=0.078),
        ),
        prompts=(
            DemoPrompt(
                label="Red ball + shy peek",
                text="Go to the red ball and do a shy peek",
                target_prop="red_ball",
                expected_skill="shy-peek",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Red box + greet bow",
                text="Walk to the red box and greet it with a bow",
                target_prop="red_box",
                expected_skill="greeting-bow",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Red pillar + side lean",
                text="Approach the tall red cylinder and do a side lean",
                target_prop="red_pillar",
                expected_skill="side-lean",
                uses_vla=True,
            ),
        ),
        default_stop_radius_m=0.30,
        hide_obstacle=True,
    ),
    DemoScenario(
        id="curious_gallery",
        title="Four-Object Gallery",
        subtitle="Four distractors across colors and shapes.",
        props=(
            _cylinder("purple_cylinder", "purple", 1.20, 0.56, radius=0.038, half_h=0.072),
            _box("green_box", "green", 1.31, 0.19, half=0.048),
            _ball("orange_ball", "orange", 1.31, -0.19, r=0.042),
            _box("yellow_box", "yellow", 1.20, -0.56, half=0.048),
        ),
        prompts=(
            DemoPrompt(
                label="Purple cylinder + tilt",
                text="Walk to the purple cylinder and do a curious tilt",
                target_prop="purple_cylinder",
                expected_skill="curious-tilt",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Green box + proud",
                text="Go to the green box and stand like a proud duck",
                target_prop="green_box",
                expected_skill="proud-duck",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Orange ball + peek",
                text="Approach the orange ball and do a shy peek",
                target_prop="orange_ball",
                expected_skill="shy-peek",
                uses_vla=True,
            ),
            DemoPrompt(
                label="Yellow box + bow",
                text="Walk to the yellow box and take a deep bow",
                target_prop="yellow_box",
                expected_skill="deep-bow",
                uses_vla=True,
            ),
        ),
        default_stop_radius_m=0.29,
        hide_obstacle=True,
    ),
    DemoScenario(
        id="open_stage",
        title="Open Stage",
        subtitle="Empty floor for direct commands and choreography.",
        props=(),
        prompts=(
            DemoPrompt(
                label="Walk + bow",
                text="Walk forward, then greet me with a bow",
                target_prop=None,
                expected_skill="greeting-bow",
                uses_vla=False,
            ),
            DemoPrompt(
                label="Moonwalk",
                text="Do a moonwalk",
                target_prop=None,
                expected_skill="moonwalk",
                uses_vla=False,
            ),
            DemoPrompt(
                label="Turn + stargaze",
                text="Turn left, then stargaze",
                target_prop=None,
                expected_skill="stargaze",
                uses_vla=False,
            ),
        ),
        default_stop_radius_m=0.28,
        hide_obstacle=False,
    ),
)

_SCENARIO_BY_ID: dict[str, DemoScenario] = {s.id: s for s in SCENARIOS}


def get_scenario(scenario_id: str) -> DemoScenario:
    if scenario_id not in _SCENARIO_BY_ID:
        raise ValueError(
            f"Unknown scenario {scenario_id!r}; expected one of {sorted(_SCENARIO_BY_ID)}."
        )
    return _SCENARIO_BY_ID[scenario_id]


def serialize_props(props: Sequence[PropSpec]) -> list[dict[str, Any]]:
    return [
        {
            "name": p.name,
            "shape": p.shape,
            "size": [round(float(v), 4) for v in p.size],
            "pos": [round(float(v), 4) for v in p.pos],
            "rgba": [round(float(v), 4) for v in p.rgba],
            "color_name": p.color_name,
        }
        for p in props
    ]


def scenarios_payload() -> list[dict[str, Any]]:
    return [
        {
            "id": s.id,
            "title": s.title,
            "subtitle": s.subtitle,
            "props": serialize_props(s.props),
            "prompts": [
                {
                    "label": pr.label,
                    "text": pr.text,
                    "target_prop": pr.target_prop,
                    "expected_skill": pr.expected_skill,
                    "uses_vla": pr.uses_vla,
                }
                for pr in s.prompts
            ],
        }
        for s in SCENARIOS
    ]


def prop_pool_spec_hook(
    spec: Any,
    *,
    existing_hook: Any = None,
    fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG,
) -> None:
    """``MjSpec`` hook fixing ``head_camera`` and pre-allocating hidden pooled prop geoms."""
    import mujoco

    if existing_hook is not None:
        existing_hook(spec)

    configure_head_camera(spec, fovy_deg=fovy_deg)
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.rgb1 = [0.78, 0.80, 0.82]
            tex.rgb2 = [0.72, 0.74, 0.77]
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = list(DEFAULT_WARP_SKYBOX_RGB)
            tex.rgb2 = list(DEFAULT_WARP_SKYBOX_RGB)
    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.reflectance = 0.0
    spec.visual.headlight.diffuse = [0.68, 0.68, 0.68]
    spec.visual.headlight.ambient = [0.36, 0.36, 0.36]

    shape_map: dict[PropShape, tuple[Any, list[float]]] = {
        "sphere": (mujoco.mjtGeom.mjGEOM_SPHERE, [0.035, 0.0, 0.0]),
        "box": (mujoco.mjtGeom.mjGEOM_BOX, [0.04, 0.04, 0.04]),
        "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, [0.035, 0.06, 0.0]),
    }
    for shape in POOL_SHAPES:
        mjt, default_size = shape_map[shape]
        for idx in range(MAX_PROPS_PER_SHAPE):
            geom = spec.worldbody.add_geom()
            geom.name = pool_geom_name(shape, idx)
            geom.type = mjt
            geom.size = list(default_size)
            geom.pos = [0.0, 0.0, _PARKED_Z_M]
            geom.rgba = [0.5, 0.5, 0.5, 1.0]
            geom.group = 2
            geom.contype = 0
            geom.conaffinity = 0


def resolve_prop_pool_ids(model: Any) -> dict[PropShape, tuple[int, ...]]:
    """Resolve compiled MuJoCo geom IDs for every pooled prop slot."""
    import mujoco

    out: dict[PropShape, tuple[int, ...]] = {}
    for shape in POOL_SHAPES:
        ids: list[int] = []
        for idx in range(MAX_PROPS_PER_SHAPE):
            name = pool_geom_name(shape, idx)
            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            if gid < 0:
                raise RuntimeError(
                    f"Pooled prop geom {name!r} missing from model; pass prop_pool_spec_hook."
                )
            ids.append(gid)
        out[shape] = tuple(ids)
    return out


def apply_scenario_to_model(
    model: Any,
    data: Any,
    pool_ids: Mapping[PropShape, Sequence[int]],
    props: Sequence[PropSpec],
) -> list[dict[str, Any]]:
    """Move pooled geoms to match ``props`` and park unused slots below the floor.

    Caller must hold ``body.lock``.
    """
    import mujoco

    used: dict[PropShape, int] = {s: 0 for s in POOL_SHAPES}
    for prop in props:
        slots = pool_ids.get(prop.shape, ())
        idx = used[prop.shape]
        if idx >= len(slots):
            raise ValueError(
                f"Too many {prop.shape!r} props ({idx + 1} > {len(slots)} pooled slots)."
            )
        gid = slots[idx]
        model.geom_pos[gid] = [float(prop.pos[0]), float(prop.pos[1]), float(prop.pos[2])]
        model.geom_size[gid] = [float(prop.size[0]), float(prop.size[1]), float(prop.size[2])]
        model.geom_rgba[gid] = [
            float(prop.rgba[0]),
            float(prop.rgba[1]),
            float(prop.rgba[2]),
            float(prop.rgba[3]),
        ]
        used[prop.shape] = idx + 1

    for shape in POOL_SHAPES:
        slots = pool_ids.get(shape, ())
        for idx in range(used[shape], len(slots)):
            gid = slots[idx]
            model.geom_pos[gid] = [0.0, 0.0, _PARKED_Z_M]

    mujoco.mj_forward(model, data)
    return serialize_props(props)
