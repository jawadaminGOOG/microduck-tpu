"""Declarative VLA scene specification and ``MjSpec`` hook for Microduck.

Fixes two Phase 0 upstream XML quirks in ``robot_walk.xml`` without modifying
cached upstream files:
  1. ``head_camera`` ships with ``quat="0 0 -1 0"`` (pointing backward into the
     head shell). Setting ``quat="0 0 0 1"`` aligns camera ``-Z`` with the
     ``head_camera`` site's forward ``+X`` axis and ``+Y`` with world up ``+Z``.
  2. Shifting ``head_camera`` forward along body-local ``-Z`` by 18 mm clears
     the circular lens barrel vignette while keeping the beak visible when
     pitching downward for close-range pickup tasks.
  3. Setting an explicit vertical ``fovy`` (default ``70.0`` deg; upstream XML
     omits ``fovy`` and falls back to MuJoCo's narrow 45 deg).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

# Aligned with head_camera site (+X forward, +Z up) inside bottom_head_shell.
HEAD_CAMERA_FORWARD_QUAT: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
DEFAULT_HEAD_CAMERA_FORWARD_OFFSET_M: float = 0.018
DEFAULT_HEAD_CAMERA_FOVY_DEG: float = 70.0
DEFAULT_WARP_SKYBOX_RGB: tuple[float, float, float] = (0.28, 0.42, 0.58)

BALL_RADIUS_M: float = 0.035  # 70 mm diameter hollow ball (matches upstream ball.xml)

# High-contrast target colors selected to separate cleanly on randomized neutral floors.
COLOR_PALETTE_RGBA: dict[str, tuple[float, float, float, float]] = {
    "orange": (1.00, 0.45, 0.05, 1.0),
    "green": (0.10, 0.78, 0.25, 1.0),
    "blue": (0.12, 0.40, 0.95, 1.0),
    "red": (0.92, 0.14, 0.14, 1.0),
    "yellow": (0.96, 0.84, 0.10, 1.0),
    "purple": (0.62, 0.20, 0.88, 1.0),
}

PropShape = Literal["sphere", "box", "cylinder"]


@dataclass(frozen=True)
class PropSpec:
    """One static or mocap prop injected into ``spec.worldbody``."""

    name: str
    shape: PropShape
    size: tuple[float, float, float]  # MuJoCo geom half-sizes / (r, 0, 0) / (r, h/2, 0)
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    color_name: str = ""
    collides: bool = False  # non-colliding with physics contacts (still visible to ToF mj_ray)
    is_target: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("PropSpec.name must be non-empty.")
        if self.shape not in ("sphere", "box", "cylinder"):
            raise ValueError(f"Unsupported prop shape {self.shape!r}.")
        for field_name, tup, expected in (
            ("size", self.size, 3),
            ("pos", self.pos, 3),
            ("rgba", self.rgba, 4),
        ):
            if len(tup) != expected or not all(
                not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v)) for v in tup
            ):
                raise ValueError(f"PropSpec.{field_name} must have {expected} finite floats, got {tup!r}.")
        req_pos = 1 if self.shape == "sphere" else (2 if self.shape == "cylinder" else 3)
        if any(float(self.size[i]) <= 0.0 for i in range(req_pos)) or any(float(v) < 0.0 for v in self.size):
            raise ValueError(f"PropSpec.size invalid for shape={self.shape!r}: {self.size!r}.")


@dataclass(frozen=True)
class SceneSpec:
    """Deterministic visual and prop layout for a VLA episode."""

    task: str
    prompt: str
    seed: int
    props: tuple[PropSpec, ...] = ()
    target_prop_name: str | None = None
    camera_fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG
    camera_forward_offset_m: float = DEFAULT_HEAD_CAMERA_FORWARD_OFFSET_M
    floor_rgb1: tuple[float, float, float] = (0.78, 0.80, 0.82)
    floor_rgb2: tuple[float, float, float] = (0.68, 0.70, 0.73)
    floor_reflectance: float = 0.0
    headlight_diffuse: tuple[float, float, float] = (0.65, 0.65, 0.65)
    headlight_ambient: tuple[float, float, float] = (0.35, 0.35, 0.35)
    follow_up_skill: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValueError("SceneSpec.prompt must be non-empty.")
        if isinstance(self.camera_fovy_deg, (bool, np.bool_)) or not math.isfinite(float(self.camera_fovy_deg)) or not (15.0 <= float(self.camera_fovy_deg) <= 140.0):
            raise ValueError(f"camera_fovy_deg must be in [15, 140], got {self.camera_fovy_deg!r}.")
        if isinstance(self.camera_forward_offset_m, (bool, np.bool_)) or not math.isfinite(float(self.camera_forward_offset_m)) or not (0.0 <= float(self.camera_forward_offset_m) <= 0.10):
            raise ValueError(
                f"camera_forward_offset_m must be in [0.0, 0.10], got {self.camera_forward_offset_m!r}."
            )
        seen_names: set[str] = set()
        for p in self.props:
            if p.name in seen_names:
                raise ValueError(f"Duplicate PropSpec.name={p.name!r} in SceneSpec.")
            seen_names.add(p.name)
        if self.target_prop_name is not None:
            if self.target_prop_name not in seen_names:
                raise ValueError(
                    f"target_prop_name={self.target_prop_name!r} not in props {sorted(seen_names)}."
                )

    def target_prop(self) -> PropSpec | None:
        if self.target_prop_name is None:
            return None
        for p in self.props:
            if p.name == self.target_prop_name:
                return p
        return None


def configure_head_camera(
    spec: Any,
    *,
    fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG,
    forward_offset_m: float = DEFAULT_HEAD_CAMERA_FORWARD_OFFSET_M,
) -> None:
    """Fix upstream ``head_camera`` orientation, forward lens-barrel offset, and ``fovy``."""
    found = False
    for cam in spec.cameras:
        if cam.name == "head_camera":
            already_oriented = np.allclose(
                np.asarray(cam.quat, dtype=np.float64),
                np.asarray(HEAD_CAMERA_FORWARD_QUAT, dtype=np.float64),
                atol=1e-6,
            )
            cam.quat = list(HEAD_CAMERA_FORWARD_QUAT)
            if not already_oriented:
                cam.pos = [
                    float(cam.pos[0]),
                    float(cam.pos[1]),
                    float(cam.pos[2]) - float(forward_offset_m),
                ]
            cam.fovy = float(fovy_deg)
            found = True
            break
    if not found:
        raise ValueError("Required camera 'head_camera' not found in MjSpec.")


def apply_scene_spec(spec: Any, scene: SceneSpec, *, existing_hook: Any = None) -> None:
    """``MjSpec`` hook configuring ``head_camera``, floor, lighting, and props."""
    import mujoco

    if existing_hook is not None:
        existing_hook(spec)

    configure_head_camera(
        spec,
        fovy_deg=scene.camera_fovy_deg,
        forward_offset_m=scene.camera_forward_offset_m,
    )

    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.rgb1 = list(scene.floor_rgb1)
            tex.rgb2 = list(scene.floor_rgb2)
    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.reflectance = float(scene.floor_reflectance)

    spec.visual.headlight.diffuse = list(scene.headlight_diffuse)
    spec.visual.headlight.ambient = list(scene.headlight_ambient)

    shape_map = {
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    }
    for prop in scene.props:
        geom = spec.worldbody.add_geom()
        geom.name = prop.name
        geom.type = shape_map[prop.shape]
        geom.size = list(prop.size)
        geom.pos = list(prop.pos)
        geom.rgba = list(prop.rgba)
        geom.group = 2
        if prop.collides:
            geom.contype = 1
            geom.conaffinity = 1
        else:
            geom.contype = 0
            geom.conaffinity = 0


def configure_warp_matched_cpu_spec(
    spec: Any,
    scene: SceneSpec,
    *,
    skybox_rgb: tuple[float, float, float] = DEFAULT_WARP_SKYBOX_RGB,
) -> None:
    """Apply ``SceneSpec`` and flatten the unnamed skybox to match ``WarpReplayRenderer``."""
    import mujoco

    apply_scene_spec(spec, scene)
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = list(skybox_rgb)
            tex.rgb2 = list(skybox_rgb)


def configure_warp_matched_cpu_model(
    model: Any,
    scene: SceneSpec,
    *,
    fovy_override_deg: float | None = DEFAULT_HEAD_CAMERA_FOVY_DEG,
) -> None:
    """Apply canonical ``fovy`` and flat-tinted floor to match ``WarpReplayRenderer``."""
    import mujoco

    model.vis.quality.offsamples = 0
    if fovy_override_deg is not None:
        cam_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera"))
        if cam_id >= 0:
            model.cam_fovy[cam_id] = float(fovy_override_deg)
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    if floor_gid >= 0:
        model.geom_matid[floor_gid] = -1
        favg = 0.5 * (
            np.asarray(scene.floor_rgb1, dtype=np.float32)
            + np.asarray(scene.floor_rgb2, dtype=np.float32)
        )
        model.geom_rgba[floor_gid] = [float(favg[0]), float(favg[1]), float(favg[2]), 1.0]


def sample_ball_approach_scene(
    seed: int,
    *,
    num_balls: int = 3,
    colors: tuple[str, ...] = ("orange", "green", "blue", "red", "yellow", "purple"),
    dist_range_m: tuple[float, float] = (0.55, 1.30),
    yaw_range_deg: tuple[float, float] = (-22.0, 22.0),
    min_separation_m: float = 0.22,
    randomize_visuals: bool = True,
    follow_up_bow_prob: float = 0.25,
    camera_fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG,
) -> SceneSpec:
    """Sample a Phase 1 in-FOV multi-ball approach scene with unique colors."""
    if num_balls < 1 or num_balls > len(colors):
        raise ValueError(f"num_balls must be in [1, {len(colors)}], got {num_balls}.")
    for c in colors:
        if c not in COLOR_PALETTE_RGBA:
            raise ValueError(f"Unknown color {c!r}; expected subset of {sorted(COLOR_PALETTE_RGBA)}.")

    rng = np.random.default_rng(int(seed))
    chosen = [str(c) for c in rng.choice(colors, size=num_balls, replace=False)]
    target_idx = int(rng.integers(0, num_balls))

    positions: list[tuple[float, float]] = []
    for _ in range(num_balls):
        for _attempt in range(200):
            dist = float(rng.uniform(*dist_range_m))
            yaw = math.radians(float(rng.uniform(*yaw_range_deg)))
            x = dist * math.cos(yaw)
            y = dist * math.sin(yaw)
            if all(math.hypot(x - px, y - py) >= min_separation_m for px, py in positions):
                positions.append((x, y))
                break
        else:
            raise RuntimeError(
                f"Failed to place {num_balls} balls with min_separation_m={min_separation_m}."
            )

    props: list[PropSpec] = []
    for i, (cname, (x, y)) in enumerate(zip(chosen, positions, strict=True)):
        base = np.asarray(COLOR_PALETTE_RGBA[cname][:3], dtype=np.float32)
        if randomize_visuals:
            base = np.clip(base + rng.uniform(-0.06, 0.06, size=3), 0.02, 1.0)
        rgba = (float(base[0]), float(base[1]), float(base[2]), 1.0)
        props.append(
            PropSpec(
                name=f"vla_ball_{i}",
                shape="sphere",
                size=(BALL_RADIUS_M, 0.0, 0.0),
                pos=(x, y, BALL_RADIUS_M),
                rgba=rgba,
                color_name=cname,
                collides=False,
                is_target=(i == target_idx),
            )
        )

    target_color = chosen[target_idx]
    do_bow = bool(rng.random() < follow_up_bow_prob)
    if do_bow:
        templates = (
            f"walk to the {target_color} ball and bow",
            f"go to the {target_color} ball, then take a bow",
            f"approach the {target_color} ball and greet it",
        )
    else:
        templates = (
            f"walk to the {target_color} ball",
            f"go to the {target_color} ball",
            f"move toward the {target_color} ball",
            f"approach the {target_color} ball",
        )
    prompt = str(templates[int(rng.integers(0, len(templates)))])

    if randomize_visuals:
        tone = float(rng.uniform(0.55, 0.88))
        tint = rng.uniform(-0.04, 0.04, size=3)
        delta = float(rng.uniform(0.04, 0.14))
        rgb1 = tuple(float(v) for v in np.clip(tone + tint, 0.35, 0.95))
        rgb2 = tuple(float(v) for v in np.clip(tone - delta + tint, 0.25, 0.90))
        diff = float(rng.uniform(0.50, 0.80))
        amb = float(rng.uniform(0.25, 0.45))
        fovy = float(np.clip(camera_fovy_deg + rng.uniform(-4.0, 4.0), 15.0, 140.0))
    else:
        rgb1 = (0.78, 0.80, 0.82)
        rgb2 = (0.68, 0.70, 0.73)
        diff, amb = 0.65, 0.35
        fovy = float(camera_fovy_deg)

    return SceneSpec(
        task="approach_ball_bow" if do_bow else "approach_ball",
        prompt=prompt,
        seed=int(seed),
        props=tuple(props),
        target_prop_name=f"vla_ball_{target_idx}",
        camera_fovy_deg=fovy,
        floor_rgb1=rgb1,
        floor_rgb2=rgb2,
        floor_reflectance=0.0,
        headlight_diffuse=(diff, diff, diff),
        headlight_ambient=(amb, amb, amb),
        follow_up_skill="greeting-bow" if do_bow else None,
        metadata={"target_color": target_color, "colors": chosen},
    )


def swap_scene_target(scene: SceneSpec, new_color: str) -> SceneSpec:
    """Return an identical visual scene with the prompt/target switched to ``new_color``."""
    match = [p for p in scene.props if p.color_name == new_color]
    if not match:
        raise ValueError(
            f"Color {new_color!r} not present in scene ({[p.color_name for p in scene.props]})."
        )
    target = match[0]
    new_props = tuple(
        PropSpec(
            name=p.name,
            shape=p.shape,
            size=p.size,
            pos=p.pos,
            rgba=p.rgba,
            color_name=p.color_name,
            collides=p.collides,
            is_target=(p.name == target.name),
        )
        for p in scene.props
    )
    old_color = str(scene.metadata.get("target_color", ""))
    pattern = re.compile(rf"\b{re.escape(old_color)}\b") if old_color else None
    if pattern is not None and pattern.search(scene.prompt):
        prompt = pattern.sub(new_color, scene.prompt, count=1)
    elif scene.follow_up_skill == "greeting-bow":
        prompt = f"walk to the {new_color} ball and bow"
    else:
        prompt = f"walk to the {new_color} ball"
    meta = dict(scene.metadata)
    meta["target_color"] = new_color
    return SceneSpec(
        task=scene.task,
        prompt=prompt,
        seed=scene.seed,
        props=new_props,
        target_prop_name=target.name,
        camera_fovy_deg=scene.camera_fovy_deg,
        camera_forward_offset_m=scene.camera_forward_offset_m,
        floor_rgb1=scene.floor_rgb1,
        floor_rgb2=scene.floor_rgb2,
        floor_reflectance=scene.floor_reflectance,
        headlight_diffuse=scene.headlight_diffuse,
        headlight_ambient=scene.headlight_ambient,
        follow_up_skill=scene.follow_up_skill,
        metadata=meta,
    )
