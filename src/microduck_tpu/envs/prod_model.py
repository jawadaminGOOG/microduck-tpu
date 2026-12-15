"""December 2026 production Microduck MJCF builder with primitive TPU collisions.

Supports two collision modes:
  - ``"primitive"`` (default for TPU training on ``walk`` / ``walk_backlash``):
    replaces the 5 high-vertex (10k+ vert) collision meshes with exact-fit
    primitives — STAND-horizontal ``mjGEOM_BOX`` soles fitted to the 1 mm bottom
    contact slice (preserving exact ``zmin`` and flat support polygon), a
    body-local ``mjGEOM_BOX`` for ``power_support``, and ``mjGEOM_CAPSULE``s for
    ``leg_left`` / ``leg_right``. Eliminates all ``MESH x MESH`` and
    ``PLANE x MESH`` SAT collisions in MJX without changing body inertias.
  - ``"mesh"`` (for CPU ``sim2sim`` validation, ``allcollisions`` safety checks,
    and optional ``maxhullvert=64`` MJX comparisons): keeps the unmodified
    upstream collision meshes.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_actuator import MixedBam, load_mixed_bam

MICRODUCK_RL_COMMIT = "5cb94ac"
ASSETS_ENV_VAR = "MICRODUCK_ASSETS_DIR"

SCENES: dict[str, str] = {
    "walk": "scene_walk.xml",
    "walk_backlash": "scene_walk_backlash.xml",
    "groundcontact": "scene.xml",
    "allcollisions": "scene_allcollisions.xml",
    "allcollisions_backlash": "scene_allcollisions_backlash.xml",
}

PRIMITIVE_VARIANTS: frozenset[str] = frozenset({"walk", "walk_backlash"})
SOLE_MESHES: frozenset[str] = frozenset({"sole_left__insert_molding", "sole_right__insert_molding"})
LEG_MESHES: frozenset[str] = frozenset({"leg_left", "leg_right"})
TRUNK_SELF_MESH: str = "power_support"

# Sole box thickness [m] and bottom contact-slice height [m] used to extract the flat sole pad.
SOLE_SLICE_M = 0.001
SOLE_BOX_THICKNESS_M = 0.012
# Capsule radius [m] for the 8.6 mm x 20 mm x 58 mm shin link (stays inside lateral thickness
# to prevent spurious STAND/bow contacts with power_support while blocking real leg-trunk hits).
LEG_CAPSULE_RADIUS_M = 0.0045
# Rotation mapping capsule local +Z axis to body local +X axis (90 deg about +Y).
_QUAT_Z_TO_X = np.array([np.cos(np.pi / 4.0), 0.0, np.sin(np.pi / 4.0), 0.0], dtype=float)

STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass
class ProdLayout:
    """Validated indexing metadata for a compiled Dec-2026 15-DoF Microduck model."""

    joints: list[str]
    actuators: list[str]
    actuated_joint_ids: np.ndarray
    actuated_qpos_adr: np.ndarray
    actuated_qvel_adr: np.ndarray
    home: np.ndarray
    trunk_body: int
    head_bodies: np.ndarray
    imu_site: int
    mouth_tip_site: int
    foot_sites: np.ndarray
    foot_geoms: np.ndarray
    floor_geom: int
    self_collision_geoms: np.ndarray
    servo_collision_geoms: np.ndarray
    friction_dofs: np.ndarray
    backlash_qpos_adr: np.ndarray
    backlash_qvel_adr: np.ndarray
    backlash_mask: np.ndarray
    keyframes: dict[str, int] = field(default_factory=dict)


def resolve_assets_dir(assets_dir: str | Path | None = None) -> Path:
    """Locate the fetched Dec-2026 ``robot/microduck`` directory (fail-fast if missing)."""
    candidates: list[Path] = []
    if assets_dir is not None and str(assets_dir).strip():
        candidates.append(Path(assets_dir))
    elif os.environ.get(ASSETS_ENV_VAR):
        candidates.append(Path(os.environ[ASSETS_ENV_VAR]))
    else:
        repo_root = Path(__file__).resolve().parents[3]
        candidates.append(
            repo_root / "assets_cache" / f"microduck_rl_{MICRODUCK_RL_COMMIT}" / "robot" / "microduck"
        )

    for cand in candidates:
        if (cand / "scene_walk.xml").is_file():
            return cand
        nested = cand / "src" / "mjlab_microduck" / "robot" / "microduck"
        if (nested / "scene_walk.xml").is_file():
            return nested
        nested2 = cand / "robot" / "microduck"
        if (nested2 / "scene_walk.xml").is_file():
            return nested2

    raise FileNotFoundError(
        "Dec-2026 Microduck assets not found. Run `python3 scripts/fetch_assets.py` "
        f"or set {ASSETS_ENV_VAR}=/path/to/robot/microduck (checked: {[str(c) for c in candidates]})."
    )


def _collides(geom: mujoco.MjsGeom) -> bool:
    return bool(geom.contype) or bool(geom.conaffinity)


def name_servo_collision_geoms(spec: mujoco.MjSpec) -> int:
    """Name every colliding XL330 housing mesh ``<body>_<k>_servo_collision``."""
    counts: dict[str, int] = {}
    named = 0
    for geom in spec.geoms:
        if geom.meshname not in L.SERVO_MESH_NAMES or not _collides(geom):
            continue
        body = geom.parent.name
        k = counts.get(body, 0)
        counts[body] = k + 1
        geom.name = f"{body}_{k}{L.SERVO_GEOM_SUFFIX}"
        named += 1
    return named


def _apply_full_collision(spec: mujoco.MjSpec) -> None:
    """Mirror ``microduck_constants.FULL_COLLISION`` on named ``*_collision`` geoms."""
    for geom in spec.geoms:
        if not geom.name or not geom.name.endswith("_collision"):
            continue
        if geom.name in L.FOOT_GEOMS:
            geom.condim = 3
            geom.priority = 1
            geom.friction = [1.0, 0.005, 0.0001]
        else:
            geom.condim = 1


def _fit_primitives_from_probe(
    scene_path: Path,
) -> dict[tuple[str, str], tuple[mujoco.mjtGeom, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute exact body-frame primitive specs keyed by ``(body_name, mesh_name)``."""
    probe = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(probe)
    stand_id = mujoco.mj_name2id(probe, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if stand_id < 0:
        raise ValueError(f"Scene {scene_path} is missing required 'STAND' keyframe.")
    data.qpos[:] = probe.key_qpos[stand_id]
    mujoco.mj_forward(probe, data)

    fits: dict[tuple[str, str], tuple[mujoco.mjtGeom, np.ndarray, np.ndarray, np.ndarray]] = {}
    for g in range(probe.ngeom):
        if not (probe.geom_contype[g] or probe.geom_conaffinity[g]):
            continue
        if probe.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(probe.geom_dataid[g])
        mname = mujoco.mj_id2name(probe, mujoco.mjtObj.mjOBJ_MESH, mid) or ""
        bid = int(probe.geom_bodyid[g])
        bname = mujoco.mj_id2name(probe, mujoco.mjtObj.mjOBJ_BODY, bid) or ""

        v0 = int(probe.mesh_vertadr[mid])
        vn = int(probe.mesh_vertnum[mid])
        verts = np.asarray(probe.mesh_vert[v0 : v0 + vn], dtype=float)

        if mname in SOLE_MESHES:
            # Fit a world-horizontal box to the 1 mm bottom contact slice at STAND,
            # then express its pose in the parent ankle body frame.
            r_geom_w = np.asarray(data.geom_xmat[g], dtype=float).reshape(3, 3)
            p_geom_w = np.asarray(data.geom_xpos[g], dtype=float)
            wv = verts @ r_geom_w.T + p_geom_w
            zmin = float(wv[:, 2].min())
            bot = wv[wv[:, 2] <= zmin + SOLE_SLICE_M]
            if bot.shape[0] < 4:
                raise ValueError(f"Too few bottom-slice vertices ({bot.shape[0]}) for {mname!r}.")
            x_lo, x_hi = float(bot[:, 0].min()), float(bot[:, 0].max())
            y_lo, y_hi = float(bot[:, 1].min()), float(bot[:, 1].max())
            z_lo, z_hi = zmin, zmin + SOLE_BOX_THICKNESS_M
            center_w = np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi), 0.5 * (z_lo + z_hi)])
            half = np.array([0.5 * (x_hi - x_lo), 0.5 * (y_hi - y_lo), 0.5 * (z_hi - z_lo)])

            r_body_w = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
            p_body_w = np.asarray(data.xpos[bid], dtype=float)
            pos_b = r_body_w.T @ (center_w - p_body_w)
            quat_b = np.zeros(4, dtype=float)
            mujoco.mju_mat2Quat(quat_b, np.ascontiguousarray(r_body_w.T).reshape(9))
            fits[(bname, mname)] = (mujoco.mjtGeom.mjGEOM_BOX, pos_b, quat_b, half)
            continue

        # Transform mesh vertices into parent body frame.
        r_gb = np.zeros(9, dtype=float)
        mujoco.mju_quat2Mat(r_gb, np.asarray(probe.geom_quat[g], dtype=float))
        bv = verts @ r_gb.reshape(3, 3).T + np.asarray(probe.geom_pos[g], dtype=float)
        lo, hi = bv.min(axis=0), bv.max(axis=0)
        center_b = 0.5 * (lo + hi)
        half_b = 0.5 * (hi - lo)

        if mname == TRUNK_SELF_MESH:
            # Slightly inset (2 mm) along bottom/sides so rounded battery-holder corners
            # do not create spurious box-corner contacts during deep bows or walking.
            inset = np.array([0.001, 0.002, 0.001], dtype=float)
            size = np.maximum(half_b - inset, 0.002)
            fits[(bname, mname)] = (
                mujoco.mjtGeom.mjGEOM_BOX,
                center_b,
                np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
                size,
            )
        elif mname in LEG_MESHES:
            radius = min(LEG_CAPSULE_RADIUS_M, float(min(half_b[1], half_b[2])) + 0.0005)
            half_len = max(float(half_b[0]) - radius, 0.002)
            fits[(bname, mname)] = (
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                center_b,
                _QUAT_Z_TO_X.copy(),
                np.array([radius, half_len, 0.0], dtype=float),
            )
        else:
            raise ValueError(
                f"Unexpected colliding mesh {(bname, mname)!r} in primitive collision mode."
            )
    return fits


def _swap_to_primitives(spec: mujoco.MjSpec, scene_path: Path) -> int:
    fits = _fit_primitives_from_probe(scene_path)
    swapped = 0
    for geom in spec.geoms:
        if not _collides(geom) or not geom.meshname:
            continue
        key = (geom.parent.name, geom.meshname)
        if key not in fits:
            raise ValueError(f"No primitive collision fit for colliding geom {key!r}.")
        gtype, pos_b, quat_b, size = fits[key]
        geom.type = gtype
        geom.meshname = ""
        geom.pos = pos_b.tolist()
        geom.quat = quat_b.tolist()
        geom.size = size.tolist()
        if geom.name not in L.FOOT_GEOMS:
            geom.condim = 1
        swapped += 1
    return swapped


def _set_collision_maxhullvert(spec: mujoco.MjSpec, maxhullvert: int) -> None:
    colliding_meshes = {g.meshname for g in spec.geoms if _collides(g) and g.meshname}
    for mesh in spec.meshes:
        if mesh.name in colliding_meshes:
            mesh.maxhullvert = int(maxhullvert)


def _to_mixed_bam_actuators(
    spec: mujoco.MjSpec,
    bam: MixedBam,
    *,
    vin_max: float,
    stiff: bool = True,
    keep_positive_frictionloss: bool = True,
) -> int:
    """Convert non-passive XML position actuators to torque motors with per-joint BAM inertia."""
    force_limit = bam.max_force_limit(vin_max)
    idx_by_name = {name: i for i, name in enumerate(bam.joint_names)}
    converted = 0

    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        if tgt_name not in idx_by_name:
            raise ValueError(f"Unexpected actuator target {tgt_name!r} not in MixedBam joints.")
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        converted += 1

    for joint in spec.joints:
        if joint.name in idx_by_name:
            i = idx_by_name[joint.name]
            joint.armature = float(bam.armature[i])
            joint.damping = np.zeros((3, 1))
            # MJX only allocates DOF-friction constraint rows when compile-time frictionloss > 0.
            joint.frictionloss = (
                max(float(bam.friction_base[i]), 1e-6) if keep_positive_frictionloss else 0.0
            )
            if stiff:
                joint.solref_friction = STIFF_SOLREF_FRICTION
                joint.solimp_friction = STIFF_SOLIMP_FRICTION

    return converted


def _add_foot_sensors(spec: mujoco.MjSpec) -> None:
    sites = {s.name for s in spec.sites}
    present = {s.name for s in spec.sensors}
    for site in L.FEET_SITES:
        if site not in sites:
            raise ValueError(f"Model is missing required foot site {site!r}.")
        name = f"{site}_linvel"
        if name in present:
            continue
        sensor = spec.add_sensor()
        sensor.name = name
        sensor.type = mujoco.mjtSensor.mjSENS_FRAMELINVEL
        sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
        sensor.objname = site


def _require_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f"Required {kind.name} {name!r} missing from Microduck model.")
    return int(idx)


def build_layout(model: mujoco.MjModel) -> ProdLayout:
    """Build and strictly validate ``ProdLayout`` (never silently skips missing bodies)."""
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "" for i in range(model.njnt)]
    actuators = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "" for i in range(model.nu)
    ]
    if tuple(actuators) != L.JOINT_NAMES:
        raise ValueError(
            f"Actuator order mismatch: expected {L.JOINT_NAMES}, got {tuple(actuators)}."
        )

    joint_ids = np.array([_require_id(model, mujoco.mjtObj.mjOBJ_JOINT, a) for a in actuators], dtype=int)
    qpos_adr = np.asarray(model.jnt_qposadr[joint_ids], dtype=int)
    qvel_adr = np.asarray(model.jnt_dofadr[joint_ids], dtype=int)

    bl_qpos, bl_qvel, bl_mask = [], [], []
    for name, qp, qv in zip(actuators, qpos_adr, qvel_adr, strict=True):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"passive_{name}_backlash")
        if jid >= 0:
            bl_qpos.append(int(model.jnt_qposadr[jid]))
            bl_qvel.append(int(model.jnt_dofadr[jid]))
            bl_mask.append(1.0)
        else:
            bl_qpos.append(int(qp))
            bl_qvel.append(int(qv))
            bl_mask.append(0.0)

    head_bodies = np.array(
        [_require_id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in L.HEAD_BODY_NAMES],
        dtype=int,
    )
    foot_sites = np.array(
        [_require_id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in L.FEET_SITES],
        dtype=int,
    )
    foot_geoms = np.array(
        [_require_id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in L.FOOT_GEOMS],
        dtype=int,
    )
    floor_geom = _require_id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    self_col = np.array(
        [i for i in range(model.ngeom) if int(model.geom_contype[i]) == 2],
        dtype=int,
    )
    servo_col = np.array(
        [
            i
            for i in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").endswith(
                L.SERVO_GEOM_SUFFIX
            )
        ],
        dtype=int,
    )
    keyframes = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) or "": i
        for i in range(model.nkey)
    }
    if "STAND" not in keyframes:
        raise ValueError("Required 'STAND' keyframe missing from Microduck model.")

    return ProdLayout(
        joints=joints,
        actuators=actuators,
        actuated_joint_ids=joint_ids,
        actuated_qpos_adr=qpos_adr,
        actuated_qvel_adr=qvel_adr,
        home=np.asarray(L.HOME_POSE, dtype=np.float32),
        trunk_body=_require_id(model, mujoco.mjtObj.mjOBJ_BODY, L.TRUNK_BODY),
        head_bodies=head_bodies,
        imu_site=_require_id(model, mujoco.mjtObj.mjOBJ_SITE, L.IMU_SITE),
        mouth_tip_site=_require_id(model, mujoco.mjtObj.mjOBJ_SITE, L.MOUTH_TIP_SITE),
        foot_sites=foot_sites,
        foot_geoms=foot_geoms,
        floor_geom=floor_geom,
        self_collision_geoms=self_col,
        servo_collision_geoms=servo_col,
        friction_dofs=np.nonzero(np.asarray(model.dof_frictionloss) > 0)[0],
        backlash_qpos_adr=np.asarray(bl_qpos, dtype=int),
        backlash_qvel_adr=np.asarray(bl_qvel, dtype=int),
        backlash_mask=np.asarray(bl_mask, dtype=np.float32),
        keyframes=keyframes,
    )


def build_prod_model(
    variant: str = "walk",
    *,
    collision_mode: str = "primitive",
    assets_dir: str | Path | None = None,
    bam: MixedBam | None = None,
    vin_max: float = 8.2,
    timestep: float = 0.005,
    iterations: int = 10,
    ls_iterations: int = 20,
    mjx_jacobian: str = "sparse",
    maxhullvert: int | None = 64,
    stiff: bool = True,
    keep_positive_frictionloss: bool = True,
    offscreen_size: tuple[int, int] | None = None,
    spec_hook: Callable[[mujoco.MjSpec], None] | None = None,
) -> tuple[mujoco.MjModel, ProdLayout, MixedBam, Path]:
    """Compile a Dec-2026 15-DoF Microduck ``MjModel`` with mixed BAM M6 actuators."""
    if variant not in SCENES:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(SCENES)}.")
    if collision_mode not in ("primitive", "mesh"):
        raise ValueError(
            f"Unsupported collision_mode={collision_mode!r}; expected 'primitive' or 'mesh'."
        )
    if collision_mode == "primitive" and variant not in PRIMITIVE_VARIANTS:
        raise ValueError(
            f"collision_mode='primitive' is only supported for {sorted(PRIMITIVE_VARIANTS)}, "
            f"not {variant!r} (use collision_mode='mesh' for full-mesh validation/safety)."
        )
    if mjx_jacobian not in ("sparse", "dense", "auto"):
        raise ValueError(
            f"Unsupported mjx_jacobian={mjx_jacobian!r}; expected 'sparse', 'dense', or 'auto'."
        )

    robot_dir = resolve_assets_dir(assets_dir)
    scene_path = robot_dir / SCENES[variant]
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing scene XML: {scene_path}")

    bam_model = bam if bam is not None else load_mixed_bam()
    spec = mujoco.MjSpec.from_file(str(scene_path))
    spec.compiler.meshdir = "assets"

    if variant.startswith("allcollisions"):
        name_servo_collision_geoms(spec)

    if collision_mode == "primitive":
        _swap_to_primitives(spec, scene_path)
    elif maxhullvert is not None:
        _set_collision_maxhullvert(spec, maxhullvert)

    _apply_full_collision(spec)
    converted = _to_mixed_bam_actuators(
        spec,
        bam_model,
        vin_max=vin_max,
        stiff=stiff,
        keep_positive_frictionloss=keep_positive_frictionloss,
    )
    if converted != L.N_JOINTS:
        raise ValueError(f"Expected to convert {L.N_JOINTS} actuators, converted {converted}.")

    _add_foot_sensors(spec)

    group = spec.find_default("self_collision_only")
    if group is not None:
        group.geom.contype = 2
        group.geom.conaffinity = 2

    spec.option.timestep = float(timestep)
    spec.option.iterations = int(iterations)
    spec.option.ls_iterations = int(ls_iterations)
    if offscreen_size is not None:
        spec.visual.global_.offwidth = int(offscreen_size[0])
        spec.visual.global_.offheight = int(offscreen_size[1])

    if spec_hook is not None:
        spec_hook(spec)

    model = spec.compile()
    if mjx_jacobian != "auto":
        model.opt.jacobian = int(
            mujoco.mjtJacobian.mjJAC_DENSE
            if mjx_jacobian == "dense"
            else mujoco.mjtJacobian.mjJAC_SPARSE
        )

    if collision_mode == "primitive":
        leftover = [
            i
            for i in range(model.ngeom)
            if (model.geom_contype[i] or model.geom_conaffinity[i])
            and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
        ]
        if leftover:
            raise RuntimeError(
                f"Primitive collision mode left {len(leftover)} colliding mesh geoms: {leftover}"
            )

    prod_layout = build_layout(model)
    return model, prod_layout, bam_model, scene_path
