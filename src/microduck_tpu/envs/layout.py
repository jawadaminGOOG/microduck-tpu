"""December 2026 production Microduck joint, observation, and hardware layout.

Mirrors ``pollen-robotics/microduck_rl@5cb94ac`` (``layout.py`` and
``robot/microduck_constants.py``) with zero JAX, PyTorch, or MuJoCo imports so
training, CPU evaluation, voice relay, and trick factory modules share one
lightweight source of truth.

Servo joints (15, actuator order == policy action order):
    0-4   left leg   (hip_yaw, hip_roll, hip_pitch, knee, ankle)
    5-8   neck/head  (neck_pitch, head_pitch, head_yaw, head_roll)
    9     mouth
    10-14 right leg  (hip_yaw, hip_roll, hip_pitch, knee, ankle)

Actor observation (65, ``layout="mouth-v1"``, ``model_api=3``):
    [0:3]   base angular velocity        [3:6]   projected gravity
    [6:21]  joint pos rel. HOME (15)     [21:36] joint velocity (15)
    [36:51] last action (15)
    [51:54] twist command (3)            [54:58] head pose command (4)
    [58:64] body pose command (6)        [64:65] mouth command (1)
"""

from __future__ import annotations

import re

LEFT_LEG_NAMES: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
)
NECK_NAMES: tuple[str, ...] = (
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
)
MOUTH_NAME: str = "mouth"
RIGHT_LEG_NAMES: tuple[str, ...] = (
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

JOINT_NAMES: tuple[str, ...] = LEFT_LEG_NAMES + NECK_NAMES + (MOUTH_NAME,) + RIGHT_LEG_NAMES
N_JOINTS: int = len(JOINT_NAMES)  # 15
JOINT_INDEX: dict[str, int] = {name: i for i, name in enumerate(JOINT_NAMES)}

LEFT_LEG: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in LEFT_LEG_NAMES)
NECK: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in NECK_NAMES)
MOUTH: int = JOINT_INDEX[MOUTH_NAME]  # 9
RIGHT_LEG: tuple[int, ...] = tuple(JOINT_INDEX[n] for n in RIGHT_LEG_NAMES)
LEGS: tuple[int, ...] = LEFT_LEG + RIGHT_LEG
NON_MOUTH: tuple[int, ...] = tuple(i for i in range(N_JOINTS) if i != MOUTH)
HEAD_YAW: int = JOINT_INDEX["head_yaw"]
# Soft joint-limit penalty excludes head_yaw (commanded up to full +-170 deg / 2.96 rad).
SOFT_LIMIT_JOINTS: tuple[int, ...] = tuple(i for i in range(N_JOINTS) if i != HEAD_YAW)

# STAND2 reference pose [rad] (matches HOME_FRAME in microduck_constants.py and STAND keyframe).
HOME_POSE_BY_NAME: dict[str, float] = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "mouth": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
}
HOME_POSE: tuple[float, ...] = tuple(HOME_POSE_BY_NAME[n] for n in JOINT_NAMES)
HOME_TRUNK_Z: float = 0.125

# Mouth travel [rad] as driven by robotd (duck-control model.rs).
MOUTH_CLOSED: float = -0.0872664626  # -5 deg (daemon idle)
MOUTH_OPEN: float = 0.5235987756  # +30 deg
MOUTH_HOME: float = 0.0
MOUTH_CMD_RESAMPLE_S: tuple[float, float] = (0.1, 2.0)
MOUTH_ZERO_PROB: float = 0.2
MOUTH_STD: float = 0.15
MOUTH_FINE_STD: float = 0.035
MOUTH_FINE_WEIGHT: float = 0.5

# Head yaw final command cap (170 deg; XML range is +-2.9671 rad).
HEAD_YAW_CMD_MAX: float = 2.96

LAYOUT_NAME: str = "mouth-v1"
MOUTH_OWNERS: tuple[str, ...] = ("robot", "policy")
DEFAULT_MOUTH_OWNER: str = "robot"

# Production 5 metal-gear + 10 plastic-gear XL330 split (single shared battery).
METAL_GEAR_JOINTS_EXPR: str = r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch"
METAL_GEAR_MOTOR: str = "xl330m288t-MG"
PLASTIC_GEAR_MOTOR: str = "xl330"
METAL_GEAR_JOINTS: tuple[str, ...] = tuple(
    n for n in JOINT_NAMES if re.fullmatch(METAL_GEAR_JOINTS_EXPR, n)
)

# Dec-2026 body, site, and geom names. Every name in HEAD_BODY_NAMES is checked fail-fast.
TRUNK_BODY: str = "trunk_base"
IMU_SITE: str = "imu"
MOUTH_TIP_SITE: str = "mouth_tip"
TOF_SITE: str = "tof"
HEAD_CAMERA_SITE: str = "head_camera"
FEET_SITES: tuple[str, str] = ("left_foot", "right_foot")
FOOT_GEOMS: tuple[str, str] = ("left_foot_collision", "right_foot_collision")
HEAD_BODY_NAMES: tuple[str, ...] = (
    "cable_guide",
    "neck_pitch",
    "yaw_bearing_surface",
    "bottom_head_shell",
    "jaw",
    "yaw2roll_2",  # retained to match upstream microduck_velocity_env_cfg.py DR
)
SERVO_MESH_NAMES: tuple[str, ...] = ("xl330", "xl330_pg", "xl330_mg")
SERVO_GEOM_SUFFIX: str = "_servo_collision"

# Observation layout slices.
COMMAND_DIMS: tuple[tuple[str, int], ...] = (
    ("twist", 3),
    ("head_pose", 4),
    ("body_pose", 6),
    ("mouth", 1),
)


def _build_obs_slices() -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name, dim in (
        ("ang_vel", 3),
        ("gravity", 3),
        ("joint_pos", N_JOINTS),
        ("joint_vel", N_JOINTS),
        ("last_action", N_JOINTS),
        *COMMAND_DIMS,
    ):
        out[name] = (cursor, cursor + dim)
        cursor += dim
    return out


OBS: dict[str, tuple[int, int]] = _build_obs_slices()
OBS_LEN: int = 65
ACTION_LEN: int = 15
# Privileged critic obs: 65 (truth) + 3 (root_lin_vel) + 2 (foot_h) + 2 (air_time)
# + 2 (last_contact) + 6 (foot_contact_forces) = 80.
PRIV_OBS_LEN: int = 80

# Exact robot metadata block for schema-2 manifest.json (publish/manifest.py:39).
ROBOT_METADATA: dict[str, object] = {
    "model": "microduck",
    "hw_rev": 1,
    "servos": "xl330",
    "control_hz": 50,
}
MANIFEST_SLOTS: tuple[str, ...] = (
    "walk",
    "stand",
    "sitstand",
    "ground_pick",
    "kick_left",
    "kick_right",
    "roulade",
)

assert len(METAL_GEAR_JOINTS) == 5
assert JOINT_NAMES[MOUTH] == "mouth"
assert OBS["mouth"] == (64, 65)
