"""TrickSpec candidate proposers: curated 8-trick seed bank, DrEureka mutator, and Gemini LLM proposer."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import numpy as np

from microduck_tpu.factory.schema import (
    JOINT_DELTA_BOUNDS,
    MANDATORY_PENALTIES,
    NAME_RE,
    PENALTY_PRIMITIVES,
    POSITIVE_PRIMITIVES,
    TrickSpec,
    TrickSpecError,
    parse_trick_spec,
)

_BASE_PENALTIES: dict[str, float] = {
    "action_rate_l2": -0.15,
    "body_ang_vel": -0.05,
    "joint_vel_l2": -0.002,
    "joint_torques_l2": -0.02,
    "dof_pos_limits": -2.0,
    "foot_slip": -0.5,
    "self_collisions": -2.0,
    "vertical_accel": -0.001,
}


def built_in_seed_specs() -> list[TrickSpec]:
    """Eight distinct, safe, expressive declarative tricks sized for an 8x1 TPU v7x sweep."""
    raw_specs: list[dict[str, Any]] = [
        {
            "name": "curious-tilt",
            "prompt": "Tilt your head curiously and look slightly to the left.",
            "description": "Inquisitive head tilt and slight turn while keeping both feet planted.",
            "unwind_s": 1.2,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": -0.04,
                    "right_hip_pitch": 0.04,
                    "neck_pitch": -0.12,
                    "head_pitch": -0.15,
                    "head_yaw": 0.50,
                    "head_roll": 0.30,
                },
                "trunk_pitch_rad": 0.04,
                "trunk_roll_rad": 0.0,
                "head_std": 0.16,
            },
            "reward_weights": {
                "leg_pose_target": 2.0,
                "head_pose_target": 3.5,
                "trunk_pitch_target": 1.5,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.6,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "proud-duck",
            "prompt": "Stand tall and puff your chest out proudly, beak tilted slightly up.",
            "description": "Tall proud posture with lifted chest and raised beak over balanced feet.",
            "unwind_s": 1.3,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": 0.20,
                    "right_hip_pitch": -0.20,
                    "left_knee": -0.05,
                    "right_knee": 0.05,
                    "left_ankle": -0.12,
                    "right_ankle": 0.12,
                    "neck_pitch": 0.28,
                    "head_pitch": -0.35,
                },
                "trunk_pitch_rad": -0.05,
                "trunk_roll_rad": 0.0,
                "trunk_height_m": 0.116,
            },
            "reward_weights": {
                "leg_pose_target": 2.2,
                "head_pose_target": 3.2,
                "trunk_pitch_target": 2.0,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 2.0,
                "stay_in_place": 1.2,
                "mouth_tracking": 0.6,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "happy-crouch",
            "prompt": "Crouch down low like you are hiding, then pop back up.",
            "description": "Balanced low squat holding both soles flat with head level.",
            "unwind_s": 1.5,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": 0.45,
                    "right_hip_pitch": -0.45,
                    "left_knee": 0.80,
                    "right_knee": -0.80,
                    "left_ankle": 0.30,
                    "right_ankle": -0.30,
                    "neck_pitch": -0.05,
                    "head_pitch": 0.0,
                },
                "trunk_pitch_rad": 0.05,
                "trunk_roll_rad": 0.0,
                "trunk_height_m": 0.095,
            },
            "reward_weights": {
                "leg_pose_target": 2.0,
                "head_pose_target": 2.0,
                "trunk_height_target": 3.0,
                "trunk_pitch_target": 1.5,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "owl-look",
            "prompt": "Turn your head way around to look over your shoulder like an owl.",
            "description": "Wide 120-deg head-yaw glance exercising the Dec-2026 +-170 deg range.",
            "unwind_s": 1.5,
            "targets": {
                "joint_deltas": {
                    "neck_pitch": 0.0,
                    "head_pitch": -0.05,
                    "head_yaw": 2.05,
                    "head_roll": -0.12,
                },
                "trunk_pitch_rad": 0.0,
                "trunk_roll_rad": 0.0,
                "head_std": 0.75,
            },
            "reward_weights": {
                "leg_pose_target": 2.2,
                "head_pose_target": 3.5,
                "upright": 2.0,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "deep-bow",
            "prompt": "Give a deep, dramatic stage bow.",
            "description": "Deep 23-deg forward bow with counter-balanced hips and flat feet.",
            "unwind_s": 1.6,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": -0.65,
                    "right_hip_pitch": 0.65,
                    "left_knee": 0.30,
                    "right_knee": -0.30,
                    "left_ankle": 0.55,
                    "right_ankle": -0.55,
                    "neck_pitch": -0.45,
                    "head_pitch": 0.15,
                    "head_roll": 0.0,
                },
                "trunk_pitch_rad": 0.40,
                "trunk_roll_rad": 0.0,
                "mouth_tip_height_m": 0.135,
            },
            "reward_weights": {
                "leg_pose_target": 2.5,
                "head_pose_target": 2.2,
                "trunk_pitch_target": 2.5,
                "trunk_roll_target": 1.5,
                "mouth_tip_height_target": 1.0,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "shy-peek",
            "prompt": "Duck down shyly and peek to the right.",
            "description": "Gentle bow-crouch paired with a right-side peek and head tilt.",
            "unwind_s": 1.5,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": -0.35,
                    "right_hip_pitch": 0.35,
                    "left_knee": 0.20,
                    "right_knee": -0.20,
                    "left_ankle": 0.30,
                    "right_ankle": -0.30,
                    "neck_pitch": -0.30,
                    "head_pitch": 0.10,
                    "head_yaw": -0.80,
                    "head_roll": -0.26,
                },
                "trunk_pitch_rad": 0.25,
                "trunk_roll_rad": 0.0,
            },
            "reward_weights": {
                "leg_pose_target": 2.2,
                "head_pose_target": 3.0,
                "trunk_pitch_target": 2.0,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "side-lean",
            "prompt": "Lean playfully to one side while tilting your head the other way.",
            "description": "Counter-tilted sideways pose shifting weight smoothly while staying planted.",
            "unwind_s": 1.4,
            "targets": {
                "joint_deltas": {
                    "left_hip_roll": -0.10,
                    "right_hip_roll": -0.10,
                    "head_roll": -0.28,
                    "head_yaw": -0.30,
                    "head_pitch": -0.10,
                },
                "trunk_pitch_rad": 0.0,
                "trunk_roll_rad": 0.14,
            },
            "reward_weights": {
                "leg_pose_target": 1.8,
                "head_pose_target": 2.8,
                "trunk_pitch_target": 1.5,
                "trunk_roll_target": 2.5,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "stargaze",
            "prompt": "Look straight up at the ceiling like you are watching stars.",
            "description": "Upward-gazing neck/head pose with steady upright standing balance.",
            "unwind_s": 1.3,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": 0.24,
                    "right_hip_pitch": -0.24,
                    "left_ankle": -0.18,
                    "right_ankle": 0.18,
                    "neck_pitch": 0.15,
                    "head_pitch": -0.65,
                    "head_yaw": 0.15,
                    "head_roll": 0.12,
                },
                "trunk_pitch_rad": -0.06,
                "trunk_roll_rad": 0.0,
                "head_std": 0.22,
            },
            "reward_weights": {
                "leg_pose_target": 2.2,
                "head_pose_target": 3.5,
                "trunk_pitch_target": 1.8,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 1.5,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
    ]
    return [parse_trick_spec(r) for r in raw_specs]


def marketplace_seed_specs() -> list[TrickSpec]:
    """Five dynamic marketplace tricks (running, happy-hop, moonwalk, squat, one-legged-bow)."""
    dynamic_penalties = dict(_BASE_PENALTIES)
    dynamic_penalties["action_rate_l2"] = -0.08
    dynamic_penalties["foot_slip"] = -0.15

    hop_penalties = dict(_BASE_PENALTIES)
    hop_penalties["action_rate_l2"] = -0.08
    hop_penalties["foot_slip"] = -0.25
    hop_penalties["vertical_accel"] = -0.0005

    moonwalk_penalties = dict(_BASE_PENALTIES)
    moonwalk_penalties["action_rate_l2"] = -0.08
    moonwalk_penalties["foot_slip"] = -0.12

    one_leg_penalties = dict(_BASE_PENALTIES)
    one_leg_penalties["foot_slip"] = -0.60

    raw_specs: list[dict[str, Any]] = [
        {
            "name": "running",
            "prompt": "Run forward with a brisk, upright athletic bipedal stride.",
            "description": "Upright athletic running gait with level head and crisp foot clearance.",
            "unwind_s": 1.4,
            "tilt_limit_deg": 40.0,
            "targets": {
                "joint_deltas": {
                    "neck_pitch": 0.0,
                    "head_pitch": 0.0,
                },
                "trunk_pitch_rad": 0.03,
                "trunk_roll_rad": 0.0,
                "target_vx_mps": 0.30,
                "air_time_min_s": 0.07,
                "leg_std": 0.50,
            },
            "reward_weights": {
                "linear_vx_target": 5.0,
                "gait_air_time": 2.8,
                "upright": 3.5,
                "trunk_pitch_target": 2.2,
                "trunk_roll_target": 1.5,
                "head_pose_target": 2.5,
                "mouth_tracking": 0.4,
            },
            "penalty_weights": dynamic_penalties,
        },
        {
            "name": "happy-hop",
            "prompt": "Do cheerful rhythmic little hops in place with a happy head bob.",
            "description": "Joyful two-foot rhythmic bounce and hop in place with soft landings.",
            "unwind_s": 1.4,
            "targets": {
                "joint_deltas": {
                    "neck_pitch": 0.05,
                    "head_pitch": -0.15,
                },
                "trunk_pitch_rad": 0.0,
                "trunk_roll_rad": 0.0,
                "osc_freq_hz": 1.8,
                "osc_amp": 0.22,
                "hop_height_m": 0.034,
                "air_time_min_s": 0.06,
                "leg_std": 0.45,
            },
            "reward_weights": {
                "periodic_hop_height": 6.0,
                "gait_air_time": 2.0,
                "periodic_head_nod": 1.4,
                "upright": 2.0,
                "trunk_roll_target": 1.2,
                "stay_in_place": 0.6,
                "mouth_tracking": 0.4,
            },
            "penalty_weights": hop_penalties,
        },
        {
            "name": "moonwalk",
            "prompt": "Glide smoothly backward in a playful moonwalk while leaning forward.",
            "description": "Backward gliding moonwalk gait with stylish forward tilt and side glance.",
            "unwind_s": 1.5,
            "targets": {
                "joint_deltas": {
                    "neck_pitch": -0.15,
                    "head_pitch": 0.18,
                    "head_yaw": 0.25,
                    "head_roll": -0.10,
                },
                "trunk_pitch_rad": 0.12,
                "trunk_roll_rad": 0.0,
                "target_vx_mps": -0.24,
                "air_time_min_s": 0.07,
                "leg_std": 0.45,
            },
            "reward_weights": {
                "linear_vx_target": 4.2,
                "gait_air_time": 2.0,
                "upright": 2.0,
                "trunk_pitch_target": 1.5,
                "trunk_roll_target": 1.2,
                "head_pose_target": 2.2,
                "leg_pose_target": 0.5,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": moonwalk_penalties,
        },
        {
            "name": "squat",
            "prompt": "Do deep, rhythmic athletic squats keeping both feet flat on the ground.",
            "description": "Deep rhythmic squat-and-bounce exercise with balanced upright torso.",
            "unwind_s": 1.5,
            "targets": {
                "joint_deltas": {
                    "left_hip_pitch": 0.55,
                    "right_hip_pitch": -0.55,
                    "left_knee": 0.95,
                    "right_knee": -0.95,
                    "left_ankle": 0.35,
                    "right_ankle": -0.35,
                    "neck_pitch": -0.10,
                    "head_pitch": 0.08,
                },
                "trunk_pitch_rad": 0.06,
                "trunk_roll_rad": 0.0,
                "trunk_height_m": 0.086,
                "osc_freq_hz": 1.1,
            },
            "reward_weights": {
                "trunk_height_target": 3.2,
                "periodic_crouch_bounce": 2.2,
                "leg_pose_target": 2.0,
                "head_pose_target": 2.0,
                "trunk_pitch_target": 1.5,
                "trunk_roll_target": 1.5,
                "both_feet_planted": 2.0,
                "stay_in_place": 1.2,
                "mouth_tracking": 0.5,
            },
            "penalty_weights": dict(_BASE_PENALTIES),
        },
        {
            "name": "one-legged-bow",
            "prompt": "Balance on your right foot, lift your left foot, and take a fancy bow.",
            "description": "Theatrical flamingo one-legged balance bow with lifted left foot.",
            "unwind_s": 1.6,
            "targets": {
                "joint_deltas": {
                    "left_hip_roll": -0.12,
                    "right_hip_roll": -0.18,
                    "left_hip_pitch": -0.55,
                    "left_knee": 0.65,
                    "left_ankle": 0.15,
                    "right_hip_pitch": 0.28,
                    "right_knee": -0.16,
                    "right_ankle": -0.22,
                    "neck_pitch": -0.35,
                    "head_pitch": 0.12,
                    "head_yaw": 0.15,
                },
                "trunk_pitch_rad": 0.22,
                "trunk_roll_rad": 0.12,
                "left_foot_lift_m": 0.028,
                "leg_std": 0.30,
            },
            "reward_weights": {
                "left_foot_lift_target": 6.5,
                "trunk_pitch_target": 2.2,
                "trunk_roll_target": 2.0,
                "head_pose_target": 2.2,
                "leg_pose_target": 1.2,
                "stay_in_place": 1.0,
                "mouth_tracking": 0.4,
            },
            "penalty_weights": one_leg_penalties,
        },
    ]
    return [parse_trick_spec(r) for r in raw_specs]


def mutate_trick_spec(
    base: TrickSpec,
    *,
    name: str,
    seed: int,
    weight_jitter: float = 0.25,
) -> TrickSpec:
    """Create a validated DrEureka-style reward/DR perturbation of ``base``."""
    if (
        isinstance(weight_jitter, bool)
        or not isinstance(weight_jitter, (int, float))
        or not math.isfinite(weight_jitter)
        or weight_jitter < 0.0
    ):
        raise ValueError(f"weight_jitter must be finite and >= 0, got {weight_jitter!r}.")
    rng = np.random.default_rng(seed)
    raw = copy.deepcopy(base.to_dict())
    raw["name"] = name
    for k, v in list(raw["reward_weights"].items()):
        if v == 0.0:
            raw["reward_weights"][k] = 0.0
            continue
        scale = float(rng.uniform(1.0 - weight_jitter, 1.0 + weight_jitter))
        raw["reward_weights"][k] = round(float(np.clip(v * scale, 0.05, 10.0)), 4)
    for k, v in list(raw["penalty_weights"].items()):
        scale = float(rng.uniform(1.0 - weight_jitter, 1.0 + weight_jitter))
        hi = MANDATORY_PENALTIES.get(k, 0.0)
        raw["penalty_weights"][k] = round(float(np.clip(v * scale, -20.0, hi)), 6)
    raw["dr"]["push_max_mps"] = round(
        float(np.clip(raw["dr"]["push_max_mps"] * rng.uniform(0.7, 1.3), 0.0, 0.30)), 3
    )
    return parse_trick_spec(raw)


class GeminiTrickProposer:
    """Optional Gemini structured-JSON proposer emitting strictly validated ``TrickSpec``s."""

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-flash",
        vertexai: bool = False,
        project: str | None = None,
        location: str = "us-central1",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.vertexai = vertexai
        self.project = project
        self.location = location
        self.api_key = api_key

    def propose(
        self,
        user_prompt: str,
        *,
        name: str,
        feedback: str = "",
    ) -> TrickSpec:
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise TrickSpecError(f"Invalid trick name {name!r}; must match {NAME_RE.pattern}.")

        from google import genai
        from google.genai import types

        client = (
            genai.Client(vertexai=True, project=self.project, location=self.location)
            if self.vertexai
            else genai.Client(api_key=self.api_key)
        )
        example = built_in_seed_specs()[0].to_dict()
        sys_prompt = (
            "Generate a SINGLE JSON TrickSpec for a 25 cm, 0.82 kg bipedal Microduck robot. "
            "Do NOT output Python code. Only use allowlisted keys and primitives.\n"
            f"Allowed reward_weights keys (values in [0, 10]): {sorted(POSITIVE_PRIMITIVES)}\n"
            f"Allowed penalty_weights keys (values MUST be <= 0): {sorted(PENALTY_PRIMITIVES)}\n"
            f"Mandatory penalties (must be <= threshold): {MANDATORY_PENALTIES}\n"
            f"Allowed joint_deltas bounds [rad from HOME]: {JOINT_DELTA_BOUNDS}\n"
            "Joint sign notes: right leg is mirrored vs left leg; neck_pitch < 0 leans neck forward; "
            "head_pitch > 0 nods beak down; trunk_pitch_rad > 0 leans trunk forward.\n"
            f"Example valid TrickSpec:\n{json.dumps(example)}"
        )
        user_msg = f"Trick name: {name}\nRequest: {user_prompt}"
        if feedback:
            user_msg += f"\nPrevious iteration feedback:\n{feedback}"

        try:
            resp = client.models.generate_content(
                model=self.model,
                contents=[user_msg],
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    response_mime_type="application/json",
                    temperature=0.5,
                ),
            )
        finally:
            if callable(getattr(client, "close", None)):
                client.close()
        try:
            raw = json.loads(resp.text or "")
        except json.JSONDecodeError as exc:
            raise TrickSpecError(f"Gemini returned invalid JSON TrickSpec: {exc}") from exc
        if not isinstance(raw, dict):
            raise TrickSpecError(f"Gemini TrickSpec must be a JSON object, got {type(raw).__name__}.")
        raw["name"] = name
        raw["prompt"] = user_prompt[:400]
        return parse_trick_spec(raw)
