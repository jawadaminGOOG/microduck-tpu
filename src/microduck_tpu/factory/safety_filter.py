"""Physics-aligned safety filter for Trick Factory candidates on ``scene_allcollisions.xml``.

Filters on:
  - survival (no fall) and zero NaNs,
  - zero ``*_servo_collision`` housing-to-floor contacts (gear-strip risk),
  - peak and RMS vertical acceleration ``|a_z|`` (NOT raw angular speed, since a
    25 cm biped naturally rotates at 3.5-5.5 rad/s),
  - mean ``action_rate_l2`` (smoothness / servo wear),
  - peak motor torque and peak supply current (including 1 A MG cap),
  - zero positive penalty-term logs (anti-double-negation check).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from microduck_tpu.eval.sim2sim import (
    CameraSpec,
    CommandSegment,
    RolloutTelemetry,
    run_sim2sim,
)
from microduck_tpu.factory.schema import verify_penalty_signs


@dataclass(frozen=True)
class SafetyThresholds:
    require_survived: bool = True
    max_servo_floor_contacts: int = 0
    max_peak_abs_az_mps2: float = 80.0
    max_rms_abs_az_mps2: float = 18.0
    max_mean_action_rate_l2: float = 1.5
    max_peak_torque_nm: float = 1.15
    max_peak_mg_supply_current_a: float = 1.05
    max_peak_supply_current_a: float = 3.2


@dataclass(frozen=True)
class SafetyVerdict:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_telemetry_safety(
    telemetry: RolloutTelemetry,
    *,
    thresholds: SafetyThresholds | None = None,
    logged_metrics: Mapping[str, float] | None = None,
) -> SafetyVerdict:
    """Apply physics-aligned safety thresholds to a completed ``RolloutTelemetry``."""
    th = thresholds or SafetyThresholds()
    reasons: list[str] = []

    if telemetry.has_nan:
        reasons.append("nan_detected")
    if th.require_survived and not telemetry.survived:
        reasons.append(f"fell_at_{telemetry.fell_at_s}s(max_tilt={telemetry.max_tilt_deg:.1f}deg)")
    if telemetry.servo_floor_contacts > th.max_servo_floor_contacts:
        reasons.append(
            f"servo_floor_contacts={telemetry.servo_floor_contacts} "
            f"(geoms={telemetry.servo_contact_geoms})"
        )
    float_checks = (
        ("peak_abs_az", telemetry.peak_abs_az_mps2, th.max_peak_abs_az_mps2, ".2f"),
        ("rms_abs_az", telemetry.rms_abs_az_mps2, th.max_rms_abs_az_mps2, ".2f"),
        ("mean_action_rate_l2", telemetry.mean_action_rate_l2, th.max_mean_action_rate_l2, ".3f"),
        ("peak_torque_nm", telemetry.peak_torque_nm, th.max_peak_torque_nm, ".3f"),
        ("peak_mg_supply_current_a", telemetry.peak_mg_supply_current_a, th.max_peak_mg_supply_current_a, ".3f"),
        ("peak_supply_current_a", telemetry.peak_supply_current_a, th.max_peak_supply_current_a, ".3f"),
    )
    for label, val, limit, fmt in float_checks:
        if not math.isfinite(val):
            reasons.append(f"{label}={val!r}(non-finite)")
        elif val > limit:
            reasons.append(f"{label}={val:{fmt}}>{limit:{fmt}}")

    pen_violations = verify_penalty_signs(logged_metrics or {})
    if pen_violations:
        reasons.append(f"positive_penalty_terms:{pen_violations}")

    checks = {
        "survived": telemetry.survived,
        "has_nan": telemetry.has_nan,
        "servo_floor_contacts": telemetry.servo_floor_contacts,
        "servo_contact_geoms": list(telemetry.servo_contact_geoms),
        "peak_abs_az_mps2": round(telemetry.peak_abs_az_mps2, 3),
        "rms_abs_az_mps2": round(telemetry.rms_abs_az_mps2, 3),
        "mean_action_rate_l2": round(telemetry.mean_action_rate_l2, 4),
        "peak_torque_nm": round(telemetry.peak_torque_nm, 4),
        "peak_mg_supply_current_a": round(telemetry.peak_mg_supply_current_a, 4),
        "peak_supply_current_a": round(telemetry.peak_supply_current_a, 4),
        "penalty_violations": pen_violations,
    }
    return SafetyVerdict(passed=(len(reasons) == 0), reasons=reasons, checks=checks)


def run_allcollisions_safety_gate(
    onnx_path: str | Path,
    *,
    hold_s: float = 2.5,
    unwind_s: float = 1.5,
    assets_dir: str | Path | None = None,
    thresholds: SafetyThresholds | None = None,
    logged_metrics: Mapping[str, float] | None = None,
    camera: CameraSpec | None = None,
    seed: int = 0,
) -> tuple[SafetyVerdict, RolloutTelemetry, list[Any]]:
    """Evaluate a candidate trick ONNX on full 70-geom ``scene_allcollisions.xml``."""
    segments = [
        CommandSegment(0.8, twist=(0.0, 0.0, 0.0), label="Stand"),
        CommandSegment(hold_s, twist=(1.0, 0.0, 0.0), label="Trick (hold)"),
        CommandSegment(unwind_s, twist=(0.0, 0.0, 0.0), label="Unwind -> Stand"),
    ]
    telemetry, frames = run_sim2sim(
        onnx_path,
        segments,
        variant="allcollisions",
        collision_mode="mesh",
        assets_dir=assets_dir,
        seed=seed,
        camera=camera,
    )
    verdict = evaluate_telemetry_safety(
        telemetry, thresholds=thresholds, logged_metrics=logged_metrics
    )
    return verdict, telemetry, frames
