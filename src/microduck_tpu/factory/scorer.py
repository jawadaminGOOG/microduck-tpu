"""Candidate trick scorers: deterministic kinematic rubric + optional Gemini VLM scorer."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from microduck_tpu.envs import layout as L
from microduck_tpu.eval.sim2sim import RolloutTelemetry
from microduck_tpu.factory.safety_filter import SafetyVerdict
from microduck_tpu.factory.schema import TrickSpec


@dataclass(frozen=True)
class TrickScore:
    scorer: str
    score_0_100: float
    breakdown: dict[str, float] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrickScorer(Protocol):
    scorer_name: str

    def score(
        self,
        spec: TrickSpec,
        telemetry: RolloutTelemetry,
        safety: SafetyVerdict,
        *,
        contact_sheet_path: Path | None = None,
        video_path: Path | None = None,
    ) -> TrickScore: ...


class KinematicRubricScorer:
    """Transparent 0-100 physics-telemetry rubric (clearly labeled, NOT a VLM)."""

    scorer_name = "kinematic_rubric"

    def score(
        self,
        spec: TrickSpec,
        telemetry: RolloutTelemetry,
        safety: SafetyVerdict,
        *,
        contact_sheet_path: Path | None = None,
        video_path: Path | None = None,
    ) -> TrickScore:
        if telemetry.has_nan or not telemetry.survived:
            return TrickScore(
                scorer=self.scorer_name,
                score_0_100=0.0,
                breakdown={"survival": 0.0},
                rationale="Candidate fell or produced NaN during full-mesh allcollisions rollout.",
            )

        if not telemetry.segments:
            raise ValueError("KinematicRubricScorer requires non-empty telemetry.segments when survived=True.")

        hold_seg = telemetry.segments[1] if len(telemetry.segments) >= 2 else telemetry.segments[0]
        unwind_seg = telemetry.segments[2] if len(telemetry.segments) >= 3 else hold_seg
        t = spec.targets
        rw = spec.reward_weights

        # 1. Safety & smoothness (35 pts)
        if not math.isfinite(telemetry.mean_action_rate_l2) or telemetry.mean_action_rate_l2 < 0.0:
            return TrickScore(
                scorer=self.scorer_name,
                score_0_100=0.0,
                breakdown={"non_finite": 0.0},
                rationale="Non-finite telemetry encountered.",
            )
        safety_pts = 20.0 if safety.passed else max(0.0, 20.0 - 8.0 * len(safety.reasons))
        smooth_pts = 15.0 * math.exp(-telemetry.mean_action_rate_l2 / 0.35)

        # 2. Hold-phase target fidelity (45 pts)
        sub_scores: list[float] = []
        if rw.get("trunk_pitch_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_trunk_pitch_rad - t.trunk_pitch_rad) / 0.14) ** 2))
        if rw.get("trunk_roll_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_trunk_roll_rad - t.trunk_roll_rad) / 0.12) ** 2))
        if rw.get("trunk_height_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_trunk_z - t.trunk_height_m) / 0.018) ** 2))
        if rw.get("head_pose_target", 0.0) > 0:
            jd = t.joint_deltas
            head_pairs = (
                ("neck_pitch", hold_seg.mean_neck_pitch_rad),
                ("head_pitch", hold_seg.mean_head_pitch_rad),
                ("head_yaw", hold_seg.mean_head_yaw_rad),
                ("head_roll", hold_seg.mean_head_roll_rad),
            )
            # Weight by target delta magnitude so a missed large turn (e.g. owl-look
            # head_yaw=2.05 rad) cannot be masked by three unchanged zero-delta joints.
            w_sum = 0.0
            s_sum = 0.0
            for jname, actual in head_pairs:
                delta = jd.get(jname, 0.0)
                err = actual - (L.HOME_POSE_BY_NAME[jname] + delta)
                w = max(0.15, abs(delta))
                s_sum += w * math.exp(-((err / 0.22) ** 2))
                w_sum += w
            sub_scores.append(s_sum / w_sum)
        if rw.get("left_foot_lift_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_left_foot_z - t.left_foot_lift_m) / 0.015) ** 2))
        if rw.get("right_foot_lift_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_right_foot_z - t.right_foot_lift_m) / 0.015) ** 2))
        if rw.get("trunk_yaw_rate_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_wz - t.trunk_yaw_rate_rad_s) / 0.45) ** 2))
        if rw.get("linear_vx_target", 0.0) > 0:
            sub_scores.append(math.exp(-((hold_seg.mean_vx - t.target_vx_mps) / 0.16) ** 2))
        if rw.get("periodic_hop_height", 0.0) > 0:
            # Reward genuine vertical motion / foot lift during hop hold; fail closed on NaN.
            if not math.isfinite(hold_seg.max_foot_z):
                sub_scores.append(float("nan"))
            else:
                sub_scores.append(
                    max(0.0, min(1.0, hold_seg.max_foot_z / max(0.012, t.hop_height_m * 0.6)))
                )
        if rw.get("both_feet_planted", 0.0) > 0:
            sub_scores.append(hold_seg.both_feet_contact_frac)

        fidelity = (sum(sub_scores) / len(sub_scores)) if sub_scores else 0.5
        fidelity_pts = 45.0 * fidelity

        # 3. Clean unwind back to upright stand (20 pts)
        unwind_upright = math.exp(-((unwind_seg.mean_trunk_pitch_rad / 0.20) ** 2)) * math.exp(
            -((unwind_seg.mean_trunk_roll_rad / 0.15) ** 2)
        )
        unwind_pts = 20.0 * (0.6 * unwind_upright + 0.4 * unwind_seg.both_feet_contact_frac)

        raw_total = safety_pts + smooth_pts + fidelity_pts + unwind_pts
        if not all(
            math.isfinite(v)
            for v in (raw_total, safety_pts, smooth_pts, fidelity_pts, unwind_pts)
        ):
            return TrickScore(
                scorer=self.scorer_name,
                score_0_100=0.0,
                breakdown={"non_finite": 0.0},
                rationale="Non-finite telemetry encountered.",
            )
        total = round(max(0.0, min(100.0, raw_total)), 2)
        return TrickScore(
            scorer=self.scorer_name,
            score_0_100=total,
            breakdown={
                "safety_20": round(safety_pts, 2),
                "smoothness_15": round(smooth_pts, 2),
                "hold_fidelity_45": round(fidelity_pts, 2),
                "unwind_20": round(unwind_pts, 2),
            },
            rationale=(
                f"Survived {telemetry.duration_s:.1f}s (max_tilt={telemetry.max_tilt_deg:.1f} deg, "
                f"servo_hits={telemetry.servo_floor_contacts}, peak_|az|={telemetry.peak_abs_az_mps2:.1f} m/s^2, "
                f"hold_fidelity={fidelity:.2f})."
            ),
        )


class GeminiVLMScorer:
    """Optional Gemini VLM scorer rating rendered MP4 or PNG contact sheets (0-100).

    Lazy-imports ``google.genai``. Never falls back silently to a fake score.
    """

    scorer_name = "gemini_vlm"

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

    def score(
        self,
        spec: TrickSpec,
        telemetry: RolloutTelemetry,
        safety: SafetyVerdict,
        *,
        contact_sheet_path: Path | None = None,
        video_path: Path | None = None,
    ) -> TrickScore:
        media_path = video_path if (video_path and video_path.is_file()) else contact_sheet_path
        if media_path is None or not media_path.is_file():
            raise FileNotFoundError("GeminiVLMScorer requires a rendered video_path or contact_sheet_path.")
        mime = "video/mp4" if media_path.suffix.lower() == ".mp4" else "image/png"

        from google import genai
        from google.genai import types

        client = (
            genai.Client(vertexai=True, project=self.project, location=self.location)
            if self.vertexai
            else genai.Client(api_key=self.api_key)
        )
        prompt = (
            f"Rate this simulated Microduck bipedal robot trick from 0 to 100.\n"
            f"Requested trick: {spec.name} — {spec.prompt or spec.description}\n"
            f"Telemetry: survived={telemetry.survived}, max_tilt_deg={telemetry.max_tilt_deg}, "
            f"safety_passed={safety.passed}, safety_reasons={safety.reasons}.\n"
            "Return strict JSON: {\"score_0_100\": number, \"expressiveness\": number, "
            "\"stability\": number, \"unwind\": number, \"rationale\": string}."
        )
        try:
            resp = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=media_path.read_bytes(), mime_type=mime),
                    prompt,
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
            )
        finally:
            if callable(getattr(client, "close", None)):
                client.close()
        try:
            data = json.loads(resp.text or "")
        except json.JSONDecodeError as exc:
            raise ValueError(f"GeminiVLMScorer received invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"GeminiVLMScorer expected JSON object, got {type(data).__name__}.")  # noqa: TRY004
        raw_score = data.get("score_0_100")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError(f"GeminiVLMScorer score_0_100 must be a finite number, got {raw_score!r}.")  # noqa: TRY004
        try:
            score_val = float(raw_score)
        except OverflowError as exc:
            raise ValueError(f"GeminiVLMScorer score_0_100 overflows float: {raw_score!r}.") from exc
        if not math.isfinite(score_val):
            raise ValueError(f"GeminiVLMScorer score_0_100 must be finite, got {raw_score!r}.")
        breakdown: dict[str, float] = {}
        for key in ("expressiveness", "stability", "unwind"):
            rv = data.get(key, 0.0)
            if isinstance(rv, bool) or not isinstance(rv, (int, float)):
                raise ValueError(f"GeminiVLMScorer {key} must be a finite number, got {rv!r}.")  # noqa: TRY004
            try:
                fv = float(rv)
            except OverflowError as exc:
                raise ValueError(f"GeminiVLMScorer {key} overflows float: {rv!r}.") from exc
            if not math.isfinite(fv):
                raise ValueError(f"GeminiVLMScorer {key} must be finite, got {rv!r}.")
            breakdown[key] = fv
        return TrickScore(
            scorer=f"{self.scorer_name}:{self.model}",
            score_0_100=round(max(0.0, min(100.0, score_val)), 2),
            breakdown=breakdown,
            rationale=str(data.get("rationale", "")),
        )
