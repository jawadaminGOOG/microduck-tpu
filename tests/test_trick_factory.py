"""Tests for Slice 5 sandboxed Trick Factory (schema, penalties, safety, approval, runner)."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import signal
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import pytest
import torch

from microduck_tpu.config import ExportConfig
from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_model import resolve_assets_dir
from microduck_tpu.eval.sim2sim import RolloutTelemetry, SegmentSummary
from microduck_tpu.export.onnx_bundle import export_policy_bundle
from microduck_tpu.factory import runner as runner_mod
from microduck_tpu.factory.approval import (
    ApprovalError,
    approve_candidate,
    promote_candidate,
    reject_candidate,
    write_candidate_report,
)
from microduck_tpu.factory.env import DeclarativeTrickEnv, verify_penalty_signs
from microduck_tpu.factory.proposer import (
    GeminiTrickProposer,
    built_in_seed_specs,
    mutate_trick_spec,
)
from microduck_tpu.factory.runner import _extract_train_result, run_parallel_sweep
from microduck_tpu.factory.safety_filter import (
    SafetyThresholds,
    evaluate_telemetry_safety,
)
from microduck_tpu.factory.schema import (
    NAME_RE,
    TrickSpec,
    TrickSpecError,
    parse_trick_spec,
)
from microduck_tpu.factory.scorer import GeminiVLMScorer, KinematicRubricScorer
from microduck_tpu.rl.networks import Actor


def _load_cli_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_trick_factory.py"
    spec = importlib.util.spec_from_file_location("run_trick_factory", str(script))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_fake_genai(monkeypatch: pytest.MonkeyPatch, response_text: str) -> dict[str, bool]:
    state = {"closed": False}

    class _FakeClient:
        def __init__(self, **_kw: Any) -> None:
            self.models = types.SimpleNamespace(
                generate_content=lambda **_k: types.SimpleNamespace(text=response_text)
            )

        def close(self) -> None:
            state["closed"] = True

    fake_types = types.SimpleNamespace(
        Part=types.SimpleNamespace(from_bytes=lambda **kw: kw),
        GenerateContentConfig=lambda **kw: kw,
    )
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    return state


def _dummy_telemetry(**overrides) -> RolloutTelemetry:
    base: dict[str, Any] = {
        "variant": "allcollisions",
        "collision_mode": "mesh",
        "bam_backend": "mixed_bam_numpy_m6",
        "survived": True,
        "fell_at_s": None,
        "has_nan": False,
        "steps": 200,
        "duration_s": 4.0,
        "max_tilt_deg": 22.0,
        "peak_abs_az_mps2": 12.0,
        "rms_abs_az_mps2": 3.0,
        "servo_floor_contacts": 0,
        "servo_contact_geoms": [],
        "self_collision_steps": 0,
        "mean_action_rate_l2": 0.08,
        "max_action_rate_l2": 0.4,
        "peak_torque_nm": 0.65,
        "peak_supply_current_a": 1.4,
        "peak_mg_supply_current_a": 0.95,
        "mean_vx": 0.0,
        "mean_vy": 0.0,
        "mean_wz": 4.5,  # high angular speed MUST NOT trigger rejection on a 25 cm biped!
        "vx_rmse": 0.0,
        "wz_rmse": 0.0,
        "displacement_xy_m": 0.01,
        "final_trunk_z": 0.116,
        "min_mouth_z": 0.15,
        "max_trunk_pitch_rad": 0.35,
        "min_trunk_pitch_rad": 0.0,
        "max_abs_trunk_roll_rad": 0.05,
        "mean_head_roll_rad": 0.2,
        "max_abs_head_yaw_rad": 0.5,
        "both_feet_contact_frac": 0.98,
        "policy_switches": 0,
        "segments": [],
    }
    base.update(overrides)
    return RolloutTelemetry(**base)


def test_schema_accepts_8_seeds_and_rejects_code_and_positive_penalties():
    seeds = built_in_seed_specs()
    assert len(seeds) == 8
    assert len({s.name for s in seeds}) == 8

    mut = mutate_trick_spec(seeds[0], name="curious-tilt-v2", seed=42)
    assert mut.name == "curious-tilt-v2"
    assert mut.sha256() != seeds[0].sha256()

    # mutate_trick_spec validates weight_jitter >= 0 and preserves 0.0 reward weights.
    with pytest.raises(ValueError, match="weight_jitter"):
        mutate_trick_spec(seeds[0], name="bad-jitter", seed=1, weight_jitter=-0.1)
    with pytest.raises(ValueError, match="weight_jitter"):
        mutate_trick_spec(seeds[0], name="nan-jitter", seed=1, weight_jitter=float("nan"))
    zero_raw = seeds[0].to_dict()
    zero_raw["reward_weights"]["upright"] = 0.0
    zero_spec = parse_trick_spec(zero_raw)
    zero_mut = mutate_trick_spec(zero_spec, name="zero-kept", seed=7)
    assert zero_mut.reward_weights["upright"] == 0.0

    base = seeds[0].to_dict()

    # Arbitrary code / unknown key rejected.
    bad_code = copy.deepcopy(base)
    bad_code["python_code"] = "__import__('os').system('echo pwned')"
    with pytest.raises(TrickSpecError, match="Forbidden/unknown"):
        parse_trick_spec(bad_code)

    # Trailing newline in name rejected by NAME_RE.fullmatch.
    assert NAME_RE.fullmatch("curious-tilt\n") is None
    for bad_name in ("curious-tilt\n", "../escape", "A-bad", "a", "a" * 49):
        bad_n = copy.deepcopy(base)
        bad_n["name"] = bad_name
        with pytest.raises(TrickSpecError, match="Invalid trick name"):
            parse_trick_spec(bad_n)

    # Bool / float schema_version rejected.
    for bad_ver in (True, 1.0, "1", 2):
        bad_v = copy.deepcopy(base)
        bad_v["schema_version"] = bad_ver
        with pytest.raises(TrickSpecError, match="schema_version"):
            parse_trick_spec(bad_v)

    # Huge int OverflowError converted to TrickSpecError.
    bad_ovf = copy.deepcopy(base)
    bad_ovf["unwind_s"] = 10**400
    with pytest.raises(TrickSpecError, match="overflows"):
        parse_trick_spec(bad_ovf)
    bad_pen_ovf = copy.deepcopy(base)
    bad_pen_ovf["penalty_weights"]["action_rate_l2"] = -(10**400)
    with pytest.raises(TrickSpecError, match="overflows"):
        parse_trick_spec(bad_pen_ovf)

    # Positive penalty weight (double-negation reward hacking) rejected.
    bad_pen = copy.deepcopy(base)
    bad_pen["penalty_weights"]["action_rate_l2"] = 0.5
    with pytest.raises(TrickSpecError, match="<= 0.0"):
        parse_trick_spec(bad_pen)

    # Missing mandatory safety penalty rejected.
    missing_pen = copy.deepcopy(base)
    del missing_pen["penalty_weights"]["self_collisions"]
    with pytest.raises(TrickSpecError, match="Mandatory safety penalty"):
        parse_trick_spec(missing_pen)

    # Unknown primitive rejected.
    bad_prim = copy.deepcopy(base)
    bad_prim["reward_weights"]["eval_arbitrary"] = 1.0
    with pytest.raises(TrickSpecError, match="Unknown reward primitive"):
        parse_trick_spec(bad_prim)

    # Mouth joint delta rejected (mouth is robot-owned).
    bad_mouth = copy.deepcopy(base)
    bad_mouth["targets"]["joint_deltas"]["mouth"] = 0.3
    with pytest.raises(TrickSpecError, match="robot-owned"):
        parse_trick_spec(bad_mouth)

    # Out-of-bounds joint delta and NaN rejected.
    bad_oob = copy.deepcopy(base)
    bad_oob["targets"]["joint_deltas"]["head_roll"] = 2.0
    with pytest.raises(TrickSpecError, match="outside allowed range"):
        parse_trick_spec(bad_oob)

    bad_nan = copy.deepcopy(base)
    bad_nan["reward_weights"]["head_pose_target"] = float("nan")
    with pytest.raises(TrickSpecError, match="outside allowed range"):
        parse_trick_spec(bad_nan)


def _dummy_segment(label: str = "Hold", **overrides: Any) -> SegmentSummary:
    base: dict[str, Any] = {
        "label": label,
        "policy": "default",
        "duration_s": 2.0,
        "steps": 100,
        "mean_vx": 0.0,
        "mean_vy": 0.0,
        "mean_wz": 0.0,
        "target_twist": (1.0, 0.0, 0.0),
        "mean_trunk_pitch_rad": 0.0,
        "max_trunk_pitch_rad": 0.05,
        "mean_trunk_roll_rad": 0.0,
        "mean_trunk_z": 0.117,
        "min_mouth_z": 0.20,
        "mean_head_roll_rad": L.HOME_POSE_BY_NAME["head_roll"],
        "mean_head_yaw_rad": L.HOME_POSE_BY_NAME["head_yaw"],
        "mean_neck_pitch_rad": L.HOME_POSE_BY_NAME["neck_pitch"],
        "mean_head_pitch_rad": L.HOME_POSE_BY_NAME["head_pitch"],
        "both_feet_contact_frac": 1.0,
        "mean_left_foot_z": 0.0,
        "mean_right_foot_z": 0.0,
        "max_foot_z": 0.0,
    }
    base.update(overrides)
    return SegmentSummary(**base)


def test_gemini_proposer_and_scorer_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # N8: GeminiTrickProposer validates name BEFORE importing google.genai.
    monkeypatch.setitem(sys.modules, "google.genai", None)
    for bad_name in ("../escape", "test-bow\n", "Bad"):
        with pytest.raises(TrickSpecError, match="Invalid trick name"):
            GeminiTrickProposer(api_key="k").propose("bow", name=bad_name)

    for bad_text in ("not-json", "[1, 2, 3]"):
        st = _install_fake_genai(monkeypatch, bad_text)
        with pytest.raises(TrickSpecError):
            GeminiTrickProposer(api_key="k").propose("bow", name="test-bow")
        assert st["closed"] is True

    seeds = {s.name: s for s in built_in_seed_specs()}
    owl = seeds["owl-look"]
    assert owl.targets.head_std == 0.75

    # Survived-rollout KinematicRubricScorer distinguishes missed vs achieved owl-look head_yaw=2.05.
    stand = _dummy_segment("Stand", target_twist=(0.0, 0.0, 0.0))
    unwind = _dummy_segment("Unwind", target_twist=(0.0, 0.0, 0.0))
    hold_hit = _dummy_segment(
        "Hold",
        mean_head_pitch_rad=L.HOME_POSE_BY_NAME["head_pitch"] - 0.05,
        mean_head_yaw_rad=L.HOME_POSE_BY_NAME["head_yaw"] + 2.05,
        mean_head_roll_rad=L.HOME_POSE_BY_NAME["head_roll"] - 0.12,
    )
    hold_miss = _dummy_segment(
        "Hold",
        mean_head_pitch_rad=L.HOME_POSE_BY_NAME["head_pitch"] - 0.05,
        mean_head_yaw_rad=L.HOME_POSE_BY_NAME["head_yaw"],
        mean_head_roll_rad=L.HOME_POSE_BY_NAME["head_roll"] - 0.12,
    )
    tel_hit = _dummy_telemetry(segments=[stand, hold_hit, unwind])
    tel_miss = _dummy_telemetry(segments=[stand, hold_miss, unwind])
    rubric = KinematicRubricScorer()
    sc_hit = rubric.score(owl, tel_hit, evaluate_telemetry_safety(tel_hit))
    sc_miss = rubric.score(owl, tel_miss, evaluate_telemetry_safety(tel_miss))
    assert sc_hit.score_0_100 - sc_miss.score_0_100 > 15.0

    # S4: NaN segment field or NaN/negative mean_action_rate_l2 returns 0.0 (not 100.0).
    for bad_tel in (
        _dummy_telemetry(segments=[stand, _dummy_segment("Hold", mean_head_yaw_rad=float("nan")), unwind]),
        _dummy_telemetry(segments=[stand, hold_hit, _dummy_segment("Unwind", both_feet_contact_frac=float("nan"))]),
        _dummy_telemetry(mean_action_rate_l2=float("nan"), segments=[stand, hold_hit, unwind]),
        _dummy_telemetry(mean_action_rate_l2=-0.5, segments=[stand, hold_hit, unwind]),
    ):
        sc_bad = rubric.score(owl, bad_tel, evaluate_telemetry_safety(bad_tel))
        assert sc_bad.score_0_100 == 0.0 and sc_bad.breakdown == {"non_finite": 0.0}

    spec = seeds["curious-tilt"]
    tel = _dummy_telemetry(survived=True, segments=[])
    verdict = evaluate_telemetry_safety(tel)

    # KinematicRubricScorer raises on empty segments when survived=True.
    with pytest.raises(ValueError, match="segments"):
        rubric.score(spec, tel, verdict)

    # GeminiVLMScorer validates media_path BEFORE importing google.genai.
    monkeypatch.setitem(sys.modules, "google.genai", None)
    with pytest.raises(FileNotFoundError):
        GeminiVLMScorer(api_key="k").score(spec, tel, verdict, video_path=tmp_path / "missing.mp4")

    sheet = tmp_path / "sheet.png"
    sheet.write_bytes(b"\x89PNG\r\n\x1a\n")
    for bad_resp in (
        "[]",
        '{"score_0_100": true}',
        '{"score_0_100": NaN}',
        '{"score_0_100": "90"}',
        '{"score_0_100": 80, "stability": true}',
        '{"score_0_100": 80, "unwind": NaN}',
        "{bad",
    ):
        st = _install_fake_genai(monkeypatch, bad_resp)
        with pytest.raises(ValueError):
            GeminiVLMScorer(api_key="k").score(spec, tel, verdict, contact_sheet_path=sheet)
        assert st["closed"] is True

    # GeminiVLMScorer happy path (clamps > 100 and closes client).
    st_ok = _install_fake_genai(
        monkeypatch,
        '{"score_0_100": 105.5, "expressiveness": 30, "stability": 35, "unwind": 20, "rationale": "Crisp"}',
    )
    sc_vlm = GeminiVLMScorer(api_key="k").score(spec, tel, verdict, contact_sheet_path=sheet)
    assert sc_vlm.score_0_100 == 100.0
    assert sc_vlm.breakdown == {"expressiveness": 30.0, "stability": 35.0, "unwind": 20.0}
    assert sc_vlm.rationale == "Crisp"
    assert st_ok["closed"] is True


def test_safety_filter_rejects_servo_hits_az_nan_and_positive_penalty_logs():
    # Clean rollout passes even with 4.5 rad/s yaw rate.
    ok = evaluate_telemetry_safety(_dummy_telemetry(), logged_metrics={"penalty/action_rate_l2": -0.02})
    assert ok.passed and ok.reasons == []

    # Servo housing floor contact rejected.
    v_servo = evaluate_telemetry_safety(
        _dummy_telemetry(servo_floor_contacts=2, servo_contact_geoms=["leg_left_0_servo_collision"])
    )
    assert not v_servo.passed and any("servo_floor_contacts" in r for r in v_servo.reasons)

    # High |a_z| impact rejected.
    v_az = evaluate_telemetry_safety(
        _dummy_telemetry(peak_abs_az_mps2=120.0),
        thresholds=SafetyThresholds(max_peak_abs_az_mps2=80.0),
    )
    assert not v_az.passed and any("peak_abs_az" in r for r in v_az.reasons)

    # Every float threshold rejects NaN, +inf, and over-limit values.
    over_cases = (
        ("peak_abs_az_mps2", "peak_abs_az", 81.0),
        ("rms_abs_az_mps2", "rms_abs_az", 19.0),
        ("mean_action_rate_l2", "mean_action_rate_l2", 2.0),
        ("peak_torque_nm", "peak_torque_nm", 1.5),
        ("peak_mg_supply_current_a", "peak_mg_supply_current_a", 1.2),
        ("peak_supply_current_a", "peak_supply_current_a", 4.0),
    )
    for field_name, label, over_val in over_cases:
        for bad_val in (float("nan"), float("inf"), over_val):
            v = evaluate_telemetry_safety(_dummy_telemetry(**{field_name: bad_val}))
            assert not v.passed and any(label in r for r in v.reasons), (field_name, bad_val)

    # Positive / non-finite logged penalty rejected.
    for bad_pen in (0.05, float("nan")):
        v_pen = evaluate_telemetry_safety(
            _dummy_telemetry(), logged_metrics={"penalty/foot_slip": bad_pen}
        )
        assert not v_pen.passed and any("positive_penalty_terms" in r for r in v_pen.reasons)


def test_mandatory_human_approval_gate_traversal_and_tamper_checks(tmp_path: Path):
    spec = built_in_seed_specs()[0]
    torch.manual_seed(0)
    actor = Actor(65, 15, hidden_sizes=(16, 16))
    onnx_p, man_p = export_policy_bundle(
        actor, torch.zeros(65), torch.ones(65),
        ExportConfig(obs_dim=65, action_dim=15, layout="mouth-v1", name=spec.name, slot=None, unwind_s=1.2),
        tmp_path / "cand",
    )
    # Place a stray .pt file in candidate dir to ensure it is never promoted.
    stray_pt = tmp_path / "cand" / "ckpt.pt"
    stray_pt.write_bytes(b"secret")
    gif_p = tmp_path / "cand" / "preview.gif"
    gif_p.write_bytes(b"GIF89a")

    # Invalid spec or mismatched spec_sha256 rejected by write_candidate_report.
    with pytest.raises(ApprovalError, match="SHA-256"):
        write_candidate_report(
            tmp_path / "bad_sha",
            candidate_id=spec.name,
            spec_dict=spec.to_dict(),
            spec_sha256="0" * 64,
            onnx_path=onnx_p,
            manifest_path=man_p,
            safety={"passed": True, "reasons": []},
            score={},
            telemetry={},
        )

    # Truthy non-bool safety.passed is treated as rejected_safety.
    rp_truthy = write_candidate_report(
        tmp_path / "truthy",
        candidate_id=spec.name,
        spec_dict=spec.to_dict(),
        spec_sha256=spec.sha256(),
        onnx_path=onnx_p,
        manifest_path=man_p,
        safety={"passed": 1, "reasons": []},
        score={},
        telemetry={},
    )
    assert json.loads(rp_truthy.read_text())["status"] == "rejected_safety"
    with pytest.raises(ApprovalError, match="failed safety gate"):
        approve_candidate(rp_truthy, reviewer="alice", watched_video=True)

    rp = write_candidate_report(
        tmp_path / "cand",
        candidate_id=spec.name,
        spec_dict=spec.to_dict(),
        spec_sha256=spec.sha256(),
        onnx_path=onnx_p,
        manifest_path=man_p,
        safety={"passed": True, "reasons": []},
        score={"scorer": "kinematic_rubric", "score_0_100": 88.0},
        telemetry={"survived": True},
        preview_gif=str(gif_p),
    )
    assert Path(json.loads(rp.read_text())["artifacts"]["preview_gif"]) == gif_p.resolve()

    # Cannot promote before human approval.
    with pytest.raises(ApprovalError, match="pending_human_review"):
        promote_candidate(rp, tmp_path / "bank")

    # Cannot approve without watched_video=True or valid non-empty string reviewer.
    with pytest.raises(ApprovalError, match="watched_video"):
        approve_candidate(rp, reviewer="alice", watched_video=False)
    with pytest.raises(ApprovalError, match="reviewer"):
        approve_candidate(rp, reviewer="  ", watched_video=True)
    with pytest.raises(ApprovalError, match="reviewer"):
        approve_candidate(rp, reviewer=123, watched_video=True)  # type: ignore[arg-type]

    # Approve and promote cleanly (no .pt copied).
    approve_candidate(rp, reviewer="alice", watched_video=True, notes="Looks smooth and balanced")
    # Re-approving an already-approved report is rejected (must be pending_human_review).
    with pytest.raises(ApprovalError, match="pending_human_review"):
        approve_candidate(rp, reviewer="bob", watched_video=True)

    bank = tmp_path / "bank"
    dst = promote_candidate(rp, bank)
    assert (dst / "policy.onnx").is_file()
    assert (dst / "manifest.json").is_file()
    assert (dst / "preview.gif").is_file()
    assert (dst / "approval.json").is_file()
    assert list(dst.glob("*.pt")) == []

    # Re-promoting atomically replaces existing dst (removes stale file inside dst).
    (dst / "stale.pt").write_bytes(b"old")
    promote_candidate(rp, bank)
    assert not (dst / "stale.pt").exists()

    # B5: Path traversal in spec.name is blocked.
    for evil_name in ("../escape", "curious-tilt\n", "../../tmp/pwn"):
        evil_rp = tmp_path / "evil_report.json"
        data = json.loads(rp.read_text())
        data["spec"]["name"] = evil_name
        evil_rp.write_text(json.dumps(data))
        with pytest.raises(ApprovalError, match="Invalid trick name"):
            promote_candidate(evil_rp, bank)
    assert not (tmp_path / "escape").exists()

    # B5: Symlink destination inside skill_bank_dir is blocked.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.pt").write_bytes(b"keep")
    sym_bank = tmp_path / "sym_bank"
    sym_bank.mkdir()
    (sym_bank / spec.name).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ApprovalError, match="outside skill bank"):
        promote_candidate(rp, sym_bank)
    assert (outside / "keep.pt").read_bytes() == b"keep"

    # B5: Wrong suffix (.pt) and symlink artifact rejected.
    bad_media_rp = tmp_path / "bad_media.json"
    data = json.loads(rp.read_text())
    data["artifacts"]["replay_mp4"] = str(stray_pt)
    bad_media_rp.write_text(json.dumps(data))
    with pytest.raises(ApprovalError, match="suffix"):
        promote_candidate(bad_media_rp, tmp_path / "bank_media")

    sym_onnx = tmp_path / "link.onnx"
    sym_onnx.symlink_to(onnx_p)
    data = json.loads(rp.read_text())
    data["artifacts"]["onnx"] = str(sym_onnx)
    bad_media_rp.write_text(json.dumps(data))
    with pytest.raises(ApprovalError, match="symlink"):
        promote_candidate(bad_media_rp, tmp_path / "bank_sym")

    # Tampering with manifest.json after approval blocks promotion.
    orig_man = Path(man_p).read_bytes()
    Path(man_p).write_bytes(orig_man + b" ")
    with pytest.raises(ApprovalError, match="manifest.json SHA-256"):
        promote_candidate(rp, tmp_path / "bank_man")
    Path(man_p).write_bytes(orig_man)

    # Tampering with policy.onnx before approval blocks approve_candidate; after blocks promote.
    rp_pre = write_candidate_report(
        tmp_path / "pre",
        candidate_id=spec.name,
        spec_dict=spec.to_dict(),
        spec_sha256=spec.sha256(),
        onnx_path=onnx_p,
        manifest_path=man_p,
        safety={"passed": True, "reasons": []},
        score={},
        telemetry={},
    )
    Path(onnx_p).write_bytes(Path(onnx_p).read_bytes() + b"\x00")
    with pytest.raises(ApprovalError, match="SHA-256"):
        approve_candidate(rp_pre, reviewer="alice", watched_video=True)
    with pytest.raises(ApprovalError, match="SHA-256"):
        promote_candidate(rp, tmp_path / "bank2")

    # Rejected candidate cannot be approved.
    reject_candidate(rp_pre, reviewer="alice", reason="wobbly")
    with pytest.raises(ApprovalError, match="pending_human_review"):
        approve_candidate(rp_pre, reviewer="alice", watched_video=True)

    # Safety-failed candidate cannot be approved even with watched_video=True.
    rp_fail = write_candidate_report(
        tmp_path / "fail",
        candidate_id="bad",
        spec_dict=spec.to_dict(),
        spec_sha256=spec.sha256(),
        onnx_path=onnx_p,
        manifest_path=man_p,
        safety={"passed": False, "reasons": ["servo_floor_contacts=1"]},
        score={"scorer": "kinematic_rubric", "score_0_100": 0.0},
        telemetry={"survived": False},
    )
    with pytest.raises(ApprovalError, match="failed safety gate"):
        approve_candidate(rp_fail, reviewer="alice", watched_video=True)

    # Additional negative branches: FIFO (non-regular, must not block via O_NONBLOCK),
    # non-dict report, symlink skill_bank_dir, non-dir dst, approval spec_sha256 mismatch,
    # bad reviewer / truthy safety.passed on promote, and manifest tamper before approve.
    if hasattr(os, "mkfifo"):
        fifo_p = tmp_path / "pipe.onnx"
        os.mkfifo(fifo_p)
        with pytest.raises(ApprovalError, match="not a regular file"):
            write_candidate_report(
                tmp_path / "fifo_cand",
                candidate_id=spec.name,
                spec_dict=spec.to_dict(),
                spec_sha256=spec.sha256(),
                onnx_path=fifo_p,
                manifest_path=man_p,
                safety={"passed": True, "reasons": []},
                score={},
                telemetry={},
            )

    bad_json_rp = tmp_path / "list_report.json"
    bad_json_rp.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ApprovalError, match="JSON object"):
        promote_candidate(bad_json_rp, tmp_path / "bank_x")

    rp_ok2 = write_candidate_report(
        tmp_path / "ok2",
        candidate_id=spec.name,
        spec_dict=spec.to_dict(),
        spec_sha256=spec.sha256(),
        onnx_path=onnx_p,
        manifest_path=man_p,
        safety={"passed": True, "reasons": []},
        score={},
        telemetry={},
    )
    Path(man_p).write_bytes(orig_man + b"\n")
    with pytest.raises(ApprovalError, match="manifest.json SHA-256"):
        approve_candidate(rp_ok2, reviewer="alice", watched_video=True)
    Path(man_p).write_bytes(orig_man)
    approve_candidate(rp_ok2, reviewer="alice", watched_video=True)

    bank_link = tmp_path / "bank_link"
    bank_link.symlink_to(bank, target_is_directory=True)
    with pytest.raises(ApprovalError, match="symlink skill_bank_dir"):
        promote_candidate(rp_ok2, bank_link)

    file_bank = tmp_path / "file_bank"
    file_bank.mkdir()
    (file_bank / spec.name).write_text("not a dir", encoding="utf-8")
    with pytest.raises(ApprovalError, match="non-directory"):
        promote_candidate(rp_ok2, file_bank)

    for mutate, pat in (
        (lambda d: d["approval"].__setitem__("spec_sha256", "f" * 64), "TrickSpec SHA-256"),
        (lambda d: d["approval"].__setitem__("reviewer", "   "), "human approval"),
        (lambda d: d["safety"].__setitem__("passed", 1), "safety gate"),
    ):
        d = json.loads(rp_ok2.read_text(encoding="utf-8"))
        mutate(d)
        tmp_rp = tmp_path / "mut_rp.json"
        tmp_rp.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ApprovalError, match=pat):
            promote_candidate(tmp_rp, tmp_path / "bank_mut")


def test_runner_validation_guards_env_stripping_and_sigkill_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    spec = built_in_seed_specs()[0]

    # _extract_train_result requires a JSON dict.
    assert _extract_train_result("TRAIN_RESULT_JSON=[1, 2]\n") is None
    assert _extract_train_result('TRAIN_RESULT_JSON="ok"\n') is None
    assert _extract_train_result('TRAIN_RESULT_JSON={"final_mean_reward": 1.5}\n') == {
        "final_mean_reward": 1.5
    }

    # Up-front validation errors.
    with pytest.raises(ValueError, match="num_cores"):
        run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu", num_cores=0)
    with pytest.raises(ValueError, match="device"):
        run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="gpu")
    for bad_to in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_s"):
            run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu", timeout_s=bad_to)
    for bad_st in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="stagger_s"):
            run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu", stagger_s=bad_st)
    with pytest.raises(ValueError, match="duplicates"):
        run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu", core_ids=[0, 0])
    with pytest.raises(ValueError, match="Duplicate TrickSpec"):
        run_parallel_sweep([spec, spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu")
    bad_spec = TrickSpec(name="../bad", prompt="", description="")
    with pytest.raises(TrickSpecError):
        run_parallel_sweep([spec, bad_spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="cpu")

    # Coordinator torch/jax guard fires when device="tpu" (both are imported in this test module).
    with pytest.raises(RuntimeError, match="already imported"):
        run_parallel_sweep([spec], work_dir=tmp_path / "w", export_root=str(tmp_path / "e"), device="tpu")

    # Fresh subprocess import check: importing runner does NOT import torch or jax.
    imp = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, microduck_tpu.factory.runner; "
                "assert 'torch' not in sys.modules and 'jax' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert imp.returncode == 0, imp.stderr

    # Child env strips distributed/libtpu vars.
    env_dump = tmp_path / "env_dump.py"
    env_dump.write_text(
        "import json, os\n"
        "keys = ['TORCH_TPU_DEVICES_PER_HOST','MASTER_ADDR','MASTER_PORT','WORLD_SIZE','RANK','LOCAL_RANK','ALLOW_MULTIPLE_LIBTPU_LOAD']\n"
        "print('TRAIN_RESULT_JSON=' + json.dumps({k: (k in os.environ) for k in keys}), flush=True)\n"
    )
    for k in runner_mod._STRIPPED_ENV_VARS:
        monkeypatch.setenv(k, "1")
    res_env = run_parallel_sweep(
        [spec],
        work_dir=tmp_path / "w_env",
        export_root=str(tmp_path / "e_env"),
        device="cpu",
        num_cores=1,
        train_script=env_dump,
        python_exe=sys.executable,
        stagger_s=0.0,
    )
    assert res_env[0].returncode == 0
    assert res_env[0].train_result is not None and not any(res_env[0].train_result.values())

    # SIG_IGN on SIGTERM escalates to SIGKILL and finishes promptly.
    monkeypatch.setattr(runner_mod, "_TERM_GRACE_S", 0.3)
    sleeper = tmp_path / "ignore_sigterm.py"
    sleeper.write_text(
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    results = run_parallel_sweep(
        [spec],
        work_dir=tmp_path / "work",
        export_root=str(tmp_path / "exp"),
        device="cpu",
        num_cores=1,
        timeout_s=0.5,
        train_script=sleeper,
        python_exe=sys.executable,
        stagger_s=0.0,
    )
    assert len(results) == 1
    assert results[0].timed_out is True
    assert results[0].returncode == -int(signal.SIGKILL)
    assert results[0].elapsed_s < 10.0

    # Popen raising closes the opened log file handle.
    opened: list[Any] = []
    real_open = open

    def _tracking_open(file, *args, **kwargs):
        fh = real_open(file, *args, **kwargs)
        if str(file).endswith(".log"):
            opened.append(fh)
        return fh

    def _boom_popen(*_a, **_kw):
        raise OSError("spawn failed")

    monkeypatch.setattr("builtins.open", _tracking_open)
    monkeypatch.setattr(subprocess, "Popen", _boom_popen)
    with pytest.raises(OSError, match="spawn failed"):
        run_parallel_sweep(
            [spec],
            work_dir=tmp_path / "w_fail",
            export_root=str(tmp_path / "e_fail"),
            device="cpu",
            num_cores=1,
            train_script=env_dump,
            stagger_s=0.0,
        )
    assert len(opened) == 1 and opened[0].closed


def test_runner_tpu_same_chip_exit_hold_barrier(tmp_path: Path):
    """Verify paired cores (0, 1) hold fast-finisher exit until sibling finishes, without false timeout."""
    worker = tmp_path / "fake_train.py"
    stamp_dir = tmp_path / "stamps"
    stamp_dir.mkdir()
    worker.write_text(
        "import atexit, json, os, time\n"
        "from pathlib import Path\n"
        "cid = os.environ['TPU_VISIBLE_DEVICES']\n"
        "assert os.environ['TORCH_TPU_TOPOLOGY'] == '1,1,1,1'\n"
        f"sd = Path({str(stamp_dir)!r})\n"
        "atexit.register(lambda: (sd / f'exit_{cid}').write_text(str(time.monotonic())))\n"
        "time.sleep(0.05 if cid == '0' else 0.9)\n"
        "(sd / f'done_{cid}').write_text(str(time.monotonic()))\n"
        "print('TRAIN_RESULT_JSON=' + json.dumps({'core': int(cid)}), flush=True)\n"
    )
    driver = f"""
import json, sys
from pathlib import Path
from microduck_tpu.factory.proposer import built_in_seed_specs
from microduck_tpu.factory.runner import run_parallel_sweep
specs = built_in_seed_specs()[:2]
res = run_parallel_sweep(
    specs,
    work_dir={str(tmp_path / 'work_pair')!r},
    export_root={str(tmp_path / 'exp_pair')!r},
    device='tpu',
    core_ids=[0, 1],
    hold_sibling_exit=True,
    timeout_s=2.0,
    stagger_s=1.5,
    train_script={str(worker)!r},
    python_exe=sys.executable,
)
print('OUT=' + json.dumps([r.to_dict() for r in res]))
"""
    proc = subprocess.run(
        [sys.executable, "-c", driver], capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("OUT="))
    rows = {r["core_id"]: r for r in json.loads(out_line[4:])}
    assert rows[0]["returncode"] == 0 and rows[0]["timed_out"] is False
    assert rows[1]["returncode"] == 0 and rows[1]["timed_out"] is False
    # Core 0's total elapsed exceeded timeout_s=2.0s while holding, yet was NOT marked timed_out.
    assert rows[0]["elapsed_s"] >= 2.0
    exit_0 = float((stamp_dir / "exit_0").read_text())
    done_1 = float((stamp_dir / "done_1").read_text())
    assert exit_0 >= done_1
    # Barrier temp directory cleaned up on exit.
    assert list((tmp_path / "work_pair").glob("barrier_*")) == []

    # Unpaired 1-per-chip core_ids=[0, 2] does NOT hold core 0 for core 2.
    stamp_dir2 = tmp_path / "stamps2"
    stamp_dir2.mkdir()
    worker2 = tmp_path / "fake_train2.py"
    worker2.write_text(worker.read_text().replace(str(stamp_dir), str(stamp_dir2)))
    driver2 = f"""
import json, sys
from microduck_tpu.factory.proposer import built_in_seed_specs
from microduck_tpu.factory.runner import run_parallel_sweep
specs = built_in_seed_specs()[:2]
res = run_parallel_sweep(
    specs,
    work_dir={str(tmp_path / 'work_unpaired')!r},
    export_root={str(tmp_path / 'exp_unpaired')!r},
    device='tpu',
    core_ids=[0, 2],
    hold_sibling_exit=True,
    timeout_s=5.0,
    stagger_s=0.0,
    train_script={str(worker2)!r},
    python_exe=sys.executable,
)
assert all(r.returncode == 0 and not r.timed_out for r in res)
"""
    proc2 = subprocess.run(
        [sys.executable, "-c", driver2], capture_output=True, text=True, check=False, timeout=30
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert float((stamp_dir2 / "exit_0").read_text()) < float((stamp_dir2 / "done_2").read_text())


def _run_tpu_sweep_subproc(
    *,
    work_dir: Path,
    export_root: Path,
    worker: Path,
    num_specs: int,
    timeout_s: float = 5.0,
) -> list[dict[str, Any]]:
    driver = f"""
import json, sys
from microduck_tpu.factory.proposer import built_in_seed_specs
from microduck_tpu.factory.runner import run_parallel_sweep
specs = built_in_seed_specs()[:{num_specs}]
res = run_parallel_sweep(
    specs,
    work_dir={str(work_dir)!r},
    export_root={str(export_root)!r},
    device='tpu',
    core_ids=[0, 1],
    hold_sibling_exit=True,
    timeout_s={timeout_s!r},
    stagger_s=0.0,
    train_script={str(worker)!r},
    python_exe=sys.executable,
)
print('OUT=' + json.dumps([r.to_dict() for r in res]))
"""
    proc = subprocess.run(
        [sys.executable, "-c", driver], capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out_line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("OUT="))
    return json.loads(out_line[4:])


def test_runner_barrier_reuse_crash_exception_and_timeout(tmp_path: Path):
    names = [s.name for s in built_in_seed_specs()[:3]]

    # 1. 3-spec reuse on [0, 1]: spec 2 starts only after both spec 0 and spec 1 exit.
    sd1 = tmp_path / "sd_reuse"
    sd1.mkdir()
    w1 = tmp_path / "w_reuse.py"
    w1.write_text(
        "import atexit, sys, time\n"
        "from pathlib import Path\n"
        "name = sys.argv[sys.argv.index('--export-name') + 1]\n"
        f"sd = Path({str(sd1)!r})\n"
        "(sd / f'start_{name}').write_text(str(time.monotonic()))\n"
        "atexit.register(lambda: (sd / f'exit_{name}').write_text(str(time.monotonic())))\n"
        f"time.sleep(0.05 if name != {names[1]!r} else 0.6)\n"
    )
    r1 = _run_tpu_sweep_subproc(
        work_dir=tmp_path / "w1", export_root=tmp_path / "e1", worker=w1, num_specs=3
    )
    assert len(r1) == 3 and all(r["returncode"] == 0 and not r["timed_out"] for r in r1)
    start_2 = float((sd1 / f"start_{names[2]}").read_text())
    assert start_2 >= float((sd1 / f"exit_{names[0]}").read_text())
    assert start_2 >= float((sd1 / f"exit_{names[1]}").read_text())
    assert list((tmp_path / "w1").glob("barrier_*")) == []

    # 2. Sibling os._exit(1): draining_chips prevents launching spec 2 until sibling exits.
    sd2 = tmp_path / "sd_crash"
    sd2.mkdir()
    w2 = tmp_path / "w_crash.py"
    w2.write_text(
        "import atexit, os, sys, time\n"
        "from pathlib import Path\n"
        "name = sys.argv[sys.argv.index('--export-name') + 1]\n"
        f"sd = Path({str(sd2)!r})\n"
        "(sd / f'start_{name}').write_text(str(time.monotonic()))\n"
        f"if name == {names[0]!r}:\n"
        "    time.sleep(0.05)\n"
        "    os._exit(1)\n"
        "atexit.register(lambda: (sd / f'exit_{name}').write_text(str(time.monotonic())))\n"
        f"time.sleep(0.9 if name == {names[1]!r} else 0.05)\n"
    )
    r2 = {
        r["candidate_id"]: r
        for r in _run_tpu_sweep_subproc(
            work_dir=tmp_path / "w2", export_root=tmp_path / "e2", worker=w2, num_specs=3
        )
    }
    assert r2[names[0]]["returncode"] == 1
    assert r2[names[1]]["returncode"] == 0 and r2[names[2]]["returncode"] == 0
    assert float((sd2 / f"start_{names[2]}").read_text()) >= float((sd2 / f"exit_{names[1]}").read_text())

    # 3. Sibling Python exception preserves rc=1 and still holds until sibling finishes.
    sd3 = tmp_path / "sd_exc"
    sd3.mkdir()
    w3 = tmp_path / "w_exc.py"
    w3.write_text(
        "import atexit, sys, time\n"
        "from pathlib import Path\n"
        "name = sys.argv[sys.argv.index('--export-name') + 1]\n"
        f"sd = Path({str(sd3)!r})\n"
        "atexit.register(lambda: (sd / f'exit_{name}').write_text(str(time.monotonic())))\n"
        f"if name == {names[0]!r}:\n"
        "    raise RuntimeError('kaboom')\n"
        "time.sleep(0.7)\n"
        "(sd / f'done_{name}').write_text(str(time.monotonic()))\n"
    )
    r3 = {
        r["candidate_id"]: r
        for r in _run_tpu_sweep_subproc(
            work_dir=tmp_path / "w3", export_root=tmp_path / "e3", worker=w3, num_specs=2
        )
    }
    assert r3[names[0]]["returncode"] == 1 and not r3[names[0]]["timed_out"]
    assert r3[names[1]]["returncode"] == 0 and not r3[names[1]]["timed_out"]
    assert float((sd3 / f"exit_{names[0]}").read_text()) >= float((sd3 / f"done_{names[1]}").read_text())

    # 4. Sibling timeout kills slow core and releases held fast core with rc=0, timed_out=False.
    w4 = tmp_path / "w_to.py"
    w4.write_text(
        "import sys, time\n"
        "name = sys.argv[sys.argv.index('--export-name') + 1]\n"
        f"time.sleep(0.05 if name == {names[0]!r} else 60.0)\n"
    )
    r4 = {
        r["candidate_id"]: r
        for r in _run_tpu_sweep_subproc(
            work_dir=tmp_path / "w4", export_root=tmp_path / "e4", worker=w4, num_specs=2, timeout_s=0.8
        )
    }
    assert r4[names[0]]["returncode"] == 0 and r4[names[0]]["timed_out"] is False
    assert r4[names[1]]["timed_out"] is True


def test_cli_validation_and_penalty_metrics_loader(tmp_path: Path):
    cli = _load_cli_module()

    with pytest.raises(SystemExit):
        cli.main(["sweep", "--export-root", str(tmp_path), "--specs-dir", "a", "--mutate-from", "b"])
    with pytest.raises(ValueError, match="--num-candidates"):
        cli.main(["sweep", "--export-root", str(tmp_path), "--device", "cpu", "--num-candidates", "0"])
    with pytest.raises(FileNotFoundError, match="--specs-dir"):
        cli.main(["sweep", "--export-root", str(tmp_path), "--device", "cpu", "--specs-dir", str(tmp_path / "nope")])
    empty_dir = tmp_path / "empty_specs"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="no \\*\\.json"):
        cli.main(["sweep", "--export-root", str(tmp_path), "--device", "cpu", "--specs-dir", str(empty_dir)])
    with pytest.raises(ValueError, match="--render"):
        cli.main(["evaluate", "--candidates-dir", str(tmp_path), "--scorer", "gemini"])

    assert cli._parse_core_ids("0, 2, 4, 6") == [0, 2, 4, 6]
    with pytest.raises(ValueError, match="--core-ids"):
        cli._parse_core_ids("0,,2")

    mp = tmp_path / "metrics.json"
    mp.write_text(json.dumps({"summary": {"penalty/a": -0.5}, "history": [{"penalty/a": 0.02, "loss": 1.0}]}))
    assert cli._load_penalty_metrics(mp) == {"penalty/a": 0.02}

    label, _ = cli._describe_sweep_grid(tmp_path, 4)
    assert label == "4-Candidate Sweep"
    (tmp_path / "sweep_summary.json").write_text(
        json.dumps({"device": "tpu", "results": [{"core_id": 0}, {"core_id": 2}]})
    )
    label_tpu, _ = cli._describe_sweep_grid(tmp_path, 2)
    assert label_tpu == "2-Candidate TPU Sweep (2×1)"


def test_declarative_trick_env_penalties_strictly_non_positive():
    try:
        resolve_assets_dir()
    except FileNotFoundError:
        pytest.skip("Run scripts/fetch_assets.py first")

    spec = built_in_seed_specs()[0]
    env = DeclarativeTrickEnv(trick_spec=spec, envs=1, collision_mode="primitive", nominal=True)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert state.obs["state"].shape == (65,)
    assert state.obs["privileged_state"].shape == (80,)
    action = jnp.full((15,), 0.25, dtype=jnp.float32)
    nxt = jax.jit(env.step)(state, action)
    py_metrics = {k: float(v) for k, v in nxt.metrics.items()}
    assert any(k.startswith("penalty/") for k in py_metrics)
    assert py_metrics["penalty/action_rate_l2"] < 0.0
    assert verify_penalty_signs(py_metrics) == []
    assert int(nxt.info["obs_step"]) == 1

    # Fallen candidate scores 0.0.
    scorer = KinematicRubricScorer()
    bad_tel = _dummy_telemetry(survived=False, fell_at_s=0.5)
    sc = scorer.score(spec, bad_tel, evaluate_telemetry_safety(bad_tel))
    assert sc.score_0_100 == 0.0


def test_marketplace_specs_new_primitives_env_and_scorer(tmp_path: Path):
    from microduck_tpu.factory.proposer import marketplace_seed_specs
    from microduck_tpu.factory.runner import run_parallel_sweep
    from microduck_tpu.factory.schema import save_trick_spec

    mkt = {s.name: s for s in marketplace_seed_specs()}
    assert set(mkt) == {"running", "happy-hop", "moonwalk", "squat", "one-legged-bow"}

    # Validate bounds, bool, and NaN rejection on new target fields.
    base = mkt["running"].to_dict()
    for field_name, bad_val in (
        ("target_vx_mps", 0.99),
        ("target_vx_mps", -0.99),
        ("target_vx_mps", True),
        ("target_vx_mps", float("nan")),
        ("air_time_min_s", 0.01),
        ("air_time_min_s", 0.50),
        ("air_time_min_s", False),
        ("hop_height_m", -0.01),
        ("hop_height_m", 0.10),
        ("hop_height_m", float("inf")),
    ):
        bad = json.loads(json.dumps(base))
        bad["targets"][field_name] = bad_val
        with pytest.raises(TrickSpecError, match=field_name):
            parse_trick_spec(bad)

    # export_every_iters validation AND positive forwarding on run_parallel_sweep & CLI.
    for bad_every in (-1, True, 1.5):
        with pytest.raises(ValueError, match="export_every_iters"):
            run_parallel_sweep(
                [mkt["squat"]],
                work_dir=tmp_path / "w",
                export_root=str(tmp_path / "e"),
                device="cpu",
                export_every_iters=bad_every,  # type: ignore[arg-type]
            )

    probe_script = tmp_path / "probe_train.py"
    argv_log = tmp_path / "probe_argv.json"
    probe_script.write_text(
        "import json, sys\n"
        f"open({str(argv_log)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    run_parallel_sweep(
        [mkt["squat"]],
        work_dir=tmp_path / "w_pos",
        export_root=str(tmp_path / "e_pos"),
        device="cpu",
        num_cores=1,
        export_every_iters=50,
        train_script=probe_script,
    )
    argv_pos = json.loads(argv_log.read_text(encoding="utf-8"))
    assert "--export-every-iters" in argv_pos
    assert argv_pos[argv_pos.index("--export-every-iters") + 1] == "50"

    run_parallel_sweep(
        [mkt["squat"]],
        work_dir=tmp_path / "w_zero",
        export_root=str(tmp_path / "e_zero"),
        device="cpu",
        num_cores=1,
        export_every_iters=0,
        train_script=probe_script,
    )
    argv_zero = json.loads(argv_log.read_text(encoding="utf-8"))
    assert "--export-every-iters" not in argv_zero

    # CLI sweep --export-every-iters wiring check.
    cli = _load_cli_module()
    captured: dict[str, Any] = {}

    def _fake_sweep(specs_in, **kw):
        captured["export_every_iters"] = kw["export_every_iters"]
        return []

    spec_dir = tmp_path / "cli_specs"
    spec_dir.mkdir()
    save_trick_spec(mkt["squat"], spec_dir / "squat.json")
    orig_sweep = cli.run_parallel_sweep
    cli.run_parallel_sweep = _fake_sweep
    try:
        cli.main(
            [
                "sweep",
                "--specs-dir",
                str(spec_dir),
                "--export-root",
                str(tmp_path / "cli_exp"),
                "--device",
                "cpu",
                "--export-every-iters",
                "50",
            ]
        )
    finally:
        cli.run_parallel_sweep = orig_sweep
    assert captured["export_every_iters"] == 50

    # KinematicRubricScorer sensitivity on linear_vx_target & periodic_hop_height + NaN/negative guards.
    rubric = KinematicRubricScorer()
    stand = _dummy_segment("Stand", target_twist=(0.0, 0.0, 0.0))
    unwind = _dummy_segment("Unwind", target_twist=(0.0, 0.0, 0.0))

    tel_run_hit = _dummy_telemetry(
        segments=[stand, _dummy_segment("Hold", mean_vx=mkt["running"].targets.target_vx_mps), unwind]
    )
    tel_run_miss = _dummy_telemetry(segments=[stand, _dummy_segment("Hold", mean_vx=0.0), unwind])
    sc_run_hit = rubric.score(mkt["running"], tel_run_hit, evaluate_telemetry_safety(tel_run_hit))
    sc_run_miss = rubric.score(mkt["running"], tel_run_miss, evaluate_telemetry_safety(tel_run_miss))
    assert sc_run_hit.score_0_100 - sc_run_miss.score_0_100 > 10.0

    tel_hop_hit = _dummy_telemetry(segments=[stand, _dummy_segment("Hold", max_foot_z=0.03), unwind])
    tel_hop_miss = _dummy_telemetry(segments=[stand, _dummy_segment("Hold", max_foot_z=0.0), unwind])
    tel_hop_neg = _dummy_telemetry(segments=[stand, _dummy_segment("Hold", max_foot_z=-0.05), unwind])
    tel_hop_nan = _dummy_telemetry(segments=[stand, _dummy_segment("Hold", max_foot_z=float("nan")), unwind])
    sc_hop_hit = rubric.score(mkt["happy-hop"], tel_hop_hit, evaluate_telemetry_safety(tel_hop_hit))
    sc_hop_miss = rubric.score(mkt["happy-hop"], tel_hop_miss, evaluate_telemetry_safety(tel_hop_miss))
    sc_hop_neg = rubric.score(mkt["happy-hop"], tel_hop_neg, evaluate_telemetry_safety(tel_hop_neg))
    sc_hop_nan = rubric.score(mkt["happy-hop"], tel_hop_nan, evaluate_telemetry_safety(tel_hop_nan))
    assert sc_hop_hit.score_0_100 - sc_hop_miss.score_0_100 > 15.0
    assert sc_hop_neg.score_0_100 == pytest.approx(sc_hop_miss.score_0_100)
    assert sc_hop_nan.score_0_100 == 0.0 and sc_hop_nan.breakdown == {"non_finite": 0.0}

    # Step DeclarativeTrickEnv on new dynamic primitives (running & happy-hop) if assets exist.
    try:
        resolve_assets_dir()
    except FileNotFoundError:
        return
    for name, prim in (("running", "linear_vx_target"), ("happy-hop", "periodic_hop_height")):
        sp = mkt[name]
        env = DeclarativeTrickEnv(trick_spec=sp, envs=1, collision_mode="primitive", nominal=True)
        st0 = jax.jit(env.reset)(jax.random.PRNGKey(0))
        st1 = jax.jit(env.step)(st0, jnp.zeros((15,), dtype=jnp.float32))
        py_m = {k: float(v) for k, v in st1.metrics.items()}
        assert verify_penalty_signs(py_m) == []
        w = sp.reward_weights[prim]
        assert 0.0 <= py_m[f"reward/{prim}"] <= w + 1e-5
        if "gait_air_time" in sp.reward_weights:
            assert 0.0 <= py_m["reward/gait_air_time"] <= sp.reward_weights["gait_air_time"] + 1e-5


def test_warm_start_actor_and_sweep_forwarding(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from microduck_tpu.config import PPOConfig
    from microduck_tpu.factory.proposer import marketplace_seed_specs
    from microduck_tpu.factory.schema import save_trick_spec
    from microduck_tpu.rl.networks import ActorCritic
    from microduck_tpu.rl.normalizer import RunningNormalizer
    from microduck_tpu.rl.ppo import PPOTrainer

    # 1. Build source trainer with distinct actor/critic/obs_norm/priv_norm weights.
    cfg = PPOConfig(init_noise_std=0.4)
    src_model = ActorCritic(8, 12, 4, hidden_sizes=(16, 8), init_noise_std=0.12)
    src_obs = RunningNormalizer(8)
    src_priv = RunningNormalizer(12)
    with torch.no_grad():
        for p in src_model.actor.layers.parameters():
            p.fill_(0.25)
        for p in src_model.critic.layers.parameters():
            p.fill_(0.75)
        src_obs.mean.fill_(1.5)
        src_obs.m2.fill_(4.0)
        src_obs.count.fill_(10.0)
        src_priv.mean.fill_(2.5)
        src_priv.count.fill_(10.0)
    src_trainer = PPOTrainer(src_model, src_obs, src_priv, cfg, device=torch.device("cpu"), compile_ppo=False)
    src_state = src_trainer.state_dict()

    # 2. Warm-start target trainer: actor layers + obs_norm copied; critic, priv_norm, optimizer stay fresh; std reset.
    dst_model = ActorCritic(8, 12, 4, hidden_sizes=(16, 8), init_noise_std=0.4)
    dst_obs = RunningNormalizer(8)
    dst_priv = RunningNormalizer(12)
    with torch.no_grad():
        for p in dst_model.critic.layers.parameters():
            p.fill_(-0.33)
    dst_trainer = PPOTrainer(dst_model, dst_obs, dst_priv, cfg, device=torch.device("cpu"), compile_ppo=False)
    dst_trainer.warm_start_actor_from_state_dict(src_state, reset_noise_std=0.35)

    for p in dst_model.actor.layers.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.25))
    assert torch.allclose(dst_model.actor.std, torch.full((4,), 0.35))
    assert torch.allclose(dst_obs.mean, torch.full((8,), 1.5))
    assert float(dst_obs.count.item()) == pytest.approx(10.0)
    # Critic & priv_norm must remain untouched.
    for p in dst_model.critic.layers.parameters():
        assert torch.allclose(p, torch.full_like(p, -0.33))
    assert torch.allclose(dst_priv.mean, torch.zeros(12))
    assert float(dst_priv.count.item()) == 0.0
    assert dst_trainer.optimizer.state == {}

    # 3. reset_noise_std=None falls back to ppo_cfg.init_noise_std.
    dst_trainer.warm_start_actor_from_state_dict(src_state)
    assert torch.allclose(dst_model.actor.std, torch.full((4,), cfg.init_noise_std))

    # 4. Negative branches fail fast AND atomically (no partial mutation of actor.layers).
    with pytest.raises(TypeError, match="trainer state dict"):
        dst_trainer.warm_start_actor_from_state_dict("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="model"):
        dst_trainer.warm_start_actor_from_state_dict({"model": {}, "obs_norm": None})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="bool"):
        dst_trainer.warm_start_actor_from_state_dict(src_state, reset_noise_std=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reset_noise_std"):
        dst_trainer.warm_start_actor_from_state_dict(src_state, reset_noise_std=0.0)

    bad_model = ActorCritic(10, 12, 4, hidden_sizes=(16, 8))
    bad_trainer = PPOTrainer(
        bad_model, RunningNormalizer(10), RunningNormalizer(12), cfg, device=torch.device("cpu"), compile_ppo=False
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        bad_trainer.warm_start_actor_from_state_dict(src_state)

    # Atomic rollback test: corrupted obs_norm (missing count / bad shape / NaN) must leave actor untouched!
    with torch.no_grad():
        for p in dst_model.actor.layers.parameters():
            p.fill_(0.99)
    bad_obs_missing_count = {
        "model": src_state["model"],
        "obs_norm": {"mean": src_state["obs_norm"]["mean"], "m2": src_state["obs_norm"]["m2"]},
    }
    with pytest.raises(ValueError, match="obs_norm keys"):
        dst_trainer.warm_start_actor_from_state_dict(bad_obs_missing_count)
    for p in dst_model.actor.layers.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.99))

    nan_obs = {
        "model": src_state["model"],
        "obs_norm": {
            "mean": torch.full((8,), float("nan")),
            "m2": src_state["obs_norm"]["m2"],
            "count": src_state["obs_norm"]["count"],
        },
    }
    with pytest.raises(ValueError, match="Non-finite"):
        dst_trainer.warm_start_actor_from_state_dict(nan_obs)
    for p in dst_model.actor.layers.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.99))

    # Missing actor layer key, non-finite actor weight, and obs_norm shape mismatch also fail atomically.
    missing_layer = {
        "model": {k: v for k, v in src_state["model"].items() if k != "actor.layers.0.weight"},
        "obs_norm": src_state["obs_norm"],
    }
    with pytest.raises(ValueError, match="layer keys"):
        dst_trainer.warm_start_actor_from_state_dict(missing_layer)
    nan_actor_model = dict(src_state["model"])
    nan_actor_model["actor.layers.0.weight"] = torch.full_like(
        src_state["model"]["actor.layers.0.weight"], float("nan")
    )
    with pytest.raises(ValueError, match="Non-finite"):
        dst_trainer.warm_start_actor_from_state_dict(
            {"model": nan_actor_model, "obs_norm": src_state["obs_norm"]}
        )
    bad_norm_shape = {
        "model": src_state["model"],
        "obs_norm": {
            "mean": torch.zeros(4),
            "m2": src_state["obs_norm"]["m2"],
            "count": src_state["obs_norm"]["count"],
        },
    }
    with pytest.raises(ValueError, match="obs_norm shape"):
        dst_trainer.warm_start_actor_from_state_dict(bad_norm_shape)
    for p in dst_model.actor.layers.parameters():
        assert torch.allclose(p, torch.full_like(p, 0.99))

    # 5. run_parallel_sweep & CLI sweep forwarding and validation.
    mkt = {s.name: s for s in marketplace_seed_specs()}
    with pytest.raises(TypeError, match="init_from_ckpt"):
        run_parallel_sweep(
            [mkt["running"]],
            work_dir=tmp_path / "w_bad0",
            export_root=str(tmp_path / "e_bad0"),
            device="cpu",
            init_from_ckpt=123,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="init_from_ckpt"):
        run_parallel_sweep(
            [mkt["running"]],
            work_dir=tmp_path / "w_bad1",
            export_root=str(tmp_path / "e_bad1"),
            device="cpu",
            init_from_ckpt="   ",
        )
    for bad_std in (0.0, -0.5, float("nan"), True):
        with pytest.raises(ValueError, match="init_noise_std"):
            run_parallel_sweep(
                [mkt["running"]],
                work_dir=tmp_path / "w_bad2",
                export_root=str(tmp_path / "e_bad2"),
                device="cpu",
                init_noise_std=bad_std,  # type: ignore[arg-type]
            )

    probe_script = tmp_path / "probe_ws.py"
    argv_log = tmp_path / "probe_ws_argv.json"
    probe_script.write_text(
        "import json, sys\n"
        f"open({str(argv_log)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    run_parallel_sweep(
        [mkt["running"]],
        work_dir=tmp_path / "w_ok",
        export_root=str(tmp_path / "e_ok"),
        device="cpu",
        num_cores=1,
        init_from_ckpt="gs://bucket/walk.pt",
        init_noise_std=0.35,
        train_script=probe_script,
    )
    argv_ws = json.loads(argv_log.read_text(encoding="utf-8"))
    assert argv_ws[argv_ws.index("--init-from-ckpt") + 1] == "gs://bucket/walk.pt"
    assert argv_ws[argv_ws.index("--init-noise-std") + 1] == "0.35"

    cli = _load_cli_module()
    captured: dict[str, Any] = {}

    def _fake_sweep(specs_in, **kw):
        captured["init_from_ckpt"] = kw["init_from_ckpt"]
        captured["init_noise_std"] = kw["init_noise_std"]
        return []

    spec_dir = tmp_path / "ws_specs"
    spec_dir.mkdir()
    save_trick_spec(mkt["running"], spec_dir / "running.json")
    orig_sweep = cli.run_parallel_sweep
    cli.run_parallel_sweep = _fake_sweep
    try:
        cli.main(
            [
                "sweep",
                "--specs-dir",
                str(spec_dir),
                "--export-root",
                str(tmp_path / "ws_exp"),
                "--device",
                "cpu",
                "--init-from-ckpt",
                "gs://bucket/walk.pt",
                "--init-noise-std",
                "0.35",
            ]
        )
    finally:
        cli.run_parallel_sweep = orig_sweep
    assert captured == {"init_from_ckpt": "gs://bucket/walk.pt", "init_noise_std": 0.35}

    # 6. Direct scripts/train.py --init-from-ckpt tests: whitespace guard, dim mismatch, happy path, resume precedence.
    from microduck_tpu.config import BridgeConfig, EnvConfig
    from microduck_tpu.rl.checkpoint import load_checkpoint, save_checkpoint

    train_spec = importlib.util.spec_from_file_location(
        "train_cli_mod", Path(__file__).resolve().parents[1] / "scripts" / "train.py"
    )
    assert train_spec is not None and train_spec.loader is not None
    train_mod = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(train_mod)

    with pytest.raises(ValueError, match="--init-from-ckpt"):
        train_mod.main(["--device", "cpu", "--init-from-ckpt", "   "])

    with pytest.raises(ValueError, match="init_noise_std"):
        PPOConfig(init_noise_std=float("nan"))
    with pytest.raises(ValueError, match="init_noise_std"):
        PPOConfig(std_min=float("nan"))
    with pytest.raises(ValueError, match="init_noise_std"):
        PPOConfig(init_noise_std=1e-6, std_min=1e-4)

    # Save a synthetic 65->15 checkpoint and a mismatched 61->14 checkpoint to exercise train.py directly.
    try:
        resolve_assets_dir()
    except FileNotFoundError:
        return

    trick_sp = save_trick_spec(mkt["running"], tmp_path / "run_spec.json")
    env_c = EnvConfig(task="declarative_trick", trick_spec_path=str(trick_sp), num_envs=2, episode_length=8)
    br_c = BridgeConfig(unroll_length=2)
    ppo_c = PPOConfig(init_noise_std=0.35, num_minibatches=2, updates_per_batch=1)

    bad_ckpt_dir = tmp_path / "bad_dim_ckpt"
    save_checkpoint(
        bad_ckpt_dir,
        trainer_state=src_state,
        global_step=10,
        iteration=1,
        curriculum_elapsed=5,
        env_cfg=env_c,
        bridge_cfg=br_c,
        ppo_cfg=ppo_c,
        obs_dim=61,
        priv_dim=76,
        action_dim=14,
    )
    with pytest.raises(ValueError, match="obs_dim mismatch"):
        train_mod.main(
            [
                "--device",
                "cpu",
                "--task",
                "declarative_trick",
                "--trick-spec",
                str(trick_sp),
                "--num-envs",
                "2",
                "--episode-length",
                "8",
                "--unroll-length",
                "2",
                "--max-iters",
                "0",
                "--num-minibatches",
                "2",
                "--updates-per-batch",
                "1",
                "--resume",
                "none",
                "--init-from-ckpt",
                str(bad_ckpt_dir),
                "--no-compile",
            ]
        )

    # Valid 65->15 warm-start checkpoint -> max_iters=0 exercises load + warm_started_from + resume precedence cleanly.
    ok_model = ActorCritic(65, 80, 15, hidden_sizes=ppo_c.hidden_sizes, init_noise_std=0.15)
    ok_obs = RunningNormalizer(65)
    ok_priv = RunningNormalizer(80)
    with torch.no_grad():
        for p in ok_model.actor.layers.parameters():
            p.fill_(0.02)
        ok_obs.mean.fill_(0.1)
        ok_obs.count.fill_(5.0)
    ok_trainer = PPOTrainer(ok_model, ok_obs, ok_priv, ppo_c, device=torch.device("cpu"), compile_ppo=False)
    init_dir = tmp_path / "init_walk_ckpt"
    save_checkpoint(
        init_dir,
        trainer_state=ok_trainer.state_dict(),
        global_step=1000,
        iteration=10,
        curriculum_elapsed=500,
        env_cfg=env_c,
        bridge_cfg=br_c,
        ppo_cfg=ppo_c,
        obs_dim=65,
        priv_dim=80,
        action_dim=15,
    )
    run_ckpt_dir = tmp_path / "ws_run_ckpt"
    res_ws = train_mod.main(
        [
            "--device",
            "cpu",
            "--task",
            "declarative_trick",
            "--trick-spec",
            str(trick_sp),
            "--num-envs",
            "2",
            "--episode-length",
            "8",
            "--unroll-length",
            "2",
            "--max-iters",
            "0",
            "--num-minibatches",
            "2",
            "--updates-per-batch",
            "1",
            "--checkpoint-dir",
            str(run_ckpt_dir),
            "--resume",
            "auto",
            "--init-from-ckpt",
            str(init_dir),
            "--init-noise-std",
            "0.35",
            "--no-compile",
        ]
    )
    assert res_ws["warm_started_from"] == str(init_dir)
    assert res_ws["resumed_from"] is None
    assert res_ws["iterations"] == 0
    # Verify warm-start actually loaded actor + obs_norm and reset actor.std while leaving priv_norm fresh.
    assert res_ws["last_checkpoint"]
    saved_ws, _ = load_checkpoint(res_ws["last_checkpoint"])
    saved_tr = saved_ws["trainer"]
    assert torch.allclose(
        saved_tr["model"]["actor.layers.0.weight"],
        torch.full_like(saved_tr["model"]["actor.layers.0.weight"], 0.02),
    )
    assert torch.allclose(saved_tr["model"]["actor.std"], torch.full((15,), 0.35))
    assert torch.allclose(saved_tr["obs_norm"]["mean"], torch.full((65,), 0.1))
    assert float(saved_tr["priv_norm"]["count"].item()) == 0.0

    # Matching obs_dim=65 with mismatched action_dim=14 fails fast.
    bad_act_dir = tmp_path / "bad_act_ckpt"
    save_checkpoint(
        bad_act_dir,
        trainer_state=ok_trainer.state_dict(),
        global_step=10,
        iteration=1,
        curriculum_elapsed=5,
        env_cfg=env_c,
        bridge_cfg=br_c,
        ppo_cfg=ppo_c,
        obs_dim=65,
        priv_dim=80,
        action_dim=14,
    )
    with pytest.raises(ValueError, match="action_dim mismatch"):
        train_mod.main(
            [
                "--device",
                "cpu",
                "--task",
                "declarative_trick",
                "--trick-spec",
                str(trick_sp),
                "--num-envs",
                "2",
                "--episode-length",
                "8",
                "--unroll-length",
                "2",
                "--max-iters",
                "0",
                "--num-minibatches",
                "2",
                "--updates-per-batch",
                "1",
                "--resume",
                "none",
                "--init-from-ckpt",
                str(bad_act_dir),
                "--no-compile",
            ]
        )

    # Pre-existing checkpoint in --checkpoint-dir with --resume auto takes precedence over --init-from-ckpt.
    save_checkpoint(
        run_ckpt_dir,
        trainer_state=ok_trainer.state_dict(),
        global_step=400,
        iteration=4,
        curriculum_elapsed=200,
        env_cfg=env_c,
        bridge_cfg=br_c,
        ppo_cfg=ppo_c,
        obs_dim=65,
        priv_dim=80,
        action_dim=15,
    )
    res_resume = train_mod.main(
        [
            "--device",
            "cpu",
            "--task",
            "declarative_trick",
            "--trick-spec",
            str(trick_sp),
            "--num-envs",
            "2",
            "--episode-length",
            "8",
            "--unroll-length",
            "2",
            "--max-iters",
            "0",
            "--num-minibatches",
            "2",
            "--updates-per-batch",
            "1",
            "--checkpoint-dir",
            str(run_ckpt_dir),
            "--resume",
            "auto",
            "--init-from-ckpt",
            str(init_dir),
            "--init-noise-std",
            "0.35",
            "--no-compile",
        ]
    )
    assert res_resume["resumed_from"] is not None
    assert res_resume["warm_started_from"] is None
    assert res_resume["iterations"] == 4
