"""Unit tests for scripts/verify_parity.py gate evaluation and JSON sanitization (no torch/jax)."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_parity.py"


def _load_verify_parity():
    spec = importlib.util.spec_from_file_location("verify_parity", str(_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DEFAULT_GATES = {
    "max_actor_diff": 1e-5,
    "max_logprob_diff": 1e-4,
    "max_mjx_dq24": 1e-3,
    "max_mesh_vx_gap": 0.05,
    "max_mesh_wz_gap": 0.15,
    "max_mesh_pitch_gap": 0.05,
}


def _clean_report(mode: str = "walk") -> dict[str, Any]:
    ms_row: dict[str, Any] = {
        "survived": 3,
        "seeds": 3,
        "has_nan": False,
        "max_servo_floor_contacts": 0,
    }
    if mode == "walk":
        ms_row.update({
            "fwd_vx_mean": 0.19,
            "turn_left_wz_mean": 0.65,
            "turn_right_wz_mean": -0.65,
        })
    else:
        ms_row["pitch_max_rad_mean"] = 0.35
    return {
        "mode": mode,
        "model_parity": {
            "max_abs_body_mass": 0.0,
            "max_abs_body_inertia": 0.0,
            "max_abs_body_ipos": 0.0,
            "max_abs_body_iquat": 0.0,
            "max_abs_dof_armature": 0.0,
            "max_abs_foot_friction": 0.0,
            "max_abs_foot_solref": 0.0,
            "max_abs_foot_solimp": 0.0,
            "foot_condim_match": True,
        },
        "actor_parity": {
            "max_abs_torch_vs_jax": 1e-6,
            "max_abs_torch_vs_onnx": 1e-6,
            "max_abs_jax_vs_onnx": 1e-6,
            "max_abs_logprob_torch_vs_jax": 1e-5,
        },
        "fixed_lag_parity": {
            "mjx_prim_f32_10_qsgF": {"dq_step24": 0.0, "has_nan": False},
            "cpu_prim_f64_10_qsgF": {"dq_step24": 1e-4, "has_nan": False},
        },
        "multiseed_cpu": {
            "cpu_prim_10_20": copy.deepcopy(ms_row),
            "cpu_gc_mesh": copy.deepcopy(ms_row),
        },
        "fused_rollout_reward": {
            "cpu_jax_mean_reward": 0.12,
            "tpu_logged_mean_reward": 0.11,
            "diff": 0.01,
        },
    }


def test_import_does_not_require_torch_or_jax(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "jax", None)
    vp = _load_verify_parity()
    assert vp.evaluate_gates(_clean_report("walk"), **_DEFAULT_GATES) == []
    assert vp.evaluate_gates(_clean_report("bow"), **_DEFAULT_GATES) == []


def test_evaluate_gates_fails_closed_on_nan_and_inf():
    vp = _load_verify_parity()
    nan = float("nan")
    inf = float("inf")

    # model_parity (including body_iquat)
    for key in ("max_abs_body_mass", "max_abs_body_iquat", "max_abs_foot_solimp"):
        for bad in (nan, inf, 1e-9):
            rep = _clean_report()
            rep["model_parity"][key] = bad
            fails = vp.evaluate_gates(rep, **_DEFAULT_GATES)
            assert any(f"model_parity.{key}" in f for f in fails), (key, bad, fails)

    # actor_parity (including log_prob)
    for key in ("max_abs_torch_vs_jax", "max_abs_torch_vs_onnx", "max_abs_jax_vs_onnx", "max_abs_logprob_torch_vs_jax"):
        for bad in (nan, inf, 1.0):
            rep = _clean_report()
            rep["actor_parity"][key] = bad
            fails = vp.evaluate_gates(rep, **_DEFAULT_GATES)
            assert any(f"actor_parity.{key}" in f for f in fails), (key, bad, fails)

    # Missing log_prob also fails closed.
    rep_no_lp = _clean_report()
    del rep_no_lp["actor_parity"]["max_abs_logprob_torch_vs_jax"]
    assert any("max_abs_logprob_torch_vs_jax" in f for f in vp.evaluate_gates(rep_no_lp, **_DEFAULT_GATES))

    # Walk multiseed: dvx, dwz_l, and dwz_r (specifically NaN right turn must NOT be masked by max()).
    for key, marker in (
        ("fwd_vx_mean", "fwd_vx"),
        ("turn_left_wz_mean", "turn_left_wz"),
        ("turn_right_wz_mean", "turn_right_wz"),
    ):
        rep = _clean_report("walk")
        rep["multiseed_cpu"]["cpu_gc_mesh"][key] = nan
        fails = vp.evaluate_gates(rep, **_DEFAULT_GATES)
        assert any(marker in f for f in fails), (key, fails)

    # Bow/trick multiseed: dp
    rep_bow = _clean_report("bow")
    rep_bow["multiseed_cpu"]["cpu_gc_mesh"]["pitch_max_rad_mean"] = nan
    assert any("pitch_max" in f for f in vp.evaluate_gates(rep_bow, **_DEFAULT_GATES))

    # fused_rollout_reward: non-finite diff or reward fields fail closed; optional max_reward_diff gates |diff|.
    for key in ("diff", "cpu_jax_mean_reward", "tpu_logged_mean_reward", "mean_reward", "tpu_final_mean_reward"):
        rep = _clean_report()
        rep["fused_rollout_reward"][key] = nan
        fails = vp.evaluate_gates(rep, **_DEFAULT_GATES)
        assert any(f"fused_rollout_reward.{key}" in f for f in fails), (key, fails)

    rep_rew = _clean_report()
    rep_rew["fused_rollout_reward"]["diff"] = -0.25
    assert vp.evaluate_gates(rep_rew, **_DEFAULT_GATES) == []
    assert any("fused_rollout_reward.|diff|" in f for f in vp.evaluate_gates(rep_rew, **_DEFAULT_GATES, max_reward_diff=0.05))
    assert vp.evaluate_gates(rep_rew, **_DEFAULT_GATES, max_reward_diff=0.5) == []


def test_non_finite_and_negative_thresholds_rejected():
    vp = _load_verify_parity()
    for bad in (float("nan"), float("inf"), -0.01):
        gates = {**_DEFAULT_GATES, "max_actor_diff": bad}
        assert vp.evaluate_gates(_clean_report(), **gates)
        assert vp.evaluate_gates(_clean_report(), **_DEFAULT_GATES, max_reward_diff=bad)

    for flag in (
        "--max-actor-diff",
        "--max-logprob-diff",
        "--max-mjx-dq24",
        "--max-mesh-vx-gap",
        "--max-mesh-wz-gap",
        "--max-mesh-pitch-gap",
        "--max-reward-diff",
    ):
        for bad_s in ("nan", "inf", "-1"):
            with pytest.raises(ValueError, match=flag):
                vp.main(["--mode", "bow", "--onnx", "x.onnx", "--skip-mjx", "--seeds", "0", flag, bad_s])


def test_sanitize_for_json_and_summarize_trace_nan():
    vp = _load_verify_parity()
    raw = {
        "a": float("nan"),
        "b": [float("inf"), float("-inf"), np.float32(1.5), np.float64("nan")],
        "c": {"ok": 0.25, "flag": True},
    }
    clean = vp.sanitize_for_json(raw)
    encoded = json.dumps(clean, allow_nan=False)
    assert json.loads(encoded) == {
        "a": None,
        "b": [None, None, 1.5, None],
        "c": {"ok": 0.25, "flag": True},
    }

    base_tr = {
        "qpos": np.zeros((2, 22), dtype=np.float64),
        "vx": np.zeros(2),
        "wz": np.zeros(2),
        "pitch": np.zeros(2),
        "mouth_z": np.full(2, 0.2),
        "hroll": np.zeros(2),
        "labels": ["Hold", "Hold"],
    }
    assert vp._summarize_trace("bow", base_tr, base_tr)["has_nan"] is False
    bad_tr = {**base_tr, "wz": np.array([0.0, np.nan])}
    assert vp._summarize_trace("bow", bad_tr, base_tr)["has_nan"] is True
