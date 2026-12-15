"""Exact parity tests for the mixed 5 MG + 10 PG quadratic supply-current-limit BAM M6."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from microduck_tpu.envs import layout as L
from microduck_tpu.envs.prod_actuator import (
    NO_CURRENT_LIMIT,
    PARAMS_ROOT,
    compute_control_volts,
    compute_friction_budget,
    compute_motor_torque,
    drive_jax,
    drive_numpy,
    load_mixed_bam,
)


def test_mixed_bam_5mg_10pg_split_and_params():
    bam = load_mixed_bam(dtype=np.float64)
    assert len(bam.joint_names) == 15
    assert bam.joint_names == L.JOINT_NAMES
    mg_idx = [i for i, m in enumerate(bam.motor_names) if m == "xl330m288t-MG"]
    pg_idx = [i for i, m in enumerate(bam.motor_names) if m == "xl330"]
    assert len(mg_idx) == 5
    assert len(pg_idx) == 10
    assert {bam.joint_names[i] for i in mg_idx} == {
        "left_hip_pitch",
        "right_hip_pitch",
        "left_knee",
        "right_knee",
        "neck_pitch",
    }
    assert np.allclose(bam.current_limit[mg_idx], 1.0)
    assert np.allclose(bam.current_limit[pg_idx], NO_CURRENT_LIMIT)
    # Mouth is plastic gear at index 9.
    assert bam.joint_names[9] == "mouth"
    assert bam.motor_names[9] == "xl330"


def test_load_mixed_bam_negative_guards(tmp_path: Path):
    with pytest.raises(ValueError, match="model='m6'"):
        load_mixed_bam(model="m1")
    with pytest.raises(FileNotFoundError, match="Missing BAM parameter file"):
        load_mixed_bam(params_root=tmp_path / "missing")

    # Missing required key raises ValueError (only current_limit has a default).
    for motor in ("xl330", "xl330m288t-MG"):
        dst = tmp_path / motor
        dst.mkdir(parents=True)
        raw = json.loads((PARAMS_ROOT / motor / "m6.json").read_text())
        if motor == "xl330":
            raw.pop("kt")
        (dst / "m6.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="kt"):
        load_mixed_bam(params_root=tmp_path)


def test_quadratic_supply_current_limit_stall_and_back_emf():
    bam = load_mixed_bam(dtype=np.float64)
    vin = 7.5
    # Huge position error forces saturation on every joint at stall (dq = 0).
    target = np.full(15, 5.0, dtype=np.float64)
    pos = np.zeros(15, dtype=np.float64)
    vel = np.zeros(15, dtype=np.float64)
    volts, duty = compute_control_volts(bam, target, pos, vel, vin, bam.kp, xp=np)

    mg = L.JOINT_INDEX["left_knee"]
    pg = L.JOINT_INDEX["left_ankle"]
    # At stall: vin * duty^2 = R * I_lim -> duty = sqrt(R * 1.0 / vin).
    expected_mg_duty = np.sqrt(bam.resistance[mg] * 1.0 / vin)
    assert np.isclose(duty[mg], expected_mg_duty, rtol=1e-12)
    assert np.isclose(volts[mg], vin * expected_mg_duty, rtol=1e-12)
    # Differs materially from a naive 1.0 A linear phase-current limit (R * I / vin).
    linear_duty = bam.resistance[mg] * 1.0 / vin
    assert duty[mg] > linear_duty * 1.5
    # Plastic-gear joint has NO current limit (max_current=None) -> hits full PWM 1.0.
    assert np.isclose(duty[pg], 1.0, rtol=1e-12)

    # Non-zero velocity back-EMF branch: supply current duty * (vin*duty - kt*dq)/R <= I_lim.
    for dq_val in (-8.0, -2.5, 0.0, 2.5, 8.0):
        for err in (-4.0, -0.3, 0.3, 4.0):
            v_arr = np.full(15, dq_val, dtype=np.float64)
            t_arr = np.full(15, err, dtype=np.float64)
            _, d = compute_control_volts(bam, t_arr, pos, v_arr, vin, bam.kp, xp=np)
            i_sup = (vin * d[mg] ** 2 - bam.kt[mg] * dq_val * d[mg]) / bam.resistance[mg]
            assert i_sup <= 1.0 + 1e-12
            assert abs(d[mg]) <= 1.0 + 1e-12


def test_single_shared_battery_sag_and_sign_gate():
    bam = load_mixed_bam(dtype=np.float32)
    vin = np.array([7.4], dtype=np.float32)
    # Verify battery sag couples MG and PG joints: loading only PG joints drops MG stall torque.
    zero = np.zeros(15, dtype=np.float32)
    pg_loaded = np.zeros(15, dtype=np.float32)
    pg_loaded[L.JOINT_INDEX["mouth"]] = 5.0
    hi_target = np.full(15, 5.0, dtype=np.float32)
    tau_unloaded, *_ = drive_numpy(bam, hi_target, zero, zero, zero, zero, zero, vin, vin_drop_gain=0.2)
    tau_loaded, *_ = drive_numpy(bam, hi_target, zero, zero, zero, zero, pg_loaded, vin, vin_drop_gain=0.2)
    mg = L.JOINT_INDEX["left_hip_pitch"]
    assert tau_loaded[mg] < tau_unloaded[mg]

    # Extreme load clamps effective bus voltage at vin_min.
    huge_load = np.full(15, 100.0, dtype=np.float32)
    tau_clamped, *_ = drive_numpy(
        bam, hi_target, zero, zero, zero, zero, huge_load, vin, vin_drop_gain=0.2, vin_min=6.0
    )
    tau_at_min, *_ = drive_numpy(
        bam, hi_target, zero, zero, zero, zero, zero, np.array([6.0], dtype=np.float32), vin_drop_gain=0.0
    )
    assert np.allclose(tau_clamped, tau_at_min, atol=1e-6)

    # quadratic_sign_gate=True disables quadratic friction when motor and external torques share sign.
    bam_gated = load_mixed_bam(quadratic_sign_gate=True, dtype=np.float64)
    bam_ungated = load_mixed_bam(quadratic_sign_gate=False, dtype=np.float64)
    mot = np.full(15, 0.8, dtype=np.float64)
    ext = np.full(15, 0.4, dtype=np.float64)
    fl_gated, _ = compute_friction_budget(bam_gated, mot, ext, np.zeros(15), xp=np)
    fl_ungated, _ = compute_friction_budget(bam_ungated, mot, ext, np.zeros(15), xp=np)
    assert np.all(fl_gated <= fl_ungated)
    if np.any(bam_gated.load_friction_external_quad > 0):
        assert np.any(fl_gated < fl_ungated)


def test_jax_numpy_parity():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    bam = load_mixed_bam(dtype=np.float32)
    rng = np.random.default_rng(42)
    target = rng.uniform(-2.0, 2.0, size=(15,)).astype(np.float32)
    pos = rng.uniform(-1.0, 1.0, size=(15,)).astype(np.float32)
    vel = rng.uniform(-6.0, 6.0, size=(15,)).astype(np.float32)
    ext = rng.uniform(-0.8, 0.8, size=(15,)).astype(np.float32)
    prev_act = rng.uniform(-0.8, 0.8, size=(15,)).astype(np.float32)
    prev_mot = rng.uniform(-0.8, 0.8, size=(15,)).astype(np.float32)
    vin = np.array([7.4], dtype=np.float32)

    np_out = drive_numpy(
        bam, target, pos, vel, ext, prev_act, prev_mot, vin,
        friction_scale=1.08, vin_drop_gain=0.15, vin_min=6.0,
    )
    jax_fn = jax.jit(
        lambda t, p, v, e, pa, pm, vi: drive_jax(
            bam, t, p, v, e, pa, pm, vi,
            friction_scale=1.08, vin_drop_gain=0.15, vin_min=6.0,
        )
    )
    jx_out = jax_fn(
        jnp.asarray(target), jnp.asarray(pos), jnp.asarray(vel),
        jnp.asarray(ext), jnp.asarray(prev_act), jnp.asarray(prev_mot), jnp.asarray(vin),
    )
    for a, b in zip(np_out, jx_out, strict=True):
        assert np.allclose(a, np.asarray(b), atol=1e-6, rtol=1e-6)


def test_exact_parity_against_upstream_rhoban_bam_if_available():
    """Compare to 1e-12 against pinned Rhoban/bam@7aa9bb8c when installed or via BAM_REPO_DIR."""
    bam_repo = os.environ.get("BAM_REPO_DIR")
    if bam_repo and Path(bam_repo).is_dir() and bam_repo not in sys.path:
        sys.path.insert(0, bam_repo)
    try:
        from bam.model import load_model
    except ImportError:
        pytest.skip("Rhoban/bam not installed (set BAM_REPO_DIR or run in eval env)")

    mg_ref = load_model(motor_name="xl330m288t-MG", model="m6")
    pg_ref = load_model(motor_name="xl330", model="m6")
    for ref in (mg_ref, pg_ref):
        ref.actuator.kp = 200.0
        ref.actuator.vin = 7.2
        ref.actuator.max_current = None

    ours = load_mixed_bam(kp=200.0, quadratic_sign_gate=True, dtype=np.float64)
    rng = np.random.default_rng(7)
    for _ in range(32):
        qt = rng.uniform(-3.0, 3.0, size=(15,))
        q = rng.uniform(-1.5, 1.5, size=(15,))
        dq = rng.uniform(-10.0, 10.0, size=(15,))
        ext = rng.uniform(-1.0, 1.0, size=(15,))
        mot = rng.uniform(-1.0, 1.0, size=(15,))
        volts, _ = compute_control_volts(ours, qt, q, dq, 7.2, 200.0, xp=np)
        tau = compute_motor_torque(ours, volts, dq, xp=np)
        fl, damp = compute_friction_budget(ours, mot, ext, dq, xp=np)

        for j, mname in enumerate(ours.motor_names):
            ref = mg_ref if mname == "xl330m288t-MG" else pg_ref
            rv = ref.actuator.compute_control(qt[j], q[j], dq[j], 0.005)
            rt = ref.actuator.compute_torque(rv, True, q[j], dq[j])
            rfl, rd = ref.compute_frictions(mot[j], ext[j], dq[j])
            assert np.isclose(volts[j], rv, atol=1e-12, rtol=1e-12)
            assert np.isclose(tau[j], rt, atol=1e-12, rtol=1e-12)
            assert np.isclose(fl[j], rfl, atol=1e-12, rtol=1e-12)
            assert np.isclose(damp[j], rd, atol=1e-12, rtol=1e-12)
