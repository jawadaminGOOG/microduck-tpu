"""Unit tests for microduck_tpu.vla.contract."""

from __future__ import annotations

import numpy as np
import pytest

from microduck_tpu.envs.layout import MOUTH_CLOSED, MOUTH_OPEN, N_JOINTS
from microduck_tpu.vla.contract import (
    ACTION_DIM,
    SCHEMA_VERSION,
    SKILL_SLOTS,
    STATE_DIM,
    VlaActionChunk,
    VlaCommand,
    VlaState,
    decode_command,
    encode_command,
    encode_state,
    snap_deadband,
)


def test_command_round_trip_and_padding() -> None:
    cmd = VlaCommand.for_skill(
        "greeting-bow",
        twist=(0.22, -0.05, 0.4),
        head_pose=(0.1, 0.25, -0.3, 0.0),
        body_pose=(0.1, -0.2, 0.05, 0.0, 0.15, -0.1),
        mouth=0.2,
        done=0.8,
    )
    vec = encode_command(cmd)
    assert vec.shape == (ACTION_DIM,)
    assert vec.dtype == np.float32

    decoded = decode_command(vec)
    assert np.allclose(decoded.twist, cmd.twist, atol=1e-6)
    assert np.allclose(decoded.head_pose, cmd.head_pose, atol=1e-6)
    assert np.allclose(decoded.body_pose, cmd.body_pose, atol=1e-6)
    assert decoded.mouth == pytest.approx(0.2, abs=1e-6)
    assert decoded.done == pytest.approx(0.8, abs=1e-6)
    assert decoded.top_skill == ("greeting-bow", pytest.approx(1.0, abs=1e-6))

    # Padded 32-dim vector (SmolVLA ceiling) decodes identically.
    padded = np.zeros(32, dtype=np.float32)
    padded[:ACTION_DIM] = vec
    padded[ACTION_DIM:] = 999.0
    assert np.allclose(encode_command(decode_command(padded)), vec)


def test_command_rejects_unknown_skill_and_non_finite() -> None:
    with pytest.raises(ValueError, match="Unknown skill"):
        VlaCommand.for_skill("backflip")
    with pytest.raises(ValueError, match="finite"):
        VlaCommand(twist=(float("nan"), 0.0, 0.0))
    bad = np.zeros(ACTION_DIM, dtype=np.float32)
    bad[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        decode_command(bad)


def test_state_encode_clips_tof_and_mouth() -> None:
    st = VlaState(
        gyro=np.array([0.1, -0.2, 0.3]),
        gravity=np.array([0.0, 0.0, -1.0]),
        joint_pos_rel=np.zeros(N_JOINTS),
        prev_mouth=99.0,
        active_skill=SKILL_SLOTS[-1],
        tof_min_m=float("inf"),
        skill_busy=True,
    )
    enc = encode_state(st)
    assert enc.shape == (STATE_DIM,)
    assert enc[28] == pytest.approx(MOUTH_OPEN, abs=1e-6)
    assert enc[29] == pytest.approx(1.0, abs=1e-6)
    assert enc[30] == pytest.approx(4.0, abs=1e-6)
    assert enc[31] == 1.0
    assert MOUTH_CLOSED < MOUTH_OPEN


def test_action_chunk_validation() -> None:
    acts = np.zeros((5, ACTION_DIM), dtype=np.float32)
    acts[:, 15] = 1.0
    chunk = VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=acts)
    assert chunk.schema_version == SCHEMA_VERSION

    with pytest.raises(ValueError, match="schema_version"):
        VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=acts, schema_version="v0")
    with pytest.raises(ValueError, match="shape"):
        VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=np.zeros((5, 3), dtype=np.float32))
    bad = acts.copy()
    bad[2, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=bad)


def test_snap_deadband() -> None:
    assert snap_deadband(0.04, -0.02, 0.5) == (0.0, 0.0, 0.5)
    assert snap_deadband(0.12, 0.0, 0.0) == (0.18, 0.0, 0.0)
    assert snap_deadband(-0.12, 0.11, 0.2) == (-0.18, 0.17, 0.2)
    assert snap_deadband(0.25, 0.0, -0.3) == (0.25, 0.0, -0.3)
    assert snap_deadband(0.25, 0.18, 0.5, done=True) == (0.0, 0.0, 0.0)
    for bad in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="snap_deadband"):
            snap_deadband(bad, 0.0, 0.0)  # type: ignore[arg-type]


def test_contract_all_negative_guards() -> None:
    with pytest.raises(ValueError, match="length 3"):
        VlaCommand(twist=(0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        VlaCommand(twist=(True, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mouth"):
        VlaCommand(mouth=float("nan"))
    with pytest.raises(ValueError, match="mouth"):
        VlaCommand(mouth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="done"):
        VlaCommand(done=float("inf"))
    with pytest.raises(ValueError, match="done"):
        VlaCommand(done=False)  # type: ignore[arg-type]

    acts = np.zeros((2, ACTION_DIM), dtype=np.float32)
    chunk = VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=acts)
    acts[0, 0] = 9.0
    assert chunk.actions[0, 0] == 0.0  # copied & read-only
    assert not chunk.actions.flags.writeable
    for kw in ({"seq": -1}, {"seq": True}, {"fps": 0.0}, {"fps": True}, {"ttl_s": 0.0}, {"ttl_s": False}):
        with pytest.raises(ValueError):
            VlaActionChunk(**{"seq": 0, "fps": 10.0, "ttl_s": 0.35, "actions": np.zeros((1, ACTION_DIM)), **kw})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=np.zeros((0, ACTION_DIM)))
    with pytest.raises(ValueError, match="shape"):
        VlaActionChunk(seq=0, fps=10.0, ttl_s=0.35, actions=np.zeros((ACTION_DIM,)))
    with pytest.raises(ValueError, match="1D action vector"):
        decode_command(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="1D action vector"):
        decode_command(np.zeros((2, 12), dtype=np.float32))

    with pytest.raises(ValueError, match="Unknown active_skill"):
        encode_state(VlaState(np.zeros(3), np.array([0, 0, -1]), np.zeros(N_JOINTS), active_skill="bogus"))
    with pytest.raises(ValueError, match="non-finite"):
        encode_state(VlaState(np.array([np.nan, 0, 0]), np.array([0, 0, -1]), np.zeros(N_JOINTS)))
