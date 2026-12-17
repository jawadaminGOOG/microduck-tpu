"""CPU unit tests for lightweight VLA trainer & teacher-controller helpers."""

from __future__ import annotations

import math

import pytest

from microduck_tpu.vla.collector import DEFAULT_APPROACH_HEAD_PITCH_RAD, PrivilegedBallController
from microduck_tpu.vla.contract import STATE_DIM


def test_privileged_controller_holds_constant_head_pitch() -> None:
    """Head pitch must not vary with target distance (prevents proprioceptive shortcut)."""
    ctrl = PrivilegedBallController((1.2, 0.0), stop_radius_m=0.26)
    pitches = []
    for x in (0.0, 0.3, 0.6, 0.9, 1.0):
        cmd, _ = ctrl.compute((x, 0.0), 0.0)
        pitches.append(cmd.head_pose[1])
    assert all(math.isclose(p, DEFAULT_APPROACH_HEAD_PITCH_RAD, abs_tol=1e-6) for p in pitches)


def test_trainer_prompt_and_schedule_helpers() -> None:
    pytest.importorskip("torch")
    import numpy as np

    from microduck_tpu.vla.trainer import (
        PREV_CMD_STATE_SLICE,
        apply_state_mask,
        cosine_lr,
        format_smolvla_prompt,
    )

    assert format_smolvla_prompt("walk to the red ball") == "walk to the red ball\n"
    assert format_smolvla_prompt("walk to the red ball\n") == "walk to the red ball\n"
    assert format_smolvla_prompt("  go  ", add_newline=False) == "go"
    assert PREV_CMD_STATE_SLICE.start == 21 and PREV_CMD_STATE_SLICE.stop == 29
    assert PREV_CMD_STATE_SLICE.stop <= STATE_DIM

    st = np.ones((4, STATE_DIM), dtype=np.float32)
    apply_state_mask(st, state_keep_dims=(29, 31))
    assert float(st.sum()) == 8.0 and st[0, 29] == 1.0 and st[0, 31] == 1.0 and st[0, 0] == 0.0
    st2 = np.ones(STATE_DIM, dtype=np.float32)
    apply_state_mask(st2, mask_prev_cmd=True)
    assert float(st2[21:29].sum()) == 0.0 and float(st2[:21].sum()) == 21.0

    assert math.isclose(cosine_lr(0, base_lr=1e-4, warmup_steps=10, max_steps=100), 1e-5)
    assert math.isclose(cosine_lr(9, base_lr=1e-4, warmup_steps=10, max_steps=100), 1e-4)
    assert math.isclose(cosine_lr(100, base_lr=1e-4, warmup_steps=10, max_steps=100, min_lr_ratio=0.05), 5e-6)


def test_checkpoint_preserves_int_buffers_and_validates_meta(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from microduck_tpu.vla.contract import SCHEMA_VERSION
    from microduck_tpu.vla.trainer import load_smolvla_checkpoint, save_smolvla_checkpoint

    class _Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.register_buffer("pos_ids", torch.tensor([0, 513, 1025], dtype=torch.int64))

    m = _Tiny()
    meta = {"schema_version": SCHEMA_VERSION, "pretrained_source": "x", "chunk_size": 4, "image_hw": [16, 16]}
    stats = {"observation.state": {"mean": [0.0], "std": [1.0]}, "action": {"mean": [0.0], "std": [1.0]}}
    d = save_smolvla_checkpoint(tmp_path / "ckpt", m, meta, stats, step=10, fps=10)
    sd = load_file(str(d / "model.safetensors"))
    assert sd["w"].dtype == torch.bfloat16
    assert sd["pos_ids"].dtype == torch.int64 and sd["pos_ids"].tolist() == [0, 513, 1025]

    with pytest.raises(ValueError, match="expected_fps"):
        load_smolvla_checkpoint(d, expected_fps=50)


def test_train_vla_cli_fail_fast() -> None:
    import subprocess
    import sys
    from pathlib import Path

    script = str(Path(__file__).resolve().parents[1] / "scripts" / "train_vla.py")
    base = [sys.executable, script, "--dataset", "ds", "--out-dir", "out", "--device", "cpu"]
    for extra, msg in (
        (["--log-every", "0"], "--log-every"),
        (["--save-every", "-1"], "--save-every"),
        (["--gcs-upload-dir", "http://bad"], "gs://"),
        (["--gcs-upload-dir", "gs:///empty"], "empty bucket"),
        (["--batch-size", "0"], "batch_size"),
    ):
        r = subprocess.run(base + extra, capture_output=True, text=True, check=False)
        assert r.returncode == 2 and msg in r.stderr
