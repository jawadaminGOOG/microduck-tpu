"""Microduck hierarchical VLA contracts, producers, TorchTPU trainer, and evaluator.

This package intentionally keeps its top-level import lightweight (no PyTorch,
JAX, MuJoCo, Warp, or LeRobot imports) so onboard/relay callers can import
``microduck_tpu.vla.contract`` and ``microduck_tpu.vla.chunk_buffer`` without
pulling ML or simulation dependencies.
"""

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

__all__ = [
    "ACTION_DIM",
    "SCHEMA_VERSION",
    "SKILL_SLOTS",
    "STATE_DIM",
    "VlaActionChunk",
    "VlaCommand",
    "VlaState",
    "decode_command",
    "encode_command",
    "encode_state",
    "snap_deadband",
]
