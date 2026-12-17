"""TTL-bounded async action-chunk buffer for hierarchical VLA control.

Pure Python/NumPy with zero ML or simulator imports. Enforces:
  1. Monotonic sequence IDs (late/reordered chunks are dropped).
  2. Strict ``ttl_s <= max_ttl_s`` cap (fail-fast on oversized TTL).
  3. Non-self-renewing watchdog semantics: only a freshly accepted chunk calls
     ``supervisor.submit_velocity(..., feed_watchdog=True)``. Subsequent 50 Hz
     ticks replaying steps from the same chunk pass ``feed_watchdog=False`` so
     a stalled/disconnected VLA server ALWAYS triggers watchdog zeroing.
  4. Hysteresis confirmation for non-``walk`` skill triggers and ``done`` flag.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from microduck_tpu.vla.contract import (
    VlaActionChunk,
    VlaCommand,
    decode_command,
    snap_deadband,
)

if TYPE_CHECKING:
    from microduck_tpu.relay.safety import MotionMode, Posture, SafetySupervisor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkStepResult:
    """Outcome of stepping ``ActionChunkBuffer`` by one control tick."""

    active: bool
    fresh_chunk: bool
    command: VlaCommand | None
    triggered_skill: str | None
    done_confirmed: bool
    expired: bool
    reason: str


class ActionChunkBuffer:
    """Holds the latest accepted ``VlaActionChunk`` and plays it at 50 Hz."""

    def __init__(
        self,
        *,
        max_ttl_s: float = 0.35,
        skill_threshold: float = 0.70,
        done_threshold: float = 0.70,
        confirm_chunks: int = 2,
        enable_deadband_snap: bool = True,
        interpolate: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_ttl_s, bool) or not math.isfinite(max_ttl_s) or max_ttl_s <= 0.0:
            raise ValueError(f"max_ttl_s must be finite and positive, got {max_ttl_s!r}.")
        if isinstance(skill_threshold, bool) or not math.isfinite(skill_threshold) or not (0.0 < skill_threshold <= 1.0):
            raise ValueError(f"skill_threshold must be in (0, 1], got {skill_threshold!r}.")
        if isinstance(done_threshold, bool) or not math.isfinite(done_threshold) or not (0.0 < done_threshold <= 1.0):
            raise ValueError(f"done_threshold must be in (0, 1], got {done_threshold!r}.")
        if isinstance(confirm_chunks, bool) or not isinstance(confirm_chunks, int) or confirm_chunks < 1:
            raise ValueError(f"confirm_chunks must be an int >= 1, got {confirm_chunks!r}.")
        self.max_ttl_s = float(max_ttl_s)
        self.skill_threshold = float(skill_threshold)
        self.done_threshold = float(done_threshold)
        self.confirm_chunks = int(confirm_chunks)
        self.enable_deadband_snap = bool(enable_deadband_snap)
        self.interpolate = bool(interpolate)
        self._clock = clock

        self._chunk: VlaActionChunk | None = None
        self._received_at: float | None = None
        self._latest_seq: int = -1
        self._fresh_pending: bool = False

        self._pending_skill: str | None = None
        self._pending_skill_count: int = 0
        self._done_count: int = 0
        self._confirmed_done: bool = False
        self._dropped_stale: int = 0
        self._dropped_invalid: int = 0

    @property
    def latest_seq(self) -> int:
        return self._latest_seq

    @property
    def dropped_stale(self) -> int:
        return self._dropped_stale

    @property
    def dropped_invalid(self) -> int:
        return self._dropped_invalid

    def record_invalid(self, reason: str = "invalid") -> None:
        """Increment invalid-chunk counter and log a warning (for upstream parse/shape failures)."""
        self._dropped_invalid += 1
        logger.warning("Dropping invalid VLA chunk: %s", reason)

    def clear_active(self) -> None:
        """Clear active chunk and hysteresis counters while preserving ``latest_seq``."""
        self._chunk = None
        self._received_at = None
        self._fresh_pending = False
        self._pending_skill = None
        self._pending_skill_count = 0
        self._done_count = 0
        self._confirmed_done = False

    def reset(self) -> None:
        """Clear buffered chunk, hysteresis counters, and ``latest_seq``."""
        self.clear_active()
        self._latest_seq = -1

    def push(self, chunk: VlaActionChunk) -> tuple[bool, str]:
        """Validate and accept a new chunk. Returns ``(accepted, reason)``."""
        if not isinstance(chunk, VlaActionChunk):
            self.record_invalid(f"invalid_type:{type(chunk).__name__}")
            return False, "invalid_type"
        if chunk.ttl_s > self.max_ttl_s:
            self.record_invalid(f"ttl_exceeded:{chunk.ttl_s:.3f}>{self.max_ttl_s:.3f}")
            raise ValueError(
                f"chunk.ttl_s ({chunk.ttl_s:.3f}s) exceeds max_ttl_s ({self.max_ttl_s:.3f}s)."
            )
        if chunk.seq <= self._latest_seq:
            self._dropped_stale += 1
            reason = f"stale_seq:{chunk.seq}<={self._latest_seq}"
            logger.warning("Dropping stale VLA chunk: %s", reason)
            return False, reason
        if not np.isfinite(chunk.actions).all():
            self.record_invalid("non_finite_actions")
            return False, "non_finite_actions"

        self._chunk = chunk
        self._received_at = self._clock()
        self._latest_seq = chunk.seq
        self._fresh_pending = True

        # Update chunk-level hysteresis on step 0 of the newly arrived chunk.
        cmd0 = decode_command(chunk.actions[0])
        skill, prob = cmd0.top_skill
        if skill != "walk" and prob >= self.skill_threshold:
            if skill == self._pending_skill:
                self._pending_skill_count += 1
            else:
                self._pending_skill = skill
                self._pending_skill_count = 1
        else:
            self._pending_skill = None
            self._pending_skill_count = 0

        if cmd0.done >= self.done_threshold:
            self._done_count += 1
            if self._done_count >= self.confirm_chunks:
                self._confirmed_done = True
        else:
            self._done_count = 0
            self._confirmed_done = False
        return True, "ok"

    def _sample_at(self, age_s: float) -> VlaCommand:
        assert self._chunk is not None
        acts = self._chunk.actions
        h = acts.shape[0]
        if h == 1 or age_s <= 0.0:
            return decode_command(acts[0])
        pos = age_s * float(self._chunk.fps)
        if not self.interpolate:
            idx = min(int(math.floor(pos)), h - 1)
            return decode_command(acts[idx])
        lo = min(int(math.floor(pos)), h - 1)
        hi = min(lo + 1, h - 1)
        alpha = float(pos - lo)
        vec = (1.0 - alpha) * acts[lo] + alpha * acts[hi]
        return decode_command(vec)

    def sample(self) -> ChunkStepResult:
        """Read the command due at the current clock timestamp without mutating a supervisor."""
        if self._chunk is None or self._received_at is None:
            return ChunkStepResult(False, False, None, None, False, False, "empty")
        age_s = max(0.0, self._clock() - self._received_at)
        horizon_s = float(self._chunk.actions.shape[0]) / float(self._chunk.fps)
        if age_s > self._chunk.ttl_s or age_s > horizon_s:
            reason = "ttl_expired" if age_s > self._chunk.ttl_s else "horizon_exhausted"
            self.clear_active()
            return ChunkStepResult(False, False, None, None, False, True, reason)

        fresh = self._fresh_pending
        self._fresh_pending = False
        cmd = self._sample_at(age_s)

        triggered_skill: str | None = None
        if fresh and self._pending_skill is not None and self._pending_skill_count >= self.confirm_chunks:
            triggered_skill = self._pending_skill
            self._pending_skill = None
            self._pending_skill_count = 0

        halt_twist = self._confirmed_done or triggered_skill is not None
        if halt_twist:
            twist = (0.0, 0.0, 0.0)
        elif self.enable_deadband_snap:
            twist = snap_deadband(*cmd.twist, done=False)
        else:
            twist = cmd.twist
        if twist != cmd.twist:
            cmd = replace(cmd, twist=twist)
        return ChunkStepResult(
            active=True,
            fresh_chunk=fresh,
            command=cmd,
            triggered_skill=triggered_skill,
            done_confirmed=self._confirmed_done,
            expired=False,
            reason="ok",
        )

    def apply_to_supervisor(
        self,
        supervisor: SafetySupervisor,
        *,
        posture: Posture,
        mode: MotionMode = "vla_approach",
        apply_mouth: bool = False,
        apply_body_pose: bool = False,
    ) -> ChunkStepResult:
        """Sample current command and forward to ``supervisor`` without self-renewing watchdog."""
        if posture != "standing":
            if self._chunk is not None:
                self.clear_active()
            supervisor.submit_velocity(0.0, 0.0, 0.0, mode=mode, feed_watchdog=False)
            return ChunkStepResult(False, False, None, None, False, False, f"posture:{posture}")

        res = self.sample()
        if not res.active or res.command is None:
            if res.expired:
                # Immediately trip watchdog and clear twist so the robot cannot coast
                # when chunk.ttl_s < watchdog_timeout_s or after delayed first sampling.
                supervisor.submit_velocity(0.0, 0.0, 0.0, mode=mode, feed_watchdog=False)
                supervisor.watchdog.trip()
            return res

        cmd = res.command
        if res.triggered_skill is not None:
            if res.triggered_skill == "stand":
                supervisor.stop_motion()
                return res
            ok, reason = supervisor.request_skill(res.triggered_skill, posture=posture)
            if ok:
                return res
            logger.warning("Skill request %r rejected (%s); holding zero twist.", res.triggered_skill, reason)
            supervisor.submit_velocity(0.0, 0.0, 0.0, mode=mode, feed_watchdog=res.fresh_chunk)
            supervisor.submit_head_pose(*cmd.head_pose)
            if apply_body_pose:
                supervisor.submit_body_pose(*cmd.body_pose)
            return replace(res, triggered_skill=None, reason=f"skill_rejected:{reason}")

        supervisor.submit_velocity(*cmd.twist, mode=mode, feed_watchdog=res.fresh_chunk)
        supervisor.submit_head_pose(*cmd.head_pose)
        if apply_body_pose:
            supervisor.submit_body_pose(*cmd.body_pose)
        if apply_mouth:
            supervisor.submit_mouth(cmd.mouth)
        return res
