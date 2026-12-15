"""MJX physics substep loop for the Dec-2026 mixed-BAM Microduck (200 Hz lag redraw).

Reuses ``microdux.plant``'s pure ``Servos``, ``Wiring``, ``wire``, ``readout``,
``loads``, and ``rest`` helpers while swapping in ``prod_actuator.drive_jax``
(5 MG + 10 PG quadratic supply-current-limit BAM M6, single battery) and
redrawing the 3-6 physics-step command lag at every 200 Hz substep (matching
``mjlab`` and ``microduck_rl/scripts/infer_policy.py:BamCommandDelay``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from microdux.plant import Servos, Wiring, loads, readout, rest, wire
from mujoco import mjx

from microduck_tpu.envs import prod_actuator

__all__ = ["Servos", "Wiring", "advance", "loads", "readout", "rest", "substep", "wire"]


def substep(
    mjx_model: mjx.Model,
    data: mjx.Data,
    servos: Servos,
    bam: prod_actuator.MixedBam,
    target: jax.Array,
    wiring: Wiring,
) -> tuple[mjx.Data, Servos, jax.Array]:
    """Advance one 5 ms (200 Hz) physics substep with mixed BAM M6 actuation."""
    external, previous_actuator = loads(data, wiring)

    # Output-side encoder position (through backlash if present); motor-side rotor velocity.
    position = readout(
        data.qpos, wiring.qpos_adr, wiring.backlash_qpos_adr, wiring.backlash_mask
    )
    velocity = data.qvel[wiring.qvel_adr]

    motor_torque, frictionloss, damping, i_supply = prod_actuator.drive_jax(
        bam,
        target=target,
        position=position,
        velocity=velocity,
        external_torque=external,
        previous_actuator_torque=previous_actuator,
        previous_motor_torque=servos.previous_motor_torque,
        vin=servos.vin,
        kp_scale=servos.kp_scale,
        kd_scale=servos.kd_scale,
        friction_scale=servos.friction_scale,
        vin_drop_gain=servos.vin_drop_gain,
        vin_min=wiring.vin_min,
    )

    stepped = mjx_model.tree_replace(
        {
            "dof_frictionloss": mjx_model.dof_frictionloss.at[wiring.qvel_adr].set(frictionloss),
            "dof_damping": mjx_model.dof_damping.at[wiring.qvel_adr].set(damping),
        }
    )
    next_data = mjx.step(stepped, data.replace(ctrl=motor_torque))
    return next_data, servos.replace(previous_motor_torque=motor_torque), i_supply


def advance(
    mjx_model: mjx.Model,
    data: mjx.Data,
    servos: Servos,
    bam: prod_actuator.MixedBam,
    target: jax.Array,
    wiring: Wiring,
    substeps: int,
    *,
    history: jax.Array,
    substep_lags: jax.Array,
) -> tuple[mjx.Data, Servos, jax.Array, jax.Array]:
    """Advance ``substeps`` (default 4 -> 20 ms / 50 Hz) with per-substep (200 Hz) lag.

    Args:
        history: Ring buffer of shape ``(max_lag + 1, nu)`` with newest target at index 0.
        substep_lags: Integer array of shape ``(substeps,)`` holding the lag [0..max_lag]
            drawn independently for each 200 Hz physics substep.

    Returns:
        ``(next_data, next_servos, next_history, peak_supply_current)`` where
        ``peak_supply_current`` has shape ``(nu,)``.
    """

    def delayed(carry, lag):
        cur_data, cur_servos, cur_hist = carry
        cur_hist = jnp.roll(cur_hist, 1, axis=0).at[0].set(target)
        held = cur_hist[lag]
        nxt_data, nxt_servos, i_sup = substep(
            mjx_model, cur_data, cur_servos, bam, held, wiring
        )
        return (nxt_data, nxt_servos, cur_hist), i_sup

    (data, servos, history), currents = jax.lax.scan(
        delayed, (data, servos, history), substep_lags, length=substeps
    )
    peak_current = jnp.max(currents, axis=0)
    return data, servos, history, peak_current
