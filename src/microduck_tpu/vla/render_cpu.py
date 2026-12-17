"""CPU MuJoCo kinematic replay renderer for VLA unit tests and local dev."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from microduck_tpu.vla.scene import (
    DEFAULT_HEAD_CAMERA_FOVY_DEG,
    SceneSpec,
    apply_scene_spec,
    configure_warp_matched_cpu_model,
    configure_warp_matched_cpu_spec,
)


def render_episode_cpu(
    scene: SceneSpec,
    qpos_seq: np.ndarray,
    *,
    width: int = 320,
    height: int = 256,
    camera_name: str = "head_camera",
    assets_dir: str | Path | None = None,
    shadows: bool = False,
    reflections: bool = False,
    match_warp_visuals: bool = True,
    fovy_override_deg: float | None = DEFAULT_HEAD_CAMERA_FOVY_DEG,
) -> np.ndarray:
    """Replay ``qpos_seq`` (T, nq) via ``mj_forward`` and render RGB (T, H, W, 3) uint8."""
    import mujoco

    from microduck_tpu.envs.prod_model import build_prod_model

    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive int, got {width!r}.")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive int, got {height!r}.")
    qpos = np.asarray(qpos_seq, dtype=np.float64)
    if qpos.ndim != 2:
        raise ValueError(f"qpos_seq must have shape (T, nq), got {qpos.shape}.")
    t_steps = qpos.shape[0]
    if t_steps == 0:
        return np.zeros((0, height, width, 3), dtype=np.uint8)

    hook = (
        (lambda sp: configure_warp_matched_cpu_spec(sp, scene))
        if match_warp_visuals
        else (lambda sp: apply_scene_spec(sp, scene))
    )
    model, _, _, _ = build_prod_model(
        variant="groundcontact",
        collision_mode="mesh",
        assets_dir=assets_dir,
        offscreen_size=(width, height),
        spec_hook=hook,
    )
    if qpos.shape[1] != model.nq:
        raise ValueError(f"qpos_seq nq={qpos.shape[1]} does not match model.nq={model.nq}.")

    if match_warp_visuals:
        configure_warp_matched_cpu_model(model, scene, fovy_override_deg=fovy_override_deg)
    else:
        model.vis.quality.offsamples = 0
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1 if shadows else 0
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1 if reflections else 0
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        opt.geomgroup[4] = 0
        opt.geomgroup[5] = 0

        frames = np.empty((t_steps, height, width, 3), dtype=np.uint8)
        for i in range(t_steps):
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera_name, scene_option=opt)
            frames[i] = renderer.render()
        return frames
    finally:
        renderer.close()
