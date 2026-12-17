"""GPU-only MuJoCo Warp kinematic replay renderer (``[render-warp]`` extra).

Isolated from the TPU training pipeline: never imported unless explicitly
requested on a CUDA GPU node. Replays compact ``qpos`` trajectories via
kinematic ``mjw.kinematics`` + ``mjw.camlight`` + ``mjw.refit_bvh`` +
``mjw.render`` so BAM M6 actuator physics remain single-source-of-truth on CPU
MuJoCo / MJX.

Caches the compiled ``MjModel``, ``mjw.Model``, ``mjw.Data``, and
``RenderContext`` per ``num_props`` and mutates prop positions/colors in-place
on GPU for fast multi-episode batch rendering.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from microduck_tpu.vla.scene import (
    DEFAULT_HEAD_CAMERA_FOVY_DEG,
    DEFAULT_WARP_SKYBOX_RGB,
    SceneSpec,
    apply_scene_spec,
)


@dataclass(frozen=True)
class WarpRenderOutput:
    rgb: np.ndarray  # (T, H, W, 3) uint8
    depth: np.ndarray | None = None  # (T, H, W) float32 if render_depth


def _require_warp() -> tuple[Any, Any]:
    try:
        import warp as wp
    except ImportError as exc:
        raise RuntimeError(
            "warp-lang is required for MuJoCo Warp rendering. "
            "Install the GPU extra on a CUDA host: pip install -e '.[render-warp]'."
        ) from exc
    if not wp.is_cuda_available():
        raise RuntimeError(
            "MuJoCo Warp rendering requires a CUDA-capable GPU; none detected."
        )
    try:
        import mujoco_warp as mjw
    except ImportError as exc:
        raise RuntimeError(
            "mujoco-warp is required for GPU rendering. "
            "Install the GPU extra on a CUDA host: pip install -e '.[render-warp]'."
        ) from exc
    return wp, mjw


@dataclass
class _CachedWarpContext:
    mjm: Any
    model: Any
    data: Any
    rc: Any
    cam_id: int
    prop_gids: list[int]
    floor_gid: int
    batch: int
    wp_rgb: Any
    wp_depth: Any
    base_geom_pos: np.ndarray
    base_geom_rgba: np.ndarray


class WarpReplayRenderer:
    """Batched kinematic replay renderer backed by ``mujoco_warp``."""

    def __init__(
        self,
        *,
        width: int = 320,
        height: int = 256,
        nworld: int = 128,
        camera_name: str = "head_camera",
        fovy_deg: float = DEFAULT_HEAD_CAMERA_FOVY_DEG,
        render_depth: bool = False,
        render_seg: bool = False,
        use_shadows: bool = False,
        background_color: tuple[float, float, float, float] = (*DEFAULT_WARP_SKYBOX_RGB, 1.0),
        backend: str = "warp",
        assets_dir: str | Path | None = None,
        max_cached_contexts: int = 8,
    ) -> None:
        for name, val in (("width", width), ("height", height), ("nworld", nworld), ("max_cached_contexts", max_cached_contexts)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}.")
        if isinstance(fovy_deg, bool) or not math.isfinite(float(fovy_deg)) or not (10.0 < float(fovy_deg) < 170.0):
            raise ValueError(f"fovy_deg must be in (10, 170), got {fovy_deg!r}.")
        if render_seg:
            raise NotImplementedError(
                "render_seg=True is not yet wired to WarpRenderOutput; leave render_seg=False."
            )
        self.wp, self.mjw = _require_warp()
        self.width = int(width)
        self.height = int(height)
        self.nworld = int(nworld)
        self.camera_name = camera_name
        self.fovy_deg = float(fovy_deg)
        self.render_depth = bool(render_depth)
        self.render_seg = False
        self.use_shadows = bool(use_shadows)
        self.background_color = background_color
        self.backend = backend
        self.assets_dir = assets_dir
        self._max_cached = int(max_cached_contexts)
        self._cache: OrderedDict[tuple[Any, ...], _CachedWarpContext] = OrderedDict()

    def close(self) -> None:
        """Release cached GPU models, data, and render contexts."""
        self._cache.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _get_context(self, scene: SceneSpec) -> _CachedWarpContext:
        import mujoco

        from microduck_tpu.envs.prod_model import build_prod_model

        key: tuple[Any, ...] = (
            round(float(scene.camera_forward_offset_m), 5),
            tuple((p.name, p.shape, tuple(round(float(s), 5) for s in p.size)) for p in scene.props),
        )
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        wp, mjw = self.wp, self.mjw
        # Compile template scene with canonical fovy so precomputed rays remain valid.
        tmpl = SceneSpec(
            task=scene.task,
            prompt=scene.prompt,
            seed=scene.seed,
            props=scene.props,
            target_prop_name=scene.target_prop_name,
            camera_fovy_deg=self.fovy_deg,
            camera_forward_offset_m=scene.camera_forward_offset_m,
            floor_rgb1=(0.75, 0.77, 0.80),
            floor_rgb2=(0.65, 0.67, 0.70),
            floor_reflectance=0.0,
        )
        mjm, _, _, _ = build_prod_model(
            variant="groundcontact",
            collision_mode="mesh",
            assets_dir=self.assets_dir,
            offscreen_size=(self.width, self.height),
            spec_hook=lambda sp: apply_scene_spec(sp, tmpl),
        )
        # Drop checker texture on floor so per-episode floor_rgb tinting via geom_rgba works cleanly.
        floor_gid = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        if floor_gid >= 0:
            mjm.geom_matid[floor_gid] = -1
            mjm.geom_rgba[floor_gid] = [0.75, 0.77, 0.80, 1.0]

        cam_id = int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, self.camera_name))
        if cam_id < 0:
            raise ValueError(f"Camera {self.camera_name!r} missing from compiled model.")
        prop_gids = [
            int(mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, p.name)) for p in scene.props
        ]
        if any(g < 0 for g in prop_gids):
            raise ValueError("One or more SceneSpec props missing from compiled model.")

        batch = self.nworld
        model = mjw.put_model(mjm)
        data = mjw.make_data(mjm, nworld=batch)
        rc = mjw.create_render_context(
            mjm,
            nworld=batch,
            cam_res=(self.width, self.height),
            render_rgb=True,
            render_depth=self.render_depth,
            render_seg=self.render_seg,
            use_textures=True,
            use_shadows=self.use_shadows,
            use_ambient_lighting=True,
            enabled_geom_groups=[0, 1, 2],
            background_color=self.background_color,
            render_skybox=False,
            use_precomputed_rays=True,
            backend=self.backend,
        )
        wp_rgb = wp.zeros((batch, self.height, self.width), dtype=wp.vec3f)
        wp_depth = (
            wp.zeros((batch, self.height, self.width), dtype=wp.float32)
            if self.render_depth
            else None
        )
        ctx = _CachedWarpContext(
            mjm=mjm,
            model=model,
            data=data,
            rc=rc,
            cam_id=cam_id,
            prop_gids=prop_gids,
            floor_gid=floor_gid,
            batch=batch,
            wp_rgb=wp_rgb,
            wp_depth=wp_depth,
            base_geom_pos=np.array(model.geom_pos.numpy(), dtype=np.float32),
            base_geom_rgba=np.array(model.geom_rgba.numpy(), dtype=np.float32),
        )
        self._cache[key] = ctx
        while len(self._cache) > self._max_cached:
            self._cache.popitem(last=False)
        return ctx

    def _apply_scene_to_gpu(self, ctx: _CachedWarpContext, scene: SceneSpec) -> None:
        wp = self.wp
        gpos = ctx.base_geom_pos.copy()
        grgba = ctx.base_geom_rgba.copy()
        for prop, gid in zip(scene.props, ctx.prop_gids, strict=True):
            gpos[..., gid, :] = np.asarray(prop.pos, dtype=np.float32)
            grgba[..., gid, :] = np.asarray(prop.rgba, dtype=np.float32)
        if ctx.floor_gid >= 0:
            floor_avg = 0.5 * (
                np.asarray(scene.floor_rgb1, dtype=np.float32)
                + np.asarray(scene.floor_rgb2, dtype=np.float32)
            )
            grgba[..., ctx.floor_gid, :3] = floor_avg
            grgba[..., ctx.floor_gid, 3] = 1.0
        wp.copy(ctx.model.geom_pos, wp.array(gpos, dtype=ctx.model.geom_pos.dtype))
        wp.copy(ctx.model.geom_rgba, wp.array(grgba, dtype=ctx.model.geom_rgba.dtype))

    def render_episode(self, scene: SceneSpec, qpos_seq: np.ndarray) -> WarpRenderOutput:
        """Render ``qpos_seq`` (T, nq) in chunks of ``nworld`` parallel GPU worlds."""
        wp, mjw = self.wp, self.mjw
        qpos = np.asarray(qpos_seq, dtype=np.float32)
        if qpos.ndim != 2:
            raise ValueError(f"qpos_seq must have shape (T, nq), got {qpos.shape}.")
        t_steps = qpos.shape[0]
        if t_steps == 0:
            empty_depth = (
                np.zeros((0, self.height, self.width), dtype=np.float32) if self.render_depth else None
            )
            return WarpRenderOutput(rgb=np.zeros((0, self.height, self.width, 3), dtype=np.uint8), depth=empty_depth)

        ctx = self._get_context(scene)
        if qpos.shape[1] != ctx.mjm.nq:
            raise ValueError(f"qpos_seq nq={qpos.shape[1]} does not match model.nq={ctx.mjm.nq}.")
        self._apply_scene_to_gpu(ctx, scene)

        rgb_out = np.empty((t_steps, self.height, self.width, 3), dtype=np.uint8)
        depth_out = (
            np.empty((t_steps, self.height, self.width), dtype=np.float32)
            if self.render_depth
            else None
        )
        batch = ctx.batch
        pad_q = np.empty((batch, ctx.mjm.nq), dtype=np.float32)

        for start in range(0, t_steps, batch):
            end = min(start + batch, t_steps)
            count = end - start
            pad_q[:count] = qpos[start:end]
            if count < batch:
                pad_q[count:] = qpos[end - 1]
            wp.copy(ctx.data.qpos, wp.array(pad_q, dtype=wp.float32))
            mjw.kinematics(ctx.model, ctx.data)
            mjw.camlight(ctx.model, ctx.data)
            mjw.refit_bvh(ctx.model, ctx.data, ctx.rc)
            mjw.render(ctx.model, ctx.data, ctx.rc)
            mjw.get_rgb(ctx.rc, ctx.cam_id, ctx.wp_rgb)
            arr = ctx.wp_rgb.numpy()[:count]
            rgb_out[start:end] = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)

            if depth_out is not None and ctx.wp_depth is not None:
                mjw.get_depth(ctx.rc, ctx.cam_id, 10.0, ctx.wp_depth)
                depth_out[start:end] = ctx.wp_depth.numpy()[:count]

        return WarpRenderOutput(rgb=rgb_out, depth=depth_out)
