"""Thin TorchTPU/CPU PyTorch trainer and loader wrapping ``SmolVLAPolicy``.

Avoids ``lerobot-train``'s CUDA/``accelerate`` CLI and ``draccus`` Python-3.14
``argparse`` incompatibilities by loading ``config.json`` and
``model.safetensors`` directly (zero patches to upstream ``lerobot``).
Reads LeRobot v3.0 Parquet shards with embedded JPEG bytes (``dtype="image"``)
via ``pyarrow`` + ``PIL`` and writes atomic checkpoints + normalization stats.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from microduck_tpu.vla.contract import ACTION_DIM, SCHEMA_VERSION, STATE_DIM

logger = logging.getLogger(__name__)

# Slice of vla-state-v1 holding previous applied commands:
# [21:24] prev_twist, [24:28] prev_head_pose, [28] prev_mouth.
PREV_CMD_STATE_SLICE = slice(21, 29)


def apply_state_mask(
    arr: np.ndarray,
    *,
    mask_prev_cmd: bool = False,
    state_keep_dims: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Zero disallowed proprioceptive dims in-place while preserving 32-dim schema."""
    if state_keep_dims is not None:
        keep = np.zeros(arr.shape[-1], dtype=bool)
        for d in state_keep_dims:
            if not (0 <= int(d) < arr.shape[-1]):
                raise ValueError(f"state_keep_dims index {d} out of range [0, {arr.shape[-1]}).")
            keep[int(d)] = True
        arr[..., ~keep] = 0.0
    elif mask_prev_cmd:
        arr[..., PREV_CMD_STATE_SLICE] = 0.0
    return arr


def format_smolvla_prompt(prompt: str, *, add_newline: bool = True) -> str:
    """Match LeRobot's ``SmolVLANewLineProcessor`` trailing-newline convention."""
    s = str(prompt).strip()
    return f"{s}\n" if (add_newline and not s.endswith("\n")) else s


def load_smolvla_config_and_policy(
    pretrained_id_or_dir: str | Path,
    *,
    chunk_size: int = 15,
    n_action_steps: int = 15,
    image_hw: tuple[int, int] = (256, 320),
    image_key: str = "observation.images.head",
    freeze_vision_encoder: bool | None = None,
    train_expert_only: bool | None = None,
    vlm_local_dir: str | Path | None = None,
    load_weights: bool = True,
    local_files_only: bool = False,
    revision: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build ``SmolVLAPolicy`` without ``draccus`` and optionally load ``model.safetensors``."""
    from huggingface_hub import hf_hub_download
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    local = Path(pretrained_id_or_dir)
    wt_path: Path | None = None
    if local.is_dir():
        cfg_path = local / "config.json"
        if load_weights:
            wt_path = local / "model.safetensors"
    else:
        repo = str(pretrained_id_or_dir)
        cfg_path = Path(
            hf_hub_download(repo, "config.json", local_files_only=local_files_only, revision=revision)
        )
        if load_weights:
            wt_path = Path(
                hf_hub_download(
                    repo, "model.safetensors", local_files_only=local_files_only, revision=revision
                )
            )

    raw_cfg = json.loads(cfg_path.read_text())
    valid_fields = {f.name for f in dataclasses.fields(SmolVLAConfig)}
    kw: dict[str, Any] = {
        k: v
        for k, v in raw_cfg.items()
        if k in valid_fields
        and k not in ("input_features", "output_features", "normalization_mapping")
    }
    if "resize_imgs_with_padding" in kw and isinstance(kw["resize_imgs_with_padding"], list):
        kw["resize_imgs_with_padding"] = tuple(int(x) for x in kw["resize_imgs_with_padding"])
    if vlm_local_dir is not None:
        kw["vlm_model_name"] = str(vlm_local_dir)
    if freeze_vision_encoder is not None:
        kw["freeze_vision_encoder"] = bool(freeze_vision_encoder)
    if train_expert_only is not None:
        kw["train_expert_only"] = bool(train_expert_only)
    kw["chunk_size"] = int(chunk_size)
    kw["n_action_steps"] = int(n_action_steps)
    kw["input_features"] = {
        image_key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, int(image_hw[0]), int(image_hw[1]))),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(STATE_DIM,)),
    }
    kw["output_features"] = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,)),
    }
    cfg = SmolVLAConfig(**kw)
    policy = SmolVLAPolicy(cfg)

    missing: list[str] = []
    unexpected: list[str] = []
    if load_weights:
        from safetensors.torch import load_file

        assert wt_path is not None
        sd = load_file(str(wt_path))
        res = policy.load_state_dict(sd, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)
        if missing or unexpected:
            logger.warning(
                "SmolVLA base weight load had missing=%d unexpected=%d keys (first 5: %s / %s).",
                len(missing),
                len(unexpected),
                missing[:5],
                unexpected[:5],
            )
    meta = {
        "schema_version": SCHEMA_VERSION,
        "pretrained_source": str(pretrained_id_or_dir),
        "vlm_model_name": str(raw_cfg.get("vlm_model_name", cfg.vlm_model_name)),
        "chunk_size": int(cfg.chunk_size),
        "n_action_steps": int(cfg.n_action_steps),
        "image_hw": [int(image_hw[0]), int(image_hw[1])],
        "image_key": image_key,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "raw_config": raw_cfg,
    }
    return policy, meta


class LeRobotImageChunkDataset(Dataset[dict[str, torch.Tensor]]):
    """In-memory-indexed LeRobot v3 Parquet (embedded JPEG) chunk dataset."""

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        tokenizer: Any,
        chunk_size: int = 15,
        max_text_tokens: int = 48,
        image_hw: tuple[int, int] = (256, 320),
        image_key: str = "observation.images.head",
        normalize: bool = True,
        mask_prev_cmd: bool = False,
        state_keep_dims: tuple[int, ...] | None = None,
        state_noise_std: float = 0.0,
        add_newline: bool = True,
        stats: dict[str, dict[str, list[float]]] | None = None,
    ) -> None:
        import pyarrow.parquet as pq

        root = Path(dataset_dir)
        self.info = json.loads((root / "meta" / "info.json").read_text())
        if self.info.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Dataset schema_version={self.info.get('schema_version')!r} != {SCHEMA_VERSION!r}."
            )
        feat = self.info.get("features", {}).get(image_key)
        if not isinstance(feat, dict) or feat.get("dtype") != "image":
            got_dtype = feat.get("dtype") if isinstance(feat, dict) else None
            raise ValueError(
                f"LeRobotImageChunkDataset requires feature {image_key!r} with dtype='image', "
                f"got {got_dtype!r}."
            )
        self.stats = stats if stats is not None else json.loads((root / "meta" / "stats.json").read_text())
        self.chunk_size = int(chunk_size)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.image_key = image_key
        self.normalize = bool(normalize)
        self.mask_prev_cmd = bool(mask_prev_cmd)
        self.state_keep_dims = tuple(int(d) for d in state_keep_dims) if state_keep_dims is not None else None
        self.state_noise_std = float(state_noise_std)
        self.add_newline = bool(add_newline)

        self.st_mean = np.asarray(self.stats["observation.state"]["mean"], dtype=np.float32)
        self.st_std = np.asarray(self.stats["observation.state"]["std"], dtype=np.float32)
        self.act_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        self.act_std = np.asarray(self.stats["action"]["std"], dtype=np.float32)
        for label, arr in (
            ("st_mean", self.st_mean),
            ("st_std", self.st_std),
            ("act_mean", self.act_mean),
            ("act_std", self.act_std),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(f"Dataset norm stat {label} contains non-finite values.")
        if not (self.st_std > 0.0).all() or not (self.act_std > 0.0).all():
            raise ValueError("Dataset norm std must be strictly positive in every dimension.")

        tasks_tbl = pq.read_table(root / "meta" / "tasks.parquet")
        task_strings: dict[int, str] = {
            int(ti): str(ts)
            for ti, ts in zip(tasks_tbl["task_index"].to_pylist(), tasks_tbl["task"].to_pylist(), strict=True)
        }
        # Pre-tokenize every unique prompt at static max_length to eliminate dynamic shapes on TPU.
        self.token_ids: dict[int, torch.Tensor] = {}
        self.token_masks: dict[int, torch.Tensor] = {}
        for tidx, prompt in task_strings.items():
            enc = tokenizer(
                [format_smolvla_prompt(prompt, add_newline=self.add_newline)],
                padding="max_length",
                max_length=int(max_text_tokens),
                truncation=True,
                return_tensors="pt",
            )
            self.token_ids[tidx] = enc["input_ids"][0].to(torch.long)
            self.token_masks[tidx] = enc["attention_mask"][0].to(torch.bool)

        shard_paths = sorted((root / "data").glob("chunk-*/file-*.parquet"))
        if not shard_paths:
            raise FileNotFoundError(f"No Parquet shards in {root / 'data'}.")

        self.episodes_img_bytes: list[list[bytes]] = []
        self.episodes_states: list[np.ndarray] = []
        self.episodes_actions: list[np.ndarray] = []
        self.episodes_task_idx: list[int] = []
        self.index_map: list[tuple[int, int]] = []

        ep_buckets: dict[int, tuple[list[tuple[int, bytes, Any, Any]], int]] = {}
        for sp in shard_paths:
            tbl = pq.read_table(sp)
            ep_idxs = tbl["episode_index"].to_pylist()
            frame_idxs = (
                tbl["frame_index"].to_pylist()
                if "frame_index" in tbl.column_names
                else list(range(len(ep_idxs)))
            )
            task_idxs = tbl["task_index"].to_pylist()
            states = tbl["observation.state"].to_pylist()
            actions = tbl["action"].to_pylist()
            imgs = tbl[image_key].to_pylist()
            for ei, fi, ti, st, ac, im in zip(ep_idxs, frame_idxs, task_idxs, states, actions, imgs, strict=True):
                ei_i = int(ei)
                if ei_i not in ep_buckets:
                    ep_buckets[ei_i] = ([], int(ti))
                ep_buckets[ei_i][0].append((int(fi), im["bytes"], st, ac))

        for ei in sorted(ep_buckets):
            rows, ti = ep_buckets[ei]
            rows.sort(key=lambda r: r[0])
            b_im = [r[1] for r in rows]
            b_st = [r[2] for r in rows]
            b_ac = [r[3] for r in rows]
            st_arr = np.asarray(b_st, dtype=np.float32)
            ac_arr = np.asarray(b_ac, dtype=np.float32)
            if self.normalize:
                st_arr = (st_arr - self.st_mean[None, :]) / self.st_std[None, :]
                ac_arr = (ac_arr - self.act_mean[None, :]) / self.act_std[None, :]
            apply_state_mask(st_arr, mask_prev_cmd=self.mask_prev_cmd, state_keep_dims=self.state_keep_dims)
            local_ep = len(self.episodes_states)
            self.episodes_img_bytes.append(b_im)
            self.episodes_states.append(st_arr)
            self.episodes_actions.append(ac_arr)
            self.episodes_task_idx.append(ti)
            for fi in range(len(b_im)):
                self.index_map.append((local_ep, fi))
        if not self.index_map:
            raise ValueError(f"Dataset at {root} contains 0 frames.")

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_i, fi = self.index_map[idx]
        raw = self.episodes_img_bytes[ep_i][fi]
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        h, w = self.image_hw
        if im.size != (w, h):
            im = im.resize((w, h), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        st_np = self.episodes_states[ep_i][fi].copy()
        st_t = torch.from_numpy(st_np)
        if self.state_noise_std > 0.0:
            st_t = st_t + torch.randn_like(st_t) * self.state_noise_std
            tmp = st_t.numpy()
            apply_state_mask(tmp, mask_prev_cmd=self.mask_prev_cmd, state_keep_dims=self.state_keep_dims)
        ac_ep = self.episodes_actions[ep_i]
        t_len = ac_ep.shape[0]
        chunk = np.empty((self.chunk_size, ACTION_DIM), dtype=np.float32)
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        for k in range(self.chunk_size):
            src = fi + k
            if src < t_len:
                chunk[k] = ac_ep[src]
            else:
                chunk[k] = ac_ep[t_len - 1]
                is_pad[k] = True

        tidx = self.episodes_task_idx[ep_i]
        return {
            self.image_key: img_t,
            "observation.state": st_t,
            "action": torch.from_numpy(chunk),
            "action_is_pad": torch.from_numpy(is_pad),
            "observation.language.tokens": self.token_ids[tidx],
            "observation.language.attention_mask": self.token_masks[tidx],
        }


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _swap_dir_safe(tmp: Path, target: Path) -> None:
    """Replace ``target`` with ``tmp`` using a backup rename so ``target`` is never lost."""
    bak = target.parent / f".{target.name}.bak.{os.getpid()}"
    if bak.exists():
        shutil.rmtree(bak)
    moved_old = False
    try:
        if target.exists():
            target.rename(bak)
            moved_old = True
        tmp.rename(target)
    except BaseException:
        if moved_old and bak.exists() and not target.exists():
            bak.rename(target)
        raise
    else:
        if moved_old and bak.exists():
            shutil.rmtree(bak, ignore_errors=True)


def save_smolvla_checkpoint(
    out_dir: str | Path,
    policy: torch.nn.Module,
    meta: dict[str, Any],
    stats: dict[str, Any],
    *,
    step: int,
    fps: int | None = None,
    train_meta: dict[str, Any] | None = None,
) -> Path:
    """Crash-safely save SmolVLA weights (safetensors) + meta + norm stats."""
    from safetensors.torch import save_file

    target = Path(out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    try:
        sd = {
            k: (
                v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
                if v.is_floating_point()
                else v.detach().to("cpu").contiguous()
            )
            for k, v in policy.state_dict().items()
        }
        save_file(sd, str(tmp / "model.safetensors"))
        raw_cfg = meta.get("raw_config")
        if isinstance(raw_cfg, dict):
            _write_json_atomic(tmp / "config.json", raw_cfg)
        clean_meta = {k: v for k, v in meta.items() if k != "raw_config"}
        resolved_fps = fps if fps is not None else (train_meta or {}).get("fps", clean_meta.get("fps"))
        full_meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            **clean_meta,
            "step": int(step),
            "normalize_state_action": bool(clean_meta.get("normalize_state_action", True)),
            **(train_meta or {}),
        }
        if resolved_fps is not None:
            full_meta["fps"] = int(resolved_fps)
        _write_json_atomic(tmp / "vla_meta.json", full_meta)
        _write_json_atomic(tmp / "stats.json", stats)
        _swap_dir_safe(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return target


def write_latest_pointer(out_root: str | Path, ckpt_name: str, *, step: int) -> Path:
    """Atomically write ``latest.json`` pointing to an immutable checkpoint subdir."""
    ptr = Path(out_root) / "latest.json"
    _write_json_atomic(
        ptr,
        {"schema_version": SCHEMA_VERSION, "checkpoint": str(ckpt_name), "step": int(step)},
    )
    return ptr


def load_smolvla_checkpoint(
    ckpt_dir: str | Path,
    *,
    base_config_source: str | Path | None = None,
    device: torch.device | str = "cpu",
    vlm_local_dir: str | Path | None = None,
    expected_fps: int | None = None,
    local_files_only: bool = False,
    revision: str | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load a saved ``save_smolvla_checkpoint`` directory onto ``device``."""
    from safetensors.torch import load_file

    root = Path(ckpt_dir)
    meta = json.loads((root / "vla_meta.json").read_text())
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema_version={meta.get('schema_version')!r} != {SCHEMA_VERSION!r}."
        )
    if expected_fps is not None:
        ckpt_fps = meta.get("fps")
        if ckpt_fps is None or int(ckpt_fps) != int(expected_fps):
            raise ValueError(
                f"Checkpoint fps={ckpt_fps!r} does not match expected_fps={int(expected_fps)}."
            )
    stats = json.loads((root / "stats.json").read_text())
    if base_config_source is not None:
        src: str | Path = base_config_source
    elif (root / "config.json").is_file():
        src = root
    else:
        src = meta["pretrained_source"]
    policy, _ = load_smolvla_config_and_policy(
        src,
        chunk_size=int(meta["chunk_size"]),
        n_action_steps=int(meta.get("n_action_steps", meta["chunk_size"])),
        image_hw=(int(meta["image_hw"][0]), int(meta["image_hw"][1])),
        image_key=str(meta.get("image_key", "observation.images.head")),
        vlm_local_dir=vlm_local_dir,
        load_weights=False,
        local_files_only=local_files_only,
        revision=revision,
    )
    sd = load_file(str(root / "model.safetensors"))
    policy.load_state_dict(sd, strict=True)
    policy = policy.to(torch.device(device))
    return policy, meta, stats


def cosine_lr(step: int, *, base_lr: float, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
