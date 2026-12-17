"""Lazy-import Qwen3-VL / Qwen-VL ``Grounder`` backend for TorchTPU, CUDA, or CPU.

Uses ``AutoModelForImageTextToText`` and ``AutoProcessor`` with a fixed
``32``-divisible image size (matching ``patch_size=16, spatial_merge_size=2``)
so visual token counts stay static for TorchTPU compilation cache reuse.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from microduck_tpu.vla.pointing import (
    ALLOWED_FOLLOW_UP_SKILLS,
    ParsedInstruction,
    PointingDetection,
    format_locate_prompt,
    format_parse_instruction_prompt,
    parse_bbox_or_point_json,
    parse_instruction_json,
)

logger = logging.getLogger(__name__)
_PATCH_STRIDE = 32


class QwenVLGrounder:
    """Grounded 2D-pointing backend wrapping ``Qwen/Qwen3-VL-2B-Instruct`` (or LoRA)."""

    def __init__(
        self,
        model_id_or_dir: str | Path,
        *,
        device: str = "tpu",
        vlm_width: int = 640,
        vlm_height: int = 512,
        adapter_dir: str | Path | None = None,
        max_new_tokens: int = 36,
        use_cache: bool = True,
        use_bf16: bool = True,
        max_area_frac: float = 0.92,
    ) -> None:
        for name, val in (("vlm_width", vlm_width), ("vlm_height", vlm_height)):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val % _PATCH_STRIDE != 0:
                raise ValueError(
                    f"{name} must be a positive multiple of {_PATCH_STRIDE}, got {val!r}."
                )
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 8:
            raise ValueError(f"max_new_tokens must be an int >= 8, got {max_new_tokens!r}.")
        if isinstance(max_area_frac, bool) or not math.isfinite(float(max_area_frac)) or not (0.0 < float(max_area_frac) <= 1.0):
            raise ValueError(f"max_area_frac must be in (0, 1], got {max_area_frac!r}.")

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.device = torch.device(device)
        self.vlm_width = int(vlm_width)
        self.vlm_height = int(vlm_height)
        self.max_new_tokens = int(max_new_tokens)
        self.use_cache = bool(use_cache)
        self.max_area_frac = float(max_area_frac)
        self.amp_dtype = (
            torch.bfloat16 if (use_bf16 and self.device.type in ("tpu", "cuda")) else torch.float32
        )

        src = str(model_id_or_dir)
        pixels = self.vlm_width * self.vlm_height
        try:
            self.processor: Any = AutoProcessor.from_pretrained(
                src, min_pixels=pixels, max_pixels=pixels
            )
        except TypeError:
            logger.warning(
                "AutoProcessor.from_pretrained(%r) rejected min_pixels/max_pixels; "
                "falling back and configuring image_processor pixel bounds directly.",
                src,
            )
            self.processor = AutoProcessor.from_pretrained(src)
            ip = getattr(self.processor, "image_processor", None)
            if ip is not None and hasattr(ip, "min_pixels") and hasattr(ip, "max_pixels"):
                ip.min_pixels = pixels
                ip.max_pixels = pixels
            elif self.device.type == "tpu":
                raise RuntimeError(
                    f"Processor for {src!r} does not expose min_pixels/max_pixels; "
                    "static visual token counts cannot be guaranteed on TPU."
                ) from None

        model: Any = AutoModelForImageTextToText.from_pretrained(src, dtype=self.amp_dtype)
        if adapter_dir is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "peft is required when --adapter-dir is set (pip install 'microduck-on-tpu[vla]')."
                ) from exc

            model = PeftModel.from_pretrained(model, str(adapter_dir)).merge_and_unload()
        self.model = model.to(self.device).eval()

        self.n_locate_calls = 0
        self.locate_latencies_s: deque[float] = deque(maxlen=4096)

    def _generate(self, messages: list[dict[str, Any]], image: Any | None, max_new: int) -> str:
        torch = self._torch
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        kw: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
        if image is not None:
            kw["images"] = [image]
        inputs = {k: v.to(self.device) for k, v in self.processor(**kw).items()}
        with (
            torch.no_grad(),
            torch.amp.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=(self.amp_dtype != torch.float32)
            ),
        ):
            out = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new),
                do_sample=False,
                use_cache=self.use_cache,
            )
        prompt_len = int(inputs["input_ids"].shape[1])
        return str(self.processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)[0])

    def parse_instruction(self, prompt: str) -> ParsedInstruction:
        """Ask the VLM once per unique prompt for target phrase + follow-up skill."""
        query = format_parse_instruction_prompt(prompt, ALLOWED_FOLLOW_UP_SKILLS)
        msgs = [{"role": "user", "content": [{"type": "text", "text": query}]}]
        raw = self._generate(msgs, image=None, max_new=48)
        return parse_instruction_json(raw, fallback_prompt=prompt)

    def locate(self, rgb: np.ndarray, target: str) -> PointingDetection | None:
        """Locate ``target`` in ``rgb`` (H, W, 3) uint8 using Qwen3-VL's ``bbox_2d`` prompt."""
        from PIL import Image

        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB image (H, W, 3), got shape={arr.shape}, dtype={arr.dtype}."
            )
        im = Image.fromarray(arr, mode="RGB")
        if im.size != (self.vlm_width, self.vlm_height):
            im = im.resize((self.vlm_width, self.vlm_height), Image.BICUBIC)
        query = format_locate_prompt(target)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": query},
                ],
            }
        ]
        t0 = time.monotonic()
        raw = self._generate(msgs, image=im, max_new=self.max_new_tokens)
        self.locate_latencies_s.append(time.monotonic() - t0)
        self.n_locate_calls += 1
        return parse_bbox_or_point_json(raw, max_area_frac=self.max_area_frac)
