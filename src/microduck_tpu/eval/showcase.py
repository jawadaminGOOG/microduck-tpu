"""Automated headless MuJoCo showcase GIF, MP4, flock-grid, and progression-reel pipeline.

Uses two-pass ``ffmpeg`` (``palettegen`` + ``paletteuse``) for crisp, compact
looping GIFs and H.264 ``yuv420p`` MP4s (compatible with Hugging Face Hub's
``replay.mp4`` widget and Google Docs/Slides).
"""

from __future__ import annotations

import contextlib
import html
import math
import shutil
import subprocess
import tempfile
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

_DEFAULT_FFMPEG_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class GalleryEntry:
    title: str
    filename: str
    caption: str
    category: str = "skill"
    metrics_line: str = ""


def _load_font(size: int):
    from PIL import ImageFont

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _validate_frames(frames: Sequence[np.ndarray], *, what: str = "media") -> tuple[int, int]:
    """Validate non-empty sequence of uniform ``(h, w, 3)`` RGB frames and return ``(h, w)``."""
    if not frames:
        raise ValueError(f"Cannot save empty frame list to {what}.")
    first = np.asarray(frames[0])
    if first.ndim != 3 or first.shape[2] != 3 or first.shape[0] <= 0 or first.shape[1] <= 0:
        raise ValueError(f"Expected RGB frames of shape (h, w, 3), got {first.shape}.")
    expected = first.shape
    for i, fr in enumerate(frames[1:], start=1):
        shape = np.asarray(fr).shape
        if shape != expected:
            raise ValueError(f"Frame {i} shape {shape} does not match expected {expected}.")
    return int(expected[0]), int(expected[1])


def _validate_fps(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")
    return fval


def annotate_frame(
    frame: np.ndarray,
    *,
    top_left: str = "",
    top_right: str = "",
    bottom_right: str = "",
    bottom_bar: str = "",
    rec_active: bool = False,
    badge_color: tuple[int, int, int] = (24, 32, 44),
) -> np.ndarray:
    """Draw clean, readable dark-pill HUD labels onto an RGB uint8 frame."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size
    font_sz = max(12, min(22, round(h * 0.042)))
    font = _load_font(font_sz)
    small_font = _load_font(max(11, font_sz - 2))
    pad = max(6, font_sz // 2)

    if top_left:
        bbox = draw.textbbox((0, 0), top_left, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.rounded_rectangle(
            [10, 10, 10 + tw + 2 * pad, 10 + th + pad + 4],
            radius=6,
            fill=(*badge_color, 195),
        )
        draw.text((10 + pad, 10 + pad // 2), top_left, font=font, fill=(255, 255, 255, 255))

    if top_right or rec_active:
        label = top_right or "REC"
        bbox = draw.textbbox((0, 0), label, font=small_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        dot_w = (th + 6) if rec_active else 0
        box_w = tw + dot_w + 2 * pad
        x0 = max(10, w - 10 - box_w)
        draw.rounded_rectangle(
            [x0, 10, x0 + box_w, 10 + th + pad + 4],
            radius=6,
            fill=(160, 24, 24, 215) if rec_active else (*badge_color, 185),
        )
        tx = x0 + pad
        if rec_active:
            cy = 10 + (th + pad + 4) // 2
            r = max(4, th // 3)
            draw.ellipse([tx, cy - r, tx + 2 * r, cy + r], fill=(255, 90, 90, 255))
            tx += 2 * r + 6
        draw.text((tx, 10 + pad // 2), label, font=small_font, fill=(255, 255, 255, 255))

    bar_h = 0
    if bottom_bar:
        bbox = draw.textbbox((0, 0), bottom_bar, font=small_font)
        th = bbox[3] - bbox[1]
        bar_h = th + pad + 8
        draw.rectangle([0, h - bar_h, w, h], fill=(16, 22, 32, 205))
        draw.text((12, h - bar_h + (bar_h - th) // 2 - 1), bottom_bar, font=small_font, fill=(242, 246, 250, 255))

    if bottom_right:
        bbox = draw.textbbox((0, 0), bottom_right, font=small_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        box_w = tw + 2 * pad
        box_h = th + pad + 4
        x0 = max(6, w - 8 - box_w)
        bottom_margin = (bar_h + 6) if bar_h else 6
        y0 = max(6, h - bottom_margin - box_h)
        draw.rounded_rectangle(
            [x0, y0, x0 + box_w, y0 + box_h],
            radius=6,
            fill=(*badge_color, 210),
        )
        draw.text(
            (x0 + pad, y0 + (box_h - th) // 2 - bbox[1]),
            bottom_right,
            font=small_font,
            fill=(255, 255, 255, 255),
        )

    return np.asarray(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def annotate_clip(
    frames: Sequence[np.ndarray],
    *,
    title: str = "",
    frame_labels: Sequence[str] | None = None,
    badge: str = "TPU v7x · TorchTPU",
) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for i, fr in enumerate(frames):
        sub = frame_labels[i] if (frame_labels and i < len(frame_labels)) else ""
        out.append(annotate_frame(fr, top_left=title, top_right=badge, bottom_bar=sub))
    return out


def _resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.shape[1] == width and frame.shape[0] == height:
        return np.asarray(frame, dtype=np.uint8)
    from PIL import Image

    return np.asarray(
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def compose_grid(
    clips: Sequence[Sequence[np.ndarray]],
    labels: Sequence[str],
    *,
    rows: int,
    cols: int,
    tile_size: tuple[int, int] = (360, 270),
    title: str = "",
    gap: int = 4,
    bg_color: tuple[int, int, int] = (18, 24, 34),
    label_pos: Literal["top-left", "bottom-right"] = "top-left",
) -> list[np.ndarray]:
    """Compose up to ``rows * cols`` clips into a synchronized looping grid (2x2, 2x3, 1x3)."""
    if label_pos not in ("top-left", "bottom-right"):
        raise ValueError(f"label_pos must be 'top-left' or 'bottom-right', got {label_pos!r}.")
    if not clips:
        raise ValueError("compose_grid requires at least one clip.")
    if len(clips) > rows * cols:
        raise ValueError(f"Got {len(clips)} clips for a {rows}x{cols} grid.")
    if len(labels) != len(clips):
        raise ValueError("labels length must match clips length.")

    tw, th = tile_size
    n_frames = max(len(c) for c in clips)
    if n_frames == 0:
        raise ValueError("All clips are empty.")

    header_h = 36 if title else 0
    total_w = cols * tw + (cols + 1) * gap
    total_h = header_h + rows * th + (rows + 1) * gap

    header_img = None
    if title:
        from PIL import Image, ImageDraw

        hi = Image.new("RGB", (total_w, header_h), bg_color)
        d = ImageDraw.Draw(hi)
        font = _load_font(16)
        d.text((gap + 8, 9), title, font=font, fill=(245, 248, 252))
        header_img = np.asarray(hi, dtype=np.uint8)

    def _label_tile(tile: np.ndarray, label: str) -> np.ndarray:
        if label_pos == "bottom-right":
            return annotate_frame(tile, bottom_right=label)
        return annotate_frame(tile, top_left=label)

    # Pre-annotate & resize tiles once per clip.
    prepared: list[list[np.ndarray]] = []
    for clip, label in zip(clips, labels, strict=True):
        if not clip:
            blank = np.full((th, tw, 3), bg_color, dtype=np.uint8)
            prepared.append([_label_tile(blank, label)])
        else:
            prepared.append([_label_tile(_resize_frame(fr, tw, th), label) for fr in clip])

    out: list[np.ndarray] = []
    for t in range(n_frames):
        canvas = np.full((total_h, total_w, 3), bg_color, dtype=np.uint8)
        if header_img is not None:
            canvas[:header_h, :, :] = header_img
        for idx, pclip in enumerate(prepared):
            r, c = divmod(idx, cols)
            y0 = header_h + gap + r * (th + gap)
            x0 = gap + c * (tw + gap)
            canvas[y0 : y0 + th, x0 : x0 + tw, :] = pclip[t % len(pclip)]
        out.append(canvas)
    return out


def compose_progression_reel(
    clips: Sequence[Sequence[np.ndarray]],
    labels: Sequence[str],
    *,
    title: str = "Training Progression (Cloud TPU v7x · TorchTPU)",
    tile_size: tuple[int, int] = (320, 260),
) -> list[np.ndarray]:
    """Compose a 1xN (typically 3-panel: early / mid / final) training progression reel."""
    return compose_grid(
        clips,
        labels,
        rows=1,
        cols=len(clips),
        tile_size=tile_size,
        title=title,
    )


def _write_raw_mp4_ffmpeg(
    frames: Sequence[np.ndarray],
    out_path: Path,
    *,
    input_fps: float,
    output_fps: float | None = None,
    timeout_s: float = _DEFAULT_FFMPEG_TIMEOUT_S,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode MP4/GIF showcase media.")
    h, w = _validate_frames(frames, what="MP4")
    in_fps = _validate_fps(input_fps, "input_fps")
    out_fps = _validate_fps(output_fps, "fps") if output_fps is not None else None

    # Separate input capture rate (-r) from output resampling (fps=) to preserve 1.0x speed.
    vf_parts: list[str] = []
    if out_fps is not None and abs(out_fps - in_fps) > 1e-6:
        vf_parts.append(f"fps={out_fps:g}")
    # Ensure even dimensions for yuv420p.
    pad_w = w + (w % 2)
    pad_h = h + (h % 2)
    if pad_w != w or pad_h != h:
        vf_parts.append(f"pad={pad_w}:{pad_h}:0:0:color=black")
    vf = ",".join(vf_parts) if vf_parts else "null"

    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{in_fps:g}",
        "-i", "-",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path.resolve()),
    ]
    with tempfile.TemporaryFile() as err_file:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_file
        )
        timed_out = threading.Event()

        def _on_timeout() -> None:
            timed_out.set()
            with contextlib.suppress(OSError):
                proc.kill()

        timer = threading.Timer(timeout_s, _on_timeout)
        timer.daemon = True
        timer.start()
        broken_pipe = False
        try:
            assert proc.stdin is not None
            try:
                for fr in frames:
                    proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
            except BrokenPipeError:
                broken_pipe = True
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    broken_pipe = True
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out.set()
                proc.kill()
                rc = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        err_file.seek(0)
        err = err_file.read().decode("utf-8", errors="replace")
    if timed_out.is_set():
        raise RuntimeError(f"ffmpeg MP4 encode timed out after {timeout_s}s: {err}")
    if rc != 0 or broken_pipe:
        raise RuntimeError(f"ffmpeg MP4 encode failed (rc={rc}): {err}")


def save_mp4(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    fps: float = 25,
    input_fps: float | None = None,
    timeout_s: float = _DEFAULT_FFMPEG_TIMEOUT_S,
) -> Path:
    """Encode RGB uint8 frames to an H.264 yuv420p MP4 at 1.0x real-time speed."""
    _validate_frames(frames, what="MP4")
    out_fps = _validate_fps(fps, "fps")
    in_fps = out_fps if input_fps is None else _validate_fps(input_fps, "input_fps")
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    _write_raw_mp4_ffmpeg(frames, dst, input_fps=in_fps, output_fps=out_fps, timeout_s=timeout_s)
    return dst


def _decode_stderr(raw: str | bytes | None) -> str:
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else (raw or "")


def _run_ffmpeg_step(cmd: list[str], *, stage: str, timeout_s: float) -> None:
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"ffmpeg GIF {stage} failed (rc={exc.returncode}): {_decode_stderr(exc.stderr)}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ffmpeg GIF {stage} timed out after {timeout_s}s: {_decode_stderr(exc.stderr)}"
        ) from exc


def save_gif(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    fps: float = 20,
    input_fps: float | None = None,
    max_width: int | None = None,
    timeout_s: float = _DEFAULT_FFMPEG_TIMEOUT_S,
) -> Path:
    """Encode RGB uint8 frames to a crisp looping GIF via two-pass ffmpeg palettegen."""
    h, w = _validate_frames(frames, what="GIF")
    out_fps = _validate_fps(fps, "fps")
    in_fps = out_fps if input_fps is None else _validate_fps(input_fps, "input_fps")
    if max_width is not None and max_width <= 0:
        raise ValueError(f"max_width must be positive, got {max_width!r}.")
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from PIL import Image

        warnings.warn(
            "ffmpeg not found on PATH; falling back to Pillow GIF encoder (lower quality).",
            RuntimeWarning,
            stacklevel=2,
        )
        if out_fps < in_fps and len(frames) > 1:
            total_s = len(frames) / in_fps
            n_out = max(1, round(total_s * out_fps))
            selected = [
                frames[min(len(frames) - 1, int(k * in_fps / out_fps))] for k in range(n_out)
            ]
            play_fps = out_fps
        else:
            selected = list(frames)
            play_fps = in_fps
        target_size: tuple[int, int] | None = None
        if max_width is not None and w > max_width:
            new_w = int(max_width)
            new_h = max(1, round(h * new_w / w))
            target_size = (new_w, new_h)
        imgs = []
        for f in selected:
            im = Image.fromarray(np.asarray(f, dtype=np.uint8))
            if target_size is not None:
                im = im.resize(target_size, Image.Resampling.LANCZOS)
            imgs.append(im)
        imgs[0].save(
            str(dst), save_all=True, append_images=imgs[1:],
            duration=max(20, round(1000.0 / play_fps)), loop=0, optimize=True,
        )
        return dst

    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "src.mp4"
        palette = Path(tmp) / "palette.png"
        _write_raw_mp4_ffmpeg(frames, mp4, input_fps=in_fps, output_fps=None, timeout_s=timeout_s)
        scale = f"fps={out_fps:g}"
        if max_width is not None and w > max_width:
            scale += f",scale={int(max_width)}:-1:flags=lanczos"
        _run_ffmpeg_step(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4),
             "-vf", f"{scale},palettegen=stats_mode=diff", str(palette)],
            stage="palettegen",
            timeout_s=timeout_s,
        )
        _run_ffmpeg_step(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(palette),
             "-lavfi", f"{scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
             "-loop", "0", str(dst.resolve())],
            stage="paletteuse",
            timeout_s=timeout_s,
        )
    return dst


def save_contact_sheet(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    *,
    num_samples: int = 6,
    cols: int = 3,
    tile_size: tuple[int, int] = (320, 240),
    title: str = "",
    label_pos: Literal["top-left", "bottom-right"] = "bottom-right",
) -> Path:
    """Save a static PNG keyframe contact sheet (for visual inspection and VLM scoring)."""
    from PIL import Image

    _validate_frames(frames, what="contact sheet")
    idxs = np.linspace(0, len(frames) - 1, min(num_samples, len(frames)), dtype=int)
    clips = [[frames[int(i)]] for i in idxs]
    labels = [f"frame {int(i)}" for i in idxs]
    rows = int(np.ceil(len(clips) / cols))
    sheet = compose_grid(
        clips, labels, rows=rows, cols=cols, tile_size=tile_size, title=title, label_pos=label_pos
    )[0]
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(str(dst))
    return dst


def write_gallery_index(out_dir: str | Path, entries: Sequence[GalleryEntry], *, title: str = "Microduck on Cloud TPU v7x — Simulation Showcase") -> tuple[Path, Path]:
    """Write both ``GALLERY.md`` and a standalone ``index.html`` for a showcase directory."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    md_lines = [f"# {title}", "", "All clips rendered headless in full-mesh CPU MuJoCo (Dec-2026 15-DoF `mouth-v1`, mixed 5 MG + 10 PG BAM M6, 200 Hz 3–6 step command delay).", ""]
    cards_html: list[str] = []
    for e in entries:
        md_lines.extend([
            f"## {e.title}",
            f"![{e.title}]({e.filename})",
            f"{e.caption}" + (f" — *{e.metrics_line}*" if e.metrics_line else ""),
            "",
        ])
        cards_html.append(
            f'<figure class="card"><img src="{html.escape(e.filename)}" alt="{html.escape(e.title)}" loading="lazy"/>'
            f'<figcaption><span class="tag">{html.escape(e.category)}</span>'
            f'<h3>{html.escape(e.title)}</h3><p>{html.escape(e.caption)}</p>'
            + (f'<div class="metrics">{html.escape(e.metrics_line)}</div>' if e.metrics_line else "")
            + "</figcaption></figure>"
        )

    md_path = root / "GALLERY.md"
    md_path.write_text("\n".join(md_lines))

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141c; color: #eef2f7; margin: 0; padding: 28px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: #9aa7b8; margin: 0 0 24px; font-size: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 20px; }}
  .card {{ background: #171f2b; border: 1px solid #263244; border-radius: 10px; overflow: hidden; margin: 0; }}
  .card img {{ width: 100%; display: block; background: #0b0f15; }}
  figcaption {{ padding: 14px 16px; }}
  .tag {{ display: inline-block; font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: #7dd3fc; margin-bottom: 4px; }}
  h3 {{ margin: 2px 0 6px; font-size: 16px; }}
  p {{ margin: 0; color: #c4cfdd; font-size: 13px; line-height: 1.45; }}
  .metrics {{ margin-top: 8px; font-family: ui-monospace, monospace; font-size: 12px; color: #86efac; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="sub">Full-mesh CPU MuJoCo · Dec-2026 65→15 mouth-v1 · 5 MG + 10 PG BAM M6 · 200 Hz 15–30 ms command delay</p>
  <div class="grid">{''.join(cards_html)}</div>
</body>
</html>
"""
    html_path = root / "index.html"
    html_path.write_text(html_doc)
    return md_path, html_path
