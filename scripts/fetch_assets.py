"""Fetch pinned Dec-2026 Microduck MJCF XMLs and CC BY-NC-SA 4.0 STL meshes.

Meshes are intentionally NOT vendored in this Apache-2.0 repository. Run this
script once per machine or container to populate ``assets_cache/`` (gitignored)
from either a local checkout of ``pollen-robotics/microduck_rl`` or its pinned
GitHub tarball.

Usage:
    python3 scripts/fetch_assets.py
    python3 scripts/fetch_assets.py --from-local /path/to/microduck_rl
    python3 scripts/fetch_assets.py --dest /work/assets_cache/robot/microduck
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse

MICRODUCK_RL_COMMIT = "5cb94ac"
MICRODUCK_RL_TARBALL_URL = (
    f"https://github.com/pollen-robotics/microduck_rl/archive/{MICRODUCK_RL_COMMIT}.tar.gz"
)
ROBOT_SUBDIR = Path("src/mjlab_microduck/robot/microduck")
REQUIRED_FILES = (
    "scene.xml",
    "scene_walk.xml",
    "scene_walk_backlash.xml",
    "scene_allcollisions.xml",
    "scene_allcollisions_backlash.xml",
    "robot_walk.xml",
    "robot_walk_backlash.xml",
    "robot_groundcontact.xml",
    "robot_allcollisions.xml",
    "robot_allcollisions_backlash.xml",
    "sensors.xml",
    "joints_properties.xml",
    "additional.xml",
    "assets/sole_left__insert_molding.stl",
    "assets/sole_right__insert_molding.stl",
    "assets/leg_left.stl",
    "assets/leg_right.stl",
    "assets/power_support.stl",
    "assets/xl330_mg.stl",
    "assets/xl330_pg.stl",
)

MAX_COMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MiB
MAX_UNCOMPRESSED_BYTES = 500 * 1024 * 1024  # 500 MiB
MAX_MEMBER_BYTES = 100 * 1024 * 1024  # 100 MiB
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB


def default_assets_dir(repo_root: Path | None = None) -> Path:
    root = repo_root or Path(__file__).resolve().parents[1]
    return root / "assets_cache" / f"microduck_rl_{MICRODUCK_RL_COMMIT}" / "robot" / "microduck"


def verify_assets(robot_dir: Path) -> None:
    missing = [rel for rel in REQUIRED_FILES if not (robot_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete Microduck assets at {robot_dir}; missing: {missing}"
        )


def _validate_https_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Asset tarball URL must use https://, got {url!r}.")


def _read_bounded(stream: BinaryIO, limit: int, *, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(min(_READ_CHUNK_BYTES, limit - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ValueError(f"{label} exceeds maximum allowed size of {limit} bytes.")
        chunks.append(chunk)
    return b"".join(chunks)


class _BoundedReader:
    """Stream wrapper that aborts once total bytes read exceed ``limit``."""

    def __init__(self, stream: BinaryIO, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        self.bytes_read = 0

    def read(self, size: int | None = -1) -> bytes:
        remaining = self._limit - self.bytes_read
        to_read = remaining + 1 if (size is None or size < 0) else min(size, remaining + 1)
        chunk = self._stream.read(to_read)
        self.bytes_read += len(chunk)
        if self.bytes_read > self._limit:
            raise ValueError(
                f"Archive uncompressed size exceeds limit of {self._limit} bytes."
            )
        return chunk


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects that downgrade or switch away from ``https://``."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_https(req: urllib.request.Request, timeout_s: float):
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return opener.open(req, timeout=timeout_s)


def _resolve_local_source(src_root: Path, robot_dir: Path) -> Path:
    candidate = src_root / ROBOT_SUBDIR
    if not candidate.is_dir():
        if (src_root / "scene_walk.xml").is_file():
            candidate = src_root
        else:
            raise FileNotFoundError(
                f"Could not find {ROBOT_SUBDIR} or scene_walk.xml under {src_root}"
            )
    src_resolved = src_root.resolve()
    cand_resolved = candidate.resolve()
    dest_resolved = robot_dir.resolve()
    if cand_resolved == dest_resolved:
        raise ValueError(
            f"Source and destination resolve to the same directory: {cand_resolved}"
        )
    if dest_resolved.is_relative_to(cand_resolved):
        raise ValueError(
            f"Destination {dest_resolved} must not be nested inside source {cand_resolved}."
        )
    if cand_resolved.is_relative_to(dest_resolved) or src_resolved.is_relative_to(dest_resolved):
        raise ValueError(
            f"Destination {dest_resolved} must not contain source {src_resolved}."
        )
    return candidate


def _copy_from_local(src_root: Path, candidate: Path, stage_dir: Path) -> bytes | None:
    shutil.copytree(candidate, stage_dir)
    lic = src_root / "LICENSE-MODELS.md"
    return lic.read_bytes() if lic.is_file() else None


def _extract_tarball_bytes(raw: bytes, stage_dir: Path) -> bytes | None:
    """Safely extract ``ROBOT_SUBDIR`` and optional ``LICENSE-MODELS.md`` into ``stage_dir``."""
    if len(raw) > MAX_COMPRESSED_BYTES:
        raise ValueError(
            f"Compressed tarball ({len(raw)} bytes) exceeds limit of {MAX_COMPRESSED_BYTES} bytes."
        )
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_resolved = stage_dir.resolve()
    prefix = f"{ROBOT_SUBDIR.as_posix()}/"
    top_dir: str | None = None
    total_uncompressed = 0
    license_bytes: bytes | None = None

    def _read_member(tf: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
        nonlocal total_uncompressed
        if member.size < 0 or member.size > MAX_MEMBER_BYTES:
            raise ValueError(
                f"Archive member {member.name!r} size ({member.size}) exceeds "
                f"per-member limit of {MAX_MEMBER_BYTES} bytes."
            )
        remaining = MAX_UNCOMPRESSED_BYTES - total_uncompressed
        if member.size > remaining:
            raise ValueError(
                f"Archive uncompressed size exceeds limit of {MAX_UNCOMPRESSED_BYTES} bytes."
            )
        src = tf.extractfile(member)
        if src is None:
            return b""
        cap = min(MAX_MEMBER_BYTES, remaining)
        data = _read_bounded(src, cap, label=f"Archive member {member.name!r}")
        total_uncompressed += len(data)
        return data

    # Stream-decompress through _BoundedReader so a gzip bomb (even in skipped
    # members) is rejected before reading past MAX_UNCOMPRESSED_BYTES.
    with (
        gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz,
        tarfile.open(fileobj=_BoundedReader(gz, MAX_UNCOMPRESSED_BYTES), mode="r|") as tf,
    ):
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if name.startswith("/") or "\\" in name or "/" not in name:
                raise ValueError(f"Unsafe archive member path: {name!r}")
            head, rest = name.split("/", 1)
            if head in ("", ".", ".."):
                raise ValueError(f"Unsafe archive top-level directory: {name!r}")
            if top_dir is None:
                top_dir = head
            elif head != top_dir:
                raise ValueError(
                    f"Archive contains multiple top-level directories: {top_dir!r} and {head!r}."
                )

            if rest == "LICENSE-MODELS.md":
                license_bytes = _read_member(tf, member)
                continue
            if not rest.startswith(prefix):
                continue

            rel_str = rest[len(prefix) :]
            rel = Path(rel_str)
            if not rel_str or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe archive member path: {name!r}")
            dst = stage_dir / rel
            if not dst.resolve().is_relative_to(stage_resolved):
                raise ValueError(f"Archive member escapes staging directory: {name!r}")
            data = _read_member(tf, member)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)

    return license_bytes


def _download_tarball(url: str, stage_dir: Path, timeout_s: float = 120.0) -> bytes | None:
    _validate_https_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "microduck-on-tpu/0.1"})
    with _open_https(req, timeout_s) as resp:
        content_length = resp.headers.get("Content-Length") if hasattr(resp, "headers") else None
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                declared = -1
            if declared > MAX_COMPRESSED_BYTES:
                raise ValueError(
                    f"Compressed tarball Content-Length ({declared}) exceeds "
                    f"limit of {MAX_COMPRESSED_BYTES} bytes."
                )
        raw = _read_bounded(resp, MAX_COMPRESSED_BYTES, label="Compressed tarball")
    return _extract_tarball_bytes(raw, stage_dir)


def _write_file_atomic(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False
        ) as f:
            tmp_path = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)


def fetch_assets(
    *,
    dest: Path | None = None,
    from_local: Path | None = None,
    url: str = MICRODUCK_RL_TARBALL_URL,
    force: bool = False,
) -> Path:
    robot_dir = Path(os.path.abspath(dest)) if dest is not None else default_assets_dir()
    if robot_dir.parent == robot_dir:
        raise ValueError(f"Destination must not be a filesystem root: {robot_dir}")
    meta_dir = robot_dir if dest is not None else robot_dir.parent.parent

    # Validate inputs before hitting the cache fast-path or touching disk.
    local_candidate: Path | None = None
    if from_local is not None:
        local_candidate = _resolve_local_source(Path(from_local), robot_dir)
    else:
        _validate_https_url(url)

    if not force and robot_dir.is_dir():
        try:
            verify_assets(robot_dir)
            return robot_dir
        except FileNotFoundError:
            pass

    meta = {
        "source_repo": "pollen-robotics/microduck_rl",
        "commit": MICRODUCK_RL_COMMIT,
        "mesh_license": "CC-BY-NC-SA-4.0 (do not commit .stl files into this repo)",
        "xml_license": "Apache-2.0",
    }
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode("utf-8")

    robot_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{robot_dir.name}.stage.", dir=robot_dir.parent
    ) as tmp:
        stage = Path(tmp) / "robot"
        if from_local is not None:
            assert local_candidate is not None
            license_bytes = _copy_from_local(Path(from_local), local_candidate, stage)
        else:
            license_bytes = _download_tarball(url, stage)

        verify_assets(stage)

        # When --dest is explicit, keep metadata strictly inside robot_dir as part of the swap.
        if dest is not None:
            if license_bytes is not None:
                (stage / "LICENSE-MODELS.md").write_bytes(license_bytes)
            (stage / "SOURCE.json").write_bytes(meta_bytes)

        backup = Path(tmp) / "backup"
        had_existing = robot_dir.exists() or robot_dir.is_symlink()
        if had_existing:
            os.replace(robot_dir, backup)
        try:
            os.replace(stage, robot_dir)
        except BaseException:
            if (
                had_existing
                and (backup.exists() or backup.is_symlink())
                and not (robot_dir.exists() or robot_dir.is_symlink())
            ):
                os.replace(backup, robot_dir)
            raise

    if dest is None:
        if license_bytes is not None:
            _write_file_atomic(meta_dir / "LICENSE-MODELS.md", license_bytes)
        _write_file_atomic(meta_dir / "SOURCE.json", meta_bytes)

    return robot_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Fetch pinned Dec-2026 Microduck MJCF/STL assets.")
    parser.add_argument("--dest", type=Path, default=None, help="Target robot/microduck directory.")
    parser.add_argument("--from-local", type=Path, default=None, help="Copy from a local microduck_rl checkout.")
    parser.add_argument("--url", type=str, default=MICRODUCK_RL_TARBALL_URL)
    parser.add_argument("--force", action="store_true", help="Re-fetch even if already present.")
    args = parser.parse_args(argv)
    out = fetch_assets(dest=args.dest, from_local=args.from_local, url=args.url, force=args.force)
    print(f"[fetch_assets] ready: {out}", flush=True)
    return out


if __name__ == "__main__":
    main()
