"""Security, confinement, size-cap, and atomic-swap tests for scripts/fetch_assets.py."""

from __future__ import annotations

import email.message
import importlib.util
import io
import json
import os
import tarfile
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_fetch_assets():
    path = REPO_ROOT / "scripts" / "fetch_assets.py"
    spec = importlib.util.spec_from_file_location("_fetch_assets", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fa = _load_fetch_assets()


def _populate_local_repo(root: Path, *, include_license: bool = True, omit: str | None = None) -> Path:
    robot = root / fa.ROBOT_SUBDIR
    for rel in fa.REQUIRED_FILES:
        if rel == omit:
            continue
        p = robot / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"content:{rel}".encode())
    if include_license:
        (root / "LICENSE-MODELS.md").write_text("CC-BY-NC-SA-4.0\n")
    return robot


def _build_tar_gz(entries: list[tuple[str, bytes]], *, symlinks: list[tuple[str, str]] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        for name, target in symlinks or []:
            info = tarfile.TarInfo(name=name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tf.addfile(info)
    return buf.getvalue()


def _valid_tar_entries(top: str = "microduck_rl-5cb94ac", *, omit: str | None = None) -> list[tuple[str, bytes]]:
    prefix = f"{top}/{fa.ROBOT_SUBDIR.as_posix()}"
    entries = [(f"{top}/LICENSE-MODELS.md", b"license-text")]
    for rel in fa.REQUIRED_FILES:
        if rel == omit:
            continue
        entries.append((f"{prefix}/{rel}", f"tar:{rel}".encode()))
    return entries


class _FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, headers: dict[str, str] | None = None):
        super().__init__(data)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_required_files_includes_allcollisions_backlash():
    assert "robot_allcollisions_backlash.xml" in fa.REQUIRED_FILES


def test_dest_confines_metadata_and_default_uses_cache_root(tmp_path: Path, monkeypatch):
    src = tmp_path / "upstream"
    _populate_local_repo(src)

    outer = tmp_path / "outer"
    dest = outer / "sub" / "custom_robot"
    out = fa.fetch_assets(dest=dest, from_local=src)
    assert out == dest
    assert (dest / "SOURCE.json").is_file()
    assert (dest / "LICENSE-MODELS.md").read_text() == "CC-BY-NC-SA-4.0\n"
    # Nothing leaked into dest.parent or dest.parent.parent.
    assert [p.name for p in outer.iterdir()] == ["sub"]
    assert [p.name for p in (outer / "sub").iterdir()] == ["custom_robot"]

    # Default (dest=None) places SOURCE.json and LICENSE-MODELS.md at robot_dir.parent.parent.
    default_robot = tmp_path / "cache" / "microduck_rl_5cb94ac" / "robot" / "microduck"
    monkeypatch.setattr(fa, "default_assets_dir", lambda: default_robot)
    out_def = fa.fetch_assets(from_local=src)
    assert out_def == default_robot
    meta_root = default_robot.parent.parent
    assert json.loads((meta_root / "SOURCE.json").read_text())["commit"] == fa.MICRODUCK_RL_COMMIT
    assert (meta_root / "LICENSE-MODELS.md").is_file()
    assert not (default_robot / "SOURCE.json").exists()


def test_rejects_non_https_urls_root_dest_missing_source_and_containment(tmp_path: Path):
    dest = tmp_path / "never_created" / "robot"
    for bad_url in ("http://example.com/a.tar.gz", "file:///etc/passwd", "ftp://example.com/a.tgz", "https://"):
        with pytest.raises(ValueError, match="https://"):
            fa.fetch_assets(dest=dest, url=bad_url)
    assert not dest.parent.exists()

    with pytest.raises(ValueError, match="filesystem root"):
        fa.fetch_assets(dest=Path("/"), url="https://example.com/a.tar.gz")

    with pytest.raises(FileNotFoundError, match="Could not find"):
        fa.fetch_assets(dest=dest, from_local=tmp_path / "does_not_exist")

    src = tmp_path / "upstream"
    robot = _populate_local_repo(src)
    with pytest.raises(ValueError, match="same directory"):
        fa.fetch_assets(dest=robot, from_local=src, force=True)
    with pytest.raises(ValueError, match="same directory"):
        fa.fetch_assets(dest=robot, from_local=robot, force=False)
    link = tmp_path / "robot_link"
    link.symlink_to(robot)
    with pytest.raises(ValueError, match="same directory"):
        fa.fetch_assets(dest=link, from_local=robot, force=True)
    with pytest.raises(ValueError, match="nested inside"):
        fa.fetch_assets(dest=robot / "nested", from_local=robot, force=True)

    # Reverse containment (B-1): dest=src or ancestor must fail without touching src.
    for force in (False, True):
        with pytest.raises(ValueError, match="must not contain source"):
            fa.fetch_assets(dest=src, from_local=src, force=force)
        assert (robot / "scene_walk.xml").read_bytes() == b"content:scene_walk.xml"
        assert (src / "LICENSE-MODELS.md").read_text() == "CC-BY-NC-SA-4.0\n"
    with pytest.raises(ValueError, match="must not contain source"):
        fa.fetch_assets(dest=tmp_path, from_local=src, force=True)
    assert (robot / "scene_walk.xml").is_file()


def test_https_redirect_handler_blocks_downgrade_and_allows_https(monkeypatch):
    handler = fa._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/start.tar.gz")
    hdrs = email.message.Message()

    for bad in ("http://example.com/downgrade.tar.gz", "ftp://example.com/a.tgz", "file:///etc/passwd"):
        with pytest.raises(ValueError, match="https://"):
            handler.redirect_request(req, io.BytesIO(), 302, "Found", hdrs, bad)

    ok_req = handler.redirect_request(
        req, io.BytesIO(), 302, "Found", hdrs, "https://codeload.example.com/ok.tar.gz"
    )
    assert ok_req is not None and ok_req.full_url == "https://codeload.example.com/ok.tar.gz"

    # Full _open_https path (offline): 302 Location: http://... raises ValueError before any HTTP request.
    class _Redirect302Handler(urllib.request.HTTPSHandler):
        def https_open(self, r):
            h = email.message.Message()
            h["Location"] = "http://evil.example/a.tar.gz"
            resp = urllib.request.addinfourl(io.BytesIO(), h, r.full_url, code=302)
            resp.msg = "Found"
            return resp

    real_build_opener = urllib.request.build_opener
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: real_build_opener(
            urllib.request.ProxyHandler({}), _Redirect302Handler(), *handlers
        ),
    )
    with pytest.raises(ValueError, match="https://"):
        fa._open_https(req, timeout_s=5.0)


def test_tarball_fetch_rejects_traversal_multi_topdir_and_skips_symlinks(tmp_path: Path, monkeypatch):
    # Valid tarball with a symlink (symlink must be ignored).
    raw_ok = _build_tar_gz(
        _valid_tar_entries(),
        symlinks=[(f"microduck_rl-5cb94ac/{fa.ROBOT_SUBDIR.as_posix()}/evil_link", "/etc/passwd")],
    )
    monkeypatch.setattr(fa, "_open_https", lambda req, timeout_s: _FakeResponse(raw_ok))
    dest = tmp_path / "ok"
    fa.fetch_assets(dest=dest, url="https://example.com/ok.tar.gz")
    assert (dest / "scene_walk.xml").read_bytes() == b"tar:scene_walk.xml"
    assert (dest / "LICENSE-MODELS.md").read_bytes() == b"license-text"
    assert not (dest / "evil_link").exists() and not (dest / "evil_link").is_symlink()

    # Path traversal member.
    bad_trav = _build_tar_gz(
        _valid_tar_entries() + [(f"microduck_rl-5cb94ac/{fa.ROBOT_SUBDIR.as_posix()}/../escape.txt", b"x")]
    )
    with pytest.raises(ValueError, match="Unsafe archive member"):
        fa._extract_tarball_bytes(bad_trav, tmp_path / "stage_trav")

    # Absolute path member.
    bad_abs = _build_tar_gz([("/etc/passwd", b"x")])
    with pytest.raises(ValueError, match="Unsafe archive member"):
        fa._extract_tarball_bytes(bad_abs, tmp_path / "stage_abs")

    # Unsafe top-level directory ('.' and '..').
    for bad_top in (".", ".."):
        bad_td = _build_tar_gz([(f"{bad_top}/README.md", b"x")])
        with pytest.raises(ValueError, match="Unsafe archive top-level"):
            fa._extract_tarball_bytes(bad_td, tmp_path / f"stage_top_{len(bad_top)}")

    # Multiple top-level directories.
    bad_multi = _build_tar_gz(_valid_tar_entries("repo-a") + [("repo-b/README.md", b"x")])
    with pytest.raises(ValueError, match="multiple top-level"):
        fa._extract_tarball_bytes(bad_multi, tmp_path / "stage_multi")


def test_tarball_size_caps_and_gzip_bomb(tmp_path: Path, monkeypatch):
    raw = _build_tar_gz(_valid_tar_entries())

    monkeypatch.setattr(fa, "MAX_COMPRESSED_BYTES", 16)
    with pytest.raises(ValueError, match="Compressed tarball"):
        fa._extract_tarball_bytes(raw, tmp_path / "c0")

    monkeypatch.setattr(fa, "_open_https", lambda req, timeout_s: _FakeResponse(raw))
    with pytest.raises(ValueError, match="exceeds"):
        fa.fetch_assets(dest=tmp_path / "c1", url="https://example.com/a.tar.gz")

    # Content-Length header rejected even before reading an oversized body.
    monkeypatch.setattr(
        fa,
        "_open_https",
        lambda req, timeout_s: _FakeResponse(b"tiny", headers={"Content-Length": "999999"}),
    )
    with pytest.raises(ValueError, match="Content-Length"):
        fa.fetch_assets(dest=tmp_path / "c_cl", url="https://example.com/a.tar.gz")

    monkeypatch.setattr(fa, "MAX_COMPRESSED_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(fa, "MAX_MEMBER_BYTES", 5)
    with pytest.raises(ValueError, match="per-member limit"):
        fa._extract_tarball_bytes(raw, tmp_path / "c2")

    monkeypatch.setattr(fa, "MAX_MEMBER_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(fa, "MAX_UNCOMPRESSED_BYTES", 30)
    with pytest.raises(ValueError, match="uncompressed size"):
        fa._extract_tarball_bytes(raw, tmp_path / "c3")

    # SF-5: gzip bomb in a *skipped* member (tiny compressed, 512 KiB uncompressed) is caught streaming.
    bomb = _build_tar_gz([("repo/ignored_bomb.bin", b"\x00" * (512 * 1024))])
    assert len(bomb) < 4096
    monkeypatch.setattr(fa, "MAX_UNCOMPRESSED_BYTES", 16 * 1024)
    with pytest.raises(ValueError, match="uncompressed size"):
        fa._extract_tarball_bytes(bomb, tmp_path / "c_bomb")


def test_atomic_swap_preserves_existing_cache_and_rolls_back(tmp_path: Path, monkeypatch):
    src_good = tmp_path / "good"
    _populate_local_repo(src_good)
    dest = tmp_path / "dest"
    fa.fetch_assets(dest=dest, from_local=src_good)
    (dest / "marker.txt").write_text("original")

    # Incomplete local re-fetch with --force must fail and preserve original cache.
    src_bad = tmp_path / "bad"
    _populate_local_repo(src_bad, omit="robot_allcollisions_backlash.xml")
    with pytest.raises(FileNotFoundError, match="robot_allcollisions_backlash.xml"):
        fa.fetch_assets(dest=dest, from_local=src_bad, force=True)
    assert (dest / "marker.txt").read_text() == "original"
    assert (dest / "robot_allcollisions_backlash.xml").is_file()

    # Incomplete tarball re-fetch with --force must also preserve original cache.
    raw_bad = _build_tar_gz(_valid_tar_entries(omit="scene_walk.xml"))
    monkeypatch.setattr(fa, "_open_https", lambda req, timeout_s: _FakeResponse(raw_bad))
    with pytest.raises(FileNotFoundError, match="scene_walk.xml"):
        fa.fetch_assets(dest=dest, url="https://example.com/bad.tar.gz", force=True)
    assert (dest / "marker.txt").read_text() == "original"
    assert not list(tmp_path.glob(".dest.stage.*"))

    # Rollback when the second os.replace (stage -> robot_dir) fails.
    real_replace = os.replace
    calls = 0

    def _fail_second(src_p, dst_p):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated swap failure")
        return real_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", _fail_second)
    with pytest.raises(OSError, match="simulated swap failure"):
        fa.fetch_assets(dest=dest, from_local=src_good, force=True)
    assert (dest / "marker.txt").read_text() == "original"
    assert not list(tmp_path.glob(".dest.stage.*"))

    # Rollback also restores a dangling symlink destination (N-1).
    dangling = tmp_path / "dangling_dest"
    dangling.symlink_to(tmp_path / "nonexistent_target")
    calls = 0
    with pytest.raises(OSError, match="simulated swap failure"):
        fa.fetch_assets(dest=dangling, from_local=src_good, force=True)
    assert dangling.is_symlink()
    assert os.readlink(dangling) == str(tmp_path / "nonexistent_target")
