"""Mandatory human-in-the-loop review and promotion gate for Trick Factory policies.

No factory-generated candidate may ever be promoted into the robot's skill bank
without:
  1. ``safety.passed is True`` (on full-mesh ``scene_allcollisions.xml``),
  2. An explicit human approval record (``reviewer`` non-empty string AND
     ``watched_video is True``),
  3. Clean bundle copy containing ONLY ``policy.onnx``, ``manifest.json``,
     ``trick_spec.json``, and optional ``replay.mp4`` / ``preview.gif`` /
     ``approval.json`` — NEVER ``.pt``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from microduck_tpu.factory.schema import NAME_RE, TrickSpecError, parse_trick_spec


class ApprovalError(PermissionError):
    """Raised when attempting to approve or promote an ineligible/unreviewed candidate."""


def _now_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_name(name: Any) -> str:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ApprovalError(f"Invalid trick name {name!r}; must match {NAME_RE.pattern}.")
    return name


def _validate_spec_and_sha(spec_dict: Any, spec_sha256: Any) -> tuple[dict[str, Any], str]:
    try:
        spec = parse_trick_spec(spec_dict)
    except TrickSpecError as exc:
        raise ApprovalError(f"Invalid TrickSpec in candidate report: {exc}") from exc
    actual_sha = spec.sha256()
    if not isinstance(spec_sha256, str) or actual_sha != spec_sha256:
        raise ApprovalError(
            f"TrickSpec SHA-256 mismatch: expected {spec_sha256!r}, got {actual_sha!r}."
        )
    return spec.to_dict(), actual_sha


def _read_regular_file(
    path: str | Path,
    *,
    expected_suffix: str,
    label: str,
) -> tuple[Path, bytes, str]:
    """Read a non-symlink regular file with the expected suffix and return (resolved, bytes, sha256)."""
    if not isinstance(path, (str, Path)) or not str(path):
        raise ApprovalError(f"Missing path for {label}.")
    p = Path(path)
    if p.suffix.lower() != expected_suffix:
        raise ApprovalError(f"{label} must have suffix {expected_suffix!r}, got {p.suffix!r}.")
    if p.is_symlink():
        raise ApprovalError(f"Refusing symlink for {label}: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(p, flags)
    except OSError as exc:
        raise ApprovalError(f"Cannot read {label} at {p}: {exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ApprovalError(f"{label} is not a regular file: {p}")
        data = fh.read()
    return p.resolve(), data, hashlib.sha256(data).hexdigest()


def _resolve_optional_media(path: str, *, expected_suffix: str, label: str) -> str:
    if not path:
        return ""
    resolved, _, _ = _read_regular_file(path, expected_suffix=expected_suffix, label=label)
    return str(resolved)


def _load_report(report_path: str | Path) -> tuple[Path, dict[str, Any]]:
    rp = Path(report_path)
    try:
        report = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApprovalError(f"Cannot read candidate report {rp}: {exc}") from exc
    if not isinstance(report, dict):
        raise ApprovalError(f"Candidate report {rp} must be a JSON object.")
    return rp, report


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_candidate_report(
    candidate_dir: str | Path,
    *,
    candidate_id: str,
    spec_dict: dict[str, Any],
    spec_sha256: str,
    onnx_path: str | Path,
    manifest_path: str | Path,
    safety: dict[str, Any],
    score: dict[str, Any],
    telemetry: dict[str, Any],
    preview_gif: str = "",
    replay_mp4: str = "",
    contact_sheet: str = "",
) -> Path:
    """Write a ``candidate_report.json`` initialized strictly to ``pending_human_review`` (or ``rejected_safety``)."""
    validated_spec, verified_spec_sha = _validate_spec_and_sha(spec_dict, spec_sha256)
    onnx_resolved, _, onnx_sha = _read_regular_file(onnx_path, expected_suffix=".onnx", label="onnx")
    man_resolved, _, man_sha = _read_regular_file(
        manifest_path, expected_suffix=".json", label="manifest"
    )
    gif_resolved = _resolve_optional_media(preview_gif, expected_suffix=".gif", label="preview_gif")
    mp4_resolved = _resolve_optional_media(replay_mp4, expected_suffix=".mp4", label="replay_mp4")
    sheet_resolved = _resolve_optional_media(
        contact_sheet, expected_suffix=".png", label="contact_sheet"
    )

    cdir = Path(candidate_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    safety_passed = isinstance(safety, dict) and safety.get("passed") is True
    status = "pending_human_review" if safety_passed else "rejected_safety"
    report = {
        "candidate_id": candidate_id,
        "status": status,
        "created_utc": _now_utc(),
        "spec_sha256": verified_spec_sha,
        "spec": validated_spec,
        "artifacts": {
            "onnx": str(onnx_resolved),
            "onnx_sha256": onnx_sha,
            "manifest": str(man_resolved),
            "manifest_sha256": man_sha,
            "preview_gif": gif_resolved,
            "replay_mp4": mp4_resolved,
            "contact_sheet": sheet_resolved,
        },
        "safety": safety,
        "score": score,
        "telemetry": telemetry,
        "approval": None,
    }
    out = cdir / "candidate_report.json"
    _write_json_atomic(out, report)
    return out


def approve_candidate(
    report_path: str | Path,
    *,
    reviewer: str,
    watched_video: bool,
    notes: str = "",
) -> dict[str, Any]:
    """Record explicit human approval after watching the rendered rollout video/GIF."""
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ApprovalError("Approval requires a non-empty human reviewer identifier.")
    if watched_video is not True:
        raise ApprovalError("Approval requires watched_video=True (mandatory human video review).")

    rp, report = _load_report(report_path)
    safety = report.get("safety")
    if not isinstance(safety, dict) or safety.get("passed") is not True:
        reasons = safety.get("reasons") if isinstance(safety, dict) else None
        raise ApprovalError(
            f"Cannot approve candidate {report.get('candidate_id')!r}: failed safety gate "
            f"({reasons})."
        )
    if report.get("status") != "pending_human_review":
        raise ApprovalError(
            f"Cannot approve candidate {report.get('candidate_id')!r}: "
            f"status={report.get('status')!r} (must be 'pending_human_review')."
        )

    _, spec_sha = _validate_spec_and_sha(report.get("spec"), report.get("spec_sha256"))
    arts = report.get("artifacts")
    if not isinstance(arts, dict):
        raise ApprovalError("Cannot approve candidate: missing artifacts record.")

    _, _, onnx_sha = _read_regular_file(arts.get("onnx", ""), expected_suffix=".onnx", label="onnx")
    if onnx_sha != arts.get("onnx_sha256"):
        raise ApprovalError("Cannot approve candidate: policy.onnx SHA-256 changed since evaluation.")
    _, _, man_sha = _read_regular_file(
        arts.get("manifest", ""), expected_suffix=".json", label="manifest"
    )
    if man_sha != arts.get("manifest_sha256"):
        raise ApprovalError(
            "Cannot approve candidate: manifest.json SHA-256 changed since evaluation."
        )

    report["status"] = "approved"
    report["approval"] = {
        "reviewer": reviewer.strip(),
        "watched_video": True,
        "notes": notes,
        "approved_utc": _now_utc(),
        "spec_sha256": spec_sha,
        "onnx_sha256": onnx_sha,
        "manifest_sha256": man_sha,
    }
    _write_json_atomic(rp, report)
    return report


def reject_candidate(report_path: str | Path, *, reviewer: str, reason: str) -> dict[str, Any]:
    rp, report = _load_report(report_path)
    rev = reviewer.strip() if isinstance(reviewer, str) and reviewer.strip() else "unknown"
    report["status"] = "rejected_human"
    report["approval"] = {
        "reviewer": rev,
        "watched_video": False,
        "notes": reason,
        "rejected_utc": _now_utc(),
    }
    _write_json_atomic(rp, report)
    return report


def promote_candidate(report_path: str | Path, skill_bank_dir: str | Path) -> Path:
    """Copy an approved, integrity-verified candidate bundle into ``skill_bank_dir/<name>``."""
    _, report = _load_report(report_path)
    if report.get("status") != "approved":
        raise ApprovalError(
            f"Refusing to promote {report.get('candidate_id')!r}: status={report.get('status')!r} "
            "(must be 'approved' by a human reviewer)."
        )
    approval = report.get("approval")
    rev = approval.get("reviewer") if isinstance(approval, dict) else None
    if (
        not isinstance(approval, dict)
        or not isinstance(rev, str)
        or not rev.strip()
        or approval.get("watched_video") is not True
    ):
        raise ApprovalError("Refusing to promote: missing verified human approval record.")
    safety = report.get("safety")
    if not isinstance(safety, dict) or safety.get("passed") is not True:
        raise ApprovalError("Refusing to promote: safety gate did not pass.")

    spec_raw = report.get("spec")
    if not isinstance(spec_raw, dict):
        raise ApprovalError("Refusing to promote: missing spec object.")
    name = _validate_name(spec_raw.get("name"))
    validated_spec, spec_sha = _validate_spec_and_sha(spec_raw, report.get("spec_sha256"))
    if approval.get("spec_sha256") != spec_sha:
        raise ApprovalError("Refusing to promote: TrickSpec SHA-256 changed after approval.")

    arts = report.get("artifacts")
    if not isinstance(arts, dict):
        raise ApprovalError("Refusing to promote: missing artifacts record.")

    _, onnx_bytes, onnx_sha = _read_regular_file(
        arts.get("onnx", ""), expected_suffix=".onnx", label="onnx"
    )
    if onnx_sha != arts.get("onnx_sha256") or onnx_sha != approval.get("onnx_sha256"):
        raise ApprovalError("Refusing to promote: policy.onnx SHA-256 changed after approval.")

    _, man_bytes, man_sha = _read_regular_file(
        arts.get("manifest", ""), expected_suffix=".json", label="manifest"
    )
    if man_sha != arts.get("manifest_sha256") or man_sha != approval.get("manifest_sha256"):
        raise ApprovalError("Refusing to promote: manifest.json SHA-256 changed after approval.")

    replay_bytes: bytes | None = None
    if arts.get("replay_mp4"):
        _, replay_bytes, _ = _read_regular_file(
            arts["replay_mp4"], expected_suffix=".mp4", label="replay_mp4"
        )
    preview_bytes: bytes | None = None
    if arts.get("preview_gif"):
        _, preview_bytes, _ = _read_regular_file(
            arts["preview_gif"], expected_suffix=".gif", label="preview_gif"
        )

    bank_dir = Path(skill_bank_dir)
    if bank_dir.is_symlink():
        raise ApprovalError(f"Refusing symlink skill_bank_dir: {bank_dir}")
    bank_dir.mkdir(parents=True, exist_ok=True)
    bank_resolved = bank_dir.resolve()
    dst = bank_dir / name
    if dst.is_symlink() or dst.resolve().parent != bank_resolved:
        raise ApprovalError(f"Refusing to promote outside skill bank: {dst}")
    if dst.exists() and not dst.is_dir():
        raise ApprovalError(f"Refusing to promote over non-directory target: {dst}")

    dst_resolved = bank_resolved / name
    stage = Path(tempfile.mkdtemp(prefix=f".stage-{name}-", dir=bank_resolved))
    backup: Path | None = None
    try:
        (stage / "policy.onnx").write_bytes(onnx_bytes)
        (stage / "manifest.json").write_bytes(man_bytes)
        (stage / "trick_spec.json").write_text(
            json.dumps(validated_spec, indent=2) + "\n", encoding="utf-8"
        )
        if replay_bytes is not None:
            (stage / "replay.mp4").write_bytes(replay_bytes)
        if preview_bytes is not None:
            (stage / "preview.gif").write_bytes(preview_bytes)
        (stage / "approval.json").write_text(
            json.dumps(approval, indent=2) + "\n", encoding="utf-8"
        )

        if dst_resolved.is_symlink() or dst_resolved.resolve().parent != bank_resolved:
            raise ApprovalError(f"Refusing to promote outside skill bank: {dst_resolved}")
        if dst_resolved.exists():
            backup = bank_resolved / f".bak-{name}-{uuid.uuid4().hex}"
            os.replace(dst_resolved, backup)
            try:
                os.replace(stage, dst_resolved)
            except BaseException:
                if backup.exists() and not dst_resolved.exists():
                    os.replace(backup, dst_resolved)
                raise
            shutil.rmtree(backup)
            backup = None
        else:
            os.replace(stage, dst_resolved)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise

    return dst
