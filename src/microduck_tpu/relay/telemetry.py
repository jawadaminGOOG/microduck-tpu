"""Admin identity helpers and usage telemetry for Microduck Live.

Records who opens the live console (deduped visits), what voice/text commands
they submit, which VLA targets and outcomes run, which demo scenarios/skills
they launch, backend switches, and safety actions (E-STOP / reset).

Events are stored in daily JSON shards under ``telemetry/`` in either a private
GCS bucket (using generation preconditions for safe updates), a local directory
(for dev/tests), or a bounded in-memory buffer when configured with no durable
store. Raw audio PCM and viewport image snapshots are never stored.

Identity comes strictly from Identity-Aware Proxy (IAP) headers when
``trust_iap_headers=True``; otherwise callers resolve to ``None`` (fail-closed)
so unproxied instances cannot be spoofed via request headers.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import statistics
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

TelemetryKind = Literal["visit", "command", "vla", "scenario", "skill", "backend", "safety"]
KINDS: tuple[TelemetryKind, ...] = ("visit", "command", "vla", "scenario", "skill", "backend", "safety")
RETENTION_DAYS: int = 90
MAX_TEXT: int = 300
MAX_EVENTS_PER_DAY: int = 5000
MAX_MEMORY_EVENTS: int = 4000
MAX_RECENT_RETURNED: int = 200
MAX_TOP_ACTIONS: int = 30
VISIT_DEDUP_SEC: float = 300.0
PREFIX: str = "telemetry/"

_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$")
_SHARD_RE = re.compile(r"^(?:days_index\.json|days/\d{4}-\d{2}-\d{2}\.json)$")
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_IAP_EMAIL_HEADER = "x-goog-authenticated-user-email"
_ALLOWED_IAP_ISSUERS = frozenset({"accounts.google.com", "iap"})
_RETRYABLE_GCS_CODES = frozenset({429, 500, 502, 503, 504})
GCS_FLUSH_INTERVAL_SEC: float = 1.5
GCS_FLUSH_BATCH_SIZE: int = 50


class StoreError(RuntimeError):
    """Raised when reading or writing a telemetry shard fails."""


class _Conflict(Exception):
    """Internal sentinel for GCS 412 / local hash precondition mismatch."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _clean_email(raw: str) -> str | None:
    val = raw.strip().lower()
    if not val or "@" not in val or len(val) > 254:
        return None
    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in val):
        return None
    local, _, domain = val.partition("@")
    if not local or not domain or "@" in domain:
        return None
    return val


def parse_admin_emails(raw: str | Sequence[str] | None) -> frozenset[str]:
    """Parse ``ADMIN_EMAILS`` from a comma-separated string, JSON array, or sequence."""
    if raw is None:
        return frozenset()
    items: list[str] = []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return frozenset()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                items = [str(x) for x in parsed if isinstance(x, str)]
            else:
                items = s.split(",")
        else:
            items = s.split(",")
    else:
        items = [str(x) for x in raw if isinstance(x, str)]
    cleaned = {_clean_email(x) for x in items}
    return frozenset(e for e in cleaned if e is not None)


def resolve_iap_user(headers: Mapping[str, str], *, trust_iap_headers: bool) -> str | None:
    """Extract the authenticated user's email from IAP headers (fail-closed)."""
    if not trust_iap_headers:
        return None
    raw: str | None = None
    for k, v in headers.items():
        if k.lower() == _IAP_EMAIL_HEADER:
            raw = v
            break
    if not raw or not isinstance(raw, str):
        return None
    val = raw.strip()
    if ":" in val:
        issuer, _, addr = val.partition(":")
        if issuer.strip().lower() not in _ALLOWED_IAP_ISSUERS:
            return None
        val = addr
    return _clean_email(val)


def _validate_shard_name(name: str) -> str:
    if not _SHARD_RE.match(name):
        raise ValueError(f"Invalid telemetry shard name: {name!r}")
    return name


class TelemetryStore:
    """Daily JSON-shard store backed by GCS, local disk, or bounded memory."""

    def __init__(
        self,
        *,
        gcs_bucket: str | None = None,
        local_dir: str | Path | None = None,
    ) -> None:
        bucket = (gcs_bucket or "").strip() or None
        if bucket is not None and not _BUCKET_RE.match(bucket):
            raise ValueError(f"Invalid GCS bucket name: {bucket!r}")
        if bucket is not None:
            self.backend: Literal["gcs", "local", "memory"] = "gcs"
            self.bucket: str | None = bucket
            self.root: Path | None = None
        elif local_dir is not None:
            self.backend = "local"
            self.bucket = None
            self.root = Path(local_dir).resolve()
        else:
            self.backend = "memory"
            self.bucket = None
            self.root = None

        self._lock = threading.Lock()
        self._mem_events: deque[dict[str, Any]] = deque(maxlen=MAX_MEMORY_EVENTS)
        self._known_days: set[str] = set()
        self._creds: Any = None
        self._cred_lock = threading.Lock()

    def _access_token(self, *, force: bool = False) -> str:
        with self._cred_lock:
            import google.auth
            from google.auth.transport.requests import Request

            if self._creds is None:
                creds, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/devstorage.read_write"]
                )
                self._creds = creds
            if force or not self._creds.valid or not self._creds.token:
                self._creds.refresh(Request())
            tok = self._creds.token
            if not tok:
                raise StoreError("Failed to obtain Google Cloud access token for GCS telemetry.")
            return str(tok)

    @staticmethod
    def _retry_delay_s(attempt: int, headers: Any = None) -> float:
        if headers is not None:
            raw = headers.get("Retry-After")
            if raw is not None:
                try:
                    parsed = float(str(raw).strip())
                except ValueError:
                    parsed = 0.0
                if 0.0 < parsed <= 30.0:
                    return parsed
        return min(10.0, 1.2 * (2**attempt))

    def _gcs_open(
        self,
        url: str,
        *,
        data: bytes | None = None,
        method: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
        max_retries: int = 4,
    ) -> Any:
        refreshed = False
        force_refresh = False
        retry_count = 0
        while True:
            tok = self._access_token(force=force_refresh)
            force_refresh = False
            req_headers = {**(headers or {}), "Authorization": f"Bearer {tok}"}
            req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
            try:
                return urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and not refreshed:
                    refreshed = True
                    force_refresh = True
                    continue
                if exc.code in _RETRYABLE_GCS_CODES and retry_count < max_retries:
                    delay = self._retry_delay_s(retry_count, exc.headers)
                    retry_count += 1
                    time.sleep(delay)
                    continue
                raise

    def _local_path(self, name: str) -> Path:
        assert self.root is not None
        _validate_shard_name(name)
        path = (self.root / name).resolve()
        if path != self.root and self.root not in path.parents:
            raise ValueError(f"Telemetry path escapes root: {name!r}")
        return path

    def get_json(self, name: str) -> tuple[dict[str, Any] | None, str]:
        _validate_shard_name(name)
        if self.backend == "memory":
            return None, "0"
        if self.backend == "local":
            path = self._local_path(name)
            with self._lock:
                if not path.is_file():
                    return None, "0"
                raw = path.read_text(encoding="utf-8")
            doc = json.loads(raw)
            return (doc if isinstance(doc, dict) else None), str(hash(raw))
        assert self.bucket is not None
        obj = urllib.parse.quote(PREFIX + name, safe="")
        try:
            with self._gcs_open(
                f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{obj}"
            ) as r_meta:
                meta = json.loads(r_meta.read().decode("utf-8"))
            gen = str(meta["generation"])
            with self._gcs_open(
                f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{obj}?alt=media&generation={gen}"
            ) as r_data:
                doc = json.loads(r_data.read().decode("utf-8"))
            return (doc if isinstance(doc, dict) else None), gen
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, "0"
            raise StoreError(f"telemetry read failed (HTTP {exc.code})") from exc
        except Exception as exc:
            raise StoreError(f"telemetry read failed ({exc.__class__.__name__})") from exc

    def put_json(self, name: str, doc: dict[str, Any], *, if_generation: str | None = None) -> None:
        _validate_shard_name(name)
        body = json.dumps(doc, separators=(",", ":"), ensure_ascii=True)
        if self.backend == "memory":
            return
        if self.backend == "local":
            path = self._local_path(name)
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                if if_generation is not None:
                    cur = str(hash(path.read_text(encoding="utf-8"))) if path.is_file() else "0"
                    if cur != if_generation:
                        raise _Conflict(name)
                fd, tmp_name = tempfile.mkstemp(prefix=".tel_", dir=str(path.parent))
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(body)
                    os.replace(tmp_name, path)
                except BaseException:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
            return
        assert self.bucket is not None
        obj = urllib.parse.quote(PREFIX + name, safe="")
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{self.bucket}/o?uploadType=media&name={obj}"
        if if_generation is not None:
            url += f"&ifGenerationMatch={urllib.parse.quote(if_generation, safe='')}"
        try:
            with self._gcs_open(
                url,
                data=body.encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
                timeout=20.0,
            ) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 412:
                raise _Conflict(name) from exc
            raise StoreError(f"telemetry write failed (HTTP {exc.code})") from exc
        except Exception as exc:
            raise StoreError(f"telemetry write failed ({exc.__class__.__name__})") from exc

    def delete_shard(self, name: str) -> None:
        _validate_shard_name(name)
        if self.backend == "memory":
            return
        if self.backend == "local":
            path = self._local_path(name)
            with self._lock:
                if path.is_file():
                    path.unlink()
            return
        assert self.bucket is not None
        obj = urllib.parse.quote(PREFIX + name, safe="")
        try:
            with self._gcs_open(
                f"https://storage.googleapis.com/storage/v1/b/{self.bucket}/o/{obj}",
                method="DELETE",
            ) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise StoreError(f"telemetry delete failed (HTTP {exc.code})") from exc

    def _update_json(
        self,
        name: str,
        default_factory: Callable[[], dict[str, Any]],
        mutator: Callable[[dict[str, Any]], None],
        *,
        attempts: int = 5,
    ) -> None:
        for i in range(attempts):
            doc, gen = self.get_json(name)
            target = doc if isinstance(doc, dict) else default_factory()
            mutator(target)
            try:
                self.put_json(name, target, if_generation=gen)
                return
            except _Conflict:
                time.sleep(0.08 * (i + 1))
        raise StoreError(f"telemetry shard {name!r} conflicted after {attempts} attempts")

    def days_index(self) -> list[str]:
        if self.backend == "memory":
            with self._lock:
                return sorted(
                    {str(e.get("at", ""))[:10] for e in self._mem_events if _DAY_RE.match(str(e.get("at", ""))[:10])},
                    reverse=True,
                )
        doc, _ = self.get_json("days_index.json")
        raw = doc.get("days") if isinstance(doc, dict) else []
        if not isinstance(raw, list):
            return []
        return sorted({d for d in raw if isinstance(d, str) and _DAY_RE.match(d)}, reverse=True)

    def day_events(self, day: str) -> list[dict[str, Any]]:
        if not _DAY_RE.match(day):
            return []
        if self.backend == "memory":
            with self._lock:
                return [dict(e) for e in self._mem_events if str(e.get("at", "")).startswith(day)]
        doc, _ = self.get_json(f"days/{day}.json")
        if isinstance(doc, dict) and isinstance(doc.get("events"), list):
            return [e for e in doc["events"] if isinstance(e, dict)]
        return []

    def append_event(self, event: dict[str, Any]) -> bool:
        """Append ``event`` and return True if a new day shard was indexed."""
        return self.append_events([event])

    def append_events(self, events: Sequence[dict[str, Any]]) -> bool:
        """Append a batch of events grouped by UTC day; returns True if any new day was indexed."""
        if not events:
            return False
        if self.backend == "memory":
            with self._lock:
                for ev in events:
                    self._mem_events.append(dict(ev))
            return False

        fallback_day = now_iso()[:10]
        by_day: dict[str, list[dict[str, Any]]] = {}
        for ev in events:
            at = str(ev.get("at") or "")
            day = at[:10] if len(at) >= 10 and _DAY_RE.match(at[:10]) else fallback_day
            by_day.setdefault(day, []).append(ev)

        for day in sorted(by_day):
            batch = by_day[day]

            def _add(doc: dict[str, Any], _day: str = day, _batch: list[dict[str, Any]] = batch) -> None:
                evs = doc.get("events")
                if not isinstance(evs, list):
                    evs = []
                seen_ids = {str(e.get("id")) for e in evs if isinstance(e, dict) and e.get("id")}
                for item in _batch:
                    eid = str(item.get("id") or "")
                    if eid and eid in seen_ids:
                        continue
                    evs.append(item)
                    if eid:
                        seen_ids.add(eid)
                if len(evs) > MAX_EVENTS_PER_DAY:
                    evs = evs[-MAX_EVENTS_PER_DAY:]
                doc["date"] = _day
                doc["events"] = evs

            self._update_json(f"days/{day}.json", lambda _d=day: {"date": _d, "events": []}, _add)

        with self._lock:
            unknown = [d for d in by_day if d not in self._known_days]
        if not unknown:
            return False

        indexed = set(self.days_index())
        missing = [d for d in unknown if d not in indexed]
        if missing:
            self._update_json(
                "days_index.json",
                lambda: {"days": []},
                lambda d: d.update(
                    {"days": sorted({x for x in (d.get("days") or []) if isinstance(x, str)} | set(missing), reverse=True)}
                ),
            )
            indexed.update(missing)
        with self._lock:
            self._known_days.update(indexed)
        return bool(missing)

    def prune(self, *, now: datetime | None = None, retention_days: int = RETENTION_DAYS) -> int:
        ref = now or datetime.now(timezone.utc)
        cutoff = (ref - timedelta(days=max(1, int(retention_days)))).strftime("%Y-%m-%d")
        if self.backend == "memory":
            with self._lock:
                before = len(self._mem_events)
                kept = [e for e in self._mem_events if str(e.get("at", ""))[:10] >= cutoff]
                self._mem_events.clear()
                self._mem_events.extend(kept)
                return before - len(kept)
        gone = [d for d in self.days_index() if d < cutoff]
        if not gone:
            return 0
        for d in gone:
            self.delete_shard(f"days/{d}.json")
        gone_set = set(gone)
        self._update_json(
            "days_index.json",
            lambda: {"days": []},
            lambda doc: doc.update(
                {"days": [d for d in (doc.get("days") or []) if isinstance(d, str) and d not in gone_set]}
            ),
        )
        with self._lock:
            self._known_days.difference_update(gone_set)
        return len(gone)


def _sanitize_meta(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None or v == "" or v == [] or v == {}:
            continue
        key = str(k)[:40]
        if isinstance(v, (bool, int, float)):
            out[key] = round(v, 2) if isinstance(v, float) else v
        elif isinstance(v, str):
            out[key] = v.strip()[:180]
        elif isinstance(v, (list, tuple)):
            out[key] = [str(x).strip()[:80] for x in v[:10]]
    return out


def build_event(
    *,
    user: str | None,
    kind: TelemetryKind,
    text: str = "",
    meta: Mapping[str, Any] | None = None,
    at: str | None = None,
) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"Unknown telemetry kind: {kind!r}")
    ts = at or now_iso()
    cleaned_user = (user or "anonymous").strip().lower()[:254] or "anonymous"
    return {
        "id": str(uuid.uuid4()),
        "at": ts,
        "user": cleaned_user,
        "kind": kind,
        "text": (text or "").strip()[:MAX_TEXT],
        "meta": _sanitize_meta(meta),
    }


def summarize_events(
    events: Sequence[dict[str, Any]],
    *,
    days: int = 30,
    exclude_user: str | None = None,
    live_users: Sequence[dict[str, Any]] | None = None,
    store_backend: str = "memory",
    now: datetime | None = None,
) -> dict[str, Any]:
    ref_now = now or datetime.now(timezone.utc)
    window_days = max(1, min(RETENTION_DAYS, int(days or 30)))
    cutoff_dt = ref_now - timedelta(days=window_days)
    cut_24h = ref_now - timedelta(hours=24)
    cut_7d = ref_now - timedelta(days=7)
    excl = exclude_user.strip().lower() if exclude_user else None
    today_str = ref_now.strftime("%Y-%m-%d")

    filtered: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        u = str(ev.get("user") or "anonymous").strip().lower()
        if excl and u == excl:
            continue
        dt = _parse_ts(ev.get("at"))
        if dt is not None and dt < cutoff_dt:
            continue
        filtered.append(ev)
    filtered.sort(key=lambda e: str(e.get("at") or ""), reverse=True)

    online_list = [
        lu for lu in (live_users or []) if not (excl and str(lu.get("user", "")).lower() == excl)
    ]
    online_set = {str(lu.get("user", "")).lower() for lu in online_list if lu.get("user")}

    users_map: dict[str, dict[str, Any]] = {}
    daily_map: dict[str, dict[str, Any]] = {}
    top_map: dict[tuple[str, str], dict[str, Any]] = {}
    users_24h: set[str] = set()
    users_7d: set[str] = set()
    vla_latencies: list[float] = []

    totals: dict[str, Any] = {
        "unique_users": 0,
        "active_24h": 0,
        "active_7d": 0,
        "online_now": len(online_set),
        "total_events": len(filtered),
        "visits": 0,
        "commands": 0,
        "commands_l1": 0,
        "commands_l2": 0,
        "commands_l3": 0,
        "vla_runs": 0,
        "vla_arrived": 0,
        "vla_median_ms": None,
        "scenarios": 0,
        "skills": 0,
        "backends": 0,
        "safety": 0,
        "estops": 0,
    }

    for ev in filtered:
        u = str(ev.get("user") or "anonymous").strip().lower()
        k = str(ev.get("kind") or "visit")
        at = str(ev.get("at") or "")
        day = at[:10] if len(at) >= 10 and _DAY_RE.match(at[:10]) else today_str
        text = str(ev.get("text") or "").strip()
        meta = ev.get("meta") if isinstance(ev.get("meta"), dict) else {}
        dt = _parse_ts(at)

        if dt is not None:
            if dt >= cut_24h:
                users_24h.add(u)
            if dt >= cut_7d:
                users_7d.add(u)

        d_rec = daily_map.setdefault(
            day,
            {"date": day, "_users": set(), "events": 0, "visits": 0, "commands": 0, "vla_runs": 0, "scenarios": 0, "skills": 0},
        )
        d_rec["_users"].add(u)
        d_rec["events"] += 1

        u_rec = users_map.setdefault(
            u,
            {
                "user": u,
                "_days": set(),
                "total_events": 0,
                "visits": 0,
                "commands": 0,
                "vla_runs": 0,
                "scenarios": 0,
                "skills": 0,
                "first_seen": at,
                "last_seen": at,
                "recent_actions": [],
                "online": u in online_set,
            },
        )
        u_rec["_days"].add(day)
        u_rec["total_events"] += 1
        if at and (not u_rec["first_seen"] or at < u_rec["first_seen"]):
            u_rec["first_seen"] = at
        if at and (not u_rec["last_seen"] or at > u_rec["last_seen"]):
            u_rec["last_seen"] = at

        if k == "visit":
            totals["visits"] += 1
            d_rec["visits"] += 1
            u_rec["visits"] += 1
        elif k == "command":
            totals["commands"] += 1
            d_rec["commands"] += 1
            u_rec["commands"] += 1
            be = str(meta.get("backend") or "")
            if be == "local_intent":
                totals["commands_l1"] += 1
            elif be == "gemini_genai":
                totals["commands_l2"] += 1
            elif be == "gemini_vla":
                totals["commands_l3"] += 1
        elif k == "vla":
            totals["vla_runs"] += 1
            d_rec["vla_runs"] += 1
            u_rec["vla_runs"] += 1
            if str(meta.get("outcome") or "") in ("arrived", "tof_hold"):
                totals["vla_arrived"] += 1
            lat = meta.get("median_vlm_ms")
            if isinstance(lat, (int, float)) and lat > 0:
                vla_latencies.append(float(lat))
        elif k == "scenario":
            totals["scenarios"] += 1
            d_rec["scenarios"] += 1
            u_rec["scenarios"] += 1
        elif k == "skill":
            totals["skills"] += 1
            d_rec["skills"] += 1
            u_rec["skills"] += 1
        elif k == "backend":
            totals["backends"] += 1
        elif k == "safety":
            totals["safety"] += 1
            if str(meta.get("action") or "") == "estop":
                totals["estops"] += 1

        if k in ("command", "vla", "scenario", "skill") and text:
            if text not in u_rec["recent_actions"] and len(u_rec["recent_actions"]) < 4:
                u_rec["recent_actions"].append(text)
            tk = (k, text.lower())
            t_rec = top_map.setdefault(
                tk,
                {"kind": k, "text": text, "count": 0, "_users": set(), "last_at": at},
            )
            t_rec["count"] += 1
            t_rec["_users"].add(u)
            if at > t_rec["last_at"]:
                t_rec["last_at"] = at
                t_rec["text"] = text

    totals["unique_users"] = len(users_map)
    totals["active_24h"] = len(users_24h)
    totals["active_7d"] = len(users_7d)
    if vla_latencies:
        totals["vla_median_ms"] = round(statistics.median(vla_latencies), 1)

    users_out = []
    for rec in users_map.values():
        rec["active_days"] = len(rec.pop("_days"))
        users_out.append(rec)
    users_out.sort(key=lambda x: (x["last_seen"], x["total_events"]), reverse=True)

    daily_out = []
    for rec in daily_map.values():
        rec["unique_users"] = len(rec.pop("_users"))
        daily_out.append(rec)
    daily_out.sort(key=lambda x: x["date"], reverse=True)

    top_out = []
    for rec in top_map.values():
        rec["unique_users"] = len(rec.pop("_users"))
        top_out.append(rec)
    top_out.sort(key=lambda x: (x["count"], x["last_at"]), reverse=True)

    return {
        "days": window_days,
        "retention_days": RETENTION_DAYS,
        "store": store_backend,
        "excluded_user": excl,
        "totals": totals,
        "live_users": online_list,
        "users": users_out,
        "daily": daily_out,
        "top_actions": top_out[:MAX_TOP_ACTIONS],
        "recent_events": filtered[:MAX_RECENT_RETURNED],
    }


class UsageTracker:
    """Thread-safe, non-blocking usage tracker with visit deduplication and GCS write batching."""

    def __init__(
        self,
        store: TelemetryStore,
        *,
        visit_dedup_sec: float = VISIT_DEDUP_SEC,
        flush_interval_s: float = GCS_FLUSH_INTERVAL_SEC,
        flush_batch_size: int = GCS_FLUSH_BATCH_SIZE,
    ) -> None:
        self.store = store
        self._visit_dedup_sec = max(0.0, float(visit_dedup_sec))
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._flush_batch_size = max(1, int(flush_batch_size))
        self._visit_lock = threading.Lock()
        self._visit_last: dict[tuple[str, str], float] = {}
        self._buf_lock = threading.Lock()
        self._pending: list[dict[str, Any]] = []
        self._inflight: list[dict[str, Any]] = []
        self._timer: threading.Timer | None = None
        self._drain_scheduled = False
        self._executor: concurrent.futures.ThreadPoolExecutor | None = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mduck-tel")
            if store.backend == "gcs"
            else None
        )
        self._closed = False
        self._last_prune_ts = 0.0

    def _should_record_visit(self, user: str | None, surface: str) -> bool:
        if self._visit_dedup_sec <= 0.0:
            return True
        now_ts = time.monotonic()
        key = ((user or "anonymous").strip().lower(), (surface or "stage").strip().lower())
        with self._visit_lock:
            prev = self._visit_last.get(key)
            if prev is not None and (now_ts - prev) < self._visit_dedup_sec:
                return False
            self._visit_last[key] = now_ts
            if len(self._visit_last) > 2048:
                cutoff = now_ts - self._visit_dedup_sec
                self._visit_last = {k: v for k, v in self._visit_last.items() if v >= cutoff}
            return True

    def _write_batch(self, events: Sequence[dict[str, Any]]) -> None:
        if not events:
            return
        try:
            new_day = self.store.append_events(events)
            if new_day and (time.monotonic() - self._last_prune_ts) > 43200.0:
                self._last_prune_ts = time.monotonic()
                self.store.prune()
        except Exception as exc:  # noqa: BLE001
            kinds = ",".join(sorted({str(e.get("kind")) for e in events}))
            logger.warning("Telemetry write dropped (%d event(s): %s): %s", len(events), kinds, exc)

    def _schedule_drain(self) -> None:
        with self._buf_lock:
            self._timer = None
            if self._drain_scheduled or not self._pending or self._executor is None or self._closed:
                return
            self._drain_scheduled = True
            try:
                self._executor.submit(self._drain)
            except RuntimeError:
                self._drain_scheduled = False

    def _arm_timer_locked(self) -> None:
        if self._closed or self._executor is None or self._timer is not None or self._drain_scheduled:
            return
        if self._flush_interval_s <= 0.0:
            self._drain_scheduled = True
            try:
                self._executor.submit(self._drain)
            except RuntimeError:
                self._drain_scheduled = False
            return
        t = threading.Timer(self._flush_interval_s, self._schedule_drain)
        t.daemon = True
        self._timer = t
        t.start()

    def _drain(self) -> None:
        while True:
            with self._buf_lock:
                if not self._pending:
                    self._drain_scheduled = False
                    return
                batch = self._pending
                self._pending = []
                self._inflight = list(batch)
            try:
                self._write_batch(batch)
            finally:
                with self._buf_lock:
                    self._inflight = []
                    if not self._pending:
                        self._drain_scheduled = False
                        return
                    if not self._closed and self._flush_interval_s > 0.0 and len(self._pending) < self._flush_batch_size:
                        self._drain_scheduled = False
                        self._arm_timer_locked()
                        return

    def record(
        self,
        *,
        user: str | None,
        kind: TelemetryKind,
        text: str = "",
        meta: Mapping[str, Any] | None = None,
        sync: bool | None = None,
    ) -> dict[str, Any] | None:
        """Record an event without ever raising into the caller."""
        if self._closed:
            return None
        try:
            if kind == "visit":
                surface = str((meta or {}).get("surface") or "stage")
                if not self._should_record_visit(user, surface):
                    return None
            ev = build_event(user=user, kind=kind, text=text, meta=meta)
        except Exception:  # noqa: BLE001
            return None

        if self._executor is None:
            self._write_batch([ev])
            return ev

        with self._buf_lock:
            if self._closed:
                return None
            self._pending.append(ev)
            if sync or len(self._pending) >= self._flush_batch_size:
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
                if not self._drain_scheduled:
                    self._drain_scheduled = True
                    try:
                        self._executor.submit(self._drain)
                    except RuntimeError:
                        self._drain_scheduled = False
                        return None
            else:
                self._arm_timer_locked()
        if sync:
            self.flush()
        return ev

    def summarize(
        self,
        *,
        days: int = 30,
        exclude_user: str | None = None,
        live_users: Sequence[dict[str, Any]] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ref_now = now or datetime.now(timezone.utc)
        window_days = max(1, min(RETENTION_DAYS, int(days or 30)))
        cutoff_day = (ref_now - timedelta(days=window_days)).strftime("%Y-%m-%d")
        today_str = ref_now.strftime("%Y-%m-%d")

        if self.store.backend == "memory":
            with self.store._lock:
                events = list(self.store._mem_events)
        else:
            indexed = [d for d in self.store.days_index() if d >= cutoff_day]
            if today_str not in indexed and today_str >= cutoff_day:
                indexed.append(today_str)
            events = []
            for day in sorted(set(indexed)):
                events.extend(self.store.day_events(day))
            with self._buf_lock:
                buffered = list(self._inflight) + list(self._pending)
            if buffered:
                seen_ids = {str(e.get("id")) for e in events if isinstance(e, dict) and e.get("id")}
                for ev in buffered:
                    eid = str(ev.get("id") or "")
                    if eid and eid in seen_ids:
                        continue
                    events.append(ev)
                    if eid:
                        seen_ids.add(eid)

        return summarize_events(
            events,
            days=window_days,
            exclude_user=exclude_user,
            live_users=live_users,
            store_backend=self.store.backend,
            now=ref_now,
        )

    def flush(self, *, timeout: float = 30.0) -> None:
        if self._executor is None:
            return
        with self._buf_lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._closed:
                return
            self._drain_scheduled = True
            try:
                fut = self._executor.submit(self._drain)
            except RuntimeError:
                self._drain_scheduled = False
                return
        try:
            fut.result(timeout=timeout)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        with self._buf_lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            executor = self._executor
            if executor is not None and (self._pending or not self._drain_scheduled):
                self._drain_scheduled = True
                try:
                    executor.submit(self._drain)
                except RuntimeError:
                    self._drain_scheduled = False
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=False)
