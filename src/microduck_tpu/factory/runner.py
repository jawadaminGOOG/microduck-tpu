"""Concurrent 8x1 single-core TPU v7x (or CPU) sweep runner with hard worker timeouts."""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from microduck_tpu.factory.schema import TrickSpec, parse_trick_spec, save_trick_spec

_LOG_TAIL_BYTES = 64 * 1024
_TERM_GRACE_S = 10.0
_KILL_GRACE_S = 5.0
_RELEASE_GRACE_S = 60.0

_STRIPPED_ENV_VARS = (
    "TORCH_TPU_DEVICES_PER_HOST",
    "MASTER_ADDR",
    "MASTER_PORT",
    "WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
    "ALLOW_MULTIPLE_LIBTPU_LOAD",
)

# Runs a training script in-process, writes done_<core_id> once finished (or on error),
# and holds Python exit until release_<chip_id> (or hold_s) so one core tearing down
# libtpu does not halt its still-running same-chip sibling on dual-core TPU v7x chips.
_EXIT_HOLD_WRAPPER = """
import os, runpy, sys, time, traceback
done_path, release_path, hold_s, script = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
script_dir = os.path.dirname(os.path.abspath(script))
if script_dir and script_dir not in sys.path:
    sys.path.insert(0, script_dir)
sys.argv = [script] + sys.argv[5:]
rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as exc:
    code = exc.code
    if code is None:
        rc = 0
    elif isinstance(code, int):
        rc = code
    else:
        print(code, file=sys.stderr)
        rc = 1
except BaseException:
    traceback.print_exc()
    rc = 1
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    tmp = done_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{rc}\\n")
    os.replace(tmp, done_path)
    deadline = time.monotonic() + hold_s
    while not os.path.exists(release_path) and time.monotonic() < deadline:
        time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))
sys.exit(rc)
""".strip()


@dataclass(frozen=True)
class WorkerResult:
    candidate_id: str
    core_id: int
    returncode: int
    timed_out: bool
    elapsed_s: float
    spec_path: str
    spec_sha256: str
    export_dir: str
    log_path: str
    train_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_log_tail(path: str | Path, max_bytes: int = _LOG_TAIL_BYTES) -> str:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        offset = max(0, size - max_bytes)
        fh.seek(offset)
        raw = fh.read()
    text = raw.decode("utf-8", errors="replace")
    if offset > 0:
        nl = text.find("\n")
        if nl != -1:
            text = text[nl + 1 :]
    return text


def _extract_train_result(log_text: str) -> dict[str, Any] | None:
    for line in reversed(log_text.splitlines()):
        if line.startswith("TRAIN_RESULT_JSON="):
            try:
                parsed = json.loads(line[len("TRAIN_RESULT_JSON=") :])
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _terminate_process_group(
    proc: subprocess.Popen[Any],
    *,
    term_timeout_s: float | None = None,
    kill_timeout_s: float | None = None,
) -> int:
    """Terminate a worker's process group (SIGTERM -> wait -> SIGKILL -> wait)."""
    term_s = _TERM_GRACE_S if term_timeout_s is None else term_timeout_s
    kill_s = _KILL_GRACE_S if kill_timeout_s is None else kill_timeout_s
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return int(proc.wait())
    try:
        return int(proc.wait(timeout=term_s))
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return int(proc.wait())
    try:
        return int(proc.wait(timeout=kill_s))
    except subprocess.TimeoutExpired:
        return int(proc.returncode) if proc.returncode is not None else -int(signal.SIGKILL)


def _write_marker_atomic(path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("1\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_core_ids(num_cores: int, core_ids: Sequence[int] | None) -> list[int]:
    if core_ids is not None:
        resolved: list[int] = []
        for cid in core_ids:
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                raise ValueError(f"core_ids entries must be non-negative ints, got {cid!r}.")
            resolved.append(cid)
        if not resolved:
            raise ValueError("core_ids must be non-empty when provided.")
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"core_ids must not contain duplicates, got {resolved!r}.")
        return sorted(resolved)
    if isinstance(num_cores, bool) or not isinstance(num_cores, int) or num_cores < 1:
        raise ValueError(f"num_cores must be >= 1, got {num_cores!r}.")
    return list(range(num_cores))


def run_parallel_sweep(
    specs: Sequence[TrickSpec],
    *,
    work_dir: str | Path,
    export_root: str,
    device: str = "tpu",
    num_cores: int = 8,
    core_ids: Sequence[int] | None = None,
    hold_sibling_exit: bool = True,
    num_envs: int = 512,
    max_iters: int = 300,
    episode_length: int = 500,
    jax_precision: str = "highest",
    mjx_jacobian: str = "sparse",
    timeout_s: float = 1800.0,
    max_wall_s: float = 0.0,
    log_every: int = 25,
    export_every_iters: int = 0,
    init_from_ckpt: str = "",
    init_noise_std: float | None = None,
    seed_base: int = 100,
    assets_dir: str | None = None,
    train_script: str | Path | None = None,
    python_exe: str = sys.executable,
    stagger_s: float = 1.5,
) -> list[WorkerResult]:
    """Launch ``specs`` concurrently across up to ``num_cores`` isolated 1-core workers.

    On TPU v7x (4-chip ``2x2x1`` host = 8 TensorCores), each worker sets
    ``TPU_VISIBLE_DEVICES=<core_id>`` and ``TORCH_TPU_TOPOLOGY="1,1,1,1"`` plus
    an isolated ``TORCHINDUCTOR_CACHE_DIR`` to prevent cross-worker cache
    contention. Pass ``core_ids`` (e.g. ``[0, 2, 4, 6]``) to run one worker per
    dual-core chip. When ``hold_sibling_exit=True`` on ``device="tpu"`` and
    both cores of a dual-core chip ``(2k, 2k+1)`` are in ``core_ids``, a
    finished worker delays process exit (and ``libtpu`` teardown) until its
    active same-chip sibling has also finished, exited, or timed out.

    The coordinator process MUST NOT have imported ``torch`` or ``jax`` (which
    would claim ``libtpu`` across all cores before spawning). Enforces a hard
    wall-clock ``timeout_s`` per worker (SIGTERM then SIGKILL).
    """
    if device not in ("tpu", "cpu"):
        raise ValueError(f"Unsupported device {device!r}; expected 'tpu' or 'cpu'.")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0.0
    ):
        raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}.")
    if (
        isinstance(stagger_s, bool)
        or not isinstance(stagger_s, (int, float))
        or not math.isfinite(stagger_s)
        or stagger_s < 0.0
    ):
        raise ValueError(f"stagger_s must be a finite non-negative number, got {stagger_s!r}.")
    if isinstance(export_every_iters, bool) or not isinstance(export_every_iters, int) or export_every_iters < 0:
        raise ValueError(f"export_every_iters must be a non-negative int, got {export_every_iters!r}.")
    if not isinstance(init_from_ckpt, str):
        raise TypeError(f"init_from_ckpt must be a string, got {type(init_from_ckpt).__name__}.")
    if init_from_ckpt and not init_from_ckpt.strip():
        raise ValueError("init_from_ckpt must not be whitespace-only.")
    if init_noise_std is not None and (
        isinstance(init_noise_std, bool)
        or not isinstance(init_noise_std, (int, float))
        or not math.isfinite(init_noise_std)
        or init_noise_std <= 0.0
    ):
        raise ValueError(f"init_noise_std must be a finite positive number, got {init_noise_std!r}.")
    resolved_cores = _resolve_core_ids(num_cores, core_ids)

    if not specs:
        return []

    # Validate all specs and unique names up front before spawning worker 0.
    validated_specs: list[TrickSpec] = []
    seen_names: set[str] = set()
    for sp in specs:
        if not isinstance(sp, TrickSpec):
            raise TypeError(f"Expected TrickSpec, got {type(sp).__name__}.")
        vsp = parse_trick_spec(sp.to_dict())
        if vsp.name in seen_names:
            raise ValueError(f"Duplicate TrickSpec name in sweep: {vsp.name!r}.")
        seen_names.add(vsp.name)
        validated_specs.append(vsp)

    if device == "tpu":
        loaded = [m for m in ("torch", "jax") if m in sys.modules]
        if loaded:
            raise RuntimeError(
                f"Coordinator process already imported {loaded} before launching TPU "
                "1-core workers; this claims libtpu and crashes child workers."
            )

    root = Path(work_dir)
    specs_dir = root / "specs"
    logs_dir = root / "logs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    core_set = set(resolved_cores)
    paired_cores = (
        {cid for cid in resolved_cores if (cid ^ 1) in core_set}
        if (device == "tpu" and hold_sibling_exit)
        else set()
    )
    barrier_dir: Path | None = None
    hold_budget_s = (
        float(timeout_s)
        + float(stagger_s) * len(resolved_cores)
        + (_TERM_GRACE_S + _KILL_GRACE_S) * len(resolved_cores)
        + _RELEASE_GRACE_S
        + 30.0
    )
    released_chips: dict[int, float] = {}
    draining_chips: set[int] = set()

    script = (
        Path(train_script)
        if train_script
        else Path(__file__).resolve().parents[3] / "scripts" / "train.py"
    )
    queue = list(enumerate(validated_specs))
    active: dict[int, dict[str, Any]] = {}
    results: list[WorkerResult] = []
    free_cores = list(resolved_cores)

    def _done_marker(core_id: int) -> Path:
        assert barrier_dir is not None
        return barrier_dir / f"done_{core_id}"

    def _release_marker(chip_id: int) -> Path:
        assert barrier_dir is not None
        return barrier_dir / f"release_{chip_id}"

    def _launch(idx: int, spec: TrickSpec, core_id: int) -> None:
        sp_path = save_trick_spec(spec, specs_dir / f"{spec.name}.json")
        log_path = logs_dir / f"{spec.name}.log"
        exp_dir = f"{export_root.rstrip('/')}/{spec.name}"
        metrics_uri = f"{exp_dir}/metrics.json"
        script_args = [
            "--device", device,
            "--task", "declarative_trick",
            "--trick-spec", str(sp_path),
            "--collision-mode", "primitive",
            "--num-envs", str(num_envs),
            "--episode-length", str(episode_length),
            "--max-iters", str(max_iters),
            "--jax-precision", jax_precision,
            "--mjx-jacobian", mjx_jacobian,
            "--seed", str(seed_base + idx),
            "--resume", "none",
            "--export-dir", exp_dir,
            "--export-name", spec.name,
            "--save-metrics-json", metrics_uri,
            "--log-every", str(log_every),
        ]
        if max_wall_s > 0:
            script_args += ["--max-wall-s", str(max_wall_s)]
        if export_every_iters > 0:
            script_args += ["--export-every-iters", str(export_every_iters)]
        if init_from_ckpt:
            script_args += ["--init-from-ckpt", init_from_ckpt.strip()]
        if init_noise_std is not None:
            script_args += ["--init-noise-std", str(init_noise_std)]
        if assets_dir:
            script_args += ["--assets-dir", str(assets_dir)]

        use_barrier = core_id in paired_cores and barrier_dir is not None
        done_path: Path | None = None
        if use_barrier:
            chip_id = core_id // 2
            done_path = _done_marker(core_id)
            rel_path = _release_marker(chip_id)
            done_path.unlink(missing_ok=True)
            if (core_id ^ 1) not in active:
                rel_path.unlink(missing_ok=True)
            cmd = [
                python_exe,
                "-c",
                _EXIT_HOLD_WRAPPER,
                str(done_path),
                str(rel_path),
                str(hold_budget_s),
                str(script),
                *script_args,
            ]
        else:
            cmd = [python_exe, str(script), *script_args]

        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        env["PYTHONUNBUFFERED"] = "1"
        for var in _STRIPPED_ENV_VARS:
            env.pop(var, None)
        env["TORCHINDUCTOR_CACHE_DIR"] = str(root / "cache" / f"core_{core_id}")
        if device == "tpu":
            env["TPU_VISIBLE_DEVICES"] = str(core_id)
            env["TORCH_TPU_TOPOLOGY"] = "1,1,1,1"

        fh = open(log_path, "w", encoding="utf-8")  # noqa: SIM115
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except BaseException:
            fh.close()
            raise

        active[core_id] = {
            "proc": proc,
            "fh": fh,
            "spec": spec,
            "spec_path": str(sp_path),
            "log_path": str(log_path),
            "export_dir": exp_dir,
            "start": time.monotonic(),
            "timed_out": False,
            "use_barrier": use_barrier,
            "done_path": done_path,
            "held_done": False,
        }
        print(f"[factory] launched {spec.name} on core {core_id} (pid={proc.pid})", flush=True)

    def _chip_blocked(cid: int) -> bool:
        if cid not in paired_cores:
            return False
        chip_id = cid // 2
        return chip_id in released_chips or chip_id in draining_chips

    def _next_launchable_core() -> int | None:
        for i, cid in enumerate(free_cores):
            if _chip_blocked(cid):
                # Wait for same-chip sibling to finish exiting/tearing down libtpu.
                continue
            return free_cores.pop(i)
        return None

    last_heartbeat = time.monotonic()
    try:
        if paired_cores:
            barrier_dir = Path(tempfile.mkdtemp(prefix="barrier_", dir=root))
        while queue or active:
            while queue:
                core_id = _next_launchable_core()
                if core_id is None:
                    break
                idx, spec = queue.pop(0)
                _launch(idx, spec, core_id)
                has_more_cores = any(not _chip_blocked(cid) for cid in free_cores)
                if stagger_s > 0 and queue and has_more_cores:
                    time.sleep(stagger_s)

            now = time.monotonic()
            done_cores: list[int] = []
            for core_id, item in active.items():
                proc: subprocess.Popen[Any] = item["proc"]
                elapsed = now - item["start"]
                done_path: Path | None = item["done_path"]
                if done_path is not None and not item["held_done"] and done_path.exists():
                    item["held_done"] = True
                    print(
                        f"[factory] core {core_id} ({item['spec'].name}) finished; "
                        f"holding exit for chip {core_id // 2} barrier",
                        flush=True,
                    )

                rc = proc.poll()
                if rc is None and not item["held_done"] and elapsed > timeout_s:
                    item["timed_out"] = True
                    print(
                        f"[factory] TIMEOUT ({timeout_s:.0f}s) killing {item['spec'].name} "
                        f"on core {core_id}",
                        flush=True,
                    )
                    rc = _terminate_process_group(proc)
                elif rc is None and item["held_done"]:
                    rel_at = released_chips.get(core_id // 2)
                    if rel_at is not None and (now - rel_at) > _RELEASE_GRACE_S:
                        print(
                            f"[factory] core {core_id} ({item['spec'].name}) did not exit "
                            f"within {_RELEASE_GRACE_S:.0f}s of barrier release; terminating",
                            flush=True,
                        )
                        rc = _terminate_process_group(proc)

                if rc is not None:
                    item["fh"].close()
                    log_text = _read_log_tail(item["log_path"])
                    tr = _extract_train_result(log_text)
                    res = WorkerResult(
                        candidate_id=item["spec"].name,
                        core_id=core_id,
                        returncode=int(rc),
                        timed_out=bool(item["timed_out"]),
                        elapsed_s=round(elapsed, 2),
                        spec_path=item["spec_path"],
                        spec_sha256=item["spec"].sha256(),
                        export_dir=item["export_dir"],
                        log_path=item["log_path"],
                        train_result=tr,
                    )
                    results.append(res)
                    done_cores.append(core_id)
                    print(
                        f"[factory] finished {res.candidate_id} (core={core_id}, rc={rc}, "
                        f"timeout={res.timed_out}, elapsed={res.elapsed_s:.1f}s, "
                        f"rew={tr.get('final_mean_reward') if tr else None}, "
                        f"sps={tr.get('steady_steps_per_s') if tr else None})",
                        flush=True,
                    )
                    if rc != 0:
                        tail = "\n".join(log_text.splitlines()[-25:])
                        print(
                            f"[factory] --- tail {res.candidate_id} (rc={rc}) ---\n{tail}",
                            flush=True,
                        )

            for cid in done_cores:
                active.pop(cid)
                free_cores.append(cid)
                if cid in paired_cores and (cid ^ 1) in active and (cid // 2) not in released_chips:
                    draining_chips.add(cid // 2)
            free_cores.sort()

            if barrier_dir is not None:
                # Release any chip whose remaining active workers have all written done_<core_id>.
                active_by_chip: dict[int, list[int]] = {}
                for cid, item in active.items():
                    if item["use_barrier"]:
                        active_by_chip.setdefault(cid // 2, []).append(cid)
                for chip_id, cids in active_by_chip.items():
                    if chip_id not in released_chips and all(active[c]["held_done"] for c in cids):
                        _write_marker_atomic(_release_marker(chip_id))
                        released_chips[chip_id] = time.monotonic()
                        print(
                            f"[factory] released chip {chip_id} exit-hold barrier (cores={sorted(cids)})",
                            flush=True,
                        )
                # Once every worker on a released/draining chip has exited, clear it for reuse.
                for chip_id in list(released_chips):
                    if chip_id not in active_by_chip:
                        _release_marker(chip_id).unlink(missing_ok=True)
                        _done_marker(chip_id * 2).unlink(missing_ok=True)
                        _done_marker(chip_id * 2 + 1).unlink(missing_ok=True)
                        released_chips.pop(chip_id, None)
                for chip_id in list(draining_chips):
                    if chip_id not in active_by_chip:
                        draining_chips.discard(chip_id)

            if active:
                if time.monotonic() - last_heartbeat >= 60.0:
                    last_heartbeat = time.monotonic()
                    parts = []
                    for cid in sorted(active):
                        it = active[cid]
                        if it["held_done"]:
                            last_tr = "done:holding"
                        else:
                            try:
                                lines = _read_log_tail(it["log_path"]).splitlines()
                                last_tr = next(
                                    (ln for ln in reversed(lines) if "[train] iter=" in ln),
                                    "compiling",
                                )
                                if "[train] iter=" in last_tr:
                                    toks = [
                                        t
                                        for t in last_tr.split()
                                        if t.startswith(("iter=", "rew=", "sps="))
                                    ]
                                    last_tr = " ".join(toks)
                            except OSError:
                                last_tr = "starting"
                        parts.append(f"c{cid}:{it['spec'].name}[{last_tr}]")
                    print("[factory:hb] " + " | ".join(parts), flush=True)
                time.sleep(0.25)
    finally:
        if barrier_dir is not None:
            for cid, item in active.items():
                if item["use_barrier"]:
                    try:
                        _write_marker_atomic(_release_marker(cid // 2))
                    except OSError:
                        pass
        for item in list(active.values()):
            try:
                _terminate_process_group(item["proc"])
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[factory] WARNING: failed to terminate {item['spec'].name}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                try:
                    item["fh"].close()
                except OSError:
                    pass
        active.clear()
        if barrier_dir is not None:
            shutil.rmtree(barrier_dir, ignore_errors=True)

    return results
