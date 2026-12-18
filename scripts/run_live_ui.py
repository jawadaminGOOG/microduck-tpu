"""Launch the Slice 4B real-time voice-controlled Microduck simulation UI.

Binds strictly to loopback (``127.0.0.1``) by default so it can be opened
directly or forwarded over SSH (``ssh -L 8765:127.0.0.1:8765 <host>``) with
zero TLS setup (``localhost`` is a secure context for browser microphone use).

Examples:
    .venv-eval/bin/python scripts/run_live_ui.py \\
      --walk-onnx runs/walk/policy.onnx \\
      --bow-onnx runs/greeting_bow/policy.onnx

    .venv-eval/bin/python scripts/run_live_ui.py \\
      --walk-onnx runs/walk/policy.onnx \\
      --bow-onnx runs/greeting_bow/policy.onnx \\
      --preview-candidates runs/trick_factory \\
      --backend gemini --vertexai --gcp-project my-project
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import math
import os
import sys
from pathlib import Path

# Must be set before any module imports mujoco (for the optional EGL MJPEG fallback).
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from aiohttp import web

from microduck_tpu.relay.intents import LocalIntentBackend
from microduck_tpu.relay.safety import SkillSpec
from microduck_tpu.relay.session import CloudLiveBackend, GeminiLiveBackend
from microduck_tpu.relay.web_server import (
    LiveSimController,
    LoadedSkill,
    create_app,
    default_threejs_dir,
    is_loopback_host,
    load_preview_candidates,
    load_skill_bank,
)
from microduck_tpu.vla.http_grounder import HttpVLGrounder


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the real-time voice-controlled Microduck MuJoCo simulation UI."
    )
    parser.add_argument("--walk-onnx", required=True, type=Path, help="Path to base 65->15 walk policy.onnx.")
    parser.add_argument("--bow-onnx", default=None, type=Path, help="Optional greeting-bow policy.onnx.")
    parser.add_argument(
        "--skill-bank",
        default=None,
        type=Path,
        help="Directory of human-approved promoted skills (requires verified approval.json).",
    )
    parser.add_argument(
        "--preview-candidates",
        default=None,
        type=Path,
        help="Optional Trick Factory candidates dir for sim-only preview (badged UNAPPROVED · SIM ONLY).",
    )
    parser.add_argument(
        "--backend",
        choices=["local", "gemini", "gemini_vla"],
        default="local",
        help="Initial backend: 'local' (default), 'gemini' (chat), or 'gemini_vla' (Gemini + TPU VLA).",
    )
    parser.add_argument("--gemini-model", default="gemini-2.5-flash", help="Gemini model id when Gemini is enabled.")
    parser.add_argument("--vertexai", action="store_true", help="Use Vertex AI ADC instead of GEMINI_API_KEY.")
    parser.add_argument("--gcp-project", default=None, help="GCP project id for --vertexai.")
    parser.add_argument("--gcp-location", default="us-central1", help="GCP region for --vertexai.")
    parser.add_argument(
        "--vla-url",
        default=None,
        help="OpenAI-compatible base URL for remote TPU VLA server (e.g. http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--vla-model",
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="Model ID sent to --vla-url /v1/chat/completions.",
    )
    parser.add_argument(
        "--vla-timeout-s",
        default=10.0,
        type=float,
        help="HTTP timeout in seconds per remote VLA inference call.",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Optional initial VLA scenario id (e.g. color_balls, shape_studio, same_color_shapes).",
    )
    parser.add_argument("--variant", default="groundcontact", choices=["groundcontact", "allcollisions", "walk"])
    parser.add_argument("--assets-dir", default=None, type=Path, help="Optional Microduck MJCF/STL directory.")
    parser.add_argument("--threejs-dir", default=None, type=Path, help="Optional cached Three.js ES module dir.")
    parser.add_argument("--fonts-dir", default=None, type=Path, help="Optional cached webfont dir.")
    parser.add_argument("--obstacle-x", default=0.58, type=float, help="Initial obstacle X in meters (<=0 disables).")
    parser.add_argument("--no-obstacle", action="store_true", help="Start with the obstacle hidden.")
    parser.add_argument("--renderer", choices=["webgl", "mjpeg"], default="webgl", help="Default viewport renderer.")
    parser.add_argument("--no-mjpeg", action="store_true", help="Disable the /api/frame.mjpg EGL fallback.")
    parser.add_argument("--stream-hz", default=30.0, type=float, help="WebSocket pose stream rate (1-50 Hz).")
    parser.add_argument(
        "--client-heartbeat-timeout-s",
        default=1.0,
        type=float,
        help="Browser heartbeat timeout in seconds before cancelling active motion/VLA (0.1-30; use 5.0 over WAN/IAP).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (loopback only unless --allow-remote).")
    parser.add_argument("--port", default=8765, type=int, help="HTTP + WebSocket port.")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow binding a non-loopback --host (WARNING: this server has no authentication).",
    )
    parser.add_argument(
        "--admin-emails",
        default=os.environ.get("ADMIN_EMAILS"),
        help="Comma-separated allowlist of admin emails allowed to view /admin (or env ADMIN_EMAILS).",
    )
    parser.add_argument(
        "--trust-iap-headers",
        action="store_true",
        help="Trust X-Goog-Authenticated-User-Email from Identity-Aware Proxy (or env TRUST_IAP_HEADERS=true).",
    )
    parser.add_argument(
        "--telemetry-gcs-bucket",
        default=os.environ.get("TELEMETRY_GCS_BUCKET"),
        help="Private GCS bucket for persistent admin usage telemetry (or env TELEMETRY_GCS_BUCKET).",
    )
    parser.add_argument(
        "--telemetry-dir",
        default=Path(os.environ["TELEMETRY_DIR"]) if os.environ.get("TELEMETRY_DIR") else None,
        type=Path,
        help="Local directory for persistent admin usage telemetry shards (or env TELEMETRY_DIR).",
    )
    parser.add_argument("--seed", default=0, type=int)
    return parser.parse_args(argv)


def _validate_and_build_backends(
    args: argparse.Namespace,
) -> tuple[dict[str, CloudLiveBackend], str, HttpVLGrounder | None]:
    backends: dict[str, CloudLiveBackend] = {"local_intent": LocalIntentBackend()}
    want_vla = args.backend == "gemini_vla"
    want_gemini = args.backend in ("gemini", "gemini_vla")
    has_genai = importlib.util.find_spec("google.genai") is not None if importlib.util.find_spec("google") else False
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    vla_url = (args.vla_url or "").strip() or None

    if want_vla and not vla_url:
        raise SystemExit(
            "ERROR: --backend gemini_vla requires --vla-url <http://host:port> "
            "pointing to the live TPU VLA endpoint."
        )

    if args.scenario and not vla_url:
        raise SystemExit("ERROR: --scenario requires --vla-url to be set.")

    grounder: HttpVLGrounder | None = None
    if vla_url is not None:
        vla_api_key = os.environ.get("VLA_API_KEY") or None
        grounder = HttpVLGrounder(
            vla_url,
            model=args.vla_model,
            timeout_s=args.vla_timeout_s,
            api_key=vla_api_key,
        )

    def _new_gemini() -> GeminiLiveBackend:
        return GeminiLiveBackend(
            model=args.gemini_model,
            vertexai=bool(args.vertexai),
            project=args.gcp_project,
            location=args.gcp_location,
            api_key=None if args.vertexai else api_key,
        )

    if want_gemini:
        if not has_genai:
            raise SystemExit(
                f"ERROR: --backend {args.backend} requires 'google-genai'. "
                "Install with: uv pip install 'google-genai>=1.0' (or '.[cloud]')."
            )
        if not args.vertexai and not api_key:
            raise SystemExit(
                f"ERROR: --backend {args.backend} requires either --vertexai (with ADC) "
                "or GEMINI_API_KEY / GOOGLE_API_KEY in the environment."
            )
        backends["gemini_genai"] = _new_gemini()
        if grounder is not None:
            # Separate GeminiLiveBackend instance so Level 2 and Level 3 chat histories stay isolated.
            backends["gemini_vla"] = _new_gemini()
        return backends, ("gemini_vla" if want_vla else "gemini_genai"), grounder

    # When starting in local mode, also register Gemini (and Gemini + VLA) for in-UI switching
    # only if credentials and google-genai are explicitly available.
    if has_genai and (args.vertexai or api_key):
        backends["gemini_genai"] = _new_gemini()
        if grounder is not None:
            backends["gemini_vla"] = _new_gemini()
    elif grounder is not None:
        sc_note = f" and --scenario {args.scenario!r}" if args.scenario else ""
        logging.getLogger(__name__).warning(
            "Ignoring --vla-url%s because Gemini credentials (--vertexai or GEMINI_API_KEY) "
            "and google-genai are not configured; gemini_vla requires Gemini.",
            sc_note,
        )
        grounder = None
    return backends, "local_intent", grounder


def validate_host(host: str, *, allow_remote: bool) -> None:
    if not is_loopback_host(host) and not allow_remote:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without --allow-remote "
            "(Microduck Live has no authentication; prefer an SSH tunnel to 127.0.0.1)."
        )
    if not is_loopback_host(host) and allow_remote:
        print(
            f"[live-ui] WARNING: binding non-loopback host {host!r} with NO authentication!",
            file=sys.stderr,
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)

    validate_host(args.host, allow_remote=args.allow_remote)
    if not (1 <= args.port <= 65535):
        raise ValueError(f"--port must be in [1, 65535], got {args.port}.")
    if not math.isfinite(args.obstacle_x):
        raise ValueError(f"--obstacle-x must be finite, got {args.obstacle_x!r}.")
    if not math.isfinite(args.stream_hz) or not (1.0 <= args.stream_hz <= 50.0):
        raise ValueError(f"--stream-hz must be in [1, 50], got {args.stream_hz!r}.")
    if not args.walk_onnx.is_file():
        raise FileNotFoundError(f"--walk-onnx not found: {args.walk_onnx}")

    vendor_dir = args.threejs_dir or default_threejs_dir()
    if args.renderer == "webgl":
        missing = [
            f for f in ("three.module.min.js", "OrbitControls.js") if not (vendor_dir / f).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing cached Three.js files {missing} in {vendor_dir}. "
                "Run: python3 scripts/fetch_assets.py --with-threejs"
            )

    backends, active_backend, vla_grounder = _validate_and_build_backends(args)

    skills: list[LoadedSkill] = []
    seen: set[str] = {"walk"}
    if args.bow_onnx is not None:
        if not args.bow_onnx.is_file():
            raise FileNotFoundError(f"--bow-onnx not found: {args.bow_onnx}")
        skills.append(
            LoadedSkill(
                name="greeting-bow",
                onnx_path=args.bow_onnx.resolve(),
                spec=SkillSpec(name="greeting-bow", kind="perpetual", default_hold_s=2.2, unwind_s=1.5),
                approved=True,
                preview_only=False,
                description="Polite forward greeting bow with playful head tilt (1.5 s unwind).",
                source="cli",
            )
        )
        seen.add("greeting-bow")

    if args.skill_bank is not None:
        for sk in load_skill_bank(args.skill_bank):
            if sk.name in seen:
                raise ValueError(f"Duplicate skill {sk.name!r} from --skill-bank.")
            skills.append(sk)
            seen.add(sk.name)

    if args.preview_candidates is not None:
        for sk in load_preview_candidates(args.preview_candidates):
            if sk.name in seen:
                logging.getLogger(__name__).warning(
                    "Skipping preview candidate %r (already loaded as approved skill).", sk.name
                )
                continue
            skills.append(sk)
            seen.add(sk.name)

    if not (0.1 <= float(args.client_heartbeat_timeout_s) <= 30.0):
        raise SystemExit(
            f"ERROR: --client-heartbeat-timeout-s must be in [0.1, 30.0], got {args.client_heartbeat_timeout_s!r}."
        )
    obstacle_x = None if (args.no_obstacle or args.obstacle_x <= 0.0) else float(args.obstacle_x)
    controller = LiveSimController(
        walk_onnx=args.walk_onnx,
        skills=skills,
        backends=backends,
        active_backend=active_backend,
        variant=args.variant,
        assets_dir=args.assets_dir,
        obstacle_x_m=obstacle_x,
        stream_hz=args.stream_hz,
        client_heartbeat_timeout_s=float(args.client_heartbeat_timeout_s),
        seed=args.seed,
        enable_mjpeg=not args.no_mjpeg,
        default_renderer=args.renderer,
        vla_grounder=vla_grounder,
        vla_model_label=args.vla_model if vla_grounder is not None else "",
        initial_scenario=args.scenario,
    )
    trust_iap = bool(args.trust_iap_headers) or os.environ.get("TRUST_IAP_HEADERS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    telemetry_tracker = None
    if args.admin_emails or args.telemetry_gcs_bucket or args.telemetry_dir is not None:
        from microduck_tpu.relay.telemetry import TelemetryStore, UsageTracker

        telemetry_tracker = UsageTracker(
            TelemetryStore(gcs_bucket=args.telemetry_gcs_bucket, local_dir=args.telemetry_dir)
        )
    app = create_app(
        controller,
        vendor_dir=vendor_dir,
        fonts_dir=args.fonts_dir,
        admin_emails=args.admin_emails,
        trust_iap_headers=trust_iap,
        telemetry=telemetry_tracker,
    )
    vla_note = f", vla={args.vla_url}" if vla_grounder is not None else ""
    print(
        f"[live-ui] Open http://localhost:{args.port}  (backend={active_backend}, skills={len(skills)}{vla_note})",
        flush=True,
    )
    print(f"[live-ui] Over SSH: ssh -L {args.port}:127.0.0.1:{args.port} <remote-host>", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
