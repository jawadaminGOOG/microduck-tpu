# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Confirmed: single-port Python `aiohttp` localhost HTTP + WebSocket server wrapping the existing `microduck_tpu.relay` stack (full-mesh CPU MuJoCo + mixed BAM M6 at 50 Hz / 200 Hz, 26.6x real-time), with a zero-build-step plain HTML/CSS/JS frontend and **Three.js WebGL2** rendering 17 streamed MuJoCo body poses on the client browser GPU (60 fps target, pinned `three` cached locally under gitignored `assets_cache/`), plus an opt-in server-side EGL MJPEG fallback (~13.6 fps, no shadows/reflections).

## Users

Primary user: the robotics / AI-infrastructure builder running the interface in a laptop browser over an SSH tunnel (`http://localhost:8765`) for interactive policy testing and live demos. (No physical robot yet; simulation only.)

## Product Purpose

Provide a real-time voice- and text-controlled browser interface over the simulated Pollen Robotics Microduck so a builder can speak commands, trigger TPU-trained ONNX skills, and immediately watch the full-mesh robot respond while verifying every safety gate in the loop.

## Positioning

Unlike a standalone 3D viewer or a browser-only physics toy, every command executes through the exact deployment-shaped Slice 4 stack: wake-word/PTT-gated relay with fail-closed REC LED, bounded tool calls, deterministic onboard safety supervisor (0.35 s velocity watchdog, 8x8 VL53L5CX ToF slow/stop, no-reverse follow mode, skill mutex with hold/unwind, latching local E-STOP), and a 50 Hz `duck-body` TCP protocol-1 daemon driving full-mesh CPU MuJoCo with mixed 5 MG + 10 PG BAM M6 actuators and exported `65 -> 15` (`mouth-v1`) ONNX policies trained on Cloud TPU v7x with TorchTPU.

## Operating Context

- Host: headless 64-core Linux CPU server (no GPU device). Full-mesh BAM M6 physics runs at 1,331.3 ticks/s (26.6x real-time); server-side Mesa EGL runs at 1.6 fps (studio shadows) or 13.6 fps (no shadows/reflections).
- Client: laptop Chrome/browser via `ssh -L 8765:127.0.0.1:8765` (localhost is a secure context for microphone access and Web Speech API).
- Voice/command backends: (1) default zero-key `local_intent` deterministic router (browser mic + text input + quick-command chips), and (2) opt-in `gemini_genai` turn-based multimodal tool calling via Vertex AI ADC or `GEMINI_API_KEY`.

## Capabilities and Constraints

- Must preserve all Slice 4 safety invariants without weakening: fail-closed REC LED (with optional fault-injection toggle), idle and hard max-session timeouts, 0.35 s onboard velocity watchdog (paired with a bounded relay velocity lease cleared on stop/skill/close/disconnect), latching local E-STOP requiring explicit non-empty operator reset, and `mouth="robot"` beak lip-sync.
- Must label backends honestly: `local_intent` is not a cloud LLM; Chrome Web Speech API uses the browser vendor's speech service (not offline STT); `gemini_genai` is turn-based chat with tool calls (not full-duplex Live WebSocket).
- Must never auto-promote unapproved Trick Factory candidates; previewed candidates require an explicit flag and display an `UNAPPROVED · SIM ONLY` badge.
- Must never vendor CC BY-NC-SA 4.0 `.stl` meshes into git; visual meshes are read at runtime from the compiled MuJoCo model backed by gitignored `assets_cache/`.
- Public-safe repository: zero internal cluster, project, bucket, hostname, or username strings in tracked files.
- Deferred until hardware/compliance gates: physical robot rollout, physical REC LED GPIO, under-13/COPPA and non-training cloud data-retention review (required before any child uses a live cloud mic/camera), and multi-user auth (binds to `127.0.0.1` by default).

## Evidence on Hand

- Real 15-DoF Microduck (`mouth-v1`, white-and-orange 25 cm bipedal robot, 17 bodies, 68 visual geoms, 39 unique meshes) in gitignored `assets_cache/microduck_rl_5cb94ac/robot/microduck/`.
- Completed TPU v7x (TorchTPU + MJX) trained ONNX policies: `prod_velocity` (2,000 iters / 196.6M steps, 55,214.4 steady steps/s), `greeting-bow` (800 iters / 78.6M steps, 49,669.6 steady steps/s), and 5 completed `8x1` Trick Factory candidates (`owl-look`, `curious-tilt`, `side-lean`, `shy-peek`, `deep-bow`; all pending human review).
- No physical robot footage exists yet; never fabricate real-robot telemetry or live-cloud claims.

## Product Principles

1. **The live robot leads.** The 3D simulation viewport owns the screen; controls and telemetry serve watching and directing the duck, especially during live demos.
2. **Safety state is unmistakable and honest.** REC LED, E-STOP, active policy/phase, ToF braking, and backend identity (`local_intent` vs `gemini_genai`) are always visible without hunting.
3. **Never stall the physics loop.** Cloud calls, rendering, and UI interactions stay decoupled from the 50 Hz daemon and 0.35 s watchdog.
4. **Zero-friction local default, real cloud opt-in.** Works immediately with no API key (mic, text, or one-click chips) and switches cleanly to Gemini without silent fallback.
