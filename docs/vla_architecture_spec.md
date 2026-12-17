# Microduck VLA Technical Specification and Architecture Design

**Status:** S1–S4 Offline Eval Verified — Phase 1 Stepped-Sim Gates Passed (Option A); Serving/UI/Warp Batch Eval Next · **Date:** December 2026 · **Scope:** Multi-skill Vision-Language-Action (VLA) autonomy for the 15-DoF Microduck biped  
**Stack:** MuJoCo Warp (isolated GPU rendering pool) + Cloud TPU / TorchTPU (System-1 RL, System-2 VLA training, optional world-model augmentation, and offboard serving)

---

## Summary

Today, Microduck combines offline reinforcement learning on Cloud TPUs with turn-based Gemini tool calling. That setup handles high-level voice commands and holds steady 50 Hz balance, yet the robot walks blind between conversational turns because commands run open-loop for fixed durations.

This specification defines a sustainable, multi-skill **hierarchical (dual-system) VLA architecture** that closes the visual feedback loop without weakening onboard balance or safety. An offboard System-2 VLA (starting with SmolVLA on TorchTPU) streams short, bounded mid-level command chunks at 2–10 Hz into the existing onboard safety supervisor and 50 Hz System-1 ONNX skill bank.

The core architectural bet is **compute disaggregation around one standard dataset contract**. TPUs have no hardware rasterizers, RT cores, or graphics stacks, so an isolated, elastic Spot GPU pool runs **MuJoCo Warp strictly for high-throughput batch rendering** (replaying kinematics rolled out by our existing physics stack so we never port the BAM M6 actuator model to CUDA). Everything else—System-1 RL, System-2 VLA training, optional video world-model augmentation, and centralized VLA serving—remains 100% TorchTPU-native on Cloud TPUs.

---

## Architecture Design Brief

*Pre-implementation architecture brief grounded in the repository and pinned upstream dependencies (updated to match shipped S1–S4 offline pipeline).*

### 1. Goal & Change Slicing

Deliver a multi-skill VLA pipeline validated first on **visual target approach plus skill triggering** (for example, walking to a named colored ball amid distractors and stopping or bowing), then extensible to kicking, beak ground pickup, obstacle avoidance, and real-robot gamepad teleoperation without changing the trainer, safety supervisor, or dataset schema.

| Slice | Boundary | Independently Testable Outcome |
| :--- | :--- | :--- |
| **S0 — Probes** | Read-only scratch checks (no repo edits) | Verify TPU container library versions and Hub/GCS weight access, inspect one rendered head-camera frame, verify ToF clearance over a 70 mm floor ball, and smoke-test MuJoCo Warp batch rendering. |
| **S1 — Contracts & Camera** | Shared `vla` schema types, scene hook exposure, bounded chunk buffer, mode-aware ToF | Zero-dependency schema validators, fail-fast `ActionChunkBuffer` watchdog unit tests, explicit head-camera `fovy` override, and optional `spec_hook` on the simulated body server. |
| **S2 — Data Producers** | Privileged rollout collector (`qpos` archive), MuJoCo Warp kinematic replay renderer (GPU), CPU fallback renderer, LeRobot v3 writer | Generates valid sharded LeRobot v3 datasets (Parquet + MP4 + metadata) on Cloud Storage from identical `qpos` archives under both Warp (GPU) and MuJoCo (CPU) backends. |
| **S3 — TorchTPU Trainer** | Thin PyTorch trainer wrapping `SmolVLAPolicy`, DDP/checkpointing, GKE JobSet template | Single-batch parity/overfit sanity check, 1-core and 8-core `tpu_dist` training on Cloud TPU v7x, crash-safe checkpoint save with `latest.json` pointer, and synchronized `SIGTERM` shutdown. *(Note: `torch.compile`, `spmd_safe`, and optimizer-state `--resume` are not yet implemented.)* |
| **S4 — Eval & Serving** | Offline single-episode CPU MuJoCo evaluator *(shipped)* + Warp GPU batch eval, async VLA policy server, and live UI backend *(planned/deferred)* | Passes Phase 1 accuracy, prompt-swap counterfactual, and zero-fall/zero-safety-bypass gates under stepped simulation; emits RFC 8259 JSON metrics. |
| **S5 — Multi-Skill & Hardware** | Privileged MJX teachers (`kick_left`, `ground_pick`, tightened-deadband `walk`), gamepad teleop producer, optional TPU world-model relighting | Co-trained multi-task VLA with zero regression on Phase 1 tasks; gamepad teleop writing the exact same LeRobot v3 schema once physical hardware arrives. |

### 2. Prior Art & Upstream Alignment

| System / Paper | What It Does | Decision & Rationale |
| :--- | :--- | :--- |
| **SmolVLA / LeRobot** (Hugging Face) | ~450M-param VLA (frozen SmolVLM2-500M backbone + ~100M flow-matching action expert, 512×512 input, padded up to 32-dim state/action). | **Adopt (Phase 1 model + v3 dataset format).** Fits easily on one TPU core, Apache-friendly OSS ecosystem, and standard LeRobot v3 Parquet+MP4 sharding decouples producers from trainers. |
| **π0 / π0.5 (`openpi`)** (Physical Intelligence) | ~3.3B flow-matching VLA (PaliGemma + 300M expert), JAX-native core with PyTorch port; co-trains on heterogeneous robot + web data. | **Bridge (Phase 2+ upgrade path).** Same LeRobot v3 schema allows upgrading capacity if SmolVLA saturates across many skills. |
| **NaVILA / Helix / WholeBodyVLA** (2024–2026) | Dual-system bipedal/humanoid VLAs: slow semantic VLM (2–10 Hz) outputs mid-level commands/latents to a fast 50–200 Hz RL balance policy. | **Adopt (control hierarchy).** Matches bipedal consensus and directly preserves our onboard 50 Hz RL balance policy and safety invariants. |
| **GR00T N1 + Cosmos Transfer** (NVIDIA) | Simulates physics/scenes on GPU, optionally translates synthetic renders via a video world model, and trains a 3B VLA offline. | **Align (rendering split).** Confirms separating synthetic rendering from VLA training; we keep optional world-model relighting on TPU alongside VLA training. |
| **Gemini Robotics + MuJoCo Warp / Veo** (Google DeepMind) | Pairs MuJoCo Warp GPU batch simulation/rendering with Veo world models for evaluation and TPU-trained foundation models. | **Adopt (renderer choice).** Uses MuJoCo Warp for batch rendering and leaves a clean depth/segmentation hook for future TPU world-model relighting. |
| **`madrona_mjx`** (superseded) | Legacy CUDA-only batch renderer bridged into MJX. | **Reject.** Superseded by native MuJoCo Warp batch rendering; no TPU support. |
| **Direct end-to-end 15-joint VLA** | Single VLA outputs raw joint targets at 50 Hz (standard for tabletop arms). | **Reject.** Cannot run onboard the 1 GB RAM RK3566, fails under Wi-Fi jitter on a 25 cm biped, and bypasses our calibrated safety supervisor. |
| **Custom Pallas PBR renderer on TPU** | Port triangle rasterizer / BVH raytracer / shaders to TPU. | **Reject.** Multi-engineer-year effort fighting dense systolic-array silicon with no RT cores or graphics APIs. |

### 3. Existing Abstractions Reused

- **Model compilation & scene injection:** `build_prod_model(..., spec_hook=...)` in `src/microduck_tpu/envs/prod_model.py:411-428` injects props, floor/lighting randomization, and `head_camera` `fovy` without modifying upstream XMLs.
- **Robot contract & reserved skill slots:** `layout.py:8-20` (65→15 `mouth-v1`), `layout.py:113` (`HEAD_CAMERA_SITE`), `layout.py:128-133` (`COMMAND_DIMS`), and `layout.py:166-174` (`MANIFEST_SLOTS`: `walk`, `stand`, `sitstand`, `ground_pick`, `kick_left`, `kick_right`, `roulade`).
- **Deterministic safety & 50 Hz twin:** `SafetySupervisor`, `SafetyLimits`, `VelocityWatchdog`, `TofObstacleGuard`, `SkillSpec` (including `tof_forward_guard`), `SkillMutex`, and `SafeCommand` in `src/microduck_tpu/relay/safety.py`; `SimRobotDaemon` and `BamDuckBodyServer` (and its `set_obstacle` pre-compiled geom pool pattern) in `src/microduck_tpu/relay/sim_daemon.py`.
- **Camera wire format & backend protocol:** `CameraStreamClient` (640×360 packed BT.601 UYVY) in `src/microduck_tpu/relay/protocol.py:26-27,236-305`; `CloudLiveBackend` and `send_video_jpeg` in `src/microduck_tpu/relay/session.py:82-92,298-302`; shadow-off EGL pattern in `src/microduck_tpu/relay/web_server.py:733-805`.
- **TPU training & GKE conventions:** `EnvConfig` (`impl="jax"` enforced) in `src/microduck_tpu/config.py:44-62`; TorchTPU device, `tpu_dist` DDP, `spmd_safe`, `cache_key_tag`, and `@torch.compile(backend="tpu", ...)` in `scripts/train.py:202-209,433-434,508-510` and `src/microduck_tpu/rl/ppo.py:158-159,255-260`; GKE template and `/dev/shm` mount in `deploy/gke/jobset.template.yaml:1-76` and `deploy/gke/README.md:9-18`.

### 4. New Abstractions & Justification

| New Module / Class | Layer | Justification (Why No Existing Seam Suffices) |
| :--- | :--- | :--- |
| `microduck_tpu.vla.contract` (`VlaCommand`, `VlaState`, `VlaActionChunk`, `encode`/`decode`) | Pure NumPy (zero ML/sim deps) | Defines the versioned, skill-agnostic `vla-cmd-v1` (24-dim) and `vla-state-v1` (32-dim) contracts shared by CPU, GPU, TPU, and relay without pulling PyTorch, Warp, or MuJoCo upward. |
| `microduck_tpu.vla.chunk_buffer` (`ActionChunkBuffer`) | Pure Python/NumPy (`relay`-safe) | `SafetySupervisor` tracks one instantaneous velocity target. Async VLA execution requires a TTL-bounded command buffer with hysteresis-gated skill decoding that never self-renews the watchdog on stale replay. |
| `microduck_tpu.vla.scene` (`SceneSpec`, `PropSpec`, `apply_scene_spec`) | MuJoCo-only (`MjSpec` hook) | `BamDuckBodyServer` hard-codes one `sim_obstacle` box. Multi-skill tasks need declarative multi-prop, floor/light randomization, and explicit `head_camera` `fovy` injection via `build_prod_model(..., spec_hook=...)`. |
| `microduck_tpu.vla.render_warp` (`WarpReplayRenderer`) | GPU-only (`[render-warp]` extra) | Isolated from TPU training (`EnvConfig.impl="jax"` stays intact). Performs batched kinematic replay rendering (`mjw.kinematics` → `camlight` → `refit_bvh` → `render`); `render_seg=True` and `--render-depth` raise `NotImplementedError` until persisted. |
| `microduck_tpu.vla.dataset` / `collector` (`EpisodeArchive`, `LeRobotV3Writer`, `write_lerobot_v3_dataset`) | `[vla]` extra (PyArrow / Pillow / optional PyAV) | Bridges compact physics-only rollout archives (`qpos` + `actions` + `scene_seed`) and rendered frames into sharded LeRobot v3 Parquet + optional MP4 shards with streaming Welford normalization stats. |
| `microduck_tpu.vla.trainer` (`load_smolvla_config_and_policy`, `LeRobotImageChunkDataset`, `save_smolvla_checkpoint`, `load_smolvla_checkpoint`) | TPU/CPU PyTorch (`[vla]` extra) | `lerobot-train` CLI targets CUDA/MPS/CPU and `accelerate`. Thin helper functions reuse `SmolVLAPolicy` while speaking TorchTPU's native `tpu` device, `tpu_dist`, static shapes, and crash-safe checkpointing. |
| `microduck_tpu.vla.client` / `server` *(planned, not yet implemented)* | Light client / `[vla]` server | `CloudLiveBackend` is turn-based text/audio with discrete tool calls. Live VLA serving will add an HTTP/OpenAI-compatible `Grounder` client against a TPU-hosted server (or `vLLM-TorchTPU`). |

### 5. File-Level Change Map

- **Create (code, shipped):** `src/microduck_tpu/vla/{__init__.py,contract.py,chunk_buffer.py,scene.py,collector.py,render_cpu.py,render_warp.py,dataset.py,trainer.py,eval.py,pointing.py,qwen_grounder.py}`. *(Planned for live serving: HTTP/OpenAI `Grounder` client + `deploy/gke/vla_serve_v6e.template.yaml`; `client.py`, `server.py`, and `scripts/serve_vla.py` are not yet implemented.)*
- **Create (scripts & deploy):** `scripts/{collect_vla_rollouts.py,render_vla_dataset.py,train_vla.py,eval_vla.py}`, `deploy/gke/vla_train_jobset.template.yaml`, `deploy/gke/warp_render_job.template.yaml`.
- **Modify (minimal, backward-compatible):**
  - `pyproject.toml`: add optional `[vla]` (including `peft>=0.14.0`) and `[render-warp]` (`mujoco-warp>=4.1.0`, `warp-lang>=1.20.0`) extras.
  - `src/microduck_tpu/relay/safety.py`: extend `MotionMode` with `"vla_approach"` (enforcing `vx >= 0` and fresh ToF like `"follow_person"`), add clamped/slew-limited `body_pose` (`body_limits` defaulting to `((0, 0),)*6`, `max_body_rate`), `feed_watchdog: bool = True` on `submit_velocity`, and validated `tof_override_stop_mm` / `tof_override_slow_mm` on `SkillSpec`.
  - `src/microduck_tpu/relay/sim_daemon.py`: read `cmd.body_pose` in place of `np.zeros(6)` at line 162 (identical zeros when unset); add optional `spec_hook` argument to `BamDuckBodyServer.__init__`.
  - `src/microduck_tpu/config.py`: add typed `VlaConfig` dataclass (keep `EnvConfig` rejecting `impl="warp"`).
- **Caller & test stand-in sweep (verified):** Existing callers of `SafetySupervisor`, `SafeCommand`, `SkillSpec`, `BamDuckBodyServer`, `SimRobotDaemon`, `CameraStreamClient`, `build_prod_model`, and `CloudLiveBackend` across `src/`, `scripts/`, and `tests/{test_relay_safety.py,test_live_ui.py,test_choreography_regression.py,test_prod_env.py}` remain unbroken because every added parameter carries a backward-compatible default (all new fields keyword-only or trailing with zero-touch defaults).
- **Create/modify (tests, hygiene & docs):** `tests/{test_vla_contract.py,test_vla_chunk_buffer.py,test_vla_scene.py,test_vla_dataset.py,test_vla_trainer_cpu.py,test_vla_pointing.py}`, plus updates to `tests/test_config.py`, `src/microduck_tpu/relay/web_server.py` (`VelocityLease.grant` mode annotation), `.gitignore`, and `deploy/gke/README.md`.

### 6. Lifecycle, Boundary & Resource Checklist

- **Zero-touch default path:** When no VLA flag is passed, `microduck_tpu.vla` is never imported; `scripts/train.py`, `eval_cpu.py`, `run_relay_sim.py`, `run_live_ui.py`, and all existing tests behave identically with zero extra memory or dependencies.
- **Fail-fast startup:** Validate schema versions, finite bounds, dataset normalization stats, explicit `head_camera` `fovy`, non-empty prompt strings, staged model weights, and mutually exclusive runtime extras (`torch_tpu` never imports `mujoco_warp`; `render_warp` fails loudly if CUDA/Warp is missing) before allocating workers or TPU memory.
- **Active edge states & preemption:** Handle dropped/late/duplicate RPC chunks (discard if `chunk.seq <= latest_seq` with warning log), NaN/Inf model outputs (reject chunk, log/count drop, do not feed watchdog), non-standing posture (abort active chunk and skill via `clear_active()`), chunk TTL/horizon expiry (immediate zero twist + `watchdog.trip()`, no coasting, hysteresis reset), rejected `request_skill` (hold zero twist and return `triggered_skill=None`), `SIGINT`/`SIGTERM` preemption (coordinated DDP stop via `GracefulStopSignal` + crash-safe checkpoint + `latest.json` upload), and empty/corrupt dataset shards (fail fast on index validation).
- **Resource budgets (per unit):**
  - *Onboard robot (RK3566, 1 GB RAM, public spec):* 0 MB VLA weights; runs only ~800 KB ONNX System-1 policy + `SafetySupervisor` + `ActionChunkBuffer` (< 1 MB) + video/telemetry streamer.
  - *TPU v7x (94.74 GiB HBM/core, 8 cores/host):* SmolVLA ~450M params (~0.9 GB bf16; ~10–16 GB peak fine-tuning VRAM including ~100M trainable expert, FP32 AdamW states, and batch-64 activations). Fits comfortably on 1 core (~15% HBM) or 8-core DDP for ~8× throughput. Keep `/dev/shm` memory-backed for Tier-2 cache and `tpu_dist`.
  - *Spot GPU renderer (L40S 48 GB or G4 RTX Pro; 64–256 GB host RAM):* Holds one `MjModel` + `nworld` (64–512) Warp states + `RenderContext` (RGB + optional depth/seg). No NVLink/InfiniBand required.
  - *Dataset storage (Phase 1, 500–2,000 episodes × 10 s × 10 Hz = 50k–200k frames at 320×240 or 512×512):* ~1–8 GB as H.264/AV1 MP4 + Parquet shards (estimate; raw `qpos` archive is < 50 MB).

### 7. Falsifiable Test Plan

1. **Unit & mutation tests (CPU, every PR):** Round-trip `VlaCommand`/`VlaState` encode/decode; skill-trigger hysteresis and confidence thresholding; `ActionChunkBuffer` staleness, monotonic `seq`, NaN rejection, and proof that replaying buffered steps *never* extends the 0.35 s watchdog; `SceneSpec` determinism and explicit `head_camera` `fovy`; ToF mode override isolation (`walk` still stops at 220 mm).
2. **Integration tests (CPU + GPU + TPU):** End-to-end 2-episode collect → CPU render → LeRobot v3 write → reload round-trip; MuJoCo Warp vs. CPU MuJoCo pixel sanity check on identical `qpos` (orientation, color separation, ball bounding-box overlap); single-batch SmolVLA forward/backward parity between CPU and TorchTPU eager; 8-core `tpu_dist` zero-drift step + checkpoint-resume round-trip.
3. **Negative controls & anti-shortcut checks:** Swap target color prompt (`"orange"` ↔ `"green"`) on identical initial scenes (must switch target ball); blank/black-frame input must not falsely pass; unlabeled/unknown skill IDs rejected fail-fast; `SafeCommand` rejects un-clamped velocities regardless of VLA output.
4. **Full sibling regression suites:** Run `tests/test_relay_safety.py`, `tests/test_live_ui.py`, `tests/test_choreography_regression.py`, `tests/test_prod_env.py`, `tests/test_config.py`, and `tests/test_onnx_contract.py` on every touched slice.

---

## Context, Constraints & Non-Goals

The repository currently deploys the December 2026 Microduck contract: a 25 cm, 0.821 kg biped with 15 actuated joints (two 5-DoF legs, a 4-DoF neck with ±170° yaw, and a 1-DoF grasping beak), five metal-gear and ten plastic-gear XL330 servos sharing one battery, a 50 Hz control loop over 200 Hz physics, and a 65-to-15 `mouth-v1` observation contract. Public Pollen Robotics specs list an onboard Rockchip RK3566 quad-core processor with 1 GB RAM, a wide-angle front camera, an 8×8 VL53L5CX time-of-flight (ToF) matrix, dual IMUs, microphone/speaker, and dual NFC antennas. No physical robot is on hand yet; all local validation uses the full-mesh CPU MuJoCo digital twin (`mujoco 4.1.0` on TPU eval runs; `>= 3.10.0` in `pyproject.toml`).

Verified baseline facts from the existing TorchTPU stack:
- **TPU environment:** Single four-chip Cloud TPU v7x host (8 logical cores, 94.74 GiB HBM/core, 224 host CPUs, ~990 GB host RAM), Python 3.14.10, TorchTPU 0.3.0-rc1, PyTorch 2.14.0+cpu, JAX 0.11.2, and libtpu 0.0.50. `lerobot 0.7.1` pins `transformers>=5.22.0,<5.23.0` and `huggingface-hub>=1.31.0,<3.0.0`; both `lerobot 0.7.1` and `av 19.1.0` install cleanly alongside pinned PyTorch 2.14.0+cpu.
- **Phase 0 verified findings:**
  - *Upstream `head_camera` bug:* `robot_walk.xml:401` ships with `quat="0 0 -1 0"` (pointing backward inside `bottom_head_shell`) and no `fovy`. Setting `quat="0 0 0 1"` aligns the camera with the `head_camera` site (`+X` forward, `+Z` up), and shifting 18 mm forward clears the circular lens-barrel vignette (`src/microduck_tpu/vla/scene.py`).
  - *SmolVLA on TorchTPU:* Bypassing `draccus.parse` (which raises `TypeError` on Python 3.14 `typing.Dict | None` annotations) loads `lerobot/smolvla_base` directly via `json` + `safetensors` with `missing=0, unexpected=0` (450.0M total, 99.9M trainable). On 1 TPU v7x core in eager `bfloat16` (batch 4, `chunk_size=15`, `action_dim=24`), cold step 0 took 7.55 s and warm steps took **0.119–0.125 s** (97.7% compilation cache hit rate, 0 unbounded dynamic hits); `predict_action_chunk` returned `(1, 15, 24)`.
  - *Locked decisions:* (1) **10 Hz** dataset cadence (`chunk_size=15`, `n_action_steps=3` = 0.30 s, raw 50 Hz `qpos` retained); (2) **in-FOV spawn** (0.55–1.30 m, ±22° yaw); (3) **Spot GPU** rendering pool with `mujoco_warp 4.1.0` (verified kinematic replay on A100-40GB); (4) **world-model relighting deferred to Phase 3**.
  - *System-1 teacher & ToF check:* At `head_pitch=0`, the 8×8 ToF central slice returns zero hits on a 70 mm floor ball (`0.18–0.85 m`). Comparing checkpoints on 20 privileged ball-approach scenes: `walk@600` reached 20/20 (100%, 0 falls; 469/500 = 93.8% across 500 full seeds with 134 bows), whereas `walk@1600` stalled on 3/20 and `walk@2000` on 11/20 due to late-curriculum standstill deadband.
  - *Safety supervisor seam:* Because `SafetySupervisor.submit_velocity` calls `watchdog.feed()` unconditionally, an opt-in `feed_watchdog: bool = True` keyword-only argument was added so `ActionChunkBuffer` updates velocity targets across buffered ticks without self-renewing the 0.35 s watchdog.
- **Measured throughput:** Production walk trains at 55,214.4 steps/s (0.65 GiB HBM/core, 66 min for 196.6M steps); full-mesh CPU MuJoCo physics runs at 1,331.3 ticks/s on one core (26.6× real-time); single-thread 640×480 Mesa EGL renders at 13.6 fps (no shadows/reflections) or 1.6 fps (studio shadows).
- **Known interface constraints:** The current walking policy carries a standstill deadband below `0.17 m/s` forward and `0.16 m/s` sideways. The cached `head_camera` tag omits vertical field of view (defaulting to MuJoCo's 45°), and the default walking floor is dark blue-gray, which camouflages blue objects unless randomized. On GKE TPU jobs, `pods/exec` and `kubectl cp` are disallowed, and jobs face bounded wall-clock limits (120 minutes on the standard queue; 180 minutes on the shared pool).

**Explicit non-goals for this architecture:**
- Replacing the 50 Hz RL balance policy with an end-to-end 15-joint VLA or running VLA weights on the RK3566.
- Introducing CUDA or NVIDIA libraries into the TPU training container or changing `EnvConfig` away from `impl="jax"`.
- Writing a custom PBR renderer or BVH raytracer in JAX/Pallas for TPU.
- Running online pixel-based PPO over a 450M-parameter VLA in Phase 1.
- Allowing any offboard model to bypass the onboard watchdog, ToF guard, E-STOP, or fail-closed recording LED.
- Vendoring CC BY-NC-SA 4.0 `.stl` meshes, pretrained model checkpoints, or private cluster/bucket strings into git.

---

## Proposed Architecture

The system separates work into **four decoupled compute planes** connected by one asynchronous Cloud Storage data plane. Every plane runs on the hardware best matched to its workload, and swapping any producer or evaluator leaves the TPU trainer and onboard safety stack untouched.

### Figure 1: Disaggregated Four-Plane VLA Architecture

```mermaid
flowchart TD
    subgraph P1["Plane 1: Data Producers & Renderers (Async, Elastic)"]
        PHYS["Physics Rollout (MJX on TPU or CPU MuJoCo)\nPrivileged Teacher + BAM M6 + SafetySupervisor"]
        WARP["MuJoCo Warp Replay Renderer (Spot GPU)\nKinematics forward + batch RGB / depth / seg"]
        REAL["Physical Microduck Teleop (Phase 3, 0% CUDA)\nGamepad over System 1 + head camera"]
        PHYS -->|"compact qpos + action archive"| WARP
    end

    GCS[("Plane 2: Shared Data Plane (Cloud Storage)\nLeRobot v3 Shards (Parquet + MP4 + meta/)\n+ Versioned Checkpoints & Pretrained Weights")]

    subgraph P3["Plane 3: TPU Pipeline (Cloud TPU v7x, 100% TorchTPU)"]
        S1T["System-1 RL (MJX + TorchTPU)\nwalk, kick, ground_pick, Trick Factory"]
        S2T["System-2 VLA Trainer (TorchTPU)\nSmolVLAPolicy (frozen VLM + 100M expert)"]
        WM["Optional World Model (Phase 3, TPU)\nRelight RGB from depth / seg / prompt"]
        SRV["Offboard VLA Server (2-10 Hz)\nBatched flow-matching inference"]
    end

    subgraph P4["Plane 4: Control, Safety & Evaluation"]
        BUF["ActionChunkBuffer + SafetySupervisor\n0.35 s watchdog, ToF guard, clamps, E-STOP"]
        S1R["Onboard 50 Hz RL Skill Bank (ONNX, ~800 KB)\nRK3566 (real) or CPU MuJoCo / Warp (eval)"]
    end

    WARP -->|"LeRobot v3"| GCS
    REAL -->|"LeRobot v3"| GCS
    WARP -.->|"depth / seg (Phase 3)"| WM -.-> GCS
    GCS --> S2T --> GCS
    S1T -->|"ONNX bundle"| S1R
    GCS --> SRV
    SRV -->|"chunk + seq + ttl_s"| BUF --> S1R
    S1R -->|"RGB + proprio + prompt"| SRV
```

*Illustrative Sketch — Not Measured Data. MuJoCo Warp handles only GPU-accelerated batch rendering via kinematic replay; physics truth, VLA training, optional world-model augmentation, and serving stay on the TPU/CPU stack.*

### Plane 1: Data Producers & MuJoCo Warp Kinematic Replay

**Why kinematic replay instead of porting BAM M6 to Warp:** Our walking and trick policies depend on a calibrated mixed-gear BAM M6 actuator model (quadratic 1 A shared-battery current limit, friction loss, backlash, and 200 Hz 3–6 step command delay). Re-implementing that solver inside Warp would create a second physics stack to keep in parity. Instead, rollouts execute once on our existing **CPU MuJoCo** (with the full simulated daemon and safety supervisor) or **MJX on TPU** (for high-volume privileged RL teachers), recording compact `qpos`, prop poses, actions, and scene randomization seeds. The Spot GPU pool running **MuJoCo Warp** loads those trajectories, calls kinematic `forward` (plus BVH refit), and batch-renders RGB frames—along with optional depth and segmentation buffers—across `nworld` parallel scenes at thousands of frames per second.

**Camera geometry and domain randomization:** A 70 mm ball at 2.0 m spans roughly 4.2% of frame height at MuJoCo's default 45° vertical FOV (~10 px at 240 px tall) and only 1.75% at 90° (~4 px at 240 px; ~9 px at 512 px—smaller than a single ViT patch). `apply_scene_spec` therefore sets an explicit, recorded `fovy` on `head_camera` (calibrated to the target lens, or randomized slightly during training), randomizes floor color away from the dark blue-gray default, varies directional/ambient lighting and prop colors/poses, and uses full 39-mesh visual geometry so beak occlusion is faithfully preserved for future pickup skills. MuJoCo Warp also supports NVIDIA OptiX (`backend="optix"`) on RT-core GPUs and 3D Gaussian Splatting (3DGS) assets when scaling to scanned real rooms.

**Swappable producers:** A lightweight CPU MuJoCo renderer stays available strictly for unit tests and zero-GPU developer laptops. Once physical hardware arrives (Phase 3), an operator drives the robot with a standard gamepad over System 1 (velocity, head pose, and skill buttons), producing the exact same dataset format with zero simulation or GPUs.

### Plane 2: Decoupled Data Plane (LeRobot v3.0)

Every producer writes **LeRobot v3.0** sharded datasets to Cloud Storage: columnar Apache Parquet files for telemetry and actions, H.264/AV1 MP4 shards for camera streams, and relational `meta/` indexes (`info.json`, `stats`, `episodes/`). Storing datasets rather than streaming live pixels from GPU to TPU prevents expensive TPU slices from idling on rendering jitter or Spot preemption, enables exact replay across experiments, and makes datasets directly reusable by future models (such as π0.5) and external benchmarks.

**Temporal cadence decision:** Rollout archives record full 50 Hz physics state, while exported LeRobot datasets default to **10 Hz** (`0.1 s` per step). Each VLA action chunk predicts `chunk_size = 15` future steps (`1.5 s` horizon), and the controller executes `n_action_steps = 3` (`0.30 s`) before replanning—cutting rendering and video-decode volume by 5× versus 50 Hz while keeping the replan window strictly inside the `0.35 s` watchdog. Because SmolVLA's action expert uses RoPE, shrinking `chunk_size` from its 50-step default is clean; if Phase 1 ablations show that preserving the pretrained 50-step temporal stride measurably improves convergence, the same `qpos` archive can re-export at 50 Hz (`chunk_size = 50`, `n_action_steps = 10` = `0.20 s`) without re-running physics.

**Unified hybrid action and state schemas:** Rather than changing tensor dimensions per task, every skill shares `vla-cmd-v1` (24 dims, padded to SmolVLA's 32-dim ceiling) combining continuous motion (`twist`, `head_pose`, reserved `body_pose`, `mouth`, `done`) with a 9-slot skill-trigger distribution aligned with `MANIFEST_SLOTS`. `vla-state-v1` (32 dims) carries IMU angular velocity and gravity, 15 relative joint positions, prior commanded motion, active skill indicator, and minimum valid ToF distance. Exact field indices appear in the Appendix.

### Plane 3: TPU Pipeline (TorchTPU Training, Serving & Augmentation)

**System-1 RL remains unchanged and feeds System 2:** Adding a new complex physical behavior (such as `ground_pick` or `kick_left`) uses the existing MJX + TorchTPU trainer to learn a blind or privileged-state RL policy on TPU in under an hour. That policy serves both as the **onboard System-1 ONNX skill** and as the **privileged teacher** whose rollouts are rendered into the VLA corpus.

**Thin TorchTPU trainer for SmolVLA:** Stock LeRobot training CLIs assume CUDA, MPS, or CPU via `accelerate` and default to `torchcodec` and `flash_attn`. We avoid modifying LeRobot internals by writing a compact trainer that loads `SmolVLAPolicy` directly from weights staged in Cloud Storage (reading embedded JPEGs via `pyarrow` + `PIL`) and plugs into this repository's verified TorchTPU 0.3.0 conventions: native `tpu` device, `tpu_dist` DDP across 8 cores, `GracefulStopSignal`, `probe_tier3_cache_writable`, explicit `cache_key_tag` (scoped by `world_size` and `TORCH_TPU_TOPOLOGY`), and memory-backed `/dev/shm`. By default, the vision encoder and 16-layer SmolLM2 backbone (~350M params) remain frozen in `bfloat16`, while only the ~100M-parameter flow-matching action expert and projection layers train with FP32 AdamW optimizer states. *(Note: `scripts/train_vla.py` currently runs eager TorchTPU — `torch.compile`, `spmd_safe`, and optimizer-state `--resume` are not yet implemented.)*

**Compiler hygiene (two-stage bring-up):**
1. *Static input shapes before H2D:* Resize frames to the configured static `(H, W)` and pre-tokenize/pad text tokens to a fixed `max_length` inside the CPU DataLoader so custom 4D attention masks never change shape across steps.
2. *Eager first, compiled second (planned):* Validate parity and cache reuse in eager mode first (using PyTorch SDPA/eager attention). Enabling `torch.compile(backend="tpu", fullgraph=True, dynamic=False)` remains future work if throughput becomes the bottleneck.
3. *Overfitting & preemption guard:* Default SmolVLA schedules (20,000 steps × batch 64 = 1.28M samples) equal ~51 epochs over 25,000 frames. Save frequent atomic checkpoints (and flush on `SIGTERM`) and evaluate early checkpoints to catch visual memorization well inside the 120-minute job cap.

### Plane 4: Onboard Control, Safety & Evaluation

### Figure 2: Async Action-Chunk Execution & Fail-Safe Lifecycle

```mermaid
sequenceDiagram
    participant BOT as Onboard 50 Hz Daemon
    participant SUP as SafetySupervisor + ChunkBuffer
    participant VLA as Offboard VLA Server (2-10 Hz)

    BOT->>VLA: obs (RGB, proprio, prompt, seq=10)
    VLA-->>SUP: chunk (15 steps @ 10 Hz, seq=10, ttl=0.35 s)
    Note over SUP: Accepts chunk (seq > latest)<br/>Feeds 0.35 s watchdog once
    loop 15 ticks at 50 Hz (0.30 s)
        SUP->>BOT: SafeCommand (clamped, ToF-checked)
    end
    BOT->>VLA: obs (seq=25)
    Note over VLA: Network drop or server stall
    Note over SUP: Watchdog expires at 0.35 s<br/>Buffered replay does NOT renew timer
    SUP->>BOT: SafeCommand (twist=0, immediate stop)
    Note over BOT: Continues balancing locally at 50 Hz
```

*Illustrative Sketch — Not Measured Data. Buffered chunks smooth execution between 3–5 Hz replans, yet only a freshly received, monotonic, finite chunk renews the onboard 0.35 s velocity watchdog.*

**Decoding flow-matching outputs safely:**
- *Skill hysteresis:* Continuous flow matching outputs floats in `[0, 1]` over the 9 skill slots. A non-`walk` skill request triggers only when its slot stays `argmax` above a threshold (default `0.70`) across two consecutive replan chunks, preventing accidental mid-stride `ground_pick` or `kick` fires. Once requested, `SkillMutex` enforces mutual exclusion, entry posture, and smooth unwind.
- *Velocity deadband mitigation:* Phase 1 snaps decoded forward/lateral commands inside the standstill deadband (`|vx| < 0.17 m/s`, `|vy| < 0.16 m/s`) cleanly to zero (when `done` or below half-deadband) or the minimum stable gait speed (`0.18 m/s` forward), avoiding stall/oscillation from flow-matching interpolation. Phase 2 retrains `prod_velocity` on TPU with a tightened low-speed band for fine approach.
- *Mode-aware ToF braking:* Normal `walk` and `follow_person` retain the strict 450 mm slow and 220 mm stop envelope. Skills that must physically approach a target (`ground_pick`, `kick_left`, `kick_right`) opt into explicit per-skill `tof_override_stop_mm` / `tof_override_slow_mm` bounds on `SkillSpec`, while E-STOP, posture checks, and the 0.35 s watchdog remain unconditional.

**Closed-loop evaluation:** Because GKE TPU jobs forbid `pods/exec`, automated evaluation runs as a headless batch job writing JSON summaries (RFC 8259, `allow_nan=False`) to Cloud Storage. Currently shipped `eval.py` / `scripts/eval_vla.py` implements **single-episode stepped-simulation CPU MuJoCo evaluation** (using `_StepClock`, which pauses sim time while waiting synchronously for each `policy_fn` chunk). Batched Warp GPU closed-loop evaluation (64–256 parallel environments) is planned for Phase 2.

---

## Production Sizing & TPU-to-GPU Ratio

For offline VLA training, **training dominates total compute** by roughly 10×–100×+ over raster/PBR rendering because each rendered frame is reused across dozens of epochs and experiments. Rendering needs **graphics GPUs** (RT cores and 48+ GB local VRAM such as L40S or G4 RTX Pro, with zero NVLink/InfiniBand needed), not H100/B200 training GPUs. Run **reserved TPU slices** for continuous training, world-model augmentation, and serving, paired with an **elastic Spot GPU pool** that bursts only during dataset rendering and checkpoint evaluation.

Steady-state ratio formula (invert for `TPU : GPU`):

```text
N_GPU / N_TPU = (R_train * C * f_syn * S) / (E * R_render)
```

where `R_train` is training samples/s per TPU chip, `C` is cameras per sample, `f_syn` is synthetic data fraction (`0.0` for pure real teleop), `S` is rollout/eval overhead (`~1.5–3.0`), `E` is frame reuse (epochs × experiments; `1` for on-policy RL), and `R_render` is aggregate rendered RGB FPS per GPU.

| Workload Profile (3B VLA, 2–3 cams) | Reuse (*E*) | Est. GPU Render FPS | Indicative **TPU : GPU** | Dominant Cost |
| :--- | :--- | :--- | :--- | :--- |
| Offline SFT + real teleop / MuJoCo Warp | 30–100× | 5,000–30,000+ | **~16:1 to 64:1+** | Training *(eval burst sets GPU floor)* |
| Offline SFT + coarse sim + TPU world model | 30–100× | 5,000–30,000+ | **~32:1+** | Training + world model *(both on TPU)* |
| Offline SFT + heavy RTX path tracing + CI | 10–30× | 20–200 | **~2:1 to 8:1** | Training + nontrivial PBR render/eval |
| Online pixel RL / high-rate DAgger | 1× | 100–2,000 | **~2:1 down to 1:5** | Rendering *(flips GPU-heavy)* |

*Illustrative Estimates — Not Measured Data. Benchmark `R_train` and `R_render` on your target scene and resolution before provisioning production quotas.*

### Phase 0–1 Measured Pipeline & Experiment Results

All runs executed on one 4-chip Cloud TPU v7x host (8 logical cores, `tpu_dist` DDP, `bfloat16` autocast, FP32 AdamW, 0 CUDA libraries) with datasets rendered offline via `mujoco_warp 4.1.0` (`warp-lang 1.20.1`, `nworld=64`, `320×256` RGB @ 10 Hz, embedded JPEG `quality=92` in LeRobot v3 Parquet) on an isolated Spot A100-SXM4-40GB GPU.

- **Data collection & rendering:**
  - `ball_v1`: 469/500 (93.8%) teacher episodes (`31/500` = `6.2%` teacher falls; `126,334` 50 Hz steps in `49.9 s`, `2,530.4 steps/s`; `134` requested-episode bows) → `23,763` frames rendered in **`67.83 s` (`350.32 fps` incl. compile)**, `camera_fovy_deg = 73.12°`.
  - `ball_v2` (paired counterfactuals, fixed `head_pitch=0.28 rad`, `±28°` yaw, `0.50–1.25 m`, `min_sep=0.25 m`): 1,101/1,200 (91.8%) episodes (`99/1,200` = `8.25%` teacher falls; `312` requested-episode bows; `272,606` 50 Hz steps in `107.0 s`, `2,548.1 steps/s`) → `50,502` frames rendered in **`128.35 s` (`393.48 fps` incl. compile)**, `camera_fovy_deg = 70.0°`.
- **Compiler, oracle, and dataset learnability checks:**
  - Across archived 8-core DDP runs (1, 2, 4b) and single-core Option A eval, TorchTPU compilation cache hit **`99.9%`** (truncated display; Run 4b rank 0: `79,740,745 / 79,741,224` = `99.9994%`; worker ranks: `79,740,503 / 79,740,981`) with **`0` unbounded dynamic hits**.
  - A 200-step single-batch overfit probe (`34.5 s` on 1 TPU core, frozen SmolVLM2, `99.9M` trainable) reproduced same-scene paired-counterfactual steering (`GT wz [0.59, 0.22, -0.28, 0.49, 0.15, 0.22, 0.46, 0.01]` → `PR [0.58, 0.20, -0.19, 0.42, 0.10, 0.22, 0.47, 0.02]`) and `done` (`0.01–0.04` start → `0.90–1.12` arrival), confirming forward/backward pipeline correctness.
  - Replay of the privileged teacher through `eval.py` and `ActionChunkBuffer` at `0.30 s` replan cadence scored **`9/10`** (the single miss reached `0.13 m` before bowing), validating the evaluator and chunk buffer.
  - A 130k-parameter ConvNet+FiLM baseline trained in `21.9 s` on episode-disjoint `ball_v2` Warp frames (`ep < 900` train, `ep ≥ 900` val, `128×160` RGB) reached **`val wz_r = 0.720` (`R² = 0.493`), `done_r = 0.606`, `bow_r = 0.988`**, proving the visual dataset carries the steering signal directly from pixels.
  - Matching MuJoCo CPU `eval.py` to Warp's unnamed skybox (`mjTEXTURE_SKYBOX` set to `[0.28, 0.42, 0.58]` instead of looking up `"skybox"`), canonical `70.0°` `fovy`, and flat-tinted floor cut Warp-vs-CPU pixel MAE from `15.4/255` to **`2.40/255`** (`p90 = 5.0`).

| Run | Dataset / State Mask | Trainable / Steps / GB | Throughput (8-core) | Held-Out Arrival (≤ 0.30 m) | Wrong Color | Swap OK / Both OK | Black Frame | Falls | Bow Skill |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Run 1**† | `ball_v1` / full 32-dim | 99.9M / 2,500 / 64 | `304.9` avg (`329` final window, `524.7 s`) | 5/30 (16.7%) *(5/30 `final ≤ 0.30`)* | 7/30 (23.3%) | 3/15 / 0/15 | 0/5 (0%) | 0/30 (0%) | 30/30 *(8 TP, 7 fired >0.30 m)* |
| **Run 2** | `ball_v2` / `prev_cmd` masked + noise `0.05` | 306.5M (VLM `2e-5`) / 5,000 / 64 | `257.1–278.4` warm (`258.5` avg, `1,237.8 s`) | 8/50 (16.0%) *(9/50 `final ≤ 0.30`)* | 10/50 (20.0%) | 2/20 / 1/20 | 0/5 (0%) | 2/50 (4.0%) | 9 TP, 0 FP, 5 FN |
| **Run 3** *(step 10k)*‡ | `ball_v2` / `state=[29,31]` + weighted active loss | 99.9M / 10,000 / 128 | *(log not archived)* | 7/50 (14.0%) *(10/50 `final ≤ 0.30`)* | 17/50 (34.0%) | 3/20 / 0/20 | 0/5 (0%) | 0/50 (0%) | 1 TP, 0 FP, 13 FN |
| **Run 4b** *(step 10k)* | `ball_v2` / `state=[29,31]` + unfrozen vision/VLM | 392.9M (VLM `5e-5`) / 10,000 / 64 | `188.6–205.0` warm | 4/20 (20.0%) *(6/20 `final ≤ 0.30`)* | 6/20 (30.0%) | 3/10 / 0/10 | 0/5 (0%) | 0/20 (0%) | 0 TP, 0 FP, 6 FN |
| **Run 4b** *(step 15k)* | `ball_v2` / `state=[29,31]` + unfrozen vision/VLM | 392.9M (VLM `5e-5`) / 15,000 / 64 | `188.6–212.4` warm (`196.8` avg, `4,876.9 s`) | 10/50 (20.0%) *(11/50 `final ≤ 0.30`)* | 18/50 (36.0%) | 3/20 / 0/20 | 0/5 (0%) | 0/50 (0%) | 2 TP, 0 FP, 12 FN |
| **Option A** *(Qwen3-VL-2B, 0-shot)*\* | Grounded 2D pointing (`320×256` render → `640×512` VLM) + IMU ray-to-floor servo | **0** trained (2.1B `bf16` frozen) | `1.36 s` med / `1.44 s` p90 (`1,750 s` / 75 eps) | **47/50 (94.0%)** *(50/50 `final ≤ 0.30`)* | 3/50 (6.0%)\* | **19/20 (95.0%) / 17/20 (85.0%)** | **0/5 (0%)** *(0 false `done`)* | **0/50 (0%)** | **50/50** (14 TP, 0 FP/FN) |

*\*Option A (`Qwen/Qwen3-VL-2B-Instruct`, zero-shot, ungated Apache 2.0, `transformers 5.16.1`, `bf16` on 1 TPU v7x core, `74,354,846 / 74,356,065` = `99.9%` TorchTPU compile cache hits, `0` unbounded dynamic hits, `1,326` VLM locate calls) **passes all applicable Phase 1 stepped-simulation gates** (`≥ 80%` arrival, `≥ 75%` prompt-swap, `0%` falls, `0/5` black frame; CPU-vs-TPU `≤ 1e-3` training loss parity is N/A for zero-shot; watchdog-halt on simulated server drop is verified by unit tests in `tests/test_vla_chunk_buffer.py`, not inside `run_eval_suite`). Across all 70 active rollouts (`50` main + `20` swapped counterfactuals), `70/70 (100%)` ended with `final_dist_m ≤ 0.30 m` (main-50: `mean = 0.197 m`, `max = 0.227 m`; all-70: `mean = 0.197 m`, `max = 0.231 m` on swapped seed `10003`), and `35/35` unique prompts were parsed accurately. All 3 strict main misses (`10004` at `0.192 m`, `10017` at `0.188 m`, `10045` at `0.188 m`) reached the target (and triggered `greeting-bow` on `10004` and `10017`), with episode-minimum distractor distances `0.017–0.070 m` (swapped seed `10005` had `swap_final_dist_m = 0.178 m` and `swap_ok = false`, though the earlier eval run did not log `swap_fallen` or `swap_wrong_color_hit`; those fields are now recorded by `eval.py`). **Stepped-sim & modeling caveats:** (a) `0` watchdog trips (logged on the 55 main + black-frame episodes) holds only because `eval.py` uses `_StepClock`, pausing sim time during `policy_fn()`; at `1.36 s` warm median / `1.44 s` p90 (dropping the first 2 cold calls and pooling 220 fast `[]` black-frame calls with 1,106 active calls, excluding `parse_instruction` and rendering), eager decode is `3.9×–4.1×` slower than the `0.35 s` real-time watchdog and would halt between chunks in real time until served via compiled `vLLM-TorchTPU`. (b) MuJoCo rendered at the identical `320×256` resolution as SmolVLA and bicubic-upscaled inside `QwenVLGrounder.locate` to `640×512`. (c) The `320×256` (`14/20`) vs. `640×512` (`20/20`, `7.5/1000` median error ≈ `2.4 px`, `0/3` black-frame FP) binary resolution choice was probed on seeds `10000..10009`; on the untouched 40 seeds `10010..10049`, Option A still scored **`38/40 (95.0%)`** strict (`40/40 ≤ 0.30 m`; `10/10` swapped / `9/10` both on `10010..10019`). (d) `PointingServoPolicy` assumes a flat `z = 0` floor, fixed camera origin (`cam_height_m=0.2206 m`, `cam_forward_m=0.0889 m`, no neck-lever-arm translation FK), and noise-free sim IMU gravity/head joints; distractors have `collides=False` (so the duck can walk over ghost distractors, e.g. `10038` `0.002 m`). Compared to Runs 3–4b, Option A also uses 7 extra onboard sensor dims (`gravity [3:6]`, `head_qrel [11:15]`), is stateful across replans, matches the teacher's P-controller gains, and uses a `2.1B` frozen VLM.*

*†Run 1 used `max_steps=500`, `n=30`, `ball_v1` (`fovy=73.12°`), and different prompt wording on two seeds. ‡Run 3's raw training log (`tpu_train_run3.log`) and `step_005000` eval JSON were not preserved (0 bytes / absent), so only the archived `step_010000` eval JSONs and `vla_meta.json` are reported. Additional Run 3 `step_010000` controls (`0` falls; note `eval_vla.py` defaults differed slightly from `ball_v2` `dist/yaw/min_sep` and swap-color selection on seeds 1 and 3): 1-ball `1/10 (10.0%)`, mean final distance `0.531 m`; seeds `0..9` `2/10 (20.0%)`, wrong color `5/10`, swap `3/5`, both `1/5`. Run 4b `step_015000` weighted loss fell from `3.2428` (step 1) to `0.1122` (250-step mean at step 15k); single-step grad norm started at `18.717` (step 1), dipped to `0.906` (step 4k), spiked to `9.537` (step 12.25k), and ended at `5.210` (step 15k); `57.1M` of `450.0M` params remained frozen.*

- **Run 4b offline correlation probe (`n = 128` seen Warp frames vs. `n = 128` unseen CPU eval-matched frames, plus `B=1` vs `B=8` parity `max |Δ| = 0.0032` and vision-encoder update `197` tensors, mean `|Δw| = 0.000331`):**

| Checkpoint / Eval Mode | Seen Warp `wz_r` (shuf prompt / black) | Unseen CPU `wz_r` (shuf prompt / black) | Seen `done_r` / Unseen `done_r` | Black `done > 0.5` (seen / unseen) |
| :--- | :--- | :--- | :--- | :--- |
| `step_002500` (random noise) | `+0.604` (`+0.611` / `-0.004`) | `-0.157` (`-0.276` / `+0.078`) | `+0.376` / `+0.131` | `0.23` / `0.25` |
| `step_010000` (random noise) | `+0.937` (`+0.558` / `+0.045`) | `-0.273` (`-0.262` / `+0.155`) | `+0.552` / `+0.272` | `0.30` / `0.31` |
| `step_015000` (random noise) | `+0.858` (`+0.743` / `-0.128`) | `-0.316` (`-0.249` / `+0.038`) | `+0.762` / `+0.289` | `0.23` / `0.35` |
| `step_015000` (`noise = 0`) | **`+0.909`** (`+0.867` / `+0.121`) | `-0.295` (`-0.283` / `-0.163`) | **`+0.842`** / `+0.272` | `0.03` / `0.16` |

- **Key diagnostic findings:**
  1. *Proprioceptive shortcut (fixed):* In Run 1, linearly ramping `head_pitch` with target distance leaked distance into `observation.state`. Holding `head_pitch = 0.28 rad` and masking proprioception down to `(active_skill, skill_busy)` removed the leak.
  2. *Inactive-dim loss dilution & host syncs (fixed):* `SmolVLAPolicy.forward` averages MSE across all 24 dims (19 constant in Phase 1) and calls `.item()` 4×/step. Calling `policy.model.forward` directly with weighted active dims (`wz=2.0, done=1.5, other active=1.0, inactive=0.05`) avoids per-step host `.item()` syncs and focuses loss on active dimensions (now detected via `abs(max - min) > 1e-6`).
  3. *Root cause of the 14–20% plateau — trajectory memorization, weak language conditioning, and residual render/noise effects:* On `ball_v2` (1,101 episodes, zero image augmentation, `weight_decay = 1e-10`), 392.9M-param SmolVLA memorized training trajectories (`wz_r = +0.909`, `done_r = +0.842`, `vx_r = +0.903`, `mae_wz = 0.040 rad/s` at `noise = 0`) with almost no reliance on the prompt (`wz_r` stayed `+0.867` when prompts were shuffled; only frame 0 of each pair shares identical pixels, so later frames reveal the chosen ball from layout and floor tint). On unseen frames, steering correlation was negative across every checkpoint (`-0.157` to `-0.316`), and closed-loop arrival on Run 4b `step_015000` (`10/50` strict target, `11/50` `final_dist_m ≤ 0.30 m`, `23/50` `min_dist_m ≤ 0.30 m`, `18/50` wrong color) matched 1/3 random chance (`10/28 = 35.7%`). Closed-loop 1-ball (`3/10` random, `1/10` `noise = 0`) and seeds `0..9` (`2/10` random, `1/10` `noise = 0`) remained low. Two secondary confounders were also identified: (a) the offline probe compares Warp-JPEG seen frames against CPU-EGL unseen frames, and `WarpReplayRenderer` compiles a fixed template headlight (`0.65 / 0.35`, sum `1.00`) while `scene.py` randomizes headlight intensity (`diffuse 0.50–0.80`, `ambient 0.25–0.45`, sum `[0.75, 1.25]`: `±25%` around template, `50%` span, or `+66.7%` min-to-max); (b) random flow-matching noise triggered false `done > 0.5` on `23–35%` of black frames (`4/5` held-out closed-loop black-frame early stops at steps `30–195`), dropping to `3–16%` with `noise = 0` (on matched TRAIN10 seeds `0..4`, closed-loop black-frame early stops dropped from `3/5` random noise to `1/5` at `noise = 0`). Offline `bow_r = 1.000` reflects the already-active `skill_busy` state dim once a bow starts rather than initial trigger accuracy (`2 TP / 14` in closed loop, `0 FP`).

---

### Grounded 2D-Pointing VLM Policy (Option A — Architecture Design Brief)

Following the Run 4b memorization finding (`+0.909` seen vs. `-0.295` unseen `wz_r`; `+0.867` shuffled prompt), Option A replaces direct continuous flow-matching `(vx, wz)` regression with a **grounded 2D-pointing VLM** that outputs a normalized `0–1000` `bbox_2d` (or `point_2d`) plus an optional follow-up skill slot. A pure-NumPy 4-DOF head FK + IMU-gravity ground-plane ray tracker converts `(u, y2)` into `(distance_m, bearing_rad)` and emits the **unchanged** 24-dim `vla-cmd-v1` chunk into `ActionChunkBuffer`, `SafetySupervisor`, `SimRobotDaemon`, and the existing frozen RL ONNX skills (`walk600.onnx`, `bow.onnx`, and all 9 `SKILL_SLOTS`).

1. **Goal & Change Slicing:**
   - *Slice S2-pointing:* pure-NumPy `pointing.py`, lazy `qwen_grounder.py`, minimal `ResettablePolicy` hook in `eval.py`, `--backend {smolvla,pointing}` CLI flag in `scripts/eval_vla.py` (default `smolvla` untouched), and `tests/test_vla_pointing.py`.
   - *Slice S3 (conditional):* TorchTPU LoRA SFT script (`scripts/train_vla_pointing.py`) using auto-projected `bbox_2d` labels from `ball_v2` `qpos` + black-frame negatives, implemented **only if** zero-shot evaluation falls below the Phase 1 `80%` gate. Live UI wiring remains deferred until `≥ 80%`.

2. **Prior Art & Upstream Alignment:**

| Reference | Approach | Decision & Rationale |
| :--- | :--- | :--- |
| **NaVILA** (legged-robot VLN) | VLM emits discrete spatial commands (*"forward 75 cm"*) into an RL locomotion tracker; co-trained with VQA. | **Adopt** 2-level semantic-to-RL split; **diverge** to `bbox_2d` + ground-plane raycast for smooth 3–10 Hz steering. |
| **Gemini Robotics-ER / PaliGemma / LeLaN** | VLM maps language to `0–1000` 2D points/boxes → local steering controller. | **Adopt** `0–1000` `bbox_2d` grounding interface; `google/paligemma2-3b-mix-224` is gated (`HTTP 401`), so default to ungated Apache 2.0 `Qwen/Qwen3-VL-2B-Instruct`. |
| **Qwen3-VL-2B-Instruct** | `Qwen3VLForConditionalGeneration` (2.1B, Apache 2.0, `patch=16, merge=2` → `32 px` stride), native `0–1000` `bbox_2d` JSON. | **Adopt** canonical grounding prompt per frame; parse `(target_phrase, follow_up_skill)` once per unique prompt so grounding stays in-distribution. |
| **OpenVLA-OFT / SmolVLA / GateFlow / Shortcut Learning** | OpenVLA-OFT shows L1 beats diffusion on unimodal tasks (`97.1%` LIBERO); 2025–2026 papers show unaugmented flow-matching BC memorizes layouts and ignores prompts. | **Diverge** from flow matching for Phase 1 navigation; **preserve** `trainer.py` / `vla-cmd-v1` so π0.5 or OpenVLA-OFT stay drop-in compatible. |

3. **Existing Abstractions Reused:** `contract.py` (`ACTION_DIM`, `STATE_DIM`, `SKILL_SLOTS`, `SKILL_TO_INDEX`, `DEFAULT_CHUNK_SIZE`, `DEFAULT_APPROACH_HEAD_PITCH_RAD = 0.28`, `VlaCommand.for_skill`, `encode_command`), `scene.py` (`DEFAULT_HEAD_CAMERA_FOVY_DEG = 70.0`), `eval.py` (`PolicyFn`, `evaluate_episode`, `run_eval_suite`), and untouched `chunk_buffer.py`, `relay/safety.py`, `relay/sim_daemon.py`.

4. **New Abstractions & Justification:**
   - `PointingServoPolicy` (`src/microduck_tpu/vla/pointing.py`, pure NumPy): adapts any `Grounder` + `CameraExtrinsics` into `PolicyFn` + `ResettablePolicy`. `PrivilegedBallController` consumes world `(x, y, yaw)` whereas a VLM returns image-space `(u, y2)`; separating this into pure NumPy preserves `vla/__init__.py`'s zero-ML-import boundary.
   - `QwenVLGrounder` (`src/microduck_tpu/vla/qwen_grounder.py`, lazy `torch`/`transformers`/`PIL`): implements `Grounder` (`parse_instruction`, `locate`) via `AutoModelForImageTextToText` + `AutoProcessor` at static `32`-divisible resolution (`320×256` or `640×512`) for deterministic TorchTPU cache reuse.

5. **File-Level Change Map:** `src/microduck_tpu/vla/pointing.py` (new), `src/microduck_tpu/vla/qwen_grounder.py` (new), `src/microduck_tpu/vla/eval.py` (`ResettablePolicy` protocol + reset call), `scripts/eval_vla.py` (`--backend {smolvla,pointing}` and pointing flags), `tests/test_vla_pointing.py` (new), and `docs/vla_architecture_spec.md` (this brief + measured results).

6. **Lifecycle, Boundary & Resource Checklist:**
   - *Zero-touch default:* `--backend smolvla` runs unchanged; `vla/__init__.py` never imports `qwen_grounder` or `torch`.
   - *Fail-fast startup:* validate `fovy_deg ∈ (10, 170)`, `cam_height_m > 0`, `stop_radius_m > 0`, `chunk_size ≥ 1`, `close_confirm_hits ≥ 1`, `vlm_width`/`vlm_height` positive multiples of `32`; require `--checkpoint` for `smolvla` and `--model-id` for `pointing`.
   - *Edge states:* degenerate gravity (`‖g‖ < 0.5`), upward/horizon ray (`ray_z ≥ -0.02`), malformed/inverted/NaN boxes, and absent detections all emit safe stop `(0, 0, 0, done=0)`; single noisy close frames do not latch arrival (`close_confirm_hits = 2`, `stop_radius_m = 0.28 m` — slightly above the `0.268 m` floor-cutoff at `head_pitch = 0.28 rad`); close-range chin-slip (`last_dist ≤ 0.40 m` and `last_v_bot ≥ 0.80`) latches arrival when the target exits the bottom edge; unknown skills normalize to `None`; after arrival latches, `locate` is skipped while waiting on `skill_busy` (`True → False`) or a bounded `max_skill_wait_chunks` guard (if the skill ONNX is absent).
   - *Resource budget:* measured walking `cam_z = 0.2206 ± 0.0029 m`, `cam_x = 0.0889 m`, 4-DOF head FK parity `1.11e-16` vs. MuJoCo, ground-plane inversion error `-0.002 ± 0.016 m` / `-0.1 ± 0.7°` (`-0.002 ± 0.064 m` / `±1.5°` with `±15/1000` box jitter). `Qwen3-VL-2B-Instruct` (`bf16` ≈ `4.2 GB`) fits cleanly on 1 TPU v7x core (`80` visual tokens at `320×256`, `320` at `640×512`); instruction parsing is cached per unique prompt string; servo allocates one `(H, 24)` float32 array per replan.

7. **Falsifiable Test Plan:** Pure-NumPy unit tests (`tests/test_vla_pointing.py`) covering JSON parsing, FK/ray geometry, left/right sign, black-frame safe stop, 2-hit arrival hysteresis, chin-slip latch, `skill_busy` bow lifecycle, `reset()`, and fail-fast bounds; gated MuJoCo FK parity test (`< 1e-6`); 20-episode local noisy-oracle (`±15/1000`) closed-loop verification (`≥ 90%` arrival, `0/5` black frame, `0` falls); full sibling `pytest`; and TPU v7x 50-episode + 20-counterfactual + 5-black-frame closed-loop evaluation (`≥ 80%` arrival, `≥ 75%` swap, `0%` falls, `0/5` black frame).

---

## Verification, Rollout & Phase Gates

| Phase | Target Scope | Proposed Quantitative Gate *(Unmeasured Targets)* | Safety & Hygiene Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0** *(~1 day)* | S0 probes + S1 contracts | Confirmed TPU container library compatibility, verified `head_camera` image geometry, measured Warp FPS, and passing S1 unit tests. | Zero changes to existing default paths; all sibling safety tests green. |
| **Phase 1** *(~1–2 wks)* | Visual target approach + bow (2–3 colored balls, randomized floor/light) | ≥ 80% arrival within 0.30 m across 50 held-out scenes; ≥ 75% success on prompt-swap counterfactuals (identical scene, swapped color); ≤ 1e-3 loss parity (CPU vs. TPU eager). | 0% falls; 0% safety-supervisor bypasses; 100% watchdog-halt on simulated server drop; black-frame negative control rejected. |
| **Phase 2** *(~3–6 wks)* | Multi-skill sim (`kick_left`, `ground_pick`, obstacles, diverse 3D props) | Single co-trained multi-task VLA; ≥ 70% success on each new skill; < 5 pp regression on Phase 1 eval suite. | Mode-aware ToF verified; 0 servo-housing floor contacts; all RL teachers pass existing 70-geom Skill Factory filter. |
| **Phase 3** *(hardware-gated)* | Physical Microduck + gamepad teleop + DAgger + optional world model | Verified real-world task execution after teleop + DAgger fine-tuning; round-trip VLA latency measured and within chunk TTL budget. | Fail-closed physical REC LED verified; privacy & data-retention review completed; mat-protected trials with latching E-STOP. |

---

## Open Questions & Risks

1. **Container dependency alignment *(resolved in Phase 0)*:** Confirmed `torch-tpu:0.3.0-rc1` (Python 3.14.10, PyTorch 2.14.0+cpu, preinstalled `transformers 5.16.1` for Option A; `lerobot 0.7.1` pins `transformers>=5.22.0,<5.23.0` and installs cleanly with `uv pip --constraint`).
2. **Spawn visibility vs. active search:** Phase 1 spawns targets inside the initial `head_camera` FOV (e.g., 0.5–1.3 m ahead, ±28° yaw) because a single-frame VLA lacks episodic memory. Out-of-view search is deferred to Phase 2 (via frame history, memory tokens, or a Gemini-triggered `owl-look` scan).
3. **ToF vs. floor-ball distance *(resolved in Phase 0; updated)*:** At `head_pitch=0`, the central ToF slice (`rows 1..6`) misses a 70 mm floor ball; at `head_pitch=0.28 rad`, `mj_ray(..., geomgroup=None)` hits `contype=0` balls (`434 mm` at `0.50 m` dist vs `560 mm` without), so `collect_vla_rollouts.py` now pre-allocates prop geoms on worker bodies to keep ToF parity with `eval.py`.
4. **Sim-to-real visual gap:** MuJoCo Warp's default single-hit raycaster uses Lambertian shading without full global illumination. Bridging to a real living room will require Phase 3 real-robot gamepad teleop, optional 3DGS room scans, and/or TPU world-model relighting.
5. **Model capacity ceiling:** If SmolVLA (~450M) saturates once 5+ household skills are co-trained, migrate to π0.5 (~3.3B) or larger Qwen-VL / Gemini Robotics-ER models using the identical LeRobot v3 dataset and `Grounder` / `vla-cmd-v1` contract.

---

## Appendix: Technical Reference

<details>
<summary><strong>A1. Action Schema (<code>vla-cmd-v1</code>, 24 dims → padded to 32)</strong></summary>

| Slice | Field | Units / Range | Phase 1 Active | Safety / Supervisor Mapping |
| :--- | :--- | :--- | :--- | :--- |
| `[0:3]` | `twist` (`vx, vy, wz`) | m/s, rad/s | Yes | Clamped to `SafetyLimits` (`[-0.25, 0.30]`, `±0.20`, `±0.90`); slew-limited; deadband-snapped |
| `[3:7]` | `head_pose` (`neck_p, head_p, head_y, head_r`) | rad delta from `HOME` | Yes | Clamped to `head_limits` (`head_y` up to `±2.96 rad`); rate-limited `2.5 rad/s` |
| `[7:13]` | `body_pose` (6-DoF) | rad / m (reserved) | No (`0.0`) | Clamped to `SafetyLimits.body_limits` (default `((0, 0),)*6`), slew-limited, zeroed on watchdog/stop/non-standing; gated behind `apply_body_pose=False` in `ActionChunkBuffer` |
| `[13]` | `mouth` | rad (`[-0.087, 0.524]`) | No (closed) | Clipped to `[MOUTH_CLOSED, MOUTH_OPEN]`; ignored when `mouth="robot"` |
| `[14]` | `done` | `[0, 1]` | Yes | `>= 0.7` for 2 consecutive chunks zeroes velocity (regardless of `enable_deadband_snap`) & emits `done_confirmed` |
| `[15:24]` | `skill_onehot` (9 slots) | `[0, 1]` | Yes | `0:walk, 1:stand, 2:sitstand, 3:ground_pick, 4:kick_left, 5:kick_right, 6:roulade, 7:greeting-bow, 8:custom` |

</details>

<details>
<summary><strong>A2. State Schema (<code>vla-state-v1</code>, 32 dims)</strong></summary>

| Slice | Field | Units | Source |
| :--- | :--- | :--- | :--- |
| `[0:3]` | `gyro` | rad/s | `SensorFrame.gyro` |
| `[3:6]` | `gravity` | unit vector | `SensorFrame.gravity` |
| `[6:21]` | `joint_pos_rel_home` (15 joints) | rad | `SensorFrame.positions - HOME_POSE` |
| `[21:24]` | `prev_cmd_twist` | m/s, rad/s | Last applied `SafeCommand.twist` |
| `[24:28]` | `prev_cmd_head_pose` | rad | Last applied `SafeCommand.head_pose` |
| `[28]` | `prev_cmd_mouth` | rad | Last applied `SafeCommand.mouth_cmd` |
| `[29]` | `active_skill_idx_norm` | `[0, 1]` | `slot_idx / 8.0` |
| `[30]` | `tof_min_m` | m (clipped `[0, 4.0]`) | `TofObstacleGuard` valid central corridor min |
| `[31]` | `skill_busy` | `{0.0, 1.0}` | `SkillMutex.is_busy` |

</details>

<details>
<summary><strong>A3. LeRobot v3.0 Feature Map & Metadata</strong></summary>

```python
FEATURES_V1 = {
    "observation.images.head": {
        "dtype": "image",  # default embedded JPEG struct (or "video" for MP4)
        "shape": [256, 320, 3],  # recorded in meta/info.json
        "names": ["height", "width", "channel"],
    },
    "observation.state": {"dtype": "float32", "shape": [32]},
    "action": {"dtype": "float32", "shape": [24]},
}
```

Top-level keys in `meta/info.json`: `schema_version` (`"microduck-vla-v1"`), `fps` (`10`), `total_episodes`, `total_frames`, `total_tasks`, `chunks_size` (`1000`), `features`, plus nested `"provenance"`: `producer` (`"mujoco_warp_replay"` | `"mujoco_cpu_replay"` | `"real_teleop"` | `"world_model_aug"`), `physics_backend`, `camera_fovy_deg` (and optional `extra_meta` such as `render_wall_s`, `render_fps`).

</details>

<details>
<summary><strong>A4. Fail-Fast Compatibility Matrix</strong></summary>

| Combination | Behavior | Where Enforced |
| :--- | :--- | :--- |
| `EnvConfig(impl="warp")` | Raises `ValueError` | `src/microduck_tpu/config.py` (existing) |
| Constructing `WarpReplayRenderer` without CUDA / Warp | Raises `RuntimeError` with install hint | `WarpReplayRenderer.__init__` (`render_warp.py`) |
| `train_vla.py` dataset format | Requires `dtype="image"` (embedded JPEG via `pyarrow` + `PIL`); does not import `flash_attn` or `torchcodec` | `LeRobotImageChunkDataset.__init__` (`trainer.py`) |
| `chunk.ttl_s > max_ttl_s` | Always raises `ValueError` | `ActionChunkBuffer.push()` |
| `chunk.seq <= latest_seq` or non-finite values | Dropped + warning logged + counter incremented; watchdog NOT fed | `ActionChunkBuffer.push()` / `eval.py` |
| Skill trigger while `posture != "standing"` or `SkillMutex.is_busy` | Rejected by `SkillMutex.start()`; `apply_to_supervisor` holds zero twist & returns `triggered_skill=None` | `SafetySupervisor.request_skill()` / `chunk_buffer.py` |
| `schema_version` or `expected_fps` mismatch on checkpoint/archive load | Raises `ValueError` | `load_smolvla_checkpoint()` (`trainer.py`), `EpisodeArchive.load()` (`collector.py`) |
| Unknown skill name at encode/command build | Raises `ValueError` (`decode_command` slices fixed 9-slot `arr[15:24]`) | `VlaCommand.for_skill()` / `encode_state()` (`contract.py`) |

</details>

<details>
<summary><strong>A5. Minimal Dependency Extras & Key Runtime Commands (Templates)</strong></summary>

```toml
# Added to pyproject.toml [project.optional-dependencies]
vla = [
    "lerobot>=0.4.0",
    "av>=13.0",
    "pyarrow>=17.0",
    "safetensors>=0.4",
    "pillow>=10.0",
    "peft>=0.14.0",
]
render-warp = [
    "mujoco>=3.10.0",
    "mujoco-warp>=4.1.0",
    "warp-lang>=1.20.0",
]
```

```bash
# 1. Stage base weights once to Cloud Storage (public repo placeholders)
hf download lerobot/smolvla_base --local-dir ./smolvla_base
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --local-dir ./smolvlm2
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir ./qwen3_vl_2b
gcloud storage cp -r ./smolvla_base ./smolvlm2 ./qwen3_vl_2b gs://<bucket>/models/

# 2. Collect physics-only qpos rollouts (CPU MuJoCo, with paired counterfactuals)
python3 scripts/collect_vla_rollouts.py \
  --walk-onnx ./walk/policy.onnx --bow-onnx ./bow/policy.onnx \
  --num-episodes 600 --dist-min 0.50 --dist-max 1.25 --yaw-deg 28.0 \
  --min-sep 0.25 --bow-prob 0.25 --paired-counterfactuals \
  --workers 24 --out ./runs/vla_raw/ball_v2

# 3. Kinematic replay rendering on isolated Spot GPU node (MuJoCo Warp)
python3 scripts/render_vla_dataset.py \
  --backend warp --nworld 64 --width 320 --height 256 --fps 10 \
  --image-dtype image --jpeg-quality 92 \
  --in ./runs/vla_raw/ball_v2 --out ./ball_v2_warp

# 4. Fine-tune SmolVLA on Cloud TPU v7x (8-core TorchTPU DDP)
export JAX_PLATFORMS=cpu
export TORCH_TPU_TOPOLOGY="2,2,1,2"
export TORCH_TPU_DEVICES_PER_HOST=8
eval "$(python3 -m torch.tpu.distributed | sed 's/^/export /')"
torchrun --nproc_per_node=8 scripts/train_vla.py \
  --device tpu --pretrained ./models/smolvla_base \
  --vlm-local-dir ./models/smolvlm2 --dataset ./ball_v2_warp \
  --out-dir ./ckpt --gcs-upload-dir gs://<bucket>/vla/runs/smolvla_ball_v3 \
  --chunk-size 15 --image-height 256 --image-width 320 \
  --batch-size 16 --max-steps 10000 --warmup-steps 300 --lr 2e-4 \
  --weighted-active-loss --state-keep-dims 29,31 --save-every 5000

# 5. Evaluate Option A (grounded pointing) or SmolVLA (stepped-sim CPU MuJoCo)
python3 scripts/eval_vla.py \
  --backend pointing --model-id ./models/qwen3_vl_2b --device tpu \
  --vlm-width 640 --vlm-height 512 --stop-radius 0.28 \
  --walk-onnx ./walk/policy.onnx --bow-onnx ./bow/policy.onnx \
  --num-episodes 50 --counterfactuals 20 --black-frames 5 --bow-prob 0.25 \
  --out-json ./eval_pointing.json
```

</details>
