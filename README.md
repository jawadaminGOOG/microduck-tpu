# microduck-on-tpu

This repository trains, validates, and rehearses bipedal locomotion and expressive trick policies for the Pollen Robotics Microduck on Google Cloud TPUs without CUDA GPUs. It pairs a CPU-traced MuJoCo MJX rollout exported once to StableHLO with native PyTorch reinforcement learning, distributed training, checkpointing, and ONNX export through TorchTPU.

Production tasks target the December 2026 Microduck contract: a 65-dimensional observation and 15 actuated joints (including the robot-owned mouth joint for speech lip-sync, model API 3), driven by a mixed five metal-gear and ten plastic-gear BAM M6 servo model sharing one battery. The legacy velocity task remains available for 61-to-14 compatibility (model API 1, unmodified mesh collisions) with stock microdux.

## How It Works

```mermaid
flowchart LR
    A["CPU-Traced MJX Env\n(Primitive Collisions)"] --> B["TorchTPU Fused Rollout\n(24-Step Scan on TPU)"]
    B --> C["Compiled PyTorch PPO\n(1-Core or 8-Core DDP)"]
    C --> D["Static ONNX + Manifest v2\n(65 -> 15, mouth-v1)"]
    D --> E["Full-Mesh CPU MuJoCo Gate\n(Exact BAM M6 + GIF Showcase)"]
    E --> F["Voice Relay & Safety Layer\n(duck-body TCP Twin)"]
```

*Illustrative architecture flow — JAX runs only on the host CPU at trace time, while TorchTPU owns TPU execution and CPU MuJoCo gates every exported policy on unmodified meshes.*

Training replaces the five dense collision meshes in the walking scene with fitted primitive boxes and capsules that preserve body inertia and the exact standing sole height. This avoids expensive mesh-to-mesh contact tests on TPU while keeping full-mesh validation mandatory on CPU before any policy is promoted.

The voice relay keeps cloud reasoning strictly outside the 50 Hz balance loop. A session opens only on a local wake word or button after the recording indicator confirms it is lit, and every tool call passes through a deterministic safety supervisor with velocity clamping, slew-rate limits, an 8x8 time-of-flight obstacle brake, a reverse-motion block during person following, a skill mutex with smooth unwind, a latching local emergency stop, and an independent onboard velocity watchdog.

The trick factory expands the skill bank without executing arbitrary generated code. Candidate tricks follow a strict declarative JSON schema with mandatory negative safety penalties, train in parallel as eight independent single-core processes on one four-chip TPU host, pass a full-mesh all-collisions filter for servo-housing floor impacts and vertical acceleration, and stop at a mandatory human video-review gate before promotion.

See the [Training Progression Gallery](progressions/README.md) for side-by-side early, mid, and final full-mesh MuJoCo progression animations across core locomotion and the expressive skill library.

## Quickstart

Fetch the pinned December 2026 robot descriptions and meshes into the gitignored local cache before running production environments or CPU evaluation:

```bash
python3 scripts/fetch_assets.py
```

Train the production walking policy or the greeting bow on an eight-core TPU v7x host. The final head-yaw curriculum stage (±2.96 rad) opens at 196,608,000 steps (iteration 2,000 at 4,096 global environments and 24-step unrolls), so the walking command below runs to 294,912,000 steps (3,000 iterations) to give the policy 1,000 iterations at full range. Milestone ONNX snapshots are written to a sibling directory beside the export bundle so each bundle holds only one policy file:

```bash
export JAX_PLATFORMS=cpu
export TORCH_TPU_TOPOLOGY="2,2,1,2"
export TORCH_TPU_DEVICES_PER_HOST=8
eval "$(python3 -m torch.tpu.distributed | sed 's/^/export /')"

# Production 65 -> 15 walking policy (milestones -> gs://<bucket>/runs/walk/export_milestones)
torchrun --nproc_per_node=8 scripts/train.py \
  --device tpu --task prod_velocity --collision-mode primitive \
  --num-envs 512 --total-steps 294912000 \
  --checkpoint-dir gs://<bucket>/runs/walk/ckpt \
  --export-dir gs://<bucket>/runs/walk/export --export-every-iters 200

# Production 65 -> 15 perpetual held-pose greeting bow (1.5 s unwind)
torchrun --nproc_per_node=8 scripts/train.py \
  --device tpu --task greeting_bow --collision-mode primitive \
  --num-envs 512 --max-iters 800 \
  --checkpoint-dir gs://<bucket>/runs/bow/ckpt \
  --export-dir gs://<bucket>/runs/bow/export --export-every-iters 100
```

Set up the isolated CPU evaluation environment (no JAX, PyTorch, CUDA, or TPU required) and ensure ffmpeg is installed on your system path for MP4 and two-pass GIF encoding, then validate exported policies on unmodified full-mesh CPU MuJoCo and render the showcase gallery:

```bash
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r requirements-eval.txt
uv pip install --python .venv-eval/bin/python --no-deps -e .

.venv-eval/bin/python scripts/eval_cpu.py \
  --mode hotswap --onnx walk/policy.onnx --bow-onnx bow/policy.onnx \
  --render-gif showcase_out/hotswap.gif --out-json showcase_out/hotswap.json \
  --fail-on-fall

.venv-eval/bin/python scripts/render_showcase.py \
  --out-dir showcase_out --walk-onnx walk/policy.onnx --bow-onnx bow/policy.onnx
```

Rehearse the wake-word-gated voice relay and onboard safety supervisor against the protocol-1 simulated body. This rehearsal uses the offline `ScriptedLiveBackend` and makes no live cloud API calls, nor does it read from a real microphone or camera:

```bash
MUJOCO_GL=egl python3 scripts/run_relay_sim.py \
  --walk-onnx walk/policy.onnx --bow-onnx bow/policy.onnx \
  --render-gif showcase_out/relay_rehearsal.gif
```

Launch the interactive browser voice-control simulation console (full-mesh CPU MuJoCo physics streamed at 50 Hz to Three.js WebGL2, with an opt-in server-side MJPEG fallback). The default `local` backend is a deterministic rule router requiring no API key; pass `--backend gemini` with `--vertexai` or `GEMINI_API_KEY` for turn-based Gemini tool calling. Fetch the cached Three.js modules once before launching:

```bash
python3 scripts/fetch_assets.py --with-threejs

.venv-eval/bin/python scripts/run_live_ui.py \
  --walk-onnx walk/policy.onnx --bow-onnx bow/policy.onnx \
  --port 8765

# From a laptop over SSH (localhost is a secure context for browser mic access):
# ssh -L 8765:127.0.0.1:8765 <remote-host>
```

Verify post-training custom-op parity between the MJX training solver, PyTorch/JAX/ONNX actor outputs, and full-mesh CPU MuJoCo:

```bash
JAX_PLATFORMS=cpu python3 scripts/verify_parity.py \
  --mode bow --onnx bow/policy.onnx --checkpoint bow/ckpt.pt \
  --fail-on-mismatch
```

Run, filter, and review a parallel eight-core trick-factory sweep. The evaluation subcommand accepts a local directory only, so download exported candidates from Cloud Storage before evaluating them:

```bash
python3 scripts/run_trick_factory.py sweep \
  --device tpu --num-candidates 8 --num-cores 8 --num-envs 512 --max-iters 600 \
  --export-root gs://<bucket>/runs/trick_factory

mkdir -p ./candidates
gcloud storage cp -r "gs://<bucket>/runs/trick_factory/*" ./candidates/

MUJOCO_GL=egl python3 scripts/run_trick_factory.py evaluate \
  --candidates-dir ./candidates --out-dir ./review_queue --render

python3 scripts/run_trick_factory.py approve \
  --report ./review_queue/curious-tilt/candidate_report.json \
  --reviewer "<name>" --watched-video

python3 scripts/run_trick_factory.py promote \
  --report ./review_queue/curious-tilt/candidate_report.json \
  --skill-bank ./skill_bank
```

## Hardware-Only Items Deferred Pending a Physical Robot

- Finalizing the home LAN relay host and wiring the physical recording LED GPIO controller.
- Completing the cloud API data-retention and privacy review before live microphone or camera use.
- Mat-protected physical Microduck rollout, real-to-sim calibration, and paired side-by-side simulation-and-real video capture.

## Licensing & Attribution

- Repository source code is licensed under **Apache 2.0** (see [LICENSE](LICENSE)).
- Bundled XL330 and XL330-M288-T metal-gear BAM M6 parameter JSONs are copied verbatim from [Rhoban/bam](https://github.com/Rhoban/bam) (`7aa9bb8c`, Apache 2.0, Copyright Marc Duclusaud & Gregoire Passault).
- Upstream Microduck 3D mesh files (`.stl`) are licensed by Pollen Robotics under **CC BY-NC-SA 4.0** and are **not** vendored here; the asset fetcher downloads them into a gitignored cache at setup.
- Pinned upstream references: [noahfarr/microdux](https://github.com/noahfarr/microdux) (`c486b89`), [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (`5cb94ac`), [Rhoban/bam](https://github.com/Rhoban/bam) (`7aa9bb8c`), and [google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu) (`0.3.0`).
