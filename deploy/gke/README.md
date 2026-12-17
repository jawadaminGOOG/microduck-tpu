# GKE TPU Deployment Templates

All templates under `deploy/gke/` are intentionally parameterized so no cluster names, namespaces, or GCS bucket paths are tracked in git:

- `jobset.template.yaml` — System-1 RL training (`MJX` + `TorchTPU`).
- `vla_train_jobset.template.yaml` — System-2 SmolVLA fine-tuning on TPU v7x (`2x2x1`, `TorchTPU`, zero CUDA).
- `warp_render_job.template.yaml` — Isolated Spot GPU kinematic replay rendering with MuJoCo Warp.
- `vla_serve_v6e.template.yaml` — Shared internal TPU v6e (`1x1`, `vllm-torchtpu`) VLA inference service (`Qwen3-VL-2B-Instruct`).
- `live_ui.template.yaml` — Shared CPU-only Microduck Live UI behind GKE Gateway + IAP, wired to the shared v6e service and Vertex AI Gemini via Workload Identity. See `SHARED_DEMO_GUIDE.md` for architecture, Cloud Run per-visitor isolation, and scale-to-zero notes.

## Local Setup

1. Copy your private environment values into a git-ignored `deploy/local.env` file:
   - `KUBE_CONTEXT`, `NAMESPACE`, `LOCAL_QUEUE`, `PRIORITY_CLASS`
   - `TORCHTPU_IMAGE` (e.g. `us-docker.pkg.dev/ml-oss-artifacts-published/torch-tpu-public-release-container/torch-tpu:0.3.0-rc1`)
   - `GCS_CACHE_ROOT` (must have GCS write IAM before enabling `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`)
2. Keep the `emptyDir: {medium: Memory}` mount at `/dev/shm`: both TorchTPU's Tier-2 cache and `tpu_dist` process-group store write to `/dev/shm`, which can overflow GKE's default 64 MiB limit.
3. For 8-core DDP (`2x2x1` TPU v7x), launch from the parent shell after:
   ```bash
   export JAX_PLATFORMS=cpu
   export TORCH_TPU_TOPOLOGY="2,2,1,2"
   eval "$(python3 -m torch.tpu.distributed | sed 's/^/export /')"
   ```
4. Never use `kubectl delete --force --grace-period=0` on TPU pods; wait for `0` pods before resubmitting.
