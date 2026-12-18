# Shared GCP Demo Deployment Guide

Run one shared TPU v6e inference endpoint for your whole team, and attach lightweight CPU-only Microduck Live UI instances behind Identity-Aware Proxy (IAP). Teammates open an HTTPS URL in their browser with zero local MuJoCo, Python, or TPU setup.

## Why split the TPU from the UI

The expensive piece is the `Qwen/Qwen3-VL-2B-Instruct` VLA endpoint on TPU v6e. The web UI is a stateless-API CPU container running MuJoCo at 50 Hz (`~2 vCPU`, `~4 GiB RAM`, `< 5 MB` of ONNX policies). Separating them lets one TPU chip serve many presenters at once while keeping WebSocket frames close to each browser.

```
Browser (HTTPS + WebSocket, WebGL2 3D)
   │
   ▼
Cloud Load Balancer / GKE Gateway + IAP  (HTTPS + Google auth; enables mic PTT)
   │
   ▼
Microduck Live UI pod / Cloud Run        (CPU-only: 50 Hz MuJoCo + SafetySupervisor + ONNX)
   ├──► Vertex AI Gemini                 (via Workload Identity Federation; no static keys)
   └──► microduck-vla-serve:8000         (shared internal ClusterIP on TPU v6e, TorchTPU)
```

## Choosing a concurrency mode

One `Microduck Live` process owns **one** MuJoCo robot stage. Pick the isolation level that matches how you demo:

| Mode | Best for | Setup | Cost profile |
| :--- | :--- | :--- | :--- |
| **Shared stage (1 GKE replica)** | One presenter sharing a screen, or teammates taking turns | `deploy/gke/live_ui.template.yaml` with `replicas: 1` | Lowest — 1 CPU pod + 1 TPU v6e |
| **Per-presenter GKE pods** | 2–5 presenters with separate URLs (`alice.demo...`, `bob.demo...`) | One `Deployment` + `Service` + `HTTPRoute` rule per presenter, all pointing at the same `microduck-vla-serve` `ClusterIP` | Linear in CPU pods; 1 shared TPU v6e |
| **Shared stage (Cloud Run)** | Scale-to-zero HTTPS demo behind native Cloud Run IAP | Deploy `Dockerfile.live-ui` to Cloud Run (gen2) with `--port=8765 --concurrency=80 --max-instances=3 --min-instances=0 --no-cpu-throttling --session-affinity --timeout=3600`, env `MUJOCO_GL=osmesa,LP_NUM_THREADS=1,OMP_NUM_THREADS=1`, read-only GCS FUSE volume mount at `/assets`, and **Direct VPC egress** (`--vpc-egress=private-ranges-only`) pointed at an internal `LoadBalancer` (ILB) Service fronting `microduck-vla-serve` (Direct VPC egress cannot route to GKE `ClusterIP` or `.svc.cluster.local` DNS). Do **not** set `--concurrency=1`: a single browser tab holds `/ws` open alongside concurrent `/api/head_cam.jpg`, `/api/frame.mjpg`, and `/api/mesh/*.bin` requests, which would otherwise spill onto separate instances. | CPU scales to zero when idle; 1 shared TPU v6e |

## Quickstart (GKE Gateway + IAP)

1. **Stage assets on a read-only PVC (or GCS bucket via Cloud Storage FUSE):**
   - `/assets/weights/walk.onnx` and `/assets/weights/greeting_bow.onnx` (remove `--bow-onnx` from `live_ui.template.yaml` if omitting `greeting_bow.onnx`)
   - `/assets/skill_bank/` (approved `schema_version: 2` skill directories)
   - `/assets/mjcf/` (output of `python3 scripts/fetch_assets.py`)
   - `/assets/threejs/` (Three.js `0.170.0` `three.module.min.js` and `OrbitControls.js`)
   - `/assets/fonts/` (`cabin-latin-var.woff2`, passed via `--fonts-dir /assets/fonts`)
   - Keep upstream MJCF/STL meshes (CC BY-NC-SA 4.0) out of public container images and git.

2. **Build and push the UI image** to your private Artifact Registry:
   ```bash
   docker build -f Dockerfile.live-ui -t "${REGION}-docker.pkg.dev/${GCP_PROJECT}/${REPO}/microduck-live-ui:latest" .
   docker push "${REGION}-docker.pkg.dev/${GCP_PROJECT}/${REPO}/microduck-live-ui:latest"
   ```

3. **Grant Workload Identity to the UI service account** for Vertex AI Gemini (`roles/aiplatform.user` on `${GCP_PROJECT}`). Never embed `GEMINI_API_KEY` in a shared image or ConfigMap.

4. **Deploy the shared TPU v6e VLA endpoint:**
   ```bash
   export NAMESPACE=inference
   export VLA_IMAGE=docker.io/vllm/vllm-torchtpu:<pinned-tag>
   export MODEL_ID=Qwen/Qwen3-VL-2B-Instruct
   envsubst < deploy/gke/vla_serve_v6e.template.yaml > deploy/gke/vla_serve_v6e.local.yaml
   kubectl apply -f deploy/gke/vla_serve_v6e.local.yaml
   kubectl -n "${NAMESPACE}" rollout status deploy/microduck-vla-serve
   ```
   Keep the VLA service internal (`ClusterIP` for in-cluster GKE, or an internal `LoadBalancer` for Cloud Run — never a public external `LoadBalancer`). Pair it with a Kubernetes `NetworkPolicy` restricting ingress on port 8000 to the UI namespace and optionally set `VLA_API_KEY` on both server and client.

   *Warmup note:* The first `640×512` image request after a fresh pod start JIT-compiles the vision encoder (~29 s on TPU v6e); subsequent warm calls finish in ~170–200 ms median (comfortably inside the 350 ms watchdog). Send one dummy `640×512` `/v1/chat/completions` request after rollout before handing the URL to a presenter.

5. **Deploy the UI behind IAP:**
   Fill the placeholders in `deploy/gke/live_ui.template.yaml`, render to `live_ui.local.yaml`, and apply. Grant authorized teammates `roles/iap.httpsResourceAccessor` on the backend service. Because the Gateway terminates HTTPS, browser Push-to-Talk microphone capture works automatically without `localhost` tunnels.

## Security and cost hygiene

- **Never expose port 8765 without IAP.** `run_live_ui.py` has no built-in authentication; `--allow-remote` exists only so the container can receive traffic from an authenticating proxy or Gateway.
- **Keep `timeoutSec: 3600` on the backend policy** so WebSocket pose streams stay open during long demos without premature load-balancer resets (the default 30 s timeout drops live sessions).
- **Scale the TPU down between demo days:** `kubectl -n "${NAMESPACE}" scale deploy/microduck-vla-serve --replicas=0` (with GKE node-pool autoscaling `min=0`) eliminates idle TPU cost; scale back to `1` ~5 minutes before a session.
- **Same safety invariants hold in shared hosting:** the 0.35 s velocity watchdog, 8×8 ToF guard, fail-closed REC LED, and local E-STOP remain enforced inside the UI pod's `SafetySupervisor`, independent of Gemini and the remote TPU.
- **Optional admin usage view (`/admin`):** Set `ADMIN_EMAILS=you@example.com`, `TRUST_IAP_HEADERS=true` (only behind IAP/authenticating proxy — never on an unproxied port), and `TELEMETRY_GCS_BUCKET=<private-telemetry-bucket>` (with a 90-day lifecycle rule, separate from the read-only assets bucket). Non-admins never see the Admin tab and receive HTTP `403` on `/admin` and `/api/admin/telemetry`. Raw audio PCM and viewport snapshots are never logged.
- **WAN / IAP heartbeat tolerance:** Pass `--client-heartbeat-timeout-s 5.0` on Cloud Run / remote IAP deployments so brief Wi-Fi jitter or Chrome's 1 s background-tab timer throttle does not prematurely cancel an active VLA approach. WebSocket disconnects and the onboard 0.35 s velocity watchdog still stop motion immediately.
- **OSMesa MJPEG CPU cap on Cloud Run:** Set `LP_NUM_THREADS=1,OMP_NUM_THREADS=1` and `--max-instances=3` (with `--session-affinity`) alongside `MUJOCO_GL=osmesa`. Without capping LLVMpipe threads, a single browser falling back to `/api/frame.mjpg` pushes a 4-vCPU container past Cloud Run's 60% CPU routing threshold and triggers `429 Rate exceeded` under `--max-instances=1`. Orphaned `/api/frame.mjpg` streams also close automatically 10 s after the last WebSocket client disconnects, and the UI pauses the stream while hidden or on `/admin`.
