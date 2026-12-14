# microduck-on-tpu

TPU-native reinforcement learning (Hybrid **TorchTPU + MJX** fused rollout scan) and policy export pipeline for the Pollen Robotics **Microduck** bipedal robot.

## Architecture Overview

- **Physics (CPU-traced MJX):** Pins `noahfarr/microdux@c486b89` (`impl="jax"`) and traces `reset_op` + a fused 24-step `rollout_op` once to StableHLO via `torch.tpu.pallas.jax_op` with `JAX_PLATFORMS=cpu`.
- **RL Training (Native TorchTPU):** Runs asymmetric PPO, observation normalization (unclipped `(x - mean) / (std + 1e-2)` with Chan's parallel Welford DDP sync), GCS checkpointing, and ONNX export natively in PyTorch on Cloud TPU.
- **Export & Validation:** Emits static `[1, obs_dim] -> [1, action_dim]` ONNX models (`"obs"` / `"actions"`, opset 17, `ir_version=8`) with explicit `Sub`/`Div` normalizer nodes and schema-2 Hugging Face policy manifests.

## Licensing & Attribution

- Code in this repository is licensed under **Apache 2.0** (see [LICENSE](LICENSE)).
- Upstream Microduck 3D mesh files (`.stl`, when fetched from `pollen-robotics/microduck_rl` for production models) are licensed by Pollen Robotics under **CC BY-NC-SA 4.0** (NonCommercial-ShareAlike); no `.stl` meshes are vendored in this repository.
- Pinned upstream references:
  - [`noahfarr/microdux`](https://github.com/noahfarr/microdux) (`c486b89`)
  - [`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl) (`5cb94ac`)
  - [`google-pytorch/torch_tpu`](https://github.com/google-pytorch/torch_tpu) (`0.3.0`)
