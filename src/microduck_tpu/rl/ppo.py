"""Compiled TorchTPU asymmetric PPO learner with 1-core and 8-core DDP support."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from microduck_tpu.bridge.fused_rollout import RolloutBatch
from microduck_tpu.config import PPOConfig
from microduck_tpu.rl.gae import compute_gae, update_adaptive_kl_lr
from microduck_tpu.rl.networks import ActorCritic
from microduck_tpu.rl.normalizer import RunningNormalizer


@dataclass(frozen=True)
class PPOMetrics:
    """Per-iteration summary metrics returned on CPU for logging."""

    loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_frac: float
    grad_norm: float
    learning_rate: float
    mean_reward: float
    done_fraction: float
    truncation_fraction: float
    epoch0_kl: float


def _is_distributed(ddp_group: dist.ProcessGroup | None) -> bool:
    return ddp_group is not None or (dist.is_available() and dist.is_initialized())


def _world_size(ddp_group: dist.ProcessGroup | None) -> int:
    if not _is_distributed(ddp_group):
        return 1
    return int(dist.get_world_size(group=ddp_group))


def _use_avg_allreduce(ddp_group: dist.ProcessGroup | None) -> bool:
    if not _is_distributed(ddp_group):
        return False
    backend = dist.get_backend(ddp_group)
    # gloo on CPU lacks ReduceOp.AVG in some PyTorch builds; tpu_dist/nccl support AVG natively.
    return backend != "gloo"


class PPOTrainer:
    """Asymmetric Actor-Critic PPO learner compiled for TorchTPU (and eager on CPU)."""

    def __init__(
        self,
        model: ActorCritic,
        obs_norm: RunningNormalizer,
        priv_norm: RunningNormalizer,
        ppo_cfg: PPOConfig,
        *,
        device: torch.device,
        ddp_group: dist.ProcessGroup | None = None,
        compile_ppo: bool | None = None,
        seed: int = 0,
    ) -> None:
        self.model = model.to(device)
        self.obs_norm = obs_norm.to(device)
        self.priv_norm = priv_norm.to(device)
        self.ppo_cfg = ppo_cfg
        self.device = torch.device(device)
        self.ddp_group = ddp_group
        self.world_size = _world_size(ddp_group)
        self.use_avg_reduce = _use_avg_allreduce(ddp_group)
        self.compile_ppo = (self.device.type == "tpu") if compile_ppo is None else bool(compile_ppo)

        self._perm_gen = torch.Generator(device="cpu")
        self._perm_gen.manual_seed(int(seed))

        self.current_lr = float(ppo_cfg.learning_rate)
        if self.device.type != "cpu":
            # 0-D device lr tensor mutated in place via .fill_(new_lr) with zero recompilation.
            self.lr_tensor: torch.Tensor | None = torch.tensor(
                self.current_lr, dtype=torch.float32, device=self.device
            )
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.lr_tensor,
                weight_decay=ppo_cfg.weight_decay,
                capturable=True,
            )
        else:
            # PyTorch excludes CPU from capturable=True optimizers.
            self.lr_tensor = None
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.current_lr,
                weight_decay=ppo_cfg.weight_decay,
                capturable=False,
            )

        self._params = list(self.model.parameters())
        self._compiled_gae = self._build_gae_fn()
        self._compiled_minibatch_step = self._build_minibatch_fn()

    def set_learning_rate(self, new_lr: float) -> None:
        self.current_lr = float(new_lr)
        if self.lr_tensor is not None:
            self.lr_tensor.fill_(self.current_lr)
        else:
            for group in self.optimizer.param_groups:
                group["lr"] = self.current_lr

    @torch.no_grad()
    def sync_initial_state(self, src_rank: int = 0) -> None:
        """Broadcast model parameters and normalizer buffers from src_rank so all ranks match."""
        if not _is_distributed(self.ddp_group):
            return
        for param in self.model.parameters():
            dist.broadcast(param.data, src=src_rank, group=self.ddp_group)
        for buf in self.obs_norm.buffers():
            dist.broadcast(buf.data, src=src_rank, group=self.ddp_group)
        for buf in self.priv_norm.buffers():
            dist.broadcast(buf.data, src=src_rank, group=self.ddp_group)

    def _build_gae_fn(self):
        cfg = self.ppo_cfg
        critic = self.model.critic

        def _eval_and_gae(
            priv_obs: torch.Tensor,
            term_priv_obs: torch.Tensor,
            final_priv_obs: torch.Tensor,
            rewards: torch.Tensor,
            dones: torch.Tensor,
            truncations: torch.Tensor,
            priv_mean: torch.Tensor,
            priv_std: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            values = critic(priv_obs, priv_mean, priv_std)
            terminal_values = critic(term_priv_obs, priv_mean, priv_std)
            final_value = critic(final_priv_obs, priv_mean, priv_std)
            advantages, returns = compute_gae(
                rewards=rewards,
                values=values,
                dones=dones,
                truncations=truncations,
                terminal_values=terminal_values,
                final_value=final_value,
                gamma=cfg.discounting,
                gae_lambda=cfg.gae_lambda,
            )
            return values, advantages, returns

        if self.compile_ppo and self.device.type == "tpu":
            return torch.compile(_eval_and_gae, backend="tpu", fullgraph=True, dynamic=False)
        return _eval_and_gae

    def _build_minibatch_fn(self):
        cfg = self.ppo_cfg
        model = self.model
        params = self._params
        world_size = self.world_size
        ddp_group = self.ddp_group
        use_avg = self.use_avg_reduce
        eps = float(cfg.clipping_epsilon)
        v_coef = float(cfg.value_loss_coef)
        use_clipped_v = bool(cfg.use_clipped_value_loss)
        ent_coef = float(cfg.entropy_cost)
        max_gn = float(cfg.max_grad_norm)

        def _mb_step(
            mb_obs: torch.Tensor,
            mb_priv: torch.Tensor,
            mb_actions: torch.Tensor,
            mb_old_logp: torch.Tensor,
            mb_old_values: torch.Tensor,
            mb_advantages: torch.Tensor,
            mb_returns: torch.Tensor,
            obs_mean: torch.Tensor,
            obs_std: torch.Tensor,
            priv_mean: torch.Tensor,
            priv_std: torch.Tensor,
        ) -> tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            new_logp, entropy, _ = model.actor.evaluate_actions(
                mb_obs, mb_actions, obs_mean, obs_std
            )
            new_values = model.critic(mb_priv, priv_mean, priv_std)

            log_ratio = new_logp - mb_old_logp
            ratio = torch.exp(log_ratio)
            surr1 = mb_advantages * ratio
            surr2 = mb_advantages * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
            policy_loss = -torch.minimum(surr1, surr2).mean()

            # Exact non-negative Schulman KL estimator: 0.0 when new_logp == old_logp.
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_frac = ((ratio - 1.0).abs() > eps).to(torch.float32).mean()

            v_unclipped = (new_values - mb_returns) ** 2
            if use_clipped_v:
                v_clipped_pred = mb_old_values + torch.clamp(
                    new_values - mb_old_values, -eps, eps
                )
                v_clipped = (v_clipped_pred - mb_returns) ** 2
                value_loss = 0.5 * torch.maximum(v_unclipped, v_clipped).mean()
            else:
                value_loss = 0.5 * v_unclipped.mean()

            entropy_mean = entropy.mean()
            total_loss = policy_loss + v_coef * value_loss - ent_coef * entropy_mean
            total_loss.backward()

            # Explicit DDP gradient averaging + global L2 norm clipping in-graph.
            if world_size > 1:
                for p in params:
                    if p.grad is not None:
                        if use_avg:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=ddp_group)
                        else:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ddp_group)
                            p.grad.mul_(1.0 / float(world_size))

            sq_norm = torch.zeros((), dtype=torch.float32, device=total_loss.device)
            for p in params:
                if p.grad is not None:
                    sq_norm = sq_norm + (p.grad * p.grad).sum()
            grad_norm = torch.sqrt(sq_norm + 1e-12)
            clip_coef = torch.clamp(max_gn / (grad_norm + 1e-6), max=1.0)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(clip_coef)

            return (
                total_loss.detach(),
                policy_loss.detach(),
                value_loss.detach(),
                entropy_mean.detach(),
                approx_kl.detach(),
                clip_frac.detach(),
                grad_norm.detach(),
            )

        if self.compile_ppo and self.device.type == "tpu":
            fn = _mb_step
            if world_size > 1:
                # Inner @spmd_safe, outer @torch.compile(fullgraph=True) per TorchTPU spec.
                fn = torch.tpu.distributed.spmd_safe(fn)
            return torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
        return _mb_step

    @torch.no_grad()
    def _normalize_advantages(self, advantages: torch.Tensor) -> torch.Tensor:
        flat = advantages.reshape(-1)
        if self.world_size > 1:
            local_n = torch.tensor(float(flat.numel()), dtype=torch.float32, device=flat.device)
            local_sum = flat.sum()
            total_n = local_n.clone()
            total_sum = local_sum.clone()
            dist.all_reduce(total_n, op=dist.ReduceOp.SUM, group=self.ddp_group)
            dist.all_reduce(total_sum, op=dist.ReduceOp.SUM, group=self.ddp_group)
            mean = total_sum / torch.clamp(total_n, min=1.0)
            local_sq = ((flat - mean) ** 2).sum()
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=self.ddp_group)
            std = torch.sqrt(torch.clamp(local_sq / torch.clamp(total_n, min=1.0), min=0.0) + 1e-8)
        else:
            mean = flat.mean()
            std = torch.sqrt(((flat - mean) ** 2).mean() + 1e-8)
        return (advantages - mean) / std

    def update(
        self,
        batch: RolloutBatch,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        *,
        update_normalizers: bool = True,
    ) -> PPOMetrics:
        """Run one full PPO update (GAE, epochs x minibatches, adaptive-KL LR, post-epoch norm update).

        Args:
            batch: Stacked (T, N, ...) trajectory batch produced under frozen (obs_mean, obs_std).
            obs_mean: Frozen actor observation mean used during rollout.
            obs_std: Frozen actor observation std used during rollout.
            update_normalizers: If True (default), update obs_norm and priv_norm AFTER all PPO epochs
                so epoch-0 rollout/learner ratios equal 1.0.
        """
        priv_mean, priv_std = self.priv_norm.frozen_stats()

        with torch.no_grad():
            old_values, raw_advantages, returns = self._compiled_gae(
                batch.priv_obs,
                batch.terminal_priv_obs,
                batch.final_priv_obs,
                batch.rewards,
                batch.dones,
                batch.truncations,
                priv_mean,
                priv_std,
            )
            advantages = self._normalize_advantages(raw_advantages)

        num_steps, num_envs = batch.rewards.shape
        total_batch = int(num_steps * num_envs)
        num_mb = int(self.ppo_cfg.num_minibatches)
        if total_batch % num_mb != 0:
            raise ValueError(
                f"Flattened rollout batch size ({total_batch} = {num_steps}*{num_envs}) "
                f"must be divisible by num_minibatches ({num_mb})."
            )
        mb_size = total_batch // num_mb

        flat_obs = batch.obs.reshape(total_batch, -1).contiguous()
        flat_priv = batch.priv_obs.reshape(total_batch, -1).contiguous()
        flat_actions = batch.actions.reshape(total_batch, -1).contiguous()
        flat_old_logp = batch.log_probs.reshape(total_batch).contiguous()
        flat_old_values = old_values.reshape(total_batch).contiguous()
        flat_adv = advantages.reshape(total_batch).contiguous()
        flat_ret = returns.reshape(total_batch).contiguous()

        acc_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_ploss = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_vloss = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_ent = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_kl = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_clip = torch.zeros((), dtype=torch.float32, device=self.device)
        acc_gn = torch.zeros((), dtype=torch.float32, device=self.device)
        epoch0_kl_tensor = torch.zeros((), dtype=torch.float32, device=self.device)

        total_updates = self.ppo_cfg.updates_per_batch * num_mb

        for epoch in range(self.ppo_cfg.updates_per_batch):
            perm_cpu = torch.randperm(total_batch, generator=self._perm_gen, dtype=torch.int64)
            perm = perm_cpu.to(self.device)
            epoch_kl = torch.zeros((), dtype=torch.float32, device=self.device)

            for mb in range(num_mb):
                mb_idx = perm[mb * mb_size : (mb + 1) * mb_size]
                self.optimizer.zero_grad(set_to_none=True)
                loss, ploss, vloss, ent, kl, clip_f, gn = self._compiled_minibatch_step(
                    flat_obs[mb_idx],
                    flat_priv[mb_idx],
                    flat_actions[mb_idx],
                    flat_old_logp[mb_idx],
                    flat_old_values[mb_idx],
                    flat_adv[mb_idx],
                    flat_ret[mb_idx],
                    obs_mean,
                    obs_std,
                    priv_mean,
                    priv_std,
                )
                # Optimizer runs outside fullgraph=True with capturable=True on TPU.
                self.optimizer.step()

                acc_loss = acc_loss + loss
                acc_ploss = acc_ploss + ploss
                acc_vloss = acc_vloss + vloss
                acc_ent = acc_ent + ent
                acc_kl = acc_kl + kl
                acc_clip = acc_clip + clip_f
                acc_gn = acc_gn + gn
                epoch_kl = epoch_kl + kl
                if epoch == 0 and mb == 0:
                    epoch0_kl_tensor = kl

            # Adaptive-KL learning rate update once per epoch (all-reduced across DDP ranks).
            epoch_kl_mean = epoch_kl / float(num_mb)
            if self.world_size > 1:
                if self.use_avg_reduce:
                    dist.all_reduce(epoch_kl_mean, op=dist.ReduceOp.AVG, group=self.ddp_group)
                else:
                    dist.all_reduce(epoch_kl_mean, op=dist.ReduceOp.SUM, group=self.ddp_group)
                    epoch_kl_mean.mul_(1.0 / float(self.world_size))
            epoch_kl_val = float(epoch_kl_mean.cpu().item())
            new_lr = update_adaptive_kl_lr(
                self.current_lr,
                epoch_kl_val,
                desired_kl=self.ppo_cfg.desired_kl,
                min_lr=self.ppo_cfg.min_learning_rate,
                max_lr=self.ppo_cfg.max_learning_rate,
            )
            if new_lr != self.current_lr:
                self.set_learning_rate(new_lr)

        # Post-epoch observation normalizer updates (Chan parallel Welford across DDP ranks).
        if update_normalizers:
            self.obs_norm.update(batch.obs, ddp_group=self.ddp_group)
            self.priv_norm.update(batch.priv_obs, ddp_group=self.ddp_group)

        with torch.no_grad():
            metrics_vec = torch.stack(
                [
                    acc_loss / float(total_updates),
                    acc_ploss / float(total_updates),
                    acc_vloss / float(total_updates),
                    acc_ent / float(total_updates),
                    acc_kl / float(total_updates),
                    acc_clip / float(total_updates),
                    acc_gn / float(total_updates),
                    batch.rewards.mean(),
                    batch.dones.mean(),
                    batch.truncations.mean(),
                    epoch0_kl_tensor,
                ]
            )
            if self.world_size > 1:
                if self.use_avg_reduce:
                    dist.all_reduce(metrics_vec, op=dist.ReduceOp.AVG, group=self.ddp_group)
                else:
                    dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM, group=self.ddp_group)
                    metrics_vec.mul_(1.0 / float(self.world_size))
            vals = metrics_vec.cpu().tolist()

        return PPOMetrics(
            loss=vals[0],
            policy_loss=vals[1],
            value_loss=vals[2],
            entropy=vals[3],
            approx_kl=vals[4],
            clip_frac=vals[5],
            grad_norm=vals[6],
            learning_rate=self.current_lr,
            mean_reward=vals[7],
            done_fraction=vals[8],
            truncation_fraction=vals[9],
            epoch0_kl=vals[10],
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
            "priv_norm": self.priv_norm.state_dict(),
            "learning_rate": self.current_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.obs_norm.load_state_dict(state["obs_norm"])
        self.priv_norm.load_state_dict(state["priv_norm"])
        self.optimizer.load_state_dict(state["optimizer"])
        # Move optimizer state tensors to active device and restore 0-D TPU lr_tensor cleanly.
        for opt_state in self.optimizer.state.values():
            for k, v in list(opt_state.items()):
                if isinstance(v, torch.Tensor):
                    opt_state[k] = v.to(self.device)
        restored_lr = float(state["learning_rate"])
        if self.lr_tensor is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr_tensor
        self.set_learning_rate(restored_lr)

    def warm_start_actor_from_state_dict(
        self,
        state: dict[str, Any],
        *,
        reset_noise_std: float | None = None,
    ) -> None:
        """Warm-start actor MLP weights and ``obs_norm`` while keeping critic/optimizer fresh.

        Useful when fine-tuning a dynamic locomotion skill (e.g., upright running)
        from a converged walking checkpoint: the actor starts upright and stepping,
        while a fresh critic, fresh Adam state, and reset exploration std adapt
        cleanly to the new reward scale.
        """
        if not isinstance(state, dict):
            raise TypeError(f"Expected trainer state dict, got {type(state).__name__}.")
        model_state = state.get("model")
        obs_norm_state = state.get("obs_norm")
        if not isinstance(model_state, dict) or not isinstance(obs_norm_state, dict):
            raise TypeError("Checkpoint trainer state must contain 'model' and 'obs_norm' dicts.")

        if isinstance(reset_noise_std, bool):
            raise TypeError(f"reset_noise_std must be a float or None, got bool {reset_noise_std!r}.")
        target_std = (
            float(self.ppo_cfg.init_noise_std)
            if reset_noise_std is None
            else float(reset_noise_std)
        )
        if not math.isfinite(target_std) or target_std < self.model.actor.std_min:
            raise ValueError(
                f"reset_noise_std must be finite and >= {self.model.actor.std_min}, got {target_std!r}."
            )

        prefix = "actor.layers."
        actor_layers_state: dict[str, torch.Tensor] = {
            k[len(prefix) :]: v
            for k, v in model_state.items()
            if isinstance(k, str) and k.startswith(prefix)
        }
        expected_layers = self.model.actor.layers.state_dict()
        if set(actor_layers_state.keys()) != set(expected_layers.keys()):
            raise ValueError(
                "Actor MLP layer keys in warm-start checkpoint do not match target model: "
                f"got {sorted(actor_layers_state.keys())}, expected {sorted(expected_layers.keys())}."
            )
        for k, expected_t in expected_layers.items():
            src_t = actor_layers_state[k]
            if not isinstance(src_t, torch.Tensor) or tuple(src_t.shape) != tuple(expected_t.shape):
                raise ValueError(
                    f"Actor weight shape mismatch for {k!r}: "
                    f"checkpoint={tuple(src_t.shape) if isinstance(src_t, torch.Tensor) else type(src_t).__name__}, "
                    f"expected={tuple(expected_t.shape)}."
                )
            if not bool(torch.isfinite(src_t).all()):
                raise ValueError(f"Non-finite values in warm-start actor weight {k!r}.")

        expected_norm = self.obs_norm.state_dict()
        if set(obs_norm_state.keys()) != set(expected_norm.keys()):
            raise ValueError(
                "obs_norm keys in warm-start checkpoint do not match target normalizer: "
                f"got {sorted(obs_norm_state.keys())}, expected {sorted(expected_norm.keys())}."
            )
        for k, expected_t in expected_norm.items():
            src_t = obs_norm_state[k]
            if not isinstance(src_t, torch.Tensor) or tuple(src_t.shape) != tuple(expected_t.shape):
                raise ValueError(
                    f"obs_norm shape mismatch for {k!r}: "
                    f"checkpoint={tuple(src_t.shape) if isinstance(src_t, torch.Tensor) else type(src_t).__name__}, "
                    f"expected={tuple(expected_t.shape)}."
                )
            if not bool(torch.isfinite(src_t).all()):
                raise ValueError(f"Non-finite values in warm-start obs_norm buffer {k!r}.")

        self.model.actor.layers.load_state_dict(actor_layers_state, strict=True)
        self.obs_norm.load_state_dict(obs_norm_state, strict=True)
        with torch.no_grad():
            self.model.actor.std.fill_(target_std)
