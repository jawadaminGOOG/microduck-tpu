"""PyTorch asymmetric Actor-Critic networks matching microdux/microduck_rl PPO architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

LOG_2PI = math.log(2.0 * math.pi)


def _build_elu_mlp(in_dim: int, hidden_sizes: tuple[int, ...], out_dim: int) -> nn.ModuleList:
    dims = (in_dim, *hidden_sizes, out_dim)
    return nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])


class Actor(nn.Module):
    """ELU MLP actor with per-action linear std vector (shape: (action_dim,))."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        hidden_sizes: tuple[int, ...] = (512, 256, 128),
        init_noise_std: float = 1.0,
        std_min: float = 1e-4,
        obs_norm_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_sizes = tuple(hidden_sizes)
        self.std_min = float(std_min)
        self.obs_norm_eps = float(obs_norm_eps)

        self.layers = _build_elu_mlp(obs_dim, self.hidden_sizes, action_dim)
        self.std = nn.Parameter(torch.full((action_dim,), float(init_noise_std), dtype=torch.float32))

    def mean(
        self,
        obs: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
    ) -> torch.Tensor:
        x = (obs - obs_mean) / (obs_std + self.obs_norm_eps)
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx < num_layers - 1:
                x = torch.nn.functional.elu(x)
        return x

    def clamped_std(self) -> torch.Tensor:
        return torch.clamp(self.std, min=self.std_min)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy, action_mean) for given actions under frozen normalizer stats."""
        mu = self.mean(obs, obs_mean, obs_std)
        std = self.clamped_std()
        var_term = ((actions - mu) / std) ** 2
        log_prob = -0.5 * torch.sum(var_term + 2.0 * torch.log(std) + LOG_2PI, dim=-1)
        entropy = torch.sum(0.5 + 0.5 * LOG_2PI + torch.log(std), dim=-1)
        return log_prob, entropy, mu

    def flat_params(self) -> list[torch.Tensor]:
        """Return flat contiguous parameter list matching bridge.actor_jax parameter order."""
        out: list[torch.Tensor] = []
        for layer in self.layers:
            out.append(layer.weight.detach().contiguous())
            out.append(layer.bias.detach().contiguous())
        out.append(self.std.detach().contiguous())
        return out


class Critic(nn.Module):
    """ELU MLP value network operating on privileged_state."""

    def __init__(
        self,
        priv_dim: int,
        *,
        hidden_sizes: tuple[int, ...] = (512, 256, 128),
        obs_norm_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.hidden_sizes = tuple(hidden_sizes)
        self.obs_norm_eps = float(obs_norm_eps)
        self.layers = _build_elu_mlp(priv_dim, self.hidden_sizes, 1)

    def forward(
        self,
        priv_obs: torch.Tensor,
        priv_mean: torch.Tensor,
        priv_std: torch.Tensor,
    ) -> torch.Tensor:
        x = (priv_obs - priv_mean) / (priv_std + self.obs_norm_eps)
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx < num_layers - 1:
                x = torch.nn.functional.elu(x)
        return x.squeeze(-1)


class ActorCritic(nn.Module):
    """Combined asymmetric Actor-Critic module."""

    def __init__(
        self,
        obs_dim: int,
        priv_dim: int,
        action_dim: int,
        *,
        hidden_sizes: tuple[int, ...] = (512, 256, 128),
        init_noise_std: float = 1.0,
        std_min: float = 1e-4,
        obs_norm_eps: float = 1e-2,
    ) -> None:
        super().__init__()
        self.actor = Actor(
            obs_dim,
            action_dim,
            hidden_sizes=hidden_sizes,
            init_noise_std=init_noise_std,
            std_min=std_min,
            obs_norm_eps=obs_norm_eps,
        )
        self.critic = Critic(
            priv_dim,
            hidden_sizes=hidden_sizes,
            obs_norm_eps=obs_norm_eps,
        )
