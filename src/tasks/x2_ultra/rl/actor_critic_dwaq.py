"""Actor-Critic with DreamWaQ (β-VAE) Context Encoder.

Ported from G1DWAQ_Lab (TienKung-Lab/rsl_rl/rsl_rl/modules/actor_critic_DWAQ.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal


def get_activation(act_name: str) -> nn.Module:
  act_map: dict[str, nn.Module] = {
    "elu": nn.ELU(),
    "selu": nn.SELU(),
    "relu": nn.ReLU(),
    "crelu": nn.CELU(),
    "lrelu": nn.LeakyReLU(),
    "tanh": nn.Tanh(),
    "sigmoid": nn.Sigmoid(),
  }
  if act_name not in act_map:
    raise ValueError(f"Unsupported activation: {act_name}")
  return act_map[act_name]


class ActorCriticDWAQ(nn.Module):
  """Actor-Critic with DreamWaQ β-VAE context encoder.

  - Encoder: obs_history [B, H * obs_dim] -> (mean_vel(3), logvar_vel(3), mean_z(K), logvar_z(K))
  - Decoder: [vel(3), z(K)] -> reconstructed obs [B, obs_dim]
  - Actor:   [vel(3), z(K), obs_t] -> action distribution [B, num_actions]
  - Critic:  privileged_obs -> value [B, 1]
  """

  is_recurrent = False

  def __init__(
    self,
    num_actor_obs: int,
    num_critic_obs: int,
    num_actions: int,
    cenet_in_dim: int,
    cenet_out_dim: int,
    obs_dim: int,
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128),
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128),
    activation: str = "elu",
    init_noise_std: float = 1.0,
  ):
    super().__init__()
    self.obs_dim = obs_dim
    self.cenet_in_dim = cenet_in_dim
    self.cenet_out_dim = cenet_out_dim
    self.activation = get_activation(activation)

    # Actor MLP
    actor_layers: list[nn.Module] = []
    in_dim = num_actor_obs
    for h in actor_hidden_dims:
      actor_layers.append(nn.Linear(in_dim, h))
      actor_layers.append(get_activation(activation))
      in_dim = h
    actor_layers.append(nn.Linear(in_dim, num_actions))
    self.actor = nn.Sequential(*actor_layers)

    # Critic MLP
    critic_layers: list[nn.Module] = []
    in_dim = num_critic_obs
    for h in critic_hidden_dims:
      critic_layers.append(nn.Linear(in_dim, h))
      critic_layers.append(get_activation(activation))
      in_dim = h
    critic_layers.append(nn.Linear(in_dim, 1))
    self.critic = nn.Sequential(*critic_layers)

    # Context Encoder (β-VAE)
    self.encoder = nn.Sequential(
      nn.Linear(cenet_in_dim, 128),
      get_activation(activation),
      nn.Linear(128, 64),
      get_activation(activation),
    )
    latent_dim = cenet_out_dim - 3
    self.encode_mean_latent = nn.Linear(64, latent_dim)
    self.encode_logvar_latent = nn.Linear(64, latent_dim)
    self.encode_mean_vel = nn.Linear(64, 3)
    self.encode_logvar_vel = nn.Linear(64, 3)

    # Decoder
    self.decoder = nn.Sequential(
      nn.Linear(cenet_out_dim, 64),
      get_activation(activation),
      nn.Linear(64, 128),
      get_activation(activation),
      nn.Linear(128, self.obs_dim),
    )

    self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
    self.distribution: Normal | None = None
    Normal.set_default_validate_args = False

  def reset(self, dones=None):
    pass

  @staticmethod
  def reparameterise(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    logvar = torch.clamp(logvar, min=-10.0, max=10.0)
    std = torch.exp(0.5 * logvar)
    return mean + std * torch.randn_like(std)

  def cenet_forward(self, obs_history: torch.Tensor):
    hidden = self.encoder(obs_history)
    mean_latent = self.encode_mean_latent(hidden)
    logvar_latent = self.encode_logvar_latent(hidden)
    mean_vel = self.encode_mean_vel(hidden)
    logvar_vel = self.encode_logvar_vel(hidden)
    code_latent = self.reparameterise(mean_latent, logvar_latent)
    code_vel = self.reparameterise(mean_vel, logvar_vel)
    code = torch.cat((code_vel, code_latent), dim=-1)
    decode = self.decoder(code)
    return code, code_vel, decode, mean_vel, logvar_vel, mean_latent, logvar_latent

  def cenet_encode_deterministic(self, obs_history: torch.Tensor) -> torch.Tensor:
    hidden = self.encoder(obs_history)
    mean_vel = self.encode_mean_vel(hidden)
    mean_latent = self.encode_mean_latent(hidden)
    return torch.cat((mean_vel, mean_latent), dim=-1)

  @property
  def action_mean(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.entropy().sum(dim=-1)

  def update_distribution(self, actor_input: torch.Tensor) -> None:
    mean = self.actor(actor_input)
    mean = torch.nan_to_num(mean, nan=0.0, posinf=1e6, neginf=-1e6)
    std_param = torch.clamp(self.std, min=1e-6, max=1e3)
    std = std_param.unsqueeze(0).expand_as(mean)
    self.distribution = Normal(mean, std)

  def act(self, observations: torch.Tensor, obs_history: torch.Tensor, **kwargs) -> torch.Tensor:
    code, _, _, _, _, _, _ = self.cenet_forward(obs_history)
    actor_input = torch.cat((code, observations), dim=-1)
    self.update_distribution(actor_input)
    assert self.distribution is not None
    return self.distribution.sample()

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(self, observations: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
    code = self.cenet_encode_deterministic(obs_history)
    actor_input = torch.cat((code, observations), dim=-1)
    return self.actor(actor_input)

  def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
    return self.critic(critic_observations)
