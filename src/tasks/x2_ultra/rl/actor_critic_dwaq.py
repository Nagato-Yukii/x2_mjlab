"""Actor-Critic with DreamWaQ (β-VAE) Context Encoder and built-in Obs Normalization.

Improvements over vanilla port:
  - Built-in running EmpiricalNormalization for actor obs (and per-frame obs_hist)
    and critic obs, saved inside state_dict() and exported cleanly to ONNX.
  - Separate parameter group helpers (`ppo_parameters()`, `cenet_parameters()`) so
    PPO and β-VAE can use decoupled optimizers without gradient interference.
  - Detached latent code in `act()` so PPO gradients do not destabilize the VAE.
  - Clamped action std in [0.05, 1.0] to prevent exploration noise blow-up.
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


class RunningObsNormalizer(nn.Module):
  """Online Welford running mean/std normalizer saved as buffers in state_dict."""

  def __init__(self, dim: int, eps: float = 1e-4, clip: float = 10.0):
    super().__init__()
    self.eps = eps
    self.clip = clip
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(eps))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    if not self.training:
      return
    flat = x.reshape(-1, x.shape[-1])
    batch_count = flat.shape[0]
    if batch_count == 0:
      return
    batch_mean = flat.mean(dim=0)
    batch_var = flat.var(dim=0, unbiased=False)
    delta = batch_mean - self.mean
    tot_count = self.count + batch_count
    new_mean = self.mean + delta * (batch_count / tot_count)
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
    self.mean.copy_(new_mean)
    self.var.copy_(torch.clamp(m2 / tot_count, min=self.eps))
    self.count.copy_(tot_count)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    std = torch.sqrt(self.var + self.eps)
    out = (x - self.mean) / std
    return torch.clamp(out, -self.clip, self.clip)


class ActorCriticDWAQ(nn.Module):
  """Actor-Critic with DreamWaQ β-VAE context encoder.

  - Encoder: normalized obs_history [B, H * obs_dim] -> (vel(3), latent(K))
  - Decoder: [vel(3), latent(K)] -> reconstructed normalized obs [B, obs_dim]
  - Actor:   [vel(3), latent(K), norm_obs_t] -> action distribution [B, num_actions]
  - Critic:  normalized privileged_obs -> value [B, 1]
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
    init_noise_std: float = 0.8,
    obs_normalization: bool = True,
    max_noise_std: float = 1.0,
    min_noise_std: float = 0.05,
  ):
    super().__init__()
    self.obs_dim = obs_dim
    self.cenet_in_dim = cenet_in_dim
    self.cenet_out_dim = cenet_out_dim
    self.history_len = cenet_in_dim // obs_dim
    self.obs_normalization = obs_normalization
    self.max_noise_std = max_noise_std
    self.min_noise_std = min_noise_std
    self.activation = get_activation(activation)

    # Built-in observation normalizers
    self.obs_normalizer = (
      RunningObsNormalizer(obs_dim) if obs_normalization else nn.Identity()
    )
    self.critic_normalizer = (
      RunningObsNormalizer(num_critic_obs) if obs_normalization else nn.Identity()
    )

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

    # Decoder (reconstructs normalized single-frame obs)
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

  def ppo_parameters(self):
    yield from self.actor.parameters()
    yield from self.critic.parameters()
    yield self.std

  def cenet_parameters(self):
    yield from self.encoder.parameters()
    yield from self.encode_mean_latent.parameters()
    yield from self.encode_logvar_latent.parameters()
    yield from self.encode_mean_vel.parameters()
    yield from self.encode_logvar_vel.parameters()
    yield from self.decoder.parameters()

  @torch.no_grad()
  def update_normalizers(
    self, obs: torch.Tensor, critic_obs: torch.Tensor
  ) -> None:
    if isinstance(self.obs_normalizer, RunningObsNormalizer):
      self.obs_normalizer.update(obs)
    if isinstance(self.critic_normalizer, RunningObsNormalizer):
      self.critic_normalizer.update(critic_obs)

  def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
    return self.obs_normalizer(obs)

  def normalize_obs_hist(self, obs_hist: torch.Tensor) -> torch.Tensor:
    if not self.obs_normalization:
      return obs_hist
    # Normalize each frame of the flattened history [B, H * obs_dim] consistently
    b = obs_hist.shape[0]
    frames = obs_hist.view(b, self.history_len, self.obs_dim)
    return self.obs_normalizer(frames).reshape(b, self.cenet_in_dim)

  def normalize_critic_obs(self, critic_obs: torch.Tensor) -> torch.Tensor:
    return self.critic_normalizer(critic_obs)

  def reset(self, dones=None):
    pass

  @staticmethod
  def reparameterise(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    logvar = torch.clamp(logvar, min=-10.0, max=2.0)
    std = torch.exp(0.5 * logvar)
    return mean + std * torch.randn_like(std)

  def cenet_forward(self, obs_history: torch.Tensor):
    norm_hist = self.normalize_obs_hist(obs_history)
    hidden = self.encoder(norm_hist)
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
    norm_hist = self.normalize_obs_hist(obs_history)
    hidden = self.encoder(norm_hist)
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
    std_param = torch.clamp(self.std, min=self.min_noise_std, max=self.max_noise_std)
    std = std_param.unsqueeze(0).expand_as(mean)
    self.distribution = Normal(mean, std)

  def act(
    self,
    observations: torch.Tensor,
    obs_history: torch.Tensor,
    detach_code: bool = True,
    **kwargs,
  ) -> torch.Tensor:
    code, _, _, _, _, _, _ = self.cenet_forward(obs_history)
    if detach_code:
      code = code.detach()
    norm_obs = self.normalize_obs(observations)
    actor_input = torch.cat((code, norm_obs), dim=-1)
    self.update_distribution(actor_input)
    assert self.distribution is not None
    return self.distribution.sample()

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.log_prob(actions).sum(dim=-1)

  def act_inference(
    self, observations: torch.Tensor, obs_history: torch.Tensor
  ) -> torch.Tensor:
    code = self.cenet_encode_deterministic(obs_history)
    norm_obs = self.normalize_obs(observations)
    actor_input = torch.cat((code, norm_obs), dim=-1)
    return self.actor(actor_input)

  def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
    norm_critic = self.normalize_critic_obs(critic_observations)
    return self.critic(norm_critic)
