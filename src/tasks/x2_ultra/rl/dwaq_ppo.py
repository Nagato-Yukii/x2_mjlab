"""DreamWaQ PPO algorithm with decoupled PPO & β-VAE optimizers.

Fixes diagnosed from 30k baseline run:
  1. Per-sample mean KL divergence (instead of full-batch sum) + beta=0.05
     to prevent posterior collapse of the 16D latent variable z.
  2. Separate optimizers for PPO (actor+critic+std) and CENet (encoder+decoder)
     so VAE gradients never drown out PPO gradients or collapse adaptive LR.
  3. Built-in running obs normalization + std clamping to [0.05, 1.0].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from .actor_critic_dwaq import ActorCriticDWAQ
from .rollout_storage_dwaq import RolloutStorageDWAQ


class DWAQPPO:
  """PPO extended with decoupled DreamWaQ β-VAE context encoder."""

  def __init__(
    self,
    policy: ActorCriticDWAQ,
    num_learning_epochs: int = 5,
    num_mini_batches: int = 4,
    clip_param: float = 0.2,
    gamma: float = 0.99,
    lam: float = 0.95,
    value_loss_coef: float = 1.0,
    entropy_coef: float = 0.01,
    learning_rate: float = 1e-3,
    cenet_learning_rate: float = 1e-3,
    max_grad_norm: float = 1.0,
    use_clipped_value_loss: bool = True,
    schedule: str = "adaptive",
    desired_kl: float = 0.01,
    device: str = "cpu",
    obs_dim: int = 106,
    vel_slice: tuple[int, int] | None = None,
  ):
    self.device = device
    self.obs_dim = obs_dim
    self.vel_slice = vel_slice or (obs_dim, obs_dim + 3)

    self.desired_kl = desired_kl
    self.schedule = schedule
    self.learning_rate = learning_rate
    self.cenet_learning_rate = cenet_learning_rate

    self.policy = policy.to(self.device)
    self.storage: RolloutStorageDWAQ | None = None
    self.optimizer = optim.Adam(self.policy.ppo_parameters(), lr=learning_rate)
    self.cenet_optimizer = optim.Adam(
      self.policy.cenet_parameters(), lr=cenet_learning_rate
    )
    self.transition = RolloutStorageDWAQ.Transition()

    self.clip_param = clip_param
    self.num_learning_epochs = num_learning_epochs
    self.num_mini_batches = num_mini_batches
    self.value_loss_coef = value_loss_coef
    self.entropy_coef = entropy_coef
    self.gamma = gamma
    self.lam = lam
    self.max_grad_norm = max_grad_norm
    self.use_clipped_value_loss = use_clipped_value_loss

  def init_storage(
    self,
    num_envs: int,
    num_transitions_per_env: int,
    actor_obs_shape: list[int],
    critic_obs_shape: list[int],
    obs_hist_shape: list[int],
    action_shape: list[int],
  ) -> None:
    self.storage = RolloutStorageDWAQ(
      num_envs,
      num_transitions_per_env,
      actor_obs_shape,
      critic_obs_shape,
      obs_hist_shape,
      action_shape,
      self.device,
    )

  def test_mode(self) -> None:
    self.policy.eval()

  def train_mode(self) -> None:
    self.policy.train()

  def act(
    self,
    obs: torch.Tensor,
    critic_obs: torch.Tensor,
    obs_history: torch.Tensor,
  ) -> torch.Tensor:
    self.policy.update_normalizers(obs, critic_obs)
    self.transition.actions = self.policy.act(obs, obs_history, detach_code=True).detach()
    self.transition.values = self.policy.evaluate(critic_obs).detach()
    self.transition.actions_log_prob = self.policy.get_actions_log_prob(
      self.transition.actions
    ).detach()
    self.transition.action_mean = self.policy.action_mean.detach()
    self.transition.action_sigma = self.policy.action_std.detach()

    self.transition.observations = obs.clone()
    self.transition.observation_history = obs_history.clone()
    self.transition.critic_observations = critic_obs.clone()
    return self.transition.actions

  def process_env_step(
    self,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    infos: dict,
  ) -> None:
    assert self.storage is not None
    self.transition.rewards = rewards.clone()
    self.transition.dones = dones.clone()

    if "time_outs" in infos:
      self.transition.rewards += self.gamma * torch.squeeze(
        self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
      )

    self.storage.add_transitions(self.transition)
    self.transition.clear()
    self.policy.reset(dones)

  def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
    assert self.storage is not None
    last_values = self.policy.evaluate(last_critic_obs).detach()
    self.storage.compute_returns(last_values, self.gamma, self.lam)

  def update(self, beta: float = 0.05) -> dict[str, float]:
    assert self.storage is not None
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_autoenc_loss = 0.0
    mean_vel_loss = 0.0
    mean_recon_loss = 0.0
    mean_kl_loss = 0.0

    generator = self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    )
    vel_start, vel_end = self.vel_slice

    for (
      obs_batch,
      critic_obs_batch,
      obs_hist_batch,
      actions_batch,
      target_values_batch,
      advantages_batch,
      returns_batch,
      old_actions_log_prob_batch,
      old_mu_batch,
      old_sigma_batch,
    ) in generator:
      # ------------------------------------------------------------------
      # 1. Decoupled β-VAE Context Encoder update
      # ------------------------------------------------------------------
      (
        _code,
        code_vel,
        decode,
        _mean_vel,
        _logvar_vel,
        mean_latent,
        logvar_latent,
      ) = self.policy.cenet_forward(obs_hist_batch)

      vel_target = critic_obs_batch[:, vel_start:vel_end].detach()
      decode_target = self.policy.normalize_obs(obs_batch[:, : self.obs_dim]).detach()

      vel_loss = nn.MSELoss()(code_vel, vel_target)
      recon_loss = nn.MSELoss()(decode, decode_target)
      # Per-sample mean KL divergence (sum over latent dims, mean over batch)
      logvar_clamped = torch.clamp(logvar_latent, min=-10.0, max=2.0)
      kl_div = torch.mean(
        -0.5 * torch.sum(1.0 + logvar_clamped - mean_latent.pow(2) - logvar_clamped.exp(), dim=-1)
      )
      autoenc_loss = vel_loss + recon_loss + beta * kl_div

      self.cenet_optimizer.zero_grad()
      autoenc_loss.backward()
      nn.utils.clip_grad_norm_(self.policy.cenet_parameters(), self.max_grad_norm)
      self.cenet_optimizer.step()

      # ------------------------------------------------------------------
      # 2. PPO Actor-Critic update (detached latent code)
      # ------------------------------------------------------------------
      self.policy.act(obs_batch, obs_hist_batch, detach_code=True)
      actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
      value_batch = self.policy.evaluate(critic_obs_batch)
      mu_batch = self.policy.action_mean
      sigma_batch = self.policy.action_std
      entropy_batch = self.policy.entropy

      # Adaptive learning rate based on PPO KL divergence
      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = torch.sum(
            torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
            + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
            / (2.0 * torch.square(sigma_batch))
            - 0.5,
            dim=-1,
          )
          kl_mean = torch.mean(kl)
          if kl_mean > self.desired_kl * 2.0:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
          elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(
        actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
      )
      surrogate = -torch.squeeze(advantages_batch) * ratio
      surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = target_values_batch + (
          value_batch - target_values_batch
        ).clamp(-self.clip_param, self.clip_param)
        value_losses = (value_batch - returns_batch).pow(2)
        value_losses_clipped = (value_clipped - returns_batch).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (returns_batch - value_batch).pow(2).mean()

      ppo_loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy_batch.mean()
      )

      self.optimizer.zero_grad()
      ppo_loss.backward()
      nn.utils.clip_grad_norm_(self.policy.ppo_parameters(), self.max_grad_norm)
      self.optimizer.step()

      # Keep learned std bounded so exploration noise cannot explode
      with torch.no_grad():
        self.policy.std.clamp_(self.policy.min_noise_std, self.policy.max_noise_std)

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_autoenc_loss += autoenc_loss.item()
      mean_vel_loss += vel_loss.item()
      mean_recon_loss += recon_loss.item()
      mean_kl_loss += kl_div.item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_autoenc_loss /= num_updates
    mean_vel_loss /= num_updates
    mean_recon_loss /= num_updates
    mean_kl_loss /= num_updates
    self.storage.clear()

    return {
      "value_function": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "autoencoder": mean_autoenc_loss,
      "vel_mse": mean_vel_loss,
      "recon_mse": mean_recon_loss,
      "kl_div": mean_kl_loss,
    }
