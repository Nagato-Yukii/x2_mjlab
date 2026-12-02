"""DreamWaQ On-Policy Runner compatible with mjlab's RslRlVecEnvWrapper."""

from __future__ import annotations

import copy
import os
import statistics
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

from .actor_critic_dwaq import ActorCriticDWAQ
from .dwaq_ppo import DWAQPPO


class _OnnxDwaqPolicy(nn.Module):
  """ONNX-exportable wrapper combining obs normalization + deterministic CENet + Actor."""

  def __init__(self, policy: ActorCriticDWAQ):
    super().__init__()
    self.obs_normalizer = policy.obs_normalizer
    self.obs_normalization = policy.obs_normalization
    self.history_len = policy.history_len
    self.obs_dim = policy.obs_dim
    self.cenet_in_dim = policy.cenet_in_dim
    self.encoder = policy.encoder
    self.encode_mean_vel = policy.encode_mean_vel
    self.encode_mean_latent = policy.encode_mean_latent
    self.actor = policy.actor

  def forward(self, obs: torch.Tensor, obs_hist: torch.Tensor) -> torch.Tensor:
    norm_obs = self.obs_normalizer(obs)
    if self.obs_normalization:
      b = obs_hist.shape[0]
      norm_hist = self.obs_normalizer(
        obs_hist.view(b, self.history_len, self.obs_dim)
      ).reshape(b, self.cenet_in_dim)
    else:
      norm_hist = obs_hist
    hidden = self.encoder(norm_hist)
    code = torch.cat(
      (self.encode_mean_vel(hidden), self.encode_mean_latent(hidden)), dim=-1
    )
    return self.actor(torch.cat((code, norm_obs), dim=-1))


class DWAQOnPolicyRunner:
  """On-policy runner for DreamWaQ training and inference in mjlab."""

  def __init__(
    self,
    env: RslRlVecEnvWrapper,
    train_cfg: dict[str, Any],
    log_dir: str | None = None,
    device: str = "cpu",
  ):
    self.cfg = train_cfg
    self.alg_cfg = train_cfg["algorithm"]
    self.actor_cfg = train_cfg.get("actor", {})
    self.critic_cfg = train_cfg.get("critic", {})
    self.device = device
    self.env = env

    # Inspect observation dimensions from TensorDict
    obs_td = self.env.get_observations()
    num_obs = int(obs_td["actor"].shape[-1])
    num_critic_obs = int(obs_td["critic"].shape[-1])
    cenet_in_dim = int(obs_td["obs_hist"].shape[-1])
    cenet_out_dim = int(self.cfg.get("cenet_out_dim", 19))
    self.beta = float(self.cfg.get("vae_beta", 0.05))
    cenet_lr = float(self.cfg.get("cenet_learning_rate", 1e-3))

    actor_hidden = tuple(self.actor_cfg.get("hidden_dims", (512, 256, 128)))
    critic_hidden = tuple(self.critic_cfg.get("hidden_dims", (512, 256, 128)))
    activation = str(self.actor_cfg.get("activation", "elu"))
    obs_normalization = bool(self.actor_cfg.get("obs_normalization", True))
    dist_cfg = self.actor_cfg.get("distribution_cfg") or {}
    init_noise_std = float(dist_cfg.get("init_std", 0.8))

    policy = ActorCriticDWAQ(
      num_actor_obs=num_obs + cenet_out_dim,
      num_critic_obs=num_critic_obs,
      num_actions=self.env.num_actions,
      cenet_in_dim=cenet_in_dim,
      cenet_out_dim=cenet_out_dim,
      obs_dim=num_obs,
      actor_hidden_dims=actor_hidden,
      critic_hidden_dims=critic_hidden,
      activation=activation,
      init_noise_std=init_noise_std,
      obs_normalization=obs_normalization,
    ).to(self.device)

    alg_keys = (
      "num_learning_epochs",
      "num_mini_batches",
      "clip_param",
      "gamma",
      "lam",
      "value_loss_coef",
      "entropy_coef",
      "learning_rate",
      "max_grad_norm",
      "use_clipped_value_loss",
      "schedule",
      "desired_kl",
    )
    filtered_alg_cfg = {k: self.alg_cfg[k] for k in alg_keys if k in self.alg_cfg}

    self.alg = DWAQPPO(
      policy=policy,
      device=self.device,
      obs_dim=num_obs,
      cenet_learning_rate=cenet_lr,
      **filtered_alg_cfg,
    )

    self.num_steps_per_env = int(self.cfg["num_steps_per_env"])
    self.save_interval = int(self.cfg["save_interval"])

    self.alg.init_storage(
      num_envs=self.env.num_envs,
      num_transitions_per_env=self.num_steps_per_env,
      actor_obs_shape=[num_obs],
      critic_obs_shape=[num_critic_obs],
      obs_hist_shape=[cenet_in_dim],
      action_shape=[self.env.num_actions],
    )

    self.log_dir = log_dir
    self.writer: SummaryWriter | None = None
    self.tot_timesteps = 0
    self.tot_time = 0.0
    self.current_learning_iteration = 0
    self.git_status_repos: list[str] = []

  def add_git_repo_to_log(self, repo_file_path: str) -> None:
    self.git_status_repos.append(repo_file_path)

  def learn(
    self, num_learning_iterations: int, init_at_random_ep_len: bool = False
  ) -> None:
    if self.log_dir is not None and self.writer is None:
      os.makedirs(self.log_dir, exist_ok=True)
      self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=int(self.env.max_episode_length)
      )

    obs_td = self.env.get_observations()
    obs = obs_td["actor"].to(self.device)
    critic_obs = obs_td["critic"].to(self.device)
    obs_hist = obs_td["obs_hist"].to(self.device)

    self.alg.train_mode()

    ep_infos: list[dict[str, Any]] = []
    rewbuffer: deque[float] = deque(maxlen=100)
    lenbuffer: deque[float] = deque(maxlen=100)
    cur_reward_sum = torch.zeros(
      self.env.num_envs, dtype=torch.float, device=self.device
    )
    cur_episode_length = torch.zeros(
      self.env.num_envs, dtype=torch.float, device=self.device
    )

    start_iter = self.current_learning_iteration
    tot_iter = start_iter + num_learning_iterations

    for it in range(start_iter, tot_iter):
      start = time.time()
      with torch.inference_mode():
        for _ in range(self.num_steps_per_env):
          actions = self.alg.act(obs, critic_obs, obs_hist)
          obs_td, rewards, dones, extras = self.env.step(actions.to(self.env.device))

          obs = obs_td["actor"].to(self.device)
          critic_obs = obs_td["critic"].to(self.device)
          obs_hist = obs_td["obs_hist"].to(self.device)
          rewards = rewards.to(self.device)
          dones = dones.to(self.device)

          self.alg.process_env_step(rewards, dones, extras)

          if self.log_dir is not None:
            if "episode" in extras:
              ep_infos.append(extras["episode"])
            elif "log" in extras:
              ep_infos.append(extras["log"])
            cur_reward_sum += rewards
            cur_episode_length += 1
            new_ids = (dones > 0).nonzero(as_tuple=False)
            rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
            lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
            cur_reward_sum[new_ids] = 0
            cur_episode_length[new_ids] = 0

        stop = time.time()
        collection_time = stop - start
        start = stop
        self.alg.compute_returns(critic_obs)

      loss_dict = self.alg.update(beta=self.beta)
      stop = time.time()
      learn_time = stop - start
      self.current_learning_iteration = it

      if self.log_dir is not None:
        self._log(
          it=it,
          tot_iter=tot_iter,
          collection_time=collection_time,
          learn_time=learn_time,
          loss_dict=loss_dict,
          ep_infos=ep_infos,
          rewbuffer=rewbuffer,
          lenbuffer=lenbuffer,
        )
        if it % self.save_interval == 0:
          self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
      ep_infos.clear()

    if self.log_dir is not None:
      self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

  def _log(
    self,
    it: int,
    tot_iter: int,
    collection_time: float,
    learn_time: float,
    loss_dict: dict[str, float],
    ep_infos: list[dict[str, Any]],
    rewbuffer: deque[float],
    lenbuffer: deque[float],
  ) -> None:
    iteration_size = self.num_steps_per_env * self.env.num_envs
    self.tot_timesteps += iteration_size
    self.tot_time += collection_time + learn_time
    fps = int(iteration_size / max(collection_time + learn_time, 1e-6))

    if self.writer is not None:
      for key, val in loss_dict.items():
        self.writer.add_scalar(f"Loss/{key}", val, it)
      self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, it)
      self.writer.add_scalar("Policy/mean_noise_std", self.alg.policy.std.mean().item(), it)
      self.writer.add_scalar("Perf/total_fps", fps, it)
      if len(rewbuffer) > 0:
        self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), it)
        self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
      if ep_infos:
        for key in ep_infos[0]:
          vals = []
          for ep_info in ep_infos:
            if key not in ep_info:
              continue
            v = ep_info[key]
            if not isinstance(v, torch.Tensor):
              v = torch.tensor([v], device=self.device)
            elif len(v.shape) == 0:
              v = v.unsqueeze(0)
            vals.append(v.float().to(self.device))
          if vals:
            mean_val = torch.mean(torch.cat(vals)).item()
            tag = key if "/" in key else f"Episode/{key}"
            self.writer.add_scalar(tag, mean_val, it)

    mean_rew = f"{statistics.mean(rewbuffer):.2f}" if len(rewbuffer) > 0 else "N/A"
    mean_len = f"{statistics.mean(lenbuffer):.1f}" if len(lenbuffer) > 0 else "N/A"
    print(
      f"[DWAQ] iter {it}/{tot_iter} | fps: {fps} | "
      f"rew: {mean_rew} | len: {mean_len} | "
      f"std: {self.alg.policy.std.mean().item():.2f} | "
      f"vf: {loss_dict['value_function']:.4f} | "
      f"surr: {loss_dict['surrogate']:.4f} | "
      f"ae: {loss_dict['autoencoder']:.4f} "
      f"(vel: {loss_dict['vel_mse']:.4f}, recon: {loss_dict['recon_mse']:.4f}, kl: {loss_dict['kl_div']:.3f})"
    )

  def save(self, path: str, infos: dict | None = None) -> None:
    saved_dict = {
      "model_state_dict": self.alg.policy.state_dict(),
      "optimizer_state_dict": self.alg.optimizer.state_dict(),
      "cenet_optimizer_state_dict": self.alg.cenet_optimizer.state_dict(),
      "iter": self.current_learning_iteration,
      "infos": infos,
    }
    torch.save(saved_dict, path)
    # Export ONNX alongside checkpoint
    try:
      policy_dir = str(Path(path).parent)
      filename = "policy.onnx"
      self.export_policy_to_onnx(policy_dir, filename)
      onnx_path = os.path.join(policy_dir, filename)
      metadata = get_base_metadata(self.env.unwrapped, "local")
      attach_metadata_to_onnx(onnx_path, metadata)
    except Exception as exc:
      print(f"[WARN] DWAQ ONNX export skipped: {exc}")

  def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx") -> None:
    os.makedirs(path, exist_ok=True)
    saved_dist = self.alg.policy.distribution
    self.alg.policy.distribution = None
    try:
      policy_copy = copy.deepcopy(self.alg.policy).to("cpu").eval()
    finally:
      self.alg.policy.distribution = saved_dist
    wrapper = _OnnxDwaqPolicy(policy_copy).to("cpu").eval()
    dummy_obs = torch.zeros(1, self.alg.policy.obs_dim)
    dummy_hist = torch.zeros(1, self.alg.policy.cenet_in_dim)
    torch.onnx.export(
      wrapper,
      (dummy_obs, dummy_hist),
      os.path.join(path, filename),
      input_names=["obs", "obs_hist"],
      output_names=["actions"],
      opset_version=18,
    )

  def load(
    self,
    path: str,
    load_optimizer: bool = True,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict | None:
    del load_cfg
    loaded_dict = torch.load(
      path, map_location=map_location or self.device, weights_only=False
    )
    self.alg.policy.load_state_dict(loaded_dict["model_state_dict"], strict=strict)
    if load_optimizer and "optimizer_state_dict" in loaded_dict:
      self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
    if load_optimizer and "cenet_optimizer_state_dict" in loaded_dict:
      self.alg.cenet_optimizer.load_state_dict(loaded_dict["cenet_optimizer_state_dict"])
    self.current_learning_iteration = int(loaded_dict.get("iter", 0))
    return loaded_dict.get("infos")

  def get_inference_policy(self, device: str | None = None):
    self.alg.test_mode()
    target_device = device or self.device
    self.alg.policy.to(target_device)

    def _policy(obs: TensorDict) -> torch.Tensor:
      actor_obs = obs["actor"].to(target_device)
      obs_hist = obs["obs_hist"].to(target_device)
      with torch.inference_mode():
        return self.alg.policy.act_inference(actor_obs, obs_hist)

    return _policy
