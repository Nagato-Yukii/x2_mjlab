"""Custom MDP observation, reward, and termination functions for X2Ultra tasks.

Covers:
  - X2Ultra-Walk (ported from X2ULTRA_RL_ISAACLAB velocity_env_cfg.py)
  - X2Ultra-DreamWaQ (ported from G1DWAQ_Lab x2ultra_dwaq_config.py / g1_dwaq_env.py)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


# ===========================================================================
# Observations
# ===========================================================================


def gait_phase_obs(
  env: ManagerBasedRlEnv,
  period: float = 0.8,
  offset: float = 0.5,
  command_name: str = "twist",
) -> torch.Tensor:
  """4D bipedal gait phase: [sin(left), sin(right), cos(left), cos(right)].

  Matches G1DWAQ_Lab / X2UltraDwaqEnvCfg (sin_left, sin_right, cos_left, cos_right).
  Zeroed when the robot is commanded to stand still.
  """
  t = env.episode_length_buf.float() * env.step_dt
  left_phase = (t % period) / period
  right_phase = ((t + offset * period) % period) / period
  phase_l = 2.0 * math.pi * left_phase
  phase_r = 2.0 * math.pi * right_phase
  out = torch.stack(
    [torch.sin(phase_l), torch.sin(phase_r), torch.cos(phase_l), torch.cos(phase_r)],
    dim=-1,
  )
  cmd = env.command_manager.get_command(command_name)
  if cmd is not None:
    cmd_norm = torch.norm(cmd[:, :2], dim=-1) + torch.abs(cmd[:, 2])
    stand_mask = (cmd_norm <= 0.1).unsqueeze(-1)
    out = torch.where(stand_mask, torch.zeros_like(out), out)
  return out


def feet_pos_in_body(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Foot site positions expressed in root body frame, flattened [B, num_sites * 3]."""
  asset: Entity = env.scene[asset_cfg.name]
  site_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]  # [B, N, 3]
  root_pos_w = asset.data.root_link_pos_w[:, None, :]  # [B, 1, 3]
  root_quat_w = asset.data.root_link_quat_w[:, None, :].expand(
    -1, site_pos_w.shape[1], -1
  )
  pos_b = quat_apply_inverse(root_quat_w, site_pos_w - root_pos_w)
  return pos_b.flatten(start_dim=1)


def feet_vel_in_body(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Foot site linear velocities expressed in root body frame, flattened [B, num_sites * 3]."""
  asset: Entity = env.scene[asset_cfg.name]
  site_vel_w = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :]  # [B, N, 3]
  root_quat_w = asset.data.root_link_quat_w[:, None, :].expand(
    -1, site_vel_w.shape[1], -1
  )
  vel_b = quat_apply_inverse(root_quat_w, site_vel_w)
  return vel_b.flatten(start_dim=1)


def root_height(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Root link height relative to environment origin [B, 1]."""
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).unsqueeze(-1)


# ===========================================================================
# Rewards
# ===========================================================================


def is_alive(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Alive reward: 1.0 for every non-terminated environment."""
  return (~env.termination_manager.terminated).float()


def lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize vertical base linear velocity squared."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize roll/pitch angular velocity squared."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_vel_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint velocities squared."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize joint accelerations squared."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def energy(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize mechanical power sum(|tau * dq|)."""
  asset: Entity = env.scene[asset_cfg.name]
  qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  qfrc = asset.data.actuator_force[:, asset_cfg.joint_ids]
  return torch.sum(torch.abs(qvel * qfrc), dim=-1)


def joint_deviation_l1(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """L1 deviation of selected joints from default joint positions."""
  asset: Entity = env.scene[asset_cfg.name]
  angle = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(torch.abs(angle), dim=1)


def base_height_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared error between root height (relative to env origin) and target_height."""
  asset: Entity = env.scene[asset_cfg.name]
  curr_height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.square(curr_height - target_height)


def feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: tuple[float, ...],
  sensor_name: str,
  threshold: float = 0.55,
  command_name: str | None = None,
) -> torch.Tensor:
  """Reward alternating bipedal foot contact synchronized with gait clock.

  Matches X2ULTRA_RL_ISAACLAB's mdp.feet_gait.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  is_contact = sensor.data.found > 0  # [B, 2]

  global_phase = ((env.episode_length_buf.float() * env.step_dt) % period) / period
  phases = [(global_phase + off) % 1.0 for off in offset]
  leg_phase = torch.stack(phases, dim=-1)  # [B, 2]

  reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
  for i in range(len(offset)):
    is_stance = leg_phase[:, i] < threshold
    reward += (~(is_stance ^ is_contact[:, i])).float()

  if command_name is not None:
    cmd = env.command_manager.get_command(command_name)
    if cmd is not None:
      cmd_norm = torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
      reward *= (cmd_norm > 0.1).float()
  return reward


def foot_clearance_reward(
  env: ManagerBasedRlEnv,
  target_height: float,
  std: float,
  tanh_mult: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  height_sensor_name: str | None = None,
) -> torch.Tensor:
  """Exponential foot clearance reward weighted by horizontal foot speed.

  Matches X2ULTRA_RL_ISAACLAB's mdp.foot_clearance_reward.
  """
  asset: Entity = env.scene[asset_cfg.name]
  if height_sensor_name is not None:
    foot_z = env.scene[height_sensor_name].data.heights
  else:
    foot_z = (
      asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
    )
  foot_z_error = torch.square(foot_z - target_height)
  foot_vel_xy = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  foot_vel_tanh = torch.tanh(tanh_mult * foot_vel_xy)
  return torch.exp(-torch.sum(foot_z_error * foot_vel_tanh, dim=1) / std)


def undesired_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 1.0,
) -> torch.Tensor:
  """Count contacts exceeding force threshold on an undesired-contact sensor."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  net_forces = torch.norm(sensor.data.force, dim=-1)  # [B, N]
  return torch.sum((net_forces > threshold).float(), dim=1)


def fly(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 1.0,
) -> torch.Tensor:
  """Penalize both feet being simultaneously airborne (no ground contact)."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  net_forces = torch.norm(sensor.data.force, dim=-1)  # [B, 2]
  in_contact = net_forces > threshold
  return (~torch.any(in_contact, dim=1)).float()


def feet_air_time_positive_biped(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 0.4,
  command_name: str = "twist",
) -> torch.Tensor:
  """Reward single-stance air/contact time up to threshold for bipeds."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  assert sensor.data.current_air_time is not None
  assert sensor.data.current_contact_time is not None
  in_contact = sensor.data.found > 0  # [B, 2]
  single_stance = torch.sum(in_contact.int(), dim=1) == 1
  in_mode_time = torch.where(
    in_contact, sensor.data.current_contact_time, sensor.data.current_air_time
  )
  reward = torch.min(
    torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1
  )[0]
  reward = torch.clamp(reward, max=threshold)
  cmd = env.command_manager.get_command(command_name)
  if cmd is not None:
    cmd_norm = torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    reward *= (cmd_norm > 0.1).float()
  return reward


def feet_force_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 500.0,
  max_reward: float = 400.0,
) -> torch.Tensor:
  """Penalize excessive vertical foot contact force above threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  z_force = torch.abs(sensor.data.force[:, :, 2])
  excess = torch.clamp(z_force - threshold, min=0.0, max=max_reward)
  return torch.sum(excess, dim=1)


def feet_too_near(
  env: ManagerBasedRlEnv,
  threshold: float = 0.2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize feet coming closer than threshold in horizontal XY distance."""
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # [B, 2, 2]
  dist = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
  return torch.clamp(threshold - dist, min=0.0)


def feet_stumble(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize horizontal foot contact forces exceeding 4x vertical contact force."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  forces = sensor.data.force  # [B, 2, 3]
  horiz = torch.norm(forces[:, :, :2], dim=-1)
  vert = torch.abs(forces[:, :, 2])
  return torch.any(horiz > 4.0 * vert, dim=1).float()


def idle_when_commanded(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  cmd_threshold: float = 0.2,
  vel_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize standing still when commanded to move (DreamWaQ anti-idling reward)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  cmd_speed = torch.norm(cmd[:, :2], dim=1)
  actual_speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
  is_commanded = cmd_speed > cmd_threshold
  is_idle = actual_speed < vel_threshold
  return (is_commanded & is_idle).float()


def gait_phase_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  period: float = 0.8,
  offset: float = 0.5,
  stance_threshold: float = 0.55,
  command_name: str = "twist",
) -> torch.Tensor:
  """DreamWaQ bipedal gait phase contact reward (left/right alternating)."""
  return feet_gait(
    env,
    period=period,
    offset=(0.0, offset),
    sensor_name=sensor_name,
    threshold=stance_threshold,
    command_name=command_name,
  )


def feet_swing_height(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  target_height: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  height_sensor_name: str | None = None,
) -> torch.Tensor:
  """Penalize squared height error of swinging (airborne) feet from target_height."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  is_airborne = (sensor.data.found == 0).float()  # [B, 2]
  if height_sensor_name is not None:
    foot_z = env.scene[height_sensor_name].data.heights
  else:
    asset: Entity = env.scene[asset_cfg.name]
    foot_z = (
      asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
    )
  err = torch.square(foot_z - target_height) * is_airborne
  return torch.sum(err, dim=1)


# ===========================================================================
# Terminations
# ===========================================================================


def root_height_below_minimum(
  env: ManagerBasedRlEnv,
  minimum_height: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when root height relative to env origin falls below minimum_height."""
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return height < minimum_height


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 1.0,
) -> torch.Tensor:
  """Terminate when contact force on the given sensor exceeds threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  net_forces = torch.norm(sensor.data.force, dim=-1)
  return torch.any(net_forces > threshold, dim=1)


# ===========================================================================
# Curriculums
# ===========================================================================


def terrain_levels_dwaq(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  up_ratio: float = 0.35,
) -> torch.Tensor:
  """Terrain curriculum that avoids penalizing curved/turning trajectories.

  - Promotes (`move_up`) when the robot travels > `up_ratio * terrain_size` (3.5m on
    10m patch), OR survives the full episode while tracking a turning/moderate command
    without falling.
  - Demotes (`move_down`) when the robot falls early (terminated) or stalls on a
    mostly-straight command (`|wz| < 0.3`).
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )
  cmd_xy_norm = torch.norm(command[env_ids, :2], dim=1)
  cmd_wz_abs = torch.abs(command[env_ids, 2])
  terminated = env.termination_manager.terminated[env_ids]
  survived_full = (~terminated) & (
    env.episode_length_buf[env_ids] >= env.max_episode_length - 1
  )

  # Level up: crossed enough terrain OR survived full episode while moving/turning
  move_up = (distance > terrain_generator.size[0] * up_ratio) | (
    survived_full
    & (
      ((cmd_xy_norm > 0.25) & (distance > 2.0))
      | ((cmd_wz_abs > 0.4) & (distance > 0.8))
    )
  )

  # Level down: fell over early, or stalled on a straight-line command
  stalled_straight = (
    (cmd_wz_abs < 0.3)
    & (cmd_xy_norm > 0.25)
    & (distance < cmd_xy_norm * env.max_episode_length_s * 0.35)
  )
  move_down = (terminated | stalled_straight) & (~move_up)

  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)
  return torch.mean(terrain.terrain_levels.float())
