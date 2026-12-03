"""X2Ultra-DreamWaQ task configuration.

Ported from G1DWAQ_Lab:
  TienKung-Lab/legged_lab/envs/x2ultra/x2ultra_dwaq_config.py
  TienKung-Lab/rsl_rl/rsl_rl/{modules/actor_critic_DWAQ,algorithms/dwaq_ppo,runners/dwaq_on_policy_runner}.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  HfWaveTerrainCfg,
  TerrainEntityCfg,
  TerrainGeneratorCfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

import src.tasks.velocity.mdp as vel_mdp
from src.assets.robots.x2_ultra import (
  FOOT_GEOM_NAMES,
  FOOT_SITE_NAMES,
  X2_ULTRA_DWAQ_ACTION_SCALE,
  get_x2_ultra_robot_cfg,
)
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.x2_ultra import mdp as x2_mdp


@dataclass
class DwaqOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
  """Runner config for DreamWaQ (extends RslRlOnPolicyRunnerCfg with β-VAE params)."""

  cenet_out_dim: int = 19
  """Context encoder output dim: 3 (velocity estimate) + 16 (latent z)."""
  vae_beta: float = 0.05
  """Per-sample KL divergence weight β in β-VAE loss (avoids posterior collapse)."""
  cenet_learning_rate: float = 1.0e-3
  """Independent learning rate for the β-VAE Context Encoder optimizer."""


DWAQ_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(10.0, 10.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  curriculum=True,
  sub_terrains={
    "flat": BoxFlatTerrainCfg(proportion=0.10),
    "pyramid_stairs": BoxPyramidStairsTerrainCfg(
      proportion=0.25,
      border_width=1.0,
      step_height_range=(0.03, 0.16),
      step_width=0.30,
      platform_width=2.5,
      holes=False,
    ),
    "pyramid_stairs_inv": BoxInvertedPyramidStairsTerrainCfg(
      proportion=0.25,
      border_width=1.0,
      step_height_range=(0.03, 0.16),
      step_width=0.30,
      platform_width=2.5,
      holes=False,
    ),
    "hf_pyramid_slope": HfPyramidSlopedTerrainCfg(
      proportion=0.10,
      slope_range=(0.0, 0.40),
      platform_width=2.0,
      inverted=False,
      border_width=0.25,
    ),
    "hf_pyramid_slope_inv": HfPyramidSlopedTerrainCfg(
      proportion=0.10,
      slope_range=(0.0, 0.40),
      platform_width=2.0,
      inverted=True,
      border_width=0.25,
    ),
    "random_rough": HfRandomUniformTerrainCfg(
      proportion=0.10,
      noise_range=(0.02, 0.10),
      noise_step=0.02,
      border_width=0.25,
    ),
    "wave_terrain": HfWaveTerrainCfg(
      proportion=0.10,
      amplitude_range=(0.0, 0.18),
      num_waves=4,
      border_width=0.25,
    ),
  },
)


def _make_dwaq_actor_terms() -> dict[str, ObservationTermCfg]:
  """Single-frame actor proprioceptive observations (106 dims for 31-DoF X2Ultra)."""
  return {
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      scale=0.2,
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "velocity_commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos_rel": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True},
    ),
    "joint_vel_rel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      scale=0.05,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    "gait_phase": ObservationTermCfg(
      func=x2_mdp.gait_phase_obs,
      params={"period": 0.8, "offset": 0.5, "command_name": "twist"},
    ),
  }


def x2_ultra_dwaq_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create X2Ultra DreamWaQ blind rough-terrain locomotion environment config.

  Architecture (matching G1DWAQ_Lab X2UltraDwaqEnvCfg):
  - Actor:    106D single-frame proprioception (+ 19D CENet code inside ActorCriticDWAQ)
  - obs_hist: 106D x 5 frames = 530D (input to β-VAE Context Encoder)
  - Critic:   106D actor obs + 3D base_lin_vel (at [106:109] for VAE supervision)
              + 2D foot_contact + 6D feet_pos_b + 6D feet_vel_b
              + 6D foot_contact_forces + 1D root_height + 187D height_scan = 317D
  - Actions:  Full 31-DoF JointPositionAction (scale=0.25)
  - Terrain:  Curriculum rough terrain (ROUGH_TERRAINS_CFG)
  """
  ##
  # Sensors
  ##
  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="torso_link", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),  # 17 x 11 = 187 points
    max_distance=5.0,
    exclude_parent_body=True,
    debug_vis=False,
  )
  foot_height_scan = TerrainHeightSensorCfg(
    name="foot_height_scan",
    frame=tuple(
      ObjRef(type="site", name=name, entity="robot") for name in FOOT_SITE_NAMES
    ),
    pattern=RingPatternCfg.single_ring(radius=0.03, num_samples=6),
    ray_alignment="yaw",
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
  )
  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  undesired_contact_cfg = ContactSensorCfg(
    name="undesired_ground_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(?!.*ankle_roll).*$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  torso_contact_cfg = ContactSensorCfg(
    name="torso_ground_contact",
    primary=ContactMatch(mode="body", pattern="torso_link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )

  ##
  # Observations (actor, obs_hist, critic)
  ##
  foot_site_cfg = SceneEntityCfg("robot", site_names=FOOT_SITE_NAMES, preserve_order=True)

  critic_terms = {
    # First 106 dims mirror actor obs (noiseless) so base_lin_vel sits at [obs_dim:obs_dim+3]
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      scale=0.2,
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
    ),
    "velocity_commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos_rel": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
    ),
    "joint_vel_rel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      scale=0.05,
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    "gait_phase": ObservationTermCfg(
      func=x2_mdp.gait_phase_obs,
      params={"period": 0.8, "offset": 0.5, "command_name": "twist"},
    ),
    # Privileged velocity target for DreamWaQ β-VAE at [obs_dim : obs_dim + 3]
    "base_lin_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    # Privileged foot & terrain observations (Critic only)
    "foot_contact": ObservationTermCfg(
      func=vel_mdp.foot_contact,
      params={"sensor_name": feet_ground_cfg.name},
    ),
    "feet_pos_in_body": ObservationTermCfg(
      func=x2_mdp.feet_pos_in_body,
      params={"asset_cfg": foot_site_cfg},
    ),
    "feet_vel_in_body": ObservationTermCfg(
      func=x2_mdp.feet_vel_in_body,
      params={"asset_cfg": foot_site_cfg},
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=vel_mdp.foot_contact_forces,
      params={"sensor_name": feet_ground_cfg.name},
    ),
    "root_height": ObservationTermCfg(
      func=x2_mdp.root_height,
    ),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": terrain_scan.name},
      scale=1.0 / terrain_scan.max_distance,
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=_make_dwaq_actor_terms(),
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
    ),
    "obs_hist": ObservationGroupCfg(
      terms=_make_dwaq_actor_terms(),
      concatenate_terms=True,
      enable_corruption=True,
      history_length=5,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  ##
  # Actions (Full 31-DoF; wrist joints scaled to 0.05, others 0.25)
  ##
  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=X2_ULTRA_DWAQ_ACTION_SCALE,
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##
  commands: dict[str, CommandTermCfg] = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(10.0, 10.0),
      rel_standing_envs=0.05,
      rel_heading_envs=0.0,
      heading_command=False,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.6, 1.0),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-1.0, 1.0),
      ),
    )
  }

  ##
  # Events
  ##
  events = {
    "reset_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.05, 0.05),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES),
        "operation": "abs",
        "ranges": (0.3, 1.2),
      },
    ),
    "add_base_mass": EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": (-1.0, 3.0),
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": {
          0: (-0.05, 0.05),
          1: (-0.05, 0.05),
          2: (-0.05, 0.05),
        },
      },
    ),
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 10.0),
      params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    ),
  }

  ##
  # Rewards (ported from G1DWAQ_Lab X2UltraDwaqRewardCfg)
  ##
  rewards = {
    # Velocity tracking
    "track_lin_vel_xy_exp": RewardTermCfg(
      func=vel_mdp.track_linear_velocity,
      weight=2.5,
      params={"command_name": "twist", "std": 0.5},
    ),
    "track_ang_vel_z_exp": RewardTermCfg(
      func=vel_mdp.track_angular_velocity,
      weight=2.0,
      params={"command_name": "twist", "std": 0.5},
    ),
    # Motion quality
    "lin_vel_z_l2": RewardTermCfg(func=x2_mdp.lin_vel_z_l2, weight=-1.0),
    "ang_vel_xy_l2": RewardTermCfg(func=x2_mdp.ang_vel_xy_l2, weight=-0.05),
    "energy": RewardTermCfg(func=x2_mdp.energy, weight=-5e-5),
    "dof_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
    # Contacts
    "undesired_contacts": RewardTermCfg(
      func=x2_mdp.undesired_contacts,
      weight=-1.0,
      params={"sensor_name": undesired_contact_cfg.name, "threshold": 1.0},
    ),
    "fly": RewardTermCfg(
      func=x2_mdp.fly,
      weight=-1.0,
      params={"sensor_name": feet_ground_cfg.name, "threshold": 1.0},
    ),
    # Orientation
    "body_orientation_l2": RewardTermCfg(
      func=vel_mdp.body_orientation_l2,
      weight=-2.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",))},
    ),
    "flat_orientation_l2": RewardTermCfg(
      func=envs_mdp.flat_orientation_l2, weight=-1.0
    ),
    # Termination penalty
    "termination_penalty": RewardTermCfg(
      func=envs_mdp.is_terminated, weight=-200.0
    ),
    # Feet rewards
    "feet_air_time": RewardTermCfg(
      func=x2_mdp.feet_air_time_positive_biped,
      weight=0.15,
      params={
        "sensor_name": feet_ground_cfg.name,
        "threshold": 0.4,
        "command_name": "twist",
      },
    ),
    "feet_slide": RewardTermCfg(
      func=vel_mdp.feet_slip,
      weight=-0.25,
      params={
        "asset_cfg": foot_site_cfg,
        "sensor_name": feet_ground_cfg.name,
        "command_name": "twist",
      },
    ),
    "feet_force": RewardTermCfg(
      func=x2_mdp.feet_force_penalty,
      weight=-3e-3,
      params={
        "sensor_name": feet_ground_cfg.name,
        "threshold": 500.0,
        "max_reward": 400.0,
      },
    ),
    "feet_too_near": RewardTermCfg(
      func=x2_mdp.feet_too_near,
      weight=-2.0,
      params={"asset_cfg": foot_site_cfg, "threshold": 0.2},
    ),
    "feet_stumble": RewardTermCfg(
      func=x2_mdp.feet_stumble,
      weight=-2.0,
      params={"sensor_name": feet_ground_cfg.name},
    ),
    # Joint limits & deviations
    "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-2.0),
    "joint_deviation_hip": RewardTermCfg(
      func=x2_mdp.joint_deviation_l1,
      weight=-0.3,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(".*_hip_yaw_joint", ".*_hip_roll_joint")
        )
      },
    ),
    "joint_deviation_ankle": RewardTermCfg(
      func=x2_mdp.joint_deviation_l1,
      weight=-0.2,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(".*_ankle_pitch_joint", ".*_ankle_roll_joint")
        )
      },
    ),
    "joint_deviation_arms": RewardTermCfg(
      func=x2_mdp.joint_deviation_l1,
      weight=-0.1,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=(
            ".*waist.*",
            ".*_shoulder_roll_joint",
            ".*_shoulder_yaw_joint",
            ".*_shoulder_pitch_joint",
            ".*_elbow_joint",
            ".*_wrist.*",
            "head_yaw_joint",
            "head_pitch_joint",
          ),
        )
      },
    ),
    "joint_deviation_legs": RewardTermCfg(
      func=x2_mdp.joint_deviation_l1,
      weight=-0.02,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(".*_hip_pitch_joint", ".*_knee_joint")
        )
      },
    ),
    # DreamWaQ core locomotion rewards
    "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=0.5),
    "idle_penalty": RewardTermCfg(
      func=x2_mdp.idle_when_commanded,
      weight=-2.0,
      params={"command_name": "twist", "cmd_threshold": 0.2, "vel_threshold": 0.1},
    ),
    "gait_phase_contact": RewardTermCfg(
      func=x2_mdp.gait_phase_contact,
      weight=0.2,
      params={
        "sensor_name": feet_ground_cfg.name,
        "period": 0.8,
        "offset": 0.5,
        "stance_threshold": 0.55,
        "command_name": "twist",
      },
    ),
    "feet_swing_height": RewardTermCfg(
      func=x2_mdp.feet_swing_height,
      weight=-0.5,
      params={
        "sensor_name": feet_ground_cfg.name,
        "asset_cfg": foot_site_cfg,
        "height_sensor_name": foot_height_scan.name,
        "target_height": 0.14,
      },
    ),
  }

  ##
  # Terminations
  ##
  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "torso_contact": TerminationTermCfg(
      func=x2_mdp.illegal_contact,
      params={"sensor_name": torso_contact_cfg.name, "threshold": 1.0},
    ),
    "bad_orientation": TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(70.0)},
    ),
  }

  ##
  # Curriculum
  ##
  curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=x2_mdp.terrain_levels_dwaq,
      params={"command_name": "twist", "up_ratio": 0.35},
    ),
  }

  terrain_cfg = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=DWAQ_TERRAINS_CFG,
    max_init_terrain_level=2,
  )
  if terrain_cfg.terrain_generator is not None:
    terrain_cfg.terrain_generator.curriculum = True

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=terrain_cfg,
      entities={"robot": get_x2_ultra_robot_cfg()},
      sensors=(
        terrain_scan,
        foot_height_scan,
        feet_ground_cfg,
        undesired_contact_cfg,
        torso_contact_cfg,
      ),
      num_envs=4096,
      env_spacing=2.5,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=None,
      njmax=1000,
      contact_sensor_maxmatch=500,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
      ),
    ),
    decimation=4,
    episode_length_s=20.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.observations["obs_hist"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    cfg.scene.num_envs = 32

  return cfg


def x2_ultra_dwaq_runner_cfg() -> DwaqOnPolicyRunnerCfg:
  """DreamWaQ runner config with decoupled β-VAE + obs normalization."""
  return DwaqOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="x2ultra_dreamwaq",
    logger="tensorboard",
    save_interval=1000,
    num_steps_per_env=24,
    max_iterations=10001,
    cenet_out_dim=19,
    vae_beta=0.05,
    cenet_learning_rate=1.0e-3,
  )
