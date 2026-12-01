"""Zhiyuan X2Ultra 31-DoF robot constants for mjlab."""

from copy import deepcopy
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH

##
# MJCF and assets.
##

X2_ULTRA_XML: Path = (
  SRC_PATH / "assets" / "robots" / "x2_ultra" / "xmls" / "x2_ultra.xml"
)
assert X2_ULTRA_XML.exists(), f"Missing X2Ultra XML: {X2_ULTRA_XML}"


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(X2_ULTRA_XML))


##
# Joint groups.
##

LEG_JOINT_NAMES: tuple[str, ...] = (
  ".*_hip_pitch_joint",
  ".*_hip_roll_joint",
  ".*_hip_yaw_joint",
  ".*_knee_joint",
  ".*_ankle_pitch_joint",
  ".*_ankle_roll_joint",
)

FOOT_GEOM_NAMES: tuple[str, ...] = (r"^(left|right)_foot\d+_collision$",)
FOOT_SITE_NAMES: tuple[str, ...] = ("left_foot", "right_foot")
FOOT_BODY_NAMES: tuple[str, ...] = ("left_ankle_roll_link", "right_ankle_roll_link")

##
# Actuator configs (aligned with X2ULTRA_RL_ISAACLAB config_setting.py).
##

X2_ACTUATOR_HIP_KNEE_BIG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_knee_joint",
  ),
  stiffness=200.0,
  damping=8.0,
  effort_limit=120.0,
  armature=0.01,
)

X2_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=150.0,
  damping=6.0,
  effort_limit=120.0,
  armature=0.01,
)

X2_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=60.0,
  damping=5.0,
  effort_limit=36.0,
  armature=0.01,
)

X2_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=60.0,
  damping=5.0,
  effort_limit=24.0,
  armature=0.01,
)

X2_ACTUATOR_WAIST_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_yaw_joint",),
  stiffness=200.0,
  damping=8.0,
  effort_limit=120.0,
  armature=0.01,
)

X2_ACTUATOR_WAIST_PITCH_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=100.0,
  damping=5.0,
  effort_limit=48.0,
  armature=0.01,
)

X2_ACTUATOR_SHOULDER = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
  stiffness=40.0,
  damping=2.0,
  effort_limit=36.0,
  armature=0.01,
)

X2_ACTUATOR_ARM_MID = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
    ".*_wrist_yaw_joint",
  ),
  stiffness=40.0,
  damping=2.0,
  effort_limit=24.0,
  armature=0.01,
)

X2_ACTUATOR_WRIST = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_roll_joint"),
  stiffness=40.0,
  damping=2.0,
  effort_limit=4.8,
  armature=0.01,
)

X2_ACTUATOR_HEAD_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("head_yaw_joint",),
  stiffness=10.0,
  damping=1.0,
  effort_limit=2.6,
  armature=0.01,
)

X2_ACTUATOR_HEAD_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=("head_pitch_joint",),
  stiffness=10.0,
  damping=1.0,
  effort_limit=0.6,
  armature=0.01,
)

##
# Keyframe config (aligned with X2ULTRA_RL_ISAACLAB config_setting.py).
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.68),
  joint_pos={
    ".*_hip_pitch_joint": -0.15,
    ".*_knee_joint": 0.30,
    ".*_ankle_pitch_joint": -0.15,
    ".*_shoulder_pitch_joint": 0.3,
    ".*_elbow_joint": -0.9,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={r"^(left|right)_foot\d+_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot\d+_collision$": 1, ".*": 0},
  friction={r"^(left|right)_foot\d+_collision$": (0.6,)},
)

##
# Articulation & factory.
##

X2_ULTRA_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    X2_ACTUATOR_HIP_KNEE_BIG,
    X2_ACTUATOR_HIP_YAW,
    X2_ACTUATOR_ANKLE_PITCH,
    X2_ACTUATOR_ANKLE_ROLL,
    X2_ACTUATOR_WAIST_YAW,
    X2_ACTUATOR_WAIST_PITCH_ROLL,
    X2_ACTUATOR_SHOULDER,
    X2_ACTUATOR_ARM_MID,
    X2_ACTUATOR_WRIST,
    X2_ACTUATOR_HEAD_YAW,
    X2_ACTUATOR_HEAD_PITCH,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_x2_ultra_robot_cfg() -> EntityCfg:
  """Return a fresh EntityCfg for the Zhiyuan X2Ultra 31-DoF robot."""
  return EntityCfg(
    init_state=deepcopy(HOME_KEYFRAME),
    collisions=(deepcopy(FULL_COLLISION),),
    spec_fn=get_spec,
    articulation=deepcopy(X2_ULTRA_ARTICULATION),
  )


X2_ULTRA_ACTION_SCALE: dict[str, float] = {}
X2_ULTRA_DWAQ_ACTION_SCALE: dict[str, float] = {}
for _a in X2_ULTRA_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg)
  _e = _a.effort_limit
  _s = _a.stiffness
  assert _e is not None
  for _name in _a.target_names_expr:
    if "wrist" in _name:
      X2_ULTRA_ACTION_SCALE[_name] = 0.05
      X2_ULTRA_DWAQ_ACTION_SCALE[_name] = 0.05
    else:
      X2_ULTRA_ACTION_SCALE[_name] = 0.25 * _e / _s
      X2_ULTRA_DWAQ_ACTION_SCALE[_name] = 0.25
