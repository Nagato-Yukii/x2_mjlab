"""Register X2Ultra tasks in mjlab."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner
from src.tasks.x2_ultra.dwaq_env_cfg import (
  x2_ultra_dwaq_env_cfg,
  x2_ultra_dwaq_runner_cfg,
)
from src.tasks.x2_ultra.rl import DWAQOnPolicyRunner
from src.tasks.x2_ultra.walk_env_cfg import (
  x2_ultra_walk_env_cfg,
  x2_ultra_walk_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="X2Ultra-Walk",
  env_cfg=x2_ultra_walk_env_cfg(),
  play_env_cfg=x2_ultra_walk_env_cfg(play=True),
  rl_cfg=x2_ultra_walk_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="X2Ultra-DreamWaQ",
  env_cfg=x2_ultra_dwaq_env_cfg(),
  play_env_cfg=x2_ultra_dwaq_env_cfg(play=True),
  rl_cfg=x2_ultra_dwaq_runner_cfg(),
  runner_cls=DWAQOnPolicyRunner,
)
