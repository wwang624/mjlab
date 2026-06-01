from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import (
  saya_29dof_flat_tracking_env_cfg,
  saya_29dof_flat_tracking_wbc_obs_env_cfg,
)
from .rl_cfg import saya_29dof_tracking_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Saya-29DoF",
  env_cfg=saya_29dof_flat_tracking_env_cfg(),
  play_env_cfg=saya_29dof_flat_tracking_env_cfg(play=True),
  rl_cfg=saya_29dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Saya-29DoF-No-State-Estimation",
  env_cfg=saya_29dof_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=saya_29dof_flat_tracking_env_cfg(
    has_state_estimation=False, play=True
  ),
  rl_cfg=saya_29dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Saya-29DoF-No-State-Estimation-ori",
  env_cfg=saya_29dof_flat_tracking_env_cfg(
    has_state_estimation=False, has_obs_ori=False
  ),
  play_env_cfg=saya_29dof_flat_tracking_env_cfg(
    has_state_estimation=False, has_obs_ori=False, play=True
  ),
  rl_cfg=saya_29dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Saya-29DoF-No-State-Estimation-WBC-Obs",
  env_cfg=saya_29dof_flat_tracking_wbc_obs_env_cfg(),
  play_env_cfg=saya_29dof_flat_tracking_wbc_obs_env_cfg(play=True),
  rl_cfg=saya_29dof_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
