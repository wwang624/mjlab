from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import b1_flat_tracking_env_cfg
from .rl_cfg import b1_tracking_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-B1",
  env_cfg=b1_flat_tracking_env_cfg(),
  play_env_cfg=b1_flat_tracking_env_cfg(play=True),
  rl_cfg=b1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-B1-No-State-Estimation",
  env_cfg=b1_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=b1_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=b1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-B1-No-State-Estimation-ori",
  env_cfg=b1_flat_tracking_env_cfg(has_state_estimation=False, has_obs_ori=False),
  play_env_cfg=b1_flat_tracking_env_cfg(
    has_state_estimation=False, has_obs_ori=False, play=True
  ),
  rl_cfg=b1_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

