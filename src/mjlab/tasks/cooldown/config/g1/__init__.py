from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfgs import unitree_g1_flat_cooldown_env_cfg
from .rl_cfg import unitree_g1_cooldown_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Cooldown-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_cooldown_env_cfg(),
  play_env_cfg=unitree_g1_flat_cooldown_env_cfg(play=True),
  rl_cfg=unitree_g1_cooldown_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Cooldown-Flat-Unitree-G1-No-State-Estimation",
  env_cfg=unitree_g1_flat_cooldown_env_cfg(
      has_state_estimation=False,
      use_reset_from_motion=True,
      reset_motion_paths=(
        # "dataset/motion_npz/dance_80_1880.npz",
        "dataset/motion_npz/shark_fix_smooth_mjlab.npz",
      ),
      use_reward_mask=False,
      use_smooth_rewards=True,
      ),
  play_env_cfg=unitree_g1_flat_cooldown_env_cfg(
      has_state_estimation=False, play=True,
      use_reset_from_motion=True,
      reset_motion_paths=(
        # "dataset/motion_npz/dance_80_1880.npz",
        "dataset/motion_npz/shark_fix_smooth_mjlab.npz",
      ),
      use_reward_mask=False,
      use_smooth_rewards=True,
      ),
  rl_cfg=unitree_g1_cooldown_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Cooldown-Flat-Unitree-G1-No-State-Estimation-ori",
  env_cfg=unitree_g1_flat_cooldown_env_cfg(
    has_state_estimation=False, has_obs_ori=False,
    use_reset_from_motion=True,
    reset_motion_paths=(
      # "dataset/motion_npz/dance_80_1880.npz",
      "dataset/motion_npz/shark_fix_smooth_mjlab.npz",
    ),
    use_reward_mask=True,
    use_smooth_rewards=True,
                                           
  ),
  play_env_cfg=unitree_g1_flat_cooldown_env_cfg(
    has_state_estimation=False, has_obs_ori=False, play=True,
    use_reset_from_motion=True,
    reset_motion_paths=(
      # "dataset/motion_npz/dance_80_1880.npz",
      "dataset/motion_npz/shark_fix_smooth_mjlab.npz",
    ),
    use_reward_mask=True,
    use_smooth_rewards=True,
  ),
  rl_cfg=unitree_g1_cooldown_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
