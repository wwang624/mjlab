"""Unitree G1 flat cooldown (tracking-like) environment configurations."""

from mjlab.asset_zoo.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from mjlab.asset_zoo.robots import (
  G1_ACTION_SCALE_IMPLICIT,
  get_g1_robot_cfg_implicit,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.manager_term_config import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.cooldown.cooldown_env_cfg import make_cooldown_env_cfg
from mjlab.managers.manager_term_config import ObservationTermCfg, RewardTermCfg
from mjlab.tasks.cooldown import mdp


def unitree_g1_flat_cooldown_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  has_obs_ori: bool = True,
  use_reset_from_motion: bool = True,
  reset_motion_paths: tuple[str, ...] = (),
  use_reward_mask: bool = False,
  reward_mask_bins: tuple[tuple[int, int, float], ...] | None = None,
  use_smooth_rewards: bool = True,
  smooth_root_weight: float = 2.0,  # 增加平滑权重
  smooth_joint_vel_weight: float = 2.0,  # 增加平滑权重
  sampling_mode: str | None = "adaptive",  # e.g., "front_weighted"
  sampling_bins: tuple[tuple[int, int, float], ...] | None = (
    (0, 10, 2),
    (10, 30, 1),
    (30, 50, 0.5),
  ),
  use_anchor_pos_term: bool = False,
  anchor_pos_threshold: float = 0.25,
  use_ee_body_pos_term: bool = False,
  ee_body_pos_threshold: float = 0.25,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain cooldown configuration."""
  cfg = make_cooldown_env_cfg()

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "torso_link"
  motion_cmd.body_names = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
  )
  if sampling_mode is not None:
    motion_cmd.sampling_mode = sampling_mode
  if sampling_bins is not None:
    motion_cmd.sampling_bins = sampling_bins

  cfg.episode_length_s = 15  # 增加到15秒以适配500帧数据

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot[1-7]_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  if use_reset_from_motion:
    cfg.events["reset_from_motion"].params["dataset_paths"] = reset_motion_paths
    # If you want to use dataset root positions instead of env origin, toggle here.
    cfg.events["reset_from_motion"].params["use_dataset_root_pos"] = True
  else:
    cfg.events.pop("reset_from_motion", None)


  # if use_anchor_pos_term:
  #   cfg.terminations["anchor_pos"].params["threshold"] = anchor_pos_threshold
  # else:
  #   cfg.terminations.pop("anchor_pos", None)
  # if use_ee_body_pos_term:
  #   cfg.terminations["ee_body_pos"].params["body_names"] = (
  #     "left_ankle_roll_link",
  #     "right_ankle_roll_link",
  #     "left_wrist_yaw_link",
  #     "right_wrist_yaw_link",
  #   )
  #   cfg.terminations["ee_body_pos"].params["threshold"] = ee_body_pos_threshold
  # else:
  #   cfg.terminations.pop("ee_body_pos", None)
  # cfg.terminations.pop("anchor_ori", None)
  cfg.viewer.body_name = "torso_link"

  if not use_smooth_rewards:
    cfg.rewards.pop("smooth_root", None)
    cfg.rewards.pop("smooth_joint_vel", None)
  else:
    if "smooth_root" in cfg.rewards:
      cfg.rewards["smooth_root"].weight = smooth_root_weight
    if "smooth_joint_vel" in cfg.rewards:
      cfg.rewards["smooth_joint_vel"].weight = smooth_joint_vel_weight

  # Modify observations if we don't have state estimation.
  if not has_state_estimation:
    new_policy_terms = {
      k: v
      for k, v in cfg.observations["policy"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    new_critic_terms = {
      k: v for k, v in cfg.observations["critic"].terms.items()
    }
    if not has_obs_ori:
      new_policy_terms = {
        k: v for k, v in new_policy_terms.items() if k not in ["motion_anchor_ori_b"]
      }

      new_policy_terms["robot_anchor_gravity"] = ObservationTermCfg(
        func=mdp.robot_anchor_projected_gravity, params={"command_name": "motion"}
      )
      new_critic_terms["robot_anchor_gravity"] = ObservationTermCfg(
        func=mdp.robot_anchor_projected_gravity, params={"command_name": "motion"}
      )

      cfg.rewards["motion_global_root_ori"].weight = 0.0
      cfg.rewards["anchor_gravity_alignment"] = RewardTermCfg(
        func=mdp.anchor_gravity_alignment_reward,
        params={"command_name": "motion", "std": 0.1},
        weight=1.0,
      )

    cfg.observations["policy"] = ObservationGroupCfg(
      terms=new_policy_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )
    cfg.observations["critic"] = ObservationGroupCfg(
      terms=new_critic_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["policy"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    # Disable RSI randomization.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}

    motion_cmd.sampling_mode = "adaptive"
    

  return cfg
