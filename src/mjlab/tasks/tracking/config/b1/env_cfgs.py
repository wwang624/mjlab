"""B1 flat tracking environment configurations."""

from mjlab.asset_zoo.robots import (
  B1_ACTION_SCALE,
  get_b1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg
from mjlab.tasks.tracking import mdp


def b1_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  has_obs_ori: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create B1 flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_b1_robot_cfg()}

  # B1 has more simultaneous contacts than the default tracking config allocates.
  # mjwarp requires these to be >= the actual contact/constraint counts.
  cfg.sim.nconmax = 512
  cfg.sim.njmax = 2000

  # Track self-collisions across the whole robot subtree (root body in this MJCF).
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = B1_ACTION_SCALE

  assert cfg.commands is not None
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  # B1 MJCF variants in this repo use `waist_pitch_link` as the torso/root anchor.
  motion_cmd.anchor_body_name = "waist_pitch_link"
  motion_cmd.body_names = (
    "base_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "waist_pitch_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
  )

  cfg.events["base_com"].params["asset_cfg"].body_names = ("waist_pitch_link",)

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
  )

  cfg.viewer.body_name = "waist_pitch_link"

  # Modify observations if we don't have state estimation.
  if not has_state_estimation:
    if "self_collisions" in cfg.rewards:
      cfg.rewards["self_collisions"].weight = 0.0
    new_policy_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    new_critic_terms = {k: v for k, v in cfg.observations["critic"].terms.items()}

    if not has_obs_ori:
      new_policy_terms = {
        k: v
        for k, v in new_policy_terms.items()
        if k not in ["motion_anchor_ori_b"]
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

    cfg.observations["actor"] = ObservationGroupCfg(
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
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    # Disable RSI randomization.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
