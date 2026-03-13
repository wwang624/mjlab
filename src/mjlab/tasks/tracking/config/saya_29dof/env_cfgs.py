"""Saya 29DoF flat tracking environment configurations."""

from mjlab.asset_zoo.robots import (
  SAYA_29DOF_ACTION_SCALE,
  get_saya_29dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionVelocityFFActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg


def saya_29dof_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  has_obs_ori: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create Saya 29DoF flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_saya_29dof_robot_cfg()}

  # 29DoF + full-body collisions need larger contact buffers than defaults.
  cfg.sim.nconmax = 512
  cfg.sim.njmax = 2000
  cfg.sim.contact_sensor_maxmatch = 512

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  # Replace default joint position action with velocity feedforward-capable action.
  cfg.actions["joint_pos"] = JointPositionVelocityFFActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    scale=SAYA_29DOF_ACTION_SCALE,
    use_default_offset=True,
    velocity_feedforward_enable=True,
    velocity_feedforward_ratio={
      r".*_hip_pitch_joint": 0.9,
      r".*_hip_roll_joint": 0.9,
      r".*_hip_yaw_joint": 0.9,
      r".*_knee_joint": 0.9,
      r".*_ankle_pitch_joint": 0.9,
      r".*_ankle_roll_joint": 0.9,
      r"waist_yaw_joint": 0.9,
      r"waist_roll_joint": 0,
      r"waist_pitch_joint": 0,
      r".*_shoulder_pitch_joint": 0.9,
      r".*_shoulder_roll_joint": 0.9,
      r".*_shoulder_yaw_joint": 0.9,
      r".*_elbow_joint": 0.9,
      r".*_wrist_roll_joint": 0.9,
      r".*_wrist_yaw_joint": 0.9,
      r".*_wrist_pitch_joint": 0.9,
    },
    velocity_feedforward_alpha=0.5,
    velocity_feedforward_clip=None,
  )

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = "torso_link"
  motion_cmd.body_names = (
    "base_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_pitch_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_pitch_link",
  )

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_ankle_roll_link_geom_\d+$"
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  cfg.terminations["ee_body_pos"].params["body_names"] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
  )

  cfg.viewer.body_name = "torso_link"

  if not has_state_estimation:
    new_actor_terms = {
      k: v
      for k, v in cfg.observations["actor"].terms.items()
      if k not in ["motion_anchor_pos_b", "base_lin_vel"]
    }
    new_critic_terms = {k: v for k, v in cfg.observations["critic"].terms.items()}

    if not has_obs_ori:
      new_actor_terms = {
        k: v for k, v in new_actor_terms.items() if k not in ["motion_anchor_ori_b"]
      }
      new_actor_terms["robot_anchor_gravity"] = ObservationTermCfg(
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
      terms=new_actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )
    cfg.observations["critic"] = ObservationGroupCfg(
      terms=new_critic_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
