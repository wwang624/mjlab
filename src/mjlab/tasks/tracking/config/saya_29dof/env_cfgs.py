"""Saya 29DoF flat tracking environment configurations."""

from mjlab.actuator import DelayedActuatorCfg
from mjlab.asset_zoo.robots import (
  SAYA_29DOF_ACTION_SCALE,
  get_saya_29dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionVelocityFFActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

_SAYA_29DOF_DELAY_MIN_LAG = 0
_SAYA_29DOF_DELAY_MAX_LAG = 3
_SUPPORT_CONTACTS = (
  (
    "left_hand",
    r"^(left_hand_support_collision|left_wrist_yaw_support_collision)$",
    60.0,
  ),
  (
    "right_hand",
    r"^(right_hand_support_collision|right_wrist_yaw_support_collision)$",
    60.0,
  ),
  ("left_foot", r"^left_foot_collision.*$", 120.0),
  ("right_foot", r"^right_foot_collision.*$", 120.0),
  ("left_knee", r"^left_knee_support_collision$", 80.0),
  ("right_knee", r"^right_knee_support_collision$", 80.0),
)


def _section_uniform_noise(
  sections: tuple[tuple[int, float], ...],
) -> Unoise:
  n_min: list[float] = []
  n_max: list[float] = []
  for size, magnitude in sections:
    n_min.extend([-magnitude] * size)
    n_max.extend([magnitude] * size)
  return Unoise(n_min=tuple(n_min), n_max=tuple(n_max))


def _get_saya_29dof_delay_target(cfg: ManagerBasedRlEnvCfg) -> str | tuple[str, str]:
  action_cfg = cfg.actions.get("joint_pos")
  ff_enabled = bool(
    isinstance(action_cfg, JointPositionVelocityFFActionCfg)
    and action_cfg.velocity_feedforward_enable
  )
  return ("position", "velocity") if ff_enabled else "position"


def saya_29dof_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
  has_obs_ori: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create Saya 29DoF flat terrain tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_saya_29dof_robot_cfg()}
  # robot_cfg = cfg.scene.entities["robot"]
  # assert robot_cfg.articulation is not None
  # delay_target = _get_saya_29dof_delay_target(cfg)
  # delayed_actuators = []
  # for actuator_cfg in robot_cfg.articulation.actuators:
  #   base_cfg = (
  #     actuator_cfg.base_cfg
  #     if isinstance(actuator_cfg, DelayedActuatorCfg)
  #     else actuator_cfg
  #   )
  #   delayed_actuators.append(
  #     DelayedActuatorCfg(
  #       base_cfg=base_cfg,
  #       delay_target=delay_target,
  #       delay_min_lag=_SAYA_29DOF_DELAY_MIN_LAG,
  #       delay_max_lag=_SAYA_29DOF_DELAY_MAX_LAG,
  #     )
  #   )
  # robot_cfg.articulation.actuators = tuple(delayed_actuators)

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
  # Enable these for get-up motions with ref_contact_mask support rewards.
  # support_contact_cfgs = tuple(
  #   ContactSensorCfg(
  #     name=f"{name}_ground_contact",
  #     primary=ContactMatch(mode="geom", pattern=geom_pattern, entity="robot"),
  #     secondary=ContactMatch(mode="body", pattern="terrain"),
  #     fields=("found", "force"),
  #     reduce="netforce",
  #     num_slots=1,
  #   )
  #   for name, geom_pattern, _ in _SUPPORT_CONTACTS
  # )
  cfg.scene.sensors = (self_collision_cfg,)
  # cfg.scene.sensors = (self_collision_cfg, *support_contact_cfgs)

  # Replace default joint position action with velocity feedforward-capable action.
  cfg.actions["joint_pos"] = JointPositionVelocityFFActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    scale=SAYA_29DOF_ACTION_SCALE,
    use_default_offset=True,
    motion_offset_command_name="motion",
    velocity_feedforward_enable=True,
    velocity_feedforward_ratio={
      r".*_hip_pitch_joint": 0.9,
      r".*_hip_roll_joint": 0.9,
      r".*_hip_yaw_joint": 0.9,
      r".*_knee_joint": 0.9,
      r".*_ankle_pitch_joint": 0.9,
      r".*_ankle_roll_joint": 0.9,
      r"waist_yaw_joint": 0.9,
      r"waist_roll_joint": 0.9,
      r"waist_pitch_joint": 0.9,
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

  # Enable these for get-up motions after adding ref_contact_mask to the motion NPZ.
  # For dance tracking, keep them disabled.
  # for mask_index, (name, geom_pattern, force_scale) in enumerate(_SUPPORT_CONTACTS):
  #   sensor_name = f"{name}_ground_contact"
  #   cfg.rewards[f"{name}_support_contact"] = RewardTermCfg(
  #     func=mdp.masked_support_contact_reward,
  #     params={
  #       "command_name": "motion",
  #       "sensor_name": sensor_name,
  #       "contact_name": name,
  #       "mask_index": mask_index,
  #     },
  #     weight=1.0,
  #   )
  #   cfg.rewards[f"{name}_support_force"] = RewardTermCfg(
  #     func=mdp.masked_support_force_reward,
  #     params={
  #       "command_name": "motion",
  #       "sensor_name": sensor_name,
  #       "contact_name": name,
  #       "force_scale": force_scale,
  #       "mask_index": mask_index,
  #     },
  #     weight=1.0,
  #   )
  #   cfg.rewards[f"{name}_support_slip"] = RewardTermCfg(
  #     func=mdp.masked_support_slip_cost,
  #     params={
  #       "command_name": "motion",
  #       "sensor_name": sensor_name,
  #       "contact_name": name,
  #       "asset_cfg": SceneEntityCfg("robot", geom_names=geom_pattern),
  #       "mask_index": mask_index,
  #     },
  #     weight=-0.05,
  #   )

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
        func=mdp.anchor_motion_gravity_alignment_reward,
        params={"command_name": "motion", "std": 0.2},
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
      enable_corruption=False,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def saya_29dof_flat_tracking_wbc_obs_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Saya 29DoF tracking config with WBC-style no-state-estimation observations."""
  cfg = saya_29dof_flat_tracking_env_cfg(
    has_state_estimation=False,
    has_obs_ori=True,
    play=play,
  )

  # action_cfg = cfg.actions.get("joint_pos")
  # if isinstance(action_cfg, JointPositionVelocityFFActionCfg):
  #   action_cfg.motion_offset_command_name = None


  base_critic_terms = dict(cfg.observations["critic"].terms)

  wbc_terms = {
    "wbc_mimic": ObservationTermCfg(
      func=mdp.wbc_mimic_obs,
      params={"command_name": "motion", "horizon": 1, "frame_interval": 5},
      noise=_section_uniform_noise(
        (
          (29, 0.0),  # target joint pos, same as generated command: no noise
          (29, 0.0),  # target joint vel, same as generated command: no noise
          (3, 0.25),  # target anchor pos
          (6, 0.05),  # target anchor ori
        )
      ),
      clip=(-100.0, 100.0),
    ),
    "wbc_robot_state": ObservationTermCfg(
      func=mdp.wbc_robot_state_obs,
      params={"command_name": "motion", "biased": True},
      noise=_section_uniform_noise(
        (
          (3, 0.2),  # base angular velocity
          (3, 0.05),  # projected gravity
          (29, 0.01),  # joint pos
          (29, 0.5),  # joint vel
          (29, 0.0),  # last action
        )
      ),
      history_length=4,
      clip=(-100.0, 100.0),
    ),
  }

  cfg.observations["actor"] = ObservationGroupCfg(
    terms=wbc_terms,
    concatenate_terms=True,
    enable_corruption=not play,
  )
  critic_terms = dict(wbc_terms)
  critic_terms.update(
    {
      "priv_motion_anchor_pos_b": base_critic_terms["motion_anchor_pos_b"],
      "priv_motion_anchor_ori_b": base_critic_terms["motion_anchor_ori_b"],
      "priv_body_pos": base_critic_terms["body_pos"],
      "priv_body_ori": base_critic_terms["body_ori"],
      "priv_base_lin_vel": base_critic_terms["base_lin_vel"],
    }
  )
  cfg.observations["critic"] = ObservationGroupCfg(
    terms=critic_terms,
    concatenate_terms=True,
    enable_corruption=False,
  )
  cfg.rewards["motion_global_root_ori"].weight = 0.0
  cfg.rewards["anchor_gravity_alignment"] = RewardTermCfg(
    func=mdp.anchor_motion_gravity_alignment_reward,
    params={"command_name": "motion", "std": 0.2},
    weight=1.0,
  )
  cfg.terminations["anchor_ori"].func = mdp.bad_anchor_projected_gravity
  cfg.terminations["anchor_ori"].params["threshold"] = 0.5

  return cfg
