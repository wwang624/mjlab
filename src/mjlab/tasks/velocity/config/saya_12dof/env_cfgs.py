"""Saya 12DoF velocity environment configurations."""

from mjlab.asset_zoo.robots import (
  SAYA_12DOF_ACTION_SCALE,
  get_saya_12dof_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionVelocityFFActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


_FOOT_SITE_NAMES = (
  "left_foot_contact_force_site",
  "right_foot_contact_force_site",
)


def _configure_saya_12dof(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.scene.entities = {"robot": get_saya_12dof_robot_cfg()}

  # Replace the default action term with velocity feedforward support.
  cfg.actions["joint_pos"] = JointPositionVelocityFFActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    scale=SAYA_12DOF_ACTION_SCALE,
    use_default_offset=True,
    velocity_feedforward_enable=False,
    velocity_feedforward_ratio={
      r".*_hip_pitch_joint": 0.9,
      r".*_hip_roll_joint": 0.9,
      r".*_hip_yaw_joint": 0.9,
      r".*_knee_joint": 0.9,
      r".*_ankle_pitch_joint": 0.9,
      r".*_ankle_roll_joint": 0.9,
    },
    velocity_feedforward_alpha=0.5,
    velocity_feedforward_clip=None,
  )

  # Feet contact sensor.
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
  cfg.scene.sensors = (feet_ground_cfg,)

  # Viewer and command visualization.
  cfg.viewer.body_name = "base_link"
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.9

  # Observation/Reward asset config updates.
  # Disable curriculum learning for Saya 12DoF.
  cfg.curriculum = {}
  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = False

  cfg.observations["actor"].history_length = 1
  cfg.observations["actor"].flatten_history_dim = True
  cfg.observations["critic"].history_length = 1
  cfg.observations["critic"].flatten_history_dim = True

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = _FOOT_SITE_NAMES

  for reward_name in ["foot_clearance", "foot_swing_height", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = _FOOT_SITE_NAMES

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  # Pose tolerance settings (match lower-body defaults from G1 config).
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.3,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.35,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.6,
    r".*ankle_pitch.*": 0.35,
    r".*ankle_roll.*": 0.15,
  }


def saya_12dof_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Saya 12DoF rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()
  # Increase contact buffers for this model.
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 512
  cfg.sim.contact_sensor_maxmatch = 128
  _configure_saya_12dof(cfg)

  # Apply play mode overrides.
  if play:
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def saya_12dof_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Saya 12DoF flat terrain velocity configuration."""
  cfg = saya_12dof_rough_env_cfg(play=play)

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Disable terrain curriculum.
  if "terrain_levels" in cfg.curriculum:
    del cfg.curriculum["terrain_levels"]

  if play and "command_vel" in cfg.curriculum:
    del cfg.curriculum["command_vel"]

  return cfg
