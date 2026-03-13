"""Saya 12DoF velocity environment configurations."""

from copy import deepcopy

import mjlab.terrains as terrain_gen
from mjlab.actuator import DelayedActuatorCfg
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
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise


_FOOT_SITE_NAMES = (
  "left_foot_contact_force_site",
  "right_foot_contact_force_site",
)

_SAYA_12DOF_OBS_HISTORY_LENGTH = 1

_SAYA_12DOF_RESIDUAL_TERRAIN_CFG = TerrainGeneratorCfg(
  curriculum=False,
  size=(8.0, 8.0),
  border_width=10.0,
  num_rows=5,
  num_cols=5,
  sub_terrains={
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.55),
    "surface_noise": terrain_gen.HfRandomUniformTerrainCfg(
      proportion=0.30,
      noise_range=(0.0, 0.01),
      noise_step=0.005,
      border_width=0.25,
    ),
    "low_steps": terrain_gen.HfDiscreteObstaclesTerrainCfg(
      proportion=0.15,
      obstacle_height_mode="fixed",
      obstacle_width_range=(0.4, 0.8),
      obstacle_height_range=(0.01, 0.01),
      num_obstacles=4,
      platform_width=2.5,
      border_width=0.25,
      square_obstacles=True,
    ),
  },
)


def _get_saya_12dof_delay_target(cfg: ManagerBasedRlEnvCfg) -> str | tuple[str, str]:
  action_cfg = cfg.actions.get("joint_pos")
  ff_enabled = bool(
    isinstance(action_cfg, JointPositionVelocityFFActionCfg)
    and action_cfg.velocity_feedforward_enable
  )
  return ("position", "velocity") if ff_enabled else "position"


def _apply_saya_12dof_randomization_profile(
  cfg: ManagerBasedRlEnvCfg, *, aggressive: bool
) -> None:
  actor_terms = cfg.observations["actor"].terms
  actor_terms["base_ang_vel"].noise = Unoise(n_min=-0.2, n_max=0.2)
  actor_terms["projected_gravity"].noise = Unoise(n_min=-0.05, n_max=0.05)
  actor_terms["joint_pos"].noise = Unoise(n_min=-0.01, n_max=0.01)
  actor_terms["joint_vel"].noise = Unoise(n_min=-0.5, n_max=0.5)

  reset_base_params = cfg.events["reset_base"].params
  reset_base_params["pose_range"].update(
    {
      "roll": (-0.15, 0.15) if aggressive else (-0.1, 0.1),
      "pitch": (-0.15, 0.15) if aggressive else (-0.1, 0.1),
    }
  )
  reset_base_params["velocity_range"] = {
    "x": (-0.75, 0.75) if aggressive else (-0.5, 0.5),
    "y": (-0.75, 0.75) if aggressive else (-0.5, 0.5),
    "z": (-0.3, 0.3) if aggressive else (-0.2, 0.2),
    "roll": (-0.78, 0.78) if aggressive else (-0.52, 0.52),
    "pitch": (-0.78, 0.78) if aggressive else (-0.52, 0.52),
    "yaw": (-1.17, 1.17) if aggressive else (-0.78, 0.78),
  }

  push_robot_event = cfg.events.get("push_robot")
  if push_robot_event is not None:
    push_robot_event.params["velocity_range"].update(
      {
        "x": (-0.5, 0.5),
        "y": (-0.5, 0.5),
        "z": (-0.2, 0.2),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-0.78, 0.78),
      }
    )
  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.6)
  cfg.events["encoder_bias"].params["bias_range"] = (-0.01, 0.01)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.025, 0.025),
    1: (-0.05, 0.05),
    2: (-0.05, 0.05),
  }
  cfg.terminations["fell_over"].params["limit_angle"] = 1.2 if aggressive else 0.8

  robot_cfg = cfg.scene.entities["robot"]
  assert robot_cfg.articulation is not None
  delay_min_lag, delay_max_lag = (1, 2) if aggressive else (0, 3)
  delay_target = _get_saya_12dof_delay_target(cfg)
  delayed_actuators = []
  for actuator_cfg in robot_cfg.articulation.actuators:
    base_cfg = actuator_cfg.base_cfg if isinstance(actuator_cfg, DelayedActuatorCfg) else actuator_cfg
    delayed_actuators.append(
      DelayedActuatorCfg(
        base_cfg=base_cfg,
        delay_target=delay_target,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
      )
    )
  robot_cfg.articulation.actuators = tuple(delayed_actuators)


def configure_saya_12dof_residual_post_training(cfg: ManagerBasedRlEnvCfg) -> None:
  _apply_saya_12dof_randomization_profile(cfg, aggressive=True)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = deepcopy(_SAYA_12DOF_RESIDUAL_TERRAIN_CFG)
  cfg.scene.terrain.max_init_terrain_level = None

  if "randomize_terrain" not in cfg.events:
    cfg.events = {
      "randomize_terrain": EventTermCfg(
        func=envs_mdp.randomize_terrain,
        mode="reset",
        params={},
      ),
      **cfg.events,
    }

def _configure_saya_12dof(cfg: ManagerBasedRlEnvCfg) -> None:
  cfg.scene.entities = {"robot": get_saya_12dof_robot_cfg()}

  # Replace the default action term with velocity feedforward support.
  cfg.actions["joint_pos"] = JointPositionVelocityFFActionCfg(
    entity_name="robot",
    actuator_names=(".*",),
    scale=SAYA_12DOF_ACTION_SCALE,
    use_default_offset=True,
    velocity_feedforward_enable=True,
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

  cfg.observations["actor"].history_length = _SAYA_12DOF_OBS_HISTORY_LENGTH
  cfg.observations["actor"].flatten_history_dim = True
  cfg.observations["critic"].history_length = _SAYA_12DOF_OBS_HISTORY_LENGTH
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

  _apply_saya_12dof_randomization_profile(cfg, aggressive=False)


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

  cfg.residual_post_training_profile = "saya_12dof_flat"

  return cfg
