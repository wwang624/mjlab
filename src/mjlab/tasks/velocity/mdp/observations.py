from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def foot_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # (num_envs, num_sites)


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def residual_base_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Current action produced by the frozen base policy for residual post-training."""
  return env.get_residual_base_action()


def residual_last_base_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Base-policy action applied on the previous control step."""
  return env.get_last_base_actions()


def residual_last_total_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Combined base+residual action applied on the previous control step."""
  return env.get_last_total_actions()


def saya_actor_obs(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Actor observation ordering that matches Saya 12DoF legacy deploy."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = asset_cfg.joint_ids

  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  assert default_joint_pos is not None
  assert default_joint_vel is not None

  base_ang_vel = asset.data.root_link_ang_vel_b
  projected_gravity = asset.data.projected_gravity_b
  command = env.command_manager.get_command(command_name)
  joint_pos = asset.data.joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]
  joint_vel = asset.data.joint_vel[:, jnt_ids] - default_joint_vel[:, jnt_ids]
  actions = env.action_manager.action

  return torch.cat(
    [
      base_ang_vel,
      projected_gravity,
      command,
      joint_pos,
      joint_vel,
      actions,
    ],
    dim=-1,
  )


def saya_critic_obs(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  sensor_name: str = "feet_ground_contact",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Critic observation ordering that matches Saya 12DoF legacy deploy."""
  actor_obs = saya_actor_obs(env, command_name=command_name, asset_cfg=asset_cfg)

  asset: Entity = env.scene[asset_cfg.name]
  base_lin_vel = asset.data.root_link_lin_vel_b

  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  foot_contact = (sensor_data.found > 0).float()

  return torch.cat([actor_obs, base_lin_vel, foot_contact], dim=-1)
