from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_error_magnitude, quat_rotate_inverse

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _get_body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if (body_names is None) or (name in body_names)
  ]


def motion_global_anchor_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(
    torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1
  )
  return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
  return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_pos_relative_w[:, body_indexes]
      - command.robot_body_pos_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = (
    quat_error_magnitude(
      command.body_quat_relative_w[:, body_indexes],
      command.robot_body_quat_w[:, body_indexes],
    )
    ** 2
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_lin_vel_w[:, body_indexes]
      - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_ang_vel_w[:, body_indexes]
      - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def self_collision_cost(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Cost that returns the number of self-collisions detected by a sensor."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return sensor.data.found.squeeze(-1)


def _get_contact_mask(
  command: MotionCommand, contact_name: str, mask_index: int | None = None
) -> torch.Tensor:
  if mask_index is None:
    mask_index = command.motion.ref_contact_names.index(contact_name)
  return command.ref_contact_mask[:, mask_index].float()


def masked_support_contact_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  contact_name: str,
  mask_index: int | None = None,
) -> torch.Tensor:
  """Reward ground contact only during reference-mask support frames."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  mask = _get_contact_mask(command, contact_name, mask_index)
  in_contact = torch.any(contact_sensor.data.found > 0, dim=-1).float()
  return mask * in_contact


def masked_support_force_reward(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  contact_name: str,
  force_scale: float,
  mask_index: int | None = None,
) -> torch.Tensor:
  """Reward bounded support force only during reference-mask support frames."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.force is not None
  mask = _get_contact_mask(command, contact_name, mask_index)
  force_mag = torch.norm(contact_sensor.data.force, dim=-1).sum(dim=-1)
  return mask * torch.tanh(force_mag / force_scale)


def masked_support_slip_cost(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  contact_name: str,
  asset_cfg: SceneEntityCfg,
  mask_index: int | None = None,
) -> torch.Tensor:
  """Penalize xy sliding of support geoms during masked ground contact."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  contact_sensor: ContactSensor = env.scene[sensor_name]
  asset = env.scene[asset_cfg.name]
  assert contact_sensor.data.found is not None
  mask = _get_contact_mask(command, contact_name, mask_index)
  in_contact = (contact_sensor.data.found > 0).float()
  geom_vel_xy = asset.data.geom_lin_vel_w[:, asset_cfg.geom_ids, :2]
  slip = torch.sum(torch.square(torch.norm(geom_vel_xy, dim=-1)) * in_contact, dim=-1)
  return mask * slip


def feet_height(env:ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...] | None = None,) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  motion_feet_height = command.body_pos_w[:, body_indexes, 2]
  robot_feet_height = command.robot_body_pos_w[:, body_indexes, 2]
  error = torch.sum(
    torch.square(robot_feet_height - motion_feet_height), dim=1
  )
  
  return error

def anchor_gravity_alignment_reward(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    """奖励机器人锚点坐标系下重力向量与垂直方向的对齐（仅关心是否站稳，不关心水平朝向）"""
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    # 世界坐标系重力向量（单位向量）
    gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)
    # 机器人坐标系下的重力向量
    gravity_b = quat_rotate_inverse(command.robot_anchor_quat_w, gravity_w)
    # 期望的机器人坐标系重力向量（垂直向下：[0, 0, -1]）
    desired_gravity_b = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)
    # 计算重力向量对齐误差（仅关心垂直方向是否稳定）
    error = torch.sum(torch.square(gravity_b - desired_gravity_b), dim=-1)
    return torch.exp(-error / std**2)  # 误差越小，奖励越高


def anchor_motion_gravity_alignment_reward(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward robot anchor projected gravity matching the reference motion anchor."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(
    env.num_envs, 1
  )
  motion_gravity_b = quat_rotate_inverse(command.anchor_quat_w, gravity_w)
  robot_gravity_b = quat_rotate_inverse(command.robot_anchor_quat_w, gravity_w)
  error = torch.sum(torch.square(robot_gravity_b - motion_gravity_b), dim=-1)
  return torch.exp(-error / std**2)


def anchor_motion_gravity_z_alignment_reward(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Reward matching the z component used by the WBC runtime safety check."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(
    env.num_envs, 1
  )
  motion_gravity_b = quat_rotate_inverse(command.anchor_quat_w, gravity_w)
  robot_gravity_b = quat_rotate_inverse(command.robot_anchor_quat_w, gravity_w)
  error = torch.square(robot_gravity_b[:, 2] - motion_gravity_b[:, 2])
  return torch.exp(-error / std**2)
