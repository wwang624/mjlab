from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.sensor import BuiltinSensor
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  subtract_frame_transforms,
  quat_rotate_inverse
)

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  pos, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )

  return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  _, ori = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )
  mat = matrix_from_quat(ori)
  return mat[..., :2].reshape(mat.shape[0], -1)


def robot_body_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  pos_b, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )

  return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  _, ori_b = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )
  mat = matrix_from_quat(ori_b)
  return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_projected_gravity(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """返回机器人锚点坐标系下的重力向量（仅反映垂直姿态，不含水平朝向）"""
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    # 世界坐标系中的重力向量（通常为 [0, 0, -9.81] 或 [0, 0, -1] 单位向量）
    gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)
    # 将重力向量旋转到机器人锚点坐标系下
    gravity_b = quat_rotate_inverse(command.robot_anchor_quat_w, gravity_w)
    return gravity_b  # 形状为 (num_envs, 3)，反映机器人相对于重力的倾斜程度


def motion_anchor_projected_gravity(
  env: ManagerBasedRlEnv, command_name: str
) -> torch.Tensor:
  """Reference motion gravity vector expressed in the motion anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  gravity_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(
    env.num_envs, 1
  )
  return quat_rotate_inverse(command.anchor_quat_w, gravity_w)


def wbc_mimic_obs(
  env: ManagerBasedRlEnv,
  command_name: str,
  horizon: int = 1,
  frame_interval: int = 5,
) -> torch.Tensor:
  """WBC-style reference observation based only on neighboring motion frames.

  Order follows wbc_fsm: target joint pos, target joint vel, target anchor pos,
  target anchor orientation. Anchor pos/orientation are expressed as the transform
  from the previous reference frame to the current/future reference frame, so this
  does not depend on the robot's globally estimated anchor pose.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  max_time_idx = command.motion.time_step_total - 1
  frame_interval = max(1, int(frame_interval))

  target_joint_pos = []
  target_joint_vel = []
  target_anchor_pos = []
  target_anchor_ori = []

  for i in range(int(horizon)):
    frame_idx = torch.clamp(
      command.time_steps + i * frame_interval, min=0, max=max_time_idx
    )
    last_frame_idx = torch.clamp(frame_idx - frame_interval, min=0, max=max_time_idx)

    target_joint_pos.append(command.motion.joint_pos[frame_idx])
    target_joint_vel.append(command.motion.joint_vel[frame_idx])

    anchor_idx = command.motion_anchor_body_index
    cur_anchor_pos = command.motion.body_pos_w[frame_idx, anchor_idx]
    cur_anchor_quat = command.motion.body_quat_w[frame_idx, anchor_idx]
    last_anchor_pos = command.motion.body_pos_w[last_frame_idx, anchor_idx]
    last_anchor_quat = command.motion.body_quat_w[last_frame_idx, anchor_idx]
    pos_b, quat_b = subtract_frame_transforms(
      last_anchor_pos,
      last_anchor_quat,
      cur_anchor_pos,
      cur_anchor_quat,
    )
    target_anchor_pos.append(pos_b)
    target_anchor_ori.append(matrix_from_quat(quat_b)[..., :2].reshape(env.num_envs, -1))

  return torch.cat(
    [
      torch.cat(target_joint_pos, dim=-1),
      torch.cat(target_joint_vel, dim=-1),
      torch.cat(target_anchor_pos, dim=-1),
      torch.cat(target_anchor_ori, dim=-1),
    ],
    dim=-1,
  )


def wbc_robot_state_obs(
  env: ManagerBasedRlEnv,
  command_name: str,
  biased: bool = True,
) -> torch.Tensor:
  """WBC-style robot state: ang vel, projected gravity, joint pos/vel, actions."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  robot = command.robot
  imu_ang_vel = env.scene["robot/imu_ang_vel"]
  assert isinstance(imu_ang_vel, BuiltinSensor)
  default_joint_pos = robot.data.default_joint_pos
  default_joint_vel = robot.data.default_joint_vel
  assert default_joint_pos is not None
  assert default_joint_vel is not None
  joint_pos = robot.data.joint_pos_biased if biased else robot.data.joint_pos
  joint_pos_rel = joint_pos - default_joint_pos
  joint_vel_rel = robot.data.joint_vel - default_joint_vel
  return torch.cat(
    [
      imu_ang_vel.data,
      robot_anchor_projected_gravity(env, command_name),
      joint_pos_rel,
      joint_vel_rel,
      env.action_manager.action,
    ],
    dim=-1,
  )
