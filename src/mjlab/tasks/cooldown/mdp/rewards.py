"""Cooldown-specific reward helpers."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.action_manager import ActionManager


def reward_mask_by_motion_frame(
  env, bins: Sequence[Tuple[int, int, float]], command_name: str = "motion"
) -> torch.Tensor:
  """Return per-env reward mask based on current motion frame.

  Args:
    env: ManagerBasedRlEnv.
    bins: Sequence of (start_frame, end_frame, weight). Inclusive start, exclusive end.
    command_name: Name of the motion command term.
  """
  motion = env.command_manager.get_term(command_name)
  time_steps = motion.time_steps  # (num_envs,)
  mask = torch.zeros_like(time_steps, dtype=torch.float)
  for start, end, weight in bins:
    selector = (time_steps >= start) & (time_steps < end)
    mask = mask + selector.float() * float(weight)
  # If frames fall outside provided bins, leave weight 0.0 (or you can add a catch-all bin).
  return mask


def set_reward_mask_by_motion_frame(
  env, env_ids, bins: Sequence[Tuple[int, int, float]], command_name: str = "motion"
):
  """Set env.reward_mask_fn to apply a frame-based mask for all reward terms."""

  def _mask_fn(term_name: str):
    return reward_mask_by_motion_frame(env, bins=bins, command_name=command_name)

  env.reward_mask_fn = _mask_fn


def set_reward_phase_mask(
  env,
  env_ids=None,
  warmup_steps: int = 50,
  ramp_steps: int = 50,
  tracking_terms: tuple[str, ...] = (
    "motion_global_root_pos",
    "motion_global_root_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
  ),
):
  """课程学习风格的渐变mask：warmup阶段完全禁用tracking reward，然后逐渐增加权重。

  这种设计让策略先专注于学习稳定性，再逐步学习motion tracking。

  Args:
    env: 环境实例
    env_ids: 环境ID（未使用，保持接口兼容）
    warmup_steps: 完全禁用tracking reward的步数
    ramp_steps: 从0到1渐变的步数
    tracking_terms: 需要应用mask的tracking reward名称
  """

  def _mask_fn(term_name: str):
    steps = env.episode_length_buf
    if term_name in tracking_terms:
      # warmup阶段: mask=0，ramp阶段: 线性从0到1，之后: mask=1
      progress = (steps.float() - warmup_steps).clamp(0, ramp_steps) / max(ramp_steps, 1)
      return progress
    return torch.ones_like(steps, dtype=torch.float)

  env.reward_mask_fn = _mask_fn


def smooth_root_motion_reward(
  env,
  std_lin: float = 0.5,
  std_ang: float = 1.0,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Reward for low root linear/angular velocity (encourages gentle transitions)."""
  asset: Entity = env.scene[asset_cfg.name]
  lin_vel = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  ang_vel = torch.norm(asset.data.root_link_ang_vel_w, dim=-1)
  return torch.exp(-(lin_vel**2) / (std_lin**2)) * torch.exp(
    -(ang_vel**2) / (std_ang**2)
  )


def smooth_joint_velocity_reward(
  env,
  std: float = 0.5,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Reward for small joint velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_vel = asset.data.joint_vel
  vel_norm = torch.norm(joint_vel, dim=-1)
  return torch.exp(-(vel_norm**2) / (std**2))


def upright_reward(
  env, std: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  g_b = asset.data.projected_gravity_b
  # Desired gravity_b = (0,0,-1); error via angle cos.
  cos_err = -g_b[:, 2].clamp(-1.0, 1.0)
  return torch.exp(-(torch.acos(cos_err) ** 2) / (std**2))


def brake_root_velocity_reward(
  env,
  std_lin: float = 0.5,
  std_ang: float = 1.0,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  lin_vel = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  ang_vel = torch.norm(asset.data.root_link_ang_vel_w, dim=-1)
  return torch.exp(-(lin_vel**2) / (std_lin**2)) * torch.exp(
    -(ang_vel**2) / (std_ang**2)
  )


def action_jerk_penalty(env, std: float = 1.0) -> torch.Tensor:
  """Penalty for high action jerk (second difference)."""
  am: ActionManager = env.action_manager
  jerk = torch.norm(am.action - 2 * am.prev_action + am.prev_prev_action, dim=-1)
  return torch.exp(-(jerk**2) / (std**2))


def joint_torque_penalty(
  env,
  threshold_ratio: float = 0.8,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """惩罚过大的执行器力（力矩），防止策略用大力矩"硬刹车"。

  使用actuator_force获取当前执行器力，使用forcerange获取限制。

  Args:
    env: 环境实例
    threshold_ratio: 力矩阈值比例（相对于最大力矩）。超过此比例的部分会被惩罚。
    asset_cfg: 机器人配置

  Returns:
    惩罚值（0到1之间，0表示无惩罚，接近1表示最大惩罚）
  """
  asset: Entity = env.scene[asset_cfg.name]
  # 获取当前执行器力
  actuator_forces = asset.data.actuator_force  # (num_envs, nu)
  # 获取执行器力范围限制 (num_envs, nu, 2) -> 取最大值
  forcerange = env.sim.model.actuator_forcerange[:, asset.indexing.ctrl_ids]
  max_force = forcerange[..., 1]  # 取正向限制
  # 计算相对力（相对于限制）
  relative_forces = torch.abs(actuator_forces) / (torch.abs(max_force) + 1e-8)
  # 超过阈值的部分
  excess = (relative_forces - threshold_ratio).clamp(min=0)
  # 返回平均超额比例
  return excess.mean(dim=-1)


def joint_acceleration_penalty(
  env,
  std: float = 50.0,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """惩罚过大的关节加速度，鼓励平滑的动作过渡。

  使用joint_acc属性获取关节加速度。

  Args:
    env: 环境实例
    std: 标准差参数，控制惩罚的敏感度
    asset_cfg: 机器人配置

  Returns:
    归一化的加速度范数（作为惩罚值）
  """
  asset: Entity = env.scene[asset_cfg.name]
  # 获取关节加速度
  joint_acc = asset.data.joint_acc  # (num_envs, nv)
  # L2范数
  acc_norm = torch.norm(joint_acc, dim=-1)
  # 返回归一化的加速度（作为惩罚值）
  return acc_norm / std

