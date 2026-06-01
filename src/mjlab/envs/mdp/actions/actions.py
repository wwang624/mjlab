"""Actions that control actuator transmissions (e.g., joints, tendons, sites)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class BaseActionCfg(ActionTermCfg):
  """Configuration for actions that control actuator transmissions."""

  transmission_type: TransmissionType = TransmissionType.JOINT
  """Type of transmission to control."""

  actuator_names: tuple[str, ...] | list[str]
  """Actuator names to control."""

  scale: float | dict[str, float] = 1.0
  """Action scale. Float or dict mapping actuator names to scales."""

  offset: float | dict[str, float] = 0.0
  """Action offset. Float or dict mapping actuator names to offsets."""

  preserve_order: bool = False
  """Whether to preserve the order of actuator names."""


class BaseAction(ActionTerm):
  """Apply actions to actuator transmissions with scale/offset processing.

  Supports controlling different transmission types (e.g., joints, tendons,
  sites) with configurable affine transformations applied to raw actions.
  """

  cfg: BaseActionCfg
  _entity: Entity

  def __init__(self, cfg: BaseActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    # Find targets based on transmission type.
    target_ids, target_names = self._find_targets(cfg)
    self._target_ids = torch.tensor(target_ids, device=self.device, dtype=torch.long)
    self._target_names = target_names

    self._num_targets = len(target_ids)
    self._action_dim = len(target_ids)

    self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self._processed_actions = torch.zeros_like(self._raw_actions)

    if isinstance(cfg.scale, (float, int)):
      self._scale = float(cfg.scale)
    elif isinstance(cfg.scale, dict):
      self._scale = torch.ones(self.num_envs, self.action_dim, device=self.device)
      index_list, _, value_list = resolve_matching_names_values(
        cfg.scale, self._target_names
      )
      self._scale[:, index_list] = torch.tensor(value_list, device=self.device)
    else:
      raise ValueError(
        f"Unsupported scale type: {type(cfg.scale)}. "
        f"Supported types are float and dict."
      )

    if isinstance(cfg.offset, (float, int)):
      self._offset = float(cfg.offset)
    elif isinstance(cfg.offset, dict):
      self._offset = torch.zeros_like(self._raw_actions)
      index_list, _, value_list = resolve_matching_names_values(
        cfg.offset, self._target_names
      )
      self._offset[:, index_list] = torch.tensor(value_list, device=self.device)
    else:
      raise ValueError(
        f"Unsupported offset type: {type(cfg.offset)}. "
        f"Supported types are float and dict."
      )

  def _find_targets(self, cfg: BaseActionCfg) -> tuple[list[int], list[str]]:
    """Find target IDs and names based on transmission type.

    Args:
      cfg: Action configuration.

    Returns:
      Tuple of (target_ids, target_names).
    """
    if cfg.transmission_type == TransmissionType.JOINT:
      return self._entity.find_joints_by_actuator_names(cfg.actuator_names)
    elif cfg.transmission_type == TransmissionType.TENDON:
      return self._entity.find_tendons(
        cfg.actuator_names, preserve_order=cfg.preserve_order
      )
    elif cfg.transmission_type == TransmissionType.SITE:
      return self._entity.find_sites(
        cfg.actuator_names, preserve_order=cfg.preserve_order
      )
    else:
      raise ValueError(f"Unknown transmission type: {cfg.transmission_type}")

  # Properties.

  @property
  def scale(self) -> torch.Tensor | float:
    """Action scale."""
    return self._scale

  @property
  def offset(self) -> torch.Tensor | float:
    """Action offset."""
    return self._offset

  @property
  def raw_action(self) -> torch.Tensor:
    """Raw actions (before scale/offset)."""
    return self._raw_actions

  @property
  def action_dim(self) -> int:
    """Dimension of the action space."""
    return self._action_dim

  @property
  def target_ids(self) -> torch.Tensor:
    """Target IDs for the controlled transmission."""
    return self._target_ids

  @property
  def target_names(self) -> list[str]:
    """Target names for the controlled transmission."""
    return self._target_names

  def process_actions(
    self, actions: torch.Tensor, motion_offset: torch.Tensor | None = None
  ):
    """Process raw actions by applying scale and offset."""
    del motion_offset
    self._raw_actions[:] = actions
    self._processed_actions = self._raw_actions * self._scale + self._offset

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Reset raw actions to zero for specified environments."""
    self._raw_actions[env_ids] = 0.0


##
# Joint actions.
##


@dataclass(kw_only=True)
class JointPositionActionCfg(BaseActionCfg):
  """Configuration for joint position control."""

  use_default_offset: bool = True

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointPositionAction:
    return JointPositionAction(self, env)


@dataclass(kw_only=True)
class JointPositionVelocityFFActionCfg(BaseActionCfg):
  """Configuration for joint position control with velocity feedforward."""

  use_default_offset: bool = True
  velocity_feedforward_enable: bool = True
  velocity_feedforward_ratio: float | dict[str, float] = 0.0
  velocity_feedforward_alpha: float = 1.0
  velocity_feedforward_clip: float | None = None
  motion_offset_command_name: str | None = None

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointPositionVelocityFFAction:
    return JointPositionVelocityFFAction(self, env)


@dataclass(kw_only=True)
class JointVelocityActionCfg(BaseActionCfg):
  """Configuration for joint velocity control."""

  use_default_offset: bool = True

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointVelocityAction:
    return JointVelocityAction(self, env)


@dataclass(kw_only=True)
class JointEffortActionCfg(BaseActionCfg):
  """Configuration for joint effort (torque) control."""

  def __post_init__(self):
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> JointEffortAction:
    return JointEffortAction(self, env)


class JointPositionAction(BaseAction):
  """Control joints via position targets."""

  def __init__(self, cfg: JointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    if cfg.use_default_offset:
      self._offset = self._entity.data.default_joint_pos[:, self._target_ids].clone()

  def apply_actions(self) -> None:
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)



class JointPositionVelocityFFAction(BaseAction):
  """Control joints via position targets with velocity feedforward."""

  def __init__(self, cfg: JointPositionVelocityFFActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    if cfg.use_default_offset:
      self._offset = self._entity.data.default_joint_pos[:, self._target_ids].clone()
    self._motion_offset_command_name = cfg.motion_offset_command_name

    self._ff_enable = bool(cfg.velocity_feedforward_enable)
    self._ff_alpha = float(cfg.velocity_feedforward_alpha)
    self._ff_alpha = max(0.0, min(1.0, self._ff_alpha))
    ff_clip = cfg.velocity_feedforward_clip
    self._ff_clip = float(ff_clip) if ff_clip is not None and ff_clip > 0.0 else None
    self._ff_ratio = self._build_ratio(cfg.velocity_feedforward_ratio)

    default_pos = self._entity.data.default_joint_pos[:, self._target_ids].clone()
    self._last_target_pos = default_pos.clone()
    self._target_vel_ff = torch.zeros_like(default_pos)
    self._joint_vel_target = torch.zeros_like(default_pos)
    self._needs_ff_reset = torch.full(
      (self.num_envs,),
      self._motion_offset_command_name is not None,
      dtype=torch.bool,
      device=self.device,
    )

  def _build_ratio(self, ratio_cfg: float | dict[str, float]) -> torch.Tensor | float:
    if isinstance(ratio_cfg, (float, int)):
      return float(ratio_cfg)
    if isinstance(ratio_cfg, dict):
      ratio = torch.zeros(self.num_envs, self.action_dim, device=self.device)
      index_list, _, value_list = resolve_matching_names_values(
        ratio_cfg, self._target_names
      )
      if len(index_list) != self.action_dim:
        raise ValueError(
          "velocity_feedforward_ratio does not cover all joint targets. "
          f"Expected {self.action_dim}, got {len(index_list)}."
        )
      ratio[:, index_list] = torch.tensor(value_list, device=self.device)
      return ratio
    raise ValueError(
      f"Unsupported velocity_feedforward_ratio type: {type(ratio_cfg)}. "
      "Supported types are float and dict."
    )

  def _resolve_offset(self, motion_offset: torch.Tensor | None) -> torch.Tensor | float:
    if self._motion_offset_command_name is None:
      return self._offset
    if motion_offset is None:
      command = self._env.command_manager.get_term(self._motion_offset_command_name)
      motion_offset = command.joint_pos_next
    if motion_offset.shape[-1] != self._entity.data.joint_pos.shape[-1]:
      raise ValueError(
        "Motion offset joint dimension does not match robot joints: "
        f"{motion_offset.shape[-1]} != {self._entity.data.joint_pos.shape[-1]}."
      )
    return motion_offset[:, self._target_ids]

  def process_actions(
    self, actions: torch.Tensor, motion_offset: torch.Tensor | None = None
  ):
    self._raw_actions[:] = actions
    self._processed_actions = (
      self._raw_actions * self._scale + self._resolve_offset(motion_offset)
    )

    if self._ff_enable:
      if self._motion_offset_command_name is not None and torch.any(
        self._needs_ff_reset
      ):
        self._last_target_pos[self._needs_ff_reset] = self._processed_actions[
          self._needs_ff_reset
        ]
        self._needs_ff_reset[:] = False
      target_joint_vel = (
        self._processed_actions - self._last_target_pos
      ) / self._env.step_dt
      self._target_vel_ff += self._ff_alpha * (
        target_joint_vel - self._target_vel_ff
      )
      if isinstance(self._ff_ratio, torch.Tensor):
        joint_vel_target = self._target_vel_ff * self._ff_ratio
      else:
        joint_vel_target = self._target_vel_ff * self._ff_ratio
      if self._ff_clip is not None:
        joint_vel_target = torch.clamp(
          joint_vel_target, -self._ff_clip, self._ff_clip
        )
      self._joint_vel_target = joint_vel_target

    self._last_target_pos.copy_(self._processed_actions)

  def apply_actions(self) -> None:
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    target = self._processed_actions - encoder_bias
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
    if self._ff_enable:
      self._entity.set_joint_velocity_target(
        self._joint_vel_target, joint_ids=self._target_ids
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids=env_ids)
    if env_ids is None:
      env_ids = slice(None)
    default_pos = self._entity.data.default_joint_pos[:, self._target_ids]
    self._last_target_pos[env_ids] = default_pos[env_ids]
    self._target_vel_ff[env_ids] = 0.0
    self._joint_vel_target[env_ids] = 0.0
    self._needs_ff_reset[env_ids] = True

class JointVelocityAction(BaseAction):
  """Control joints via velocity targets."""

  def __init__(self, cfg: JointVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

    if cfg.use_default_offset:
      self._offset = self._entity.data.default_joint_vel[:, self._target_ids].clone()

  def apply_actions(self) -> None:
    self._entity.set_joint_velocity_target(
      self._processed_actions, joint_ids=self._target_ids
    )


class JointEffortAction(BaseAction):
  """Control joints via effort (torque) targets."""

  def __init__(self, cfg: JointEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    self._entity.set_joint_effort_target(
      self._processed_actions, joint_ids=self._target_ids
    )


##
# Tendon actions.
##


@dataclass(kw_only=True)
class TendonLengthActionCfg(BaseActionCfg):
  """Configuration for tendon length control."""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonLengthAction:
    return TendonLengthAction(self, env)


@dataclass(kw_only=True)
class TendonVelocityActionCfg(BaseActionCfg):
  """Configuration for tendon velocity control."""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonVelocityAction:
    return TendonVelocityAction(self, env)


@dataclass(kw_only=True)
class TendonEffortActionCfg(BaseActionCfg):
  """Configuration for tendon effort control."""

  def __post_init__(self):
    self.transmission_type = TransmissionType.TENDON

  def build(self, env: ManagerBasedRlEnv) -> TendonEffortAction:
    return TendonEffortAction(self, env)


class TendonLengthAction(BaseAction):
  """Control tendons via length targets."""

  def __init__(self, cfg: TendonLengthActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    self._entity.set_tendon_len_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


class TendonVelocityAction(BaseAction):
  """Control tendons via velocity targets."""

  def __init__(self, cfg: TendonVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    self._entity.set_tendon_vel_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


class TendonEffortAction(BaseAction):
  """Control tendons via effort targets."""

  def __init__(self, cfg: TendonEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    self._entity.set_tendon_effort_target(
      self._processed_actions, tendon_ids=self._target_ids
    )


##
# Site actions.
##


@dataclass(kw_only=True)
class SiteEffortActionCfg(BaseActionCfg):
  """Configuration for site effort control."""

  def __post_init__(self):
    self.transmission_type = TransmissionType.SITE

  def build(self, env: ManagerBasedRlEnv) -> SiteEffortAction:
    return SiteEffortAction(self, env)


class SiteEffortAction(BaseAction):
  """Control sites via effort targets."""

  def __init__(self, cfg: SiteEffortActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)

  def apply_actions(self) -> None:
    self._entity.set_site_effort_target(
      self._processed_actions, site_ids=self._target_ids
    )
