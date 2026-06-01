"""Shared utilities for ONNX policy export across RL tasks."""

import onnx
import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import (
  JointPositionAction,
  JointPositionVelocityFFAction,
)


def _get_pd_from_actuators(robot: Entity) -> tuple[list[float], list[float]] | None:
  """Try to fetch PD gains from actuator instances.

  Returns (kp, kd) in natural joint order if available, otherwise None.
  """
  if not robot.actuators:
    return None
  try:
    from mjlab.actuator.delayed_actuator import DelayedActuator
  except Exception:
    DelayedActuator = None  # type: ignore[assignment]
  name_to_index = {name: i for i, name in enumerate(robot.joint_names)}
  kp = [None] * len(robot.joint_names)
  kd = [None] * len(robot.joint_names)

  for act in robot.actuators:
    if DelayedActuator is not None and isinstance(act, DelayedActuator):
      act = act.base_actuator
    stiffness = getattr(act, "default_stiffness", None)
    damping = getattr(act, "default_damping", None)
    if stiffness is None:
      stiffness = getattr(act, "stiffness", None)
    if damping is None:
      damping = getattr(act, "damping", None)
    if stiffness is None or damping is None:
      continue

    if isinstance(stiffness, torch.Tensor):
      stiffness_vals = stiffness[0].detach().cpu().tolist()
    else:
      stiffness_vals = [float(stiffness)] * len(act.target_names)
    if isinstance(damping, torch.Tensor):
      damping_vals = damping[0].detach().cpu().tolist()
    else:
      damping_vals = [float(damping)] * len(act.target_names)

    for name, kpv, kdv in zip(act.target_names, stiffness_vals, damping_vals):
      joint_name = name.split("/")[-1]
      idx = name_to_index.get(joint_name)
      if idx is not None:
        kp[idx] = float(kpv)
        kd[idx] = float(kdv)

  if any(v is None for v in kp) or any(v is None for v in kd):
    return None
  return [float(v) for v in kp], [float(v) for v in kd]


def list_to_csv_str(arr, *, decimals: int = 3, delimiter: str = ",") -> str:
  """Convert list to CSV string with specified decimal precision."""
  fmt = f"{{:.{decimals}f}}"
  return delimiter.join(
    fmt.format(x)
    if isinstance(x, (int, float))
    else str(x)  # numbers → format, strings → as-is
    for x in arr
  )


def get_base_metadata(
  env: ManagerBasedRlEnv, run_path: str
) -> dict[str, list | str | float]:
  """Get base metadata common to all RL policy exports.

  Args:
    env: The RL environment.
    run_path: W&B run path or other identifier.

  Returns:
    Dictionary of metadata fields that are common across all tasks.
  """
  robot: Entity = env.scene["robot"]
  joint_action = env.action_manager.get_term("joint_pos")
  assert isinstance(joint_action, (JointPositionAction, JointPositionVelocityFFAction))
  # Build mapping from joint name to actuator ID for natural joint order.
  # Each spec actuator controls exactly one joint (via its target field).
  joint_name_to_ctrl_id = {}
  for actuator in robot.spec.actuators:
    joint_name = actuator.target.split("/")[-1]
    joint_name_to_ctrl_id[joint_name] = actuator.id
  # Get actuator IDs in natural joint order (same order as robot.joint_names).
  ctrl_ids_natural = [
    joint_name_to_ctrl_id[jname]
    for jname in robot.joint_names  # global joint order
    if jname in joint_name_to_ctrl_id  # skip non-actuated joints
  ]
  joint_stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids_natural, 0]
  joint_damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids_natural, 2]
  pd_from_actuators = _get_pd_from_actuators(robot)
  if pd_from_actuators is not None:
    joint_stiffness, joint_damping = pd_from_actuators
  metadata: dict[str, list | str | float] = {
    "run_path": run_path,
    "joint_names": list(robot.joint_names),
    "joint_stiffness": joint_stiffness.tolist()
    if isinstance(joint_stiffness, torch.Tensor)
    else list(joint_stiffness),
    "joint_damping": joint_damping.tolist()
    if isinstance(joint_damping, torch.Tensor)
    else list(joint_damping),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "command_names": list(env.command_manager.active_terms),
    "observation_names": env.observation_manager.active_terms["actor"],
    "action_scale": joint_action._scale[0].cpu().tolist()
    if isinstance(joint_action._scale, torch.Tensor)
    else joint_action._scale,
  }

  # Optional tracking-specific metadata (used by deployment to compute anchor orientation).
  try:
    if "motion" in env.command_manager.active_terms:
      motion_cmd = env.command_manager.get_term("motion")
      cfg = getattr(motion_cmd, "cfg", None)
      anchor_body_name = getattr(cfg, "anchor_body_name", "")
      body_names = list(getattr(cfg, "body_names", ()))
      if anchor_body_name:
        metadata["anchor_body_name"] = anchor_body_name
      if body_names:
        metadata["body_names"] = body_names
  except Exception:
    pass

  return metadata


def attach_metadata_to_onnx(
  onnx_path: str, metadata: dict[str, list | str | float]
) -> None:
  """Attach metadata to an ONNX model file.

  Args:
    onnx_path: Path to the ONNX model file.
    metadata: Dictionary of metadata key-value pairs to attach.
  """
  model = onnx.load(onnx_path)

  for k, v in metadata.items():
    entry = onnx.StringStringEntryProto()
    entry.key = k
    entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
    model.metadata_props.append(entry)

  onnx.save(model, onnx_path)
