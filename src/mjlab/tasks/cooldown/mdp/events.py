"""Cooldown-specific reset utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_NPZ_CACHE: dict[Path, dict[str, np.ndarray]] = {}
_TORCH_CACHE: dict[tuple[Path, str], dict[str, torch.Tensor]] = {}


def _load_npz(path: Path) -> dict[str, np.ndarray]:
  if path not in _NPZ_CACHE:
    if not path.exists():
      raise FileNotFoundError(f"Motion dataset not found: {path}")
    data = np.load(path)
    _NPZ_CACHE[path] = {k: v.copy() for k, v in data.items()}
  return _NPZ_CACHE[path]


def _get_dataset_tensors(path: str | Path, device: str) -> dict[str, torch.Tensor]:
  path = Path(path)
  key = (path, device)
  if key not in _TORCH_CACHE:
    npz = _load_npz(path)
    _TORCH_CACHE[key] = {k: torch.as_tensor(v, device=device) for k, v in npz.items()}
  return _TORCH_CACHE[key]


def reset_from_motion_datasets(
  env,
  env_ids: torch.Tensor | None,
  dataset_paths: Sequence[str],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  pos_noise_range: tuple[float, float] | None = None,
  use_dataset_root_pos: bool = False,
) -> None:
  """从motion数据集中随机采样帧来重置环境。

  不进行任何筛选，直接随机采样，保证数据多样性。

  Args:
    env: ManagerBasedRlEnv 实例。
    env_ids: 需要重置的环境ID。如果为None，重置所有环境。
    dataset_paths: 用于采样的npz motion文件路径序列。
    asset_cfg: 场景实体配置（默认为robot）。
    pos_noise_range: 可选的位置噪声范围，添加到env origin。
    use_dataset_root_pos: 如果为True，使用数据集中的root位置（加上env origin/噪声）。
      如果为False，root位置对齐到env origin（加上噪声）。
  """
  if len(dataset_paths) == 0:
    raise ValueError("reset_from_motion_datasets requires at least one dataset path.")

  if env_ids is None:
    env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  elif isinstance(env_ids, slice):
    env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[
      env_ids
    ]
  else:
    env_ids_t = env_ids.to(env.device, dtype=torch.long)

  asset: Entity = env.scene[asset_cfg.name]
  device = env.device

  # 确定关节选择
  joint_ids = asset_cfg.joint_ids
  if isinstance(joint_ids, list):
    joint_ids = torch.tensor(joint_ids, device=device, dtype=torch.long)

  joint_dim = asset.num_joints if isinstance(joint_ids, slice) else len(joint_ids)

  # 分配缓冲区
  root_state = torch.zeros((len(env_ids_t), 13), device=device)
  joint_pos = torch.zeros((len(env_ids_t), joint_dim), device=device)
  joint_vel = torch.zeros((len(env_ids_t), joint_dim), device=device)

  env_origins = env.scene.env_origins[env_ids_t]
  if pos_noise_range is not None:
    noise = sample_uniform(
      pos_noise_range[0], pos_noise_range[1], env_origins.shape, device=device
    )
  else:
    noise = torch.zeros_like(env_origins)

  num_datasets = len(dataset_paths)
  dataset_indices = torch.randint(num_datasets, (len(env_ids_t),), device=device)
  frame_ids_all = torch.zeros(len(env_ids_t), device=device, dtype=torch.long)

  for ds_idx, ds_path in enumerate(dataset_paths):
    mask = dataset_indices == ds_idx
    if not mask.any():
      continue
    data = _get_dataset_tensors(ds_path, device=device)
    num_frames = data["joint_pos"].shape[0]
    needed = int(mask.sum().item())
    
    # 直接随机采样，不进行任何筛选
    frame_ids = torch.randint(num_frames, (needed,), device=device)
    frame_ids_all[mask] = frame_ids

    if use_dataset_root_pos:
      root_state[mask, 0:3] = (
        data["body_pos_w"][frame_ids, 0] + env_origins[mask] + noise[mask]
      )
    else:
      # Align root position to env origin (optionally with noise) to avoid large anchor offsets.
      root_state[mask, 0:3] = env_origins[mask] + noise[mask]
    # print(data["body_pos_w"][frame_ids, 0])
    root_state[mask, 3:7] = data["body_quat_w"][frame_ids, 0]
    root_state[mask, 7:10] = data["body_lin_vel_w"][frame_ids, 0]
    root_state[mask, 10:13] = data["body_ang_vel_w"][frame_ids, 0]

    joint_pos[mask] = data["joint_pos"][frame_ids, :]
    joint_vel[mask] = data["joint_vel"][frame_ids, :]

  asset.write_root_state_to_sim(root_state, env_ids=env_ids_t)
  asset.write_joint_state_to_sim(
    joint_pos.view(len(env_ids_t), -1),
    joint_vel.view(len(env_ids_t), -1),
    env_ids=env_ids_t,
    joint_ids=joint_ids,
  )
