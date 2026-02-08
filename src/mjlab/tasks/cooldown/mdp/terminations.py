from __future__ import annotations

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.envs.mdp import terminations as base_terms


def invincible_wrapper(
  condition: torch.Tensor, env, invincible_steps: int
) -> torch.Tensor:
  """Mask out terminations for early steps."""
  return condition & (env.episode_length_buf > invincible_steps)


def root_height_below_minimum_invincible(
  env,
  minimum_height: float,
  invincible_steps: int = 10,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
  cond = base_terms.root_height_below_minimum(env, minimum_height, asset_cfg)
  return invincible_wrapper(cond, env, invincible_steps)


def bad_orientation_invincible(
  env,
  limit_angle: float,
  invincible_steps: int = 10,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
  cond = base_terms.bad_orientation(env, limit_angle, asset_cfg)
  return invincible_wrapper(cond, env, invincible_steps)
