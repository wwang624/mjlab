import os
from copy import deepcopy
import math

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from torch import nn

import wandb

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.config import ResidualPolicyCfg
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner, _migrate_actor_std_parameter
from mjlab.tasks.velocity import mdp


class _OnnxResidualPolicyModel(nn.Module):
  """ONNX wrapper that exports separate base and residual policy branches."""

  def __init__(
    self,
    base_policy: nn.Module,
    residual_policy: nn.Module,
    action_dim: int,
    base_action_obs_dim: int,
    residual_action_scale: float,
  ):
    super().__init__()
    self.base_policy = base_policy
    self.residual_policy = residual_policy
    self.action_dim = action_dim
    self.base_action_obs_dim = base_action_obs_dim
    self.residual_action_scale = residual_action_scale

    if base_action_obs_dim < 0:
      raise ValueError("base_action_obs_dim must be non-negative.")
    if base_action_obs_dim > 0 and base_action_obs_dim % action_dim != 0:
      raise ValueError(
        "base_action_obs_dim must be divisible by action_dim for history-aware export."
      )

  def forward(
    self, residual_obs: torch.Tensor, base_obs: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    base_action = self.base_policy(base_obs)

    if self.base_action_obs_dim > 0:
      raw_obs = residual_obs[:, :-self.base_action_obs_dim]
      if self.base_action_obs_dim == self.action_dim:
        base_action_obs = base_action
      else:
        base_action_history = residual_obs[:, -self.base_action_obs_dim :]
        base_action_obs = torch.cat(
          [base_action_history[:, :-self.action_dim], base_action], dim=-1
        )
      real_residual_obs = torch.cat([raw_obs, base_action_obs], dim=-1)
    else:
      real_residual_obs = residual_obs

    residual_action = self.residual_policy(real_residual_obs) * self.residual_action_scale
    total_action = base_action + residual_action
    return total_action, base_action, residual_action


def configure_velocity_residual_env(
  env_cfg: ManagerBasedRlEnvCfg,
  residual_cfg: ResidualPolicyCfg,
  *,
  apply_post_training_hook: bool = True,
) -> None:
  """Augment a velocity env config for residual post-training."""
  if not residual_cfg.enabled:
    return

  if apply_post_training_hook:
    profile = getattr(env_cfg, "residual_post_training_profile", None)
    if profile == "saya_12dof_flat":
      from mjlab.tasks.velocity.config.saya_12dof.env_cfgs import (
        configure_saya_12dof_residual_post_training,
      )

      configure_saya_12dof_residual_post_training(env_cfg)

  actor_group = env_cfg.observations["actor"]
  critic_group = env_cfg.observations["critic"]
  base_obs_group = residual_cfg.base_obs_group
  residual_obs_group = residual_cfg.residual_obs_group

  if base_obs_group not in env_cfg.observations:
    env_cfg.observations[base_obs_group] = deepcopy(actor_group)
  base_group = env_cfg.observations[base_obs_group]

  if residual_obs_group == "actor":
    residual_group = actor_group
  else:
    if residual_obs_group not in env_cfg.observations:
      env_cfg.observations[residual_obs_group] = deepcopy(actor_group)
    residual_group = env_cfg.observations[residual_obs_group]

  if "actions" in base_group.terms:
    base_actions_term = deepcopy(base_group.terms["actions"])
    base_actions_term.func = mdp.residual_last_base_action
    base_group.terms["actions"] = base_actions_term

  if "actions" in residual_group.terms:
    residual_actions_term = deepcopy(residual_group.terms["actions"])
    residual_actions_term.func = mdp.residual_last_total_action
    residual_group.terms["actions"] = residual_actions_term

  if "actions" in critic_group.terms:
    critic_actions_term = deepcopy(critic_group.terms["actions"])
    critic_actions_term.func = mdp.residual_last_total_action
    critic_group.terms["actions"] = critic_actions_term

  if residual_cfg.include_base_action_in_actor_obs:
    residual_group.terms.setdefault(
      "base_action", ObservationTermCfg(func=mdp.residual_base_action)
    )
  if residual_cfg.include_base_action_in_critic_obs:
    critic_group.terms.setdefault(
      "base_action", ObservationTermCfg(func=mdp.residual_base_action)
    )
  if residual_obs_group != base_obs_group:
    residual_group.share_terms_from = base_obs_group

  env_cfg.rewards.setdefault(
    "residual_action_l2",
    RewardTermCfg(func=mdp.residual_action_l2, weight=-0.02),
  )


def _extract_actor_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
  if "actor_state_dict" in checkpoint:
    actor_state_dict = dict(checkpoint["actor_state_dict"])
    _migrate_actor_std_parameter(actor_state_dict)
    return actor_state_dict

  if "model_state_dict" not in checkpoint:
    raise KeyError("Checkpoint is missing 'actor_state_dict' and legacy 'model_state_dict'.")

  actor_state_dict: dict[str, torch.Tensor] = {}
  model_state_dict = checkpoint["model_state_dict"]
  for key, value in model_state_dict.items():
    if key.startswith("actor."):
      actor_state_dict[key.replace("actor.", "mlp.")] = value
    elif key.startswith("actor_obs_normalizer."):
      actor_state_dict[key.replace("actor_obs_normalizer.", "obs_normalizer.")] = value
    elif key in ["std", "log_std"]:
      actor_state_dict[key] = value
  _migrate_actor_std_parameter(actor_state_dict)
  return actor_state_dict


def _build_base_actor(
  env: RslRlVecEnvWrapper,
  actor_cfg: dict,
  obs_group: str,
) -> MLPModel:
  if actor_cfg.get("class_name", "MLPModel") != "MLPModel":
    raise ValueError("Residual post-training currently supports only MLPModel actors.")

  obs_dim_cfg = env.unwrapped.observation_manager.group_obs_dim[obs_group]
  if not isinstance(obs_dim_cfg, tuple):
    raise TypeError(f"Observation group '{obs_group}' must be concatenated for residual post-training.")
  obs_dim = int(obs_dim_cfg[0])

  obs = TensorDict({obs_group: torch.zeros(1, obs_dim, device=env.device)})
  return MLPModel(
    obs=obs,
    obs_groups={obs_group: (obs_group,)},
    obs_set=obs_group,
    output_dim=env.num_actions,
    hidden_dims=list(actor_cfg["hidden_dims"]),
    activation=actor_cfg["activation"],
    obs_normalization=actor_cfg["obs_normalization"],
    stochastic=actor_cfg["stochastic"],
  )


def _build_export_model(
  base_policy: nn.Module,
  residual_policy: nn.Module,
  action_dim: int,
  base_action_obs_dim: int,
  residual_action_scale: float,
) -> _OnnxResidualPolicyModel:
  model = _OnnxResidualPolicyModel(
    base_policy,
    residual_policy,
    action_dim,
    base_action_obs_dim,
    residual_action_scale,
  )
  model.eval()
  return model


def _get_group_term_obs_dim(
  env: RslRlVecEnvWrapper,
  group_name: str,
  term_name: str,
) -> int:
  term_names = env.unwrapped.observation_manager.active_terms[group_name]
  if term_name not in term_names:
    return 0

  term_index = term_names.index(term_name)
  term_dims = env.unwrapped.observation_manager.group_obs_term_dim[group_name][term_index]
  return int(math.prod(term_dims))


def _zero_init_last_linear(module: nn.Module) -> None:
  """Zero-initialize the final linear layer to start from pure base actions."""
  last_linear: nn.Linear | None = None
  for child in module.modules():
    if isinstance(child, nn.Linear):
      last_linear = child
  if last_linear is None:
    raise ValueError("Module has no linear layer to zero-initialize.")
  nn.init.zeros_(last_linear.weight)
  if last_linear.bias is not None:
    nn.init.zeros_(last_linear.bias)


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ):
    base_actor_cfg = deepcopy(train_cfg["actor"])
    residual_cfg = train_cfg.pop("residual", {})
    self._residual_cfg = residual_cfg
    self._residual_enabled = bool(residual_cfg.get("enabled", False))
    self._residual_policy_obs_group = residual_cfg.get("residual_obs_group", "residual_actor")
    if self._residual_enabled:
      train_cfg["actor"] = deepcopy(residual_cfg["actor"])
      train_cfg["critic"] = deepcopy(residual_cfg["critic"])
      obs_groups = deepcopy(train_cfg.get("obs_groups", {"actor": ("actor",), "critic": ("critic",)}))
      obs_groups["actor"] = (self._residual_policy_obs_group,)
      train_cfg["obs_groups"] = obs_groups
    super().__init__(env, train_cfg, log_dir, device)
    self._residual_base_obs_group = residual_cfg.get("base_obs_group", "base_actor")
    self._residual_base_policy_model: nn.Module | None = None
    if self._residual_enabled:
      policy = self.alg.get_policy()
      actor = getattr(policy, "actor", None)
      _zero_init_last_linear(actor if isinstance(actor, nn.Module) else policy)
      self._configure_residual_base_policy(base_actor_cfg, residual_cfg)

  def _configure_residual_base_policy(self, actor_cfg: dict, residual_cfg: dict) -> None:
    base_checkpoint_path = residual_cfg.get("base_checkpoint_path")
    if not base_checkpoint_path:
      raise ValueError(
        "Residual post-training requires `agent.residual.base_checkpoint_path`."
      )

    base_obs_group = residual_cfg.get("base_obs_group", "base_actor")
    checkpoint = torch.load(base_checkpoint_path, map_location=self.device, weights_only=False)
    base_actor = _build_base_actor(self.env, actor_cfg, base_obs_group)
    base_actor.load_state_dict(_extract_actor_state_dict(checkpoint), strict=True)
    base_actor.to(self.device)
    base_actor.eval()
    self._residual_base_policy_model = base_actor.as_onnx(verbose=False).to(self.device)
    self._residual_base_policy_model.eval()
    self.env.unwrapped.configure_residual_base_policy(
      self._residual_base_policy_model,
      obs_group=base_obs_group,
      action_scale=float(residual_cfg.get("action_scale", 1.0)),
    )
    self.env.reset()

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    if not self._residual_enabled:
      return super().export_policy_to_onnx(path, filename, verbose)

    if self._residual_base_policy_model is None:
      raise RuntimeError("Residual base policy is not configured.")

    # RslRlVecEnvWrapper.action_space is batched as (num_envs, action_dim), so
    # shape[0] would incorrectly pick num_envs during training. Use the wrapper's
    # scalar action dimension instead.
    action_dim = self.env.num_actions
    residual_policy = self.alg.get_policy().as_onnx(verbose=verbose).to("cpu")
    base_policy = self._residual_base_policy_model.to("cpu")
    base_action_obs_dim = _get_group_term_obs_dim(
      self.env,
      self._residual_policy_obs_group,
      "base_action",
    )
    model = _build_export_model(
      base_policy,
      residual_policy,
      action_dim,
      base_action_obs_dim,
      float(self._residual_cfg.get("action_scale", 1.0)),
    )

    residual_obs_dim_cfg = self.env.unwrapped.observation_manager.group_obs_dim[
      self._residual_policy_obs_group
    ]
    base_obs_dim_cfg = self.env.unwrapped.observation_manager.group_obs_dim[
      self._residual_base_obs_group
    ]
    if not isinstance(residual_obs_dim_cfg, tuple) or not isinstance(base_obs_dim_cfg, tuple):
      raise TypeError("Residual ONNX export requires concatenated actor/base_actor observations.")

    residual_obs = torch.zeros(1, int(residual_obs_dim_cfg[0]))
    base_obs = torch.zeros(1, int(base_obs_dim_cfg[0]))

    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      model,
      (residual_obs, base_obs),
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=["residual_obs", "base_obs"],
      output_names=["actions", "base_actions", "residual_actions"],
      dynamic_axes={},
      dynamo=False,
    )

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = os.path.basename(os.path.dirname(policy_path)) + ".onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))
