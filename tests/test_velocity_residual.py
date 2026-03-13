"""Tests for velocity residual post-training helpers."""

import mujoco
import pytest
import torch
from conftest import get_test_device
from torch import nn

from mjlab.actuator import XmlMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.rl import ResidualPolicyCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.rl.runner import (
  _OnnxResidualPolicyModel,
  _zero_init_last_linear,
  configure_velocity_residual_env,
)
from mjlab.terrains import TerrainImporterCfg


class _ConstantPolicy(nn.Module):
  def __init__(self, action_dim: int, value: float):
    super().__init__()
    self.action_dim = action_dim
    self.value = value

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return torch.full(
      (obs.shape[0], self.action_dim),
      self.value,
      device=obs.device,
      dtype=obs.dtype,
    )


class _HistoryAwareResidualPolicy(nn.Module):
  def __init__(self, action_dim: int, base_action_obs_dim: int):
    super().__init__()
    self.action_dim = action_dim
    self.base_action_obs_dim = base_action_obs_dim

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    history = obs[:, -self.base_action_obs_dim :]
    prev = history[:, -2 * self.action_dim : -self.action_dim]
    curr = history[:, -self.action_dim :]
    return prev + curr


@pytest.fixture(scope="module")
def device():
  return get_test_device()


def _make_env_cfg() -> ManagerBasedRlEnvCfg:
  robot_xml = """
  <mujoco>
    <worldbody>
      <body name="base" pos="0 0 1">
        <freejoint name="free_joint"/>
        <geom name="base_geom" type="box" size="0.2 0.2 0.1" mass="1.0"/>
        <body name="link1" pos="0 0 0">
          <joint name="joint1" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
          <geom name="link1_geom" type="box" size="0.1 0.1 0.1" mass="0.1"/>
        </body>
      </body>
    </worldbody>
    <actuator>
      <motor name="actuator1" joint="joint1" gear="1.0"/>
    </actuator>
  </mujoco>
  """
  robot_cfg = EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_string(robot_xml),
    articulation=EntityArticulationInfoCfg(
      actuators=(XmlMotorActuatorCfg(target_names_expr=(".*",)),)
    ),
  )

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainImporterCfg(terrain_type="plane"),
      num_envs=2,
      extent=1.0,
      entities={"robot": robot_cfg},
    ),
    observations={
      "actor": ObservationGroupCfg(
        terms={
          "joint_pos": ObservationTermCfg(
            func=lambda env: env.scene["robot"].data.joint_pos
          ),
          "actions": ObservationTermCfg(func=mdp.last_action),
        },
      ),
      "critic": ObservationGroupCfg(
        terms={
          "joint_pos": ObservationTermCfg(
            func=lambda env: env.scene["robot"].data.joint_pos
          ),
          "actions": ObservationTermCfg(func=mdp.last_action),
        },
      ),
    },
    actions={
      "joint_pos": mdp.JointPositionActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=1.0
      )
    },
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.01, iterations=1)),
    decimation=1,
    episode_length_s=1.0,
  )


def test_configure_velocity_residual_env_adds_groups():
  env_cfg = _make_env_cfg()
  residual_cfg = ResidualPolicyCfg(enabled=True)

  configure_velocity_residual_env(env_cfg, residual_cfg)

  assert "base_actor" in env_cfg.observations
  assert "residual_actor" in env_cfg.observations
  assert env_cfg.observations["base_actor"].terms["actions"].func is velocity_mdp.residual_last_base_action
  assert env_cfg.observations["residual_actor"].terms["actions"].func is velocity_mdp.residual_last_total_action
  assert env_cfg.observations["critic"].terms["actions"].func is velocity_mdp.residual_last_total_action
  assert "base_action" not in env_cfg.observations["actor"].terms
  assert "base_action" in env_cfg.observations["residual_actor"].terms
  assert "base_action" in env_cfg.observations["critic"].terms
  assert "base_action" not in env_cfg.observations["base_actor"].terms


def test_residual_step_tracks_base_and_total_action_history(device):
  env_cfg = _make_env_cfg()
  configure_velocity_residual_env(env_cfg, ResidualPolicyCfg(enabled=True))
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    env.configure_residual_base_policy(
      _ConstantPolicy(action_dim=1, value=0.25), obs_group="base_actor"
    )
    obs, _ = env.reset()

    torch.testing.assert_close(obs["base_actor"][:, 1], torch.zeros(env.num_envs, device=device))
    torch.testing.assert_close(obs["residual_actor"][:, 1], torch.zeros(env.num_envs, device=device))
    torch.testing.assert_close(
      obs["residual_actor"][:, 2],
      torch.full((env.num_envs,), 0.25, device=device),
    )

    base_action = env.get_residual_base_action()
    torch.testing.assert_close(
      base_action,
      torch.full((env.num_envs, 1), 0.25, device=device),
    )

    residual_action = torch.full((env.num_envs, 1), 0.1, device=device)
    obs, *_ = env.step(residual_action)

    torch.testing.assert_close(
      env.action_manager.action,
      torch.full((env.num_envs, 1), 0.35, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      env.get_last_base_actions(),
      torch.full((env.num_envs, 1), 0.25, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      env.get_last_total_actions(),
      torch.full((env.num_envs, 1), 0.35, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      obs["base_actor"][:, 1],
      torch.full((env.num_envs,), 0.25, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      obs["residual_actor"][:, 1],
      torch.full((env.num_envs,), 0.35, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      obs["residual_actor"][:, 2],
      torch.full((env.num_envs,), 0.25, device=device),
      atol=1e-6,
      rtol=0.0,
    )
  finally:
    env.close()


def test_residual_step_applies_action_scale(device):
  env_cfg = _make_env_cfg()
  configure_velocity_residual_env(
    env_cfg, ResidualPolicyCfg(enabled=True, action_scale=0.5)
  )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    env.configure_residual_base_policy(
      _ConstantPolicy(action_dim=1, value=0.25),
      obs_group="base_actor",
      action_scale=0.5,
    )
    env.reset()

    residual_action = torch.full((env.num_envs, 1), 0.1, device=device)
    env.step(residual_action)

    torch.testing.assert_close(
      env.action_manager.action,
      torch.full((env.num_envs, 1), 0.3, device=device),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      env.get_last_total_actions(),
      torch.full((env.num_envs, 1), 0.3, device=device),
      atol=1e-6,
      rtol=0.0,
    )
  finally:
    env.close()


def test_residual_config_has_separate_small_network_defaults():
  residual_cfg = ResidualPolicyCfg()

  assert residual_cfg.base_obs_group == "base_actor"
  assert residual_cfg.residual_obs_group == "residual_actor"
  assert residual_cfg.action_scale == pytest.approx(0.1)
  assert residual_cfg.actor.hidden_dims == (512, 256, 128, 64)
  assert residual_cfg.critic.hidden_dims == (512, 256, 128, 64)
  assert residual_cfg.actor.stochastic is True
  assert residual_cfg.actor.init_noise_std == pytest.approx(0.05)
  assert residual_cfg.critic.stochastic is False


def test_dual_branch_onnx_wrapper_outputs_sum(device):
  base_policy = _ConstantPolicy(action_dim=2, value=0.2).to(device)
  residual_policy = _ConstantPolicy(action_dim=2, value=-0.05).to(device)
  model = _OnnxResidualPolicyModel(
    base_policy,
    residual_policy,
    action_dim=2,
    base_action_obs_dim=2,
    residual_action_scale=1.0,
  ).to(device)

  residual_obs = torch.randn(3, 4, device=device)
  base_obs = torch.randn(3, 5, device=device)
  total, base, residual = model(residual_obs, base_obs)

  torch.testing.assert_close(base, torch.full((3, 2), 0.2, device=device))
  torch.testing.assert_close(residual, torch.full((3, 2), -0.05, device=device))
  torch.testing.assert_close(total, torch.full((3, 2), 0.15, device=device))


def test_dual_branch_onnx_wrapper_preserves_base_action_history(device):
  base_policy = _ConstantPolicy(action_dim=2, value=0.2).to(device)
  residual_policy = _HistoryAwareResidualPolicy(action_dim=2, base_action_obs_dim=6).to(device)
  model = _OnnxResidualPolicyModel(
    base_policy,
    residual_policy,
    action_dim=2,
    base_action_obs_dim=6,
    residual_action_scale=1.0,
  ).to(device)

  residual_obs = torch.tensor(
    [[10.0, 20.0, 1.0, 2.0, 3.0, 4.0, 9.0, 9.0]],
    device=device,
  )
  base_obs = torch.randn(1, 5, device=device)
  total, base, residual = model(residual_obs, base_obs)

  torch.testing.assert_close(base, torch.full((1, 2), 0.2, device=device))
  torch.testing.assert_close(
    residual,
    torch.tensor([[3.2, 4.2]], device=device),
    atol=1e-6,
    rtol=0.0,
  )
  torch.testing.assert_close(
    total,
    torch.tensor([[3.4, 4.4]], device=device),
    atol=1e-6,
    rtol=0.0,
  )


def test_dual_branch_onnx_wrapper_scales_residual_output(device):
  base_policy = _ConstantPolicy(action_dim=2, value=0.2).to(device)
  residual_policy = _ConstantPolicy(action_dim=2, value=-0.4).to(device)
  model = _OnnxResidualPolicyModel(
    base_policy,
    residual_policy,
    action_dim=2,
    base_action_obs_dim=0,
    residual_action_scale=0.25,
  ).to(device)

  residual_obs = torch.randn(3, 4, device=device)
  base_obs = torch.randn(3, 5, device=device)
  total, base, residual = model(residual_obs, base_obs)

  torch.testing.assert_close(base, torch.full((3, 2), 0.2, device=device))
  torch.testing.assert_close(residual, torch.full((3, 2), -0.1, device=device))
  torch.testing.assert_close(total, torch.full((3, 2), 0.1, device=device))


def test_zero_init_last_linear_zeros_final_projection() -> None:
  module = nn.Sequential(
    nn.Linear(3, 4),
    nn.ELU(),
    nn.Linear(4, 2),
  )
  with torch.no_grad():
    module[2].weight.fill_(1.23)
    module[2].bias.fill_(-0.45)

  _zero_init_last_linear(module)

  torch.testing.assert_close(module[2].weight, torch.zeros_like(module[2].weight))
  torch.testing.assert_close(module[2].bias, torch.zeros_like(module[2].bias))
