"""Tests for RL runner checkpoint compatibility helpers."""

import torch

from mjlab.rl.runner import _migrate_actor_std_parameter


def test_migrate_actor_std_parameter_converts_legacy_std_to_log_std() -> None:
  actor_state_dict = {"std": torch.tensor([1.0, 0.5, 0.25])}

  _migrate_actor_std_parameter(actor_state_dict)

  assert "std" not in actor_state_dict
  assert "log_std" in actor_state_dict
  torch.testing.assert_close(
    actor_state_dict["log_std"],
    torch.log(torch.tensor([1.0, 0.5, 0.25])),
  )


def test_migrate_actor_std_parameter_keeps_existing_log_std() -> None:
  original = torch.tensor([0.0, -0.5])
  actor_state_dict = {"log_std": original.clone()}

  _migrate_actor_std_parameter(actor_state_dict)

  assert "std" not in actor_state_dict
  torch.testing.assert_close(actor_state_dict["log_std"], original)


def test_migrate_actor_std_parameter_converts_log_std_to_scalar_std() -> None:
  actor_state_dict = {"log_std": torch.log(torch.tensor([1.0, 0.5, 0.25]))}

  _migrate_actor_std_parameter(actor_state_dict, target_noise_std_type="scalar")

  assert "log_std" not in actor_state_dict
  assert "std" in actor_state_dict
  torch.testing.assert_close(
    actor_state_dict["std"],
    torch.tensor([1.0, 0.5, 0.25]),
  )
