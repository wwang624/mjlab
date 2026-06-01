"""Script to play RL agent with RSL-RL."""

import json
import os
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
import tyro
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_play_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  registry_name: str | None = None
  run_path: str | None = None
  checkpoint_name: str | None = None
  checkpoint_file: str | None = None
  export_onnx: Annotated[bool, tyro.conf.FlagConversionOff] = False
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  residual_enabled: bool = False
  residual_base_checkpoint_path: str | None = None
  residual_action_scale: float | None = None

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def _as_float(value: Any) -> float | None:
  if isinstance(value, torch.Tensor):
    if value.numel() == 0:
      return None
    return float(value.mean().item())
  if isinstance(value, (float, int)):
    return float(value)
  try:
    return float(value)
  except (TypeError, ValueError):
    return None


class _ReferenceJointOverridePolicy:
  """Overwrite selected joint actions with the current tracking reference."""

  def __init__(
    self,
    base_policy,
    env: "_PlayStatsWrapper",
    joint_name_patterns: tuple[str, ...],
  ) -> None:
    self._base_policy = base_policy
    self._env = env

    action_term = env.unwrapped.action_manager.get_term("joint_pos")
    target_names = list(action_term.target_names)
    action_indices = [
      idx
      for idx, name in enumerate(target_names)
      if any(re.fullmatch(pattern, name) for pattern in joint_name_patterns)
    ]
    if not action_indices:
      raise ValueError(
        "No joint action targets matched the requested override patterns: "
        f"{joint_name_patterns}"
      )

    self._action_indices = torch.tensor(
      action_indices, dtype=torch.long, device=env.unwrapped.device
    )
    self._joint_ids = action_term.target_ids[self._action_indices]
    self._command = env.unwrapped.command_manager.get_term("motion")
    self._action_term = action_term
    self._offset = action_term.offset
    self._scale = action_term.scale

  def _resolve_offset(self) -> torch.Tensor | float:
    if hasattr(self._action_term, "_resolve_offset"):
      offset = self._action_term._resolve_offset(None)
    else:
      offset = self._offset
    if isinstance(offset, torch.Tensor):
      return offset[:, self._action_indices]
    return offset

  def __call__(self, obs) -> torch.Tensor:
    actions = self._base_policy(obs)
    ref_joint_pos = self._command.joint_pos[:, self._joint_ids]

    if isinstance(self._scale, torch.Tensor):
      scale = self._scale[:, self._action_indices]
    else:
      scale = self._scale

    ref_actions = (ref_joint_pos - self._resolve_offset()) / scale
    actions = actions.clone()
    actions[:, self._action_indices] = ref_actions.to(actions.device)
    return actions


def _maybe_wrap_saya_wrist_reference_policy(
  task_id: str,
  env: "_PlayStatsWrapper",
  policy,
):
  if "Mjlab-Tracking-Flat-Saya-29DoF" not in task_id:
    return policy
  if "WBC-Obs" in task_id:
    print("[INFO] Saya 29DoF WBC-Obs play mode: wrist reference override disabled.")
    return policy

  wrist_patterns = (
    r".*_wrist_roll_joint",
    r".*_wrist_yaw_joint",
    r".*_wrist_pitch_joint",
  )
  print("[INFO] Saya 29DoF play mode: overriding wrist joints from motion reference.")
  return _ReferenceJointOverridePolicy(policy, env, wrist_patterns)


class _PlayStatsWrapper:
  def __init__(self, env: RslRlVecEnvWrapper):
    self.env = env
    self.num_envs = env.num_envs
    self.device = env.device
    self._episode_steps = torch.zeros(self.num_envs, dtype=torch.long)
    self._episode_lengths: list[int] = []
    self._episode_reward_sum: dict[str, float] = defaultdict(float)
    self._episode_reward_count: dict[str, int] = defaultdict(int)
    self._metrics_sum: dict[str, float] = defaultdict(float)
    self._metrics_count: dict[str, int] = defaultdict(int)
    self._cmd_err_sum: dict[str, float] = defaultdict(float)
    self._cmd_err_count = 0
    self._total_steps = 0
    self._has_stepped = False

  @property
  def cfg(self):
    return self.env.cfg

  @property
  def unwrapped(self):
    return self.env.unwrapped

  def get_observations(self):
    return self.env.get_observations()

  def _record_episode_log(self, log: dict[str, Any] | None, count: int) -> None:
    if not log or count <= 0:
      return
    for key, value in log.items():
      if not key.startswith("Episode_Reward/"):
        continue
      val = _as_float(value)
      if val is None:
        continue
      self._episode_reward_sum[key] += val * count
      self._episode_reward_count[key] += count

  def _record_metrics(self, log: dict[str, Any] | None) -> None:
    if not log:
      return
    for key, value in log.items():
      if not key.startswith("Metrics/"):
        continue
      val = _as_float(value)
      if val is None:
        continue
      self._metrics_sum[key] += val
      self._metrics_count[key] += 1

  def _record_command_mae(self) -> None:
    env = self.unwrapped
    if not hasattr(env, "command_manager"):
      return
    if "twist" not in env.command_manager.active_terms:
      return
    command = env.command_manager.get_command("twist")
    if command is None:
      return
    try:
      asset = env.scene["robot"]
    except Exception:
      return
    actual_lin = asset.data.root_link_lin_vel_b
    actual_ang = asset.data.root_link_ang_vel_b
    if actual_lin is None or actual_ang is None:
      return
    abs_err_lin = torch.abs(command[:, :2] - actual_lin[:, :2])
    self._cmd_err_sum["lin_x"] += float(torch.mean(abs_err_lin[:, 0]).item())
    self._cmd_err_sum["lin_y"] += float(torch.mean(abs_err_lin[:, 1]).item())
    self._cmd_err_sum["lin_xy"] += float(torch.mean(abs_err_lin).item())
    self._cmd_err_sum["ang_z"] += float(
      torch.mean(torch.abs(command[:, 2] - actual_ang[:, 2])).item()
    )
    self._cmd_err_count += 1

  def step(self, actions: torch.Tensor):
    obs, rew, dones, extras = self.env.step(actions)
    self._has_stepped = True
    self._total_steps += 1
    self._episode_steps += 1

    if isinstance(dones, torch.Tensor):
      done_envs = torch.nonzero(dones, as_tuple=False).squeeze(-1).cpu()
      if done_envs.numel() > 0:
        lengths = self._episode_steps[done_envs].tolist()
        self._episode_lengths.extend(int(x) for x in lengths)
        self._episode_steps[done_envs] = 0
        log = extras.get("log") if isinstance(extras, dict) else None
        self._record_episode_log(log, int(done_envs.numel()))

    log = extras.get("log") if isinstance(extras, dict) else None
    self._record_metrics(log)
    self._record_command_mae()
    return obs, rew, dones, extras

  def reset(self):
    active = self._episode_steps > 0
    active_count = int(torch.count_nonzero(active).item())
    if self._has_stepped and active_count > 0:
      lengths = self._episode_steps[active].tolist()
      self._episode_lengths.extend(int(x) for x in lengths)
    obs, extras = self.env.reset()
    if self._has_stepped and active_count > 0:
      log = extras.get("log") if isinstance(extras, dict) else None
      self._record_episode_log(log, active_count)
      self._episode_steps.zero_()
    self._has_stepped = False
    return obs, extras

  def close(self) -> None:
    return self.env.close()

  def _format_float(self, value: float) -> str:
    return f"{value:.6f}"

  def print_summary(self) -> None:
    print("[INFO] Play summary:")
    if self._total_steps == 0:
      print("[INFO] No steps were executed.")
      return
    step_dt = getattr(self.unwrapped, "step_dt", None)
    if step_dt is not None:
      sim_time = self._total_steps * float(step_dt)
      print(f"[INFO] Steps: {self._total_steps} | Sim time: {sim_time:.2f}s")
    else:
      print(f"[INFO] Steps: {self._total_steps}")

    if self._episode_lengths:
      total_eps = len(self._episode_lengths)
      mean_len = statistics.mean(self._episode_lengths)
      median_len = statistics.median(self._episode_lengths)
      if step_dt is not None:
        mean_s = mean_len * float(step_dt)
        median_s = median_len * float(step_dt)
        print(
          "[INFO] Episodes: "
          f"{total_eps} | "
          f"Mean len: {mean_len:.1f} steps ({mean_s:.2f}s) | "
          f"Median len: {median_len:.1f} steps ({median_s:.2f}s)"
        )
      else:
        print(
          "[INFO] Episodes: "
          f"{total_eps} | "
          f"Mean len: {mean_len:.1f} steps | "
          f"Median len: {median_len:.1f} steps"
        )
    else:
      print("[INFO] No completed episodes.")

    if self._episode_reward_count:
      print("[INFO] Episode_Reward (mean over episodes):")
      for key in sorted(self._episode_reward_count.keys()):
        count = self._episode_reward_count[key]
        if count <= 0:
          continue
        mean_val = self._episode_reward_sum[key] / count
        print(f"[INFO]   {key}: {self._format_float(mean_val)}")

    if self._metrics_count:
      print("[INFO] Metrics (mean over steps):")
      for key in sorted(self._metrics_count.keys()):
        count = self._metrics_count[key]
        if count <= 0:
          continue
        mean_val = self._metrics_sum[key] / count
        print(f"[INFO]   {key}: {self._format_float(mean_val)}")

    if self._cmd_err_count > 0:
      lin_x = self._cmd_err_sum["lin_x"] / self._cmd_err_count
      lin_y = self._cmd_err_sum["lin_y"] / self._cmd_err_count
      lin_xy = self._cmd_err_sum["lin_xy"] / self._cmd_err_count
      ang_z = self._cmd_err_sum["ang_z"] / self._cmd_err_count
      print("[INFO] Command vs actual velocity MAE (mean over steps):")
      print(f"[INFO]   lin_x: {self._format_float(lin_x)}")
      print(f"[INFO]   lin_y: {self._format_float(lin_y)}")
      print(f"[INFO]   lin_xy: {self._format_float(lin_xy)}")
      print(f"[INFO]   ang_z: {self._format_float(ang_z)}")
    else:
      print("[INFO] Command vs actual velocity MAE: not available.")

  def __getattr__(self, name: str):
    return getattr(self.env, name)


def _load_log_entries(note_path: Path) -> list[dict[str, str]]:
  entries: list[dict[str, str]] = []
  current: dict[str, str] = {}

  def flush() -> None:
    if current:
      entries.append(current.copy())
      current.clear()

  try:
    lines = note_path.read_text(encoding="utf-8").splitlines()
  except OSError:
    return entries

  for raw in lines:
    line = raw.strip()
    if not line:
      continue
    if line == "----":
      flush()
      continue
    if line.startswith("{") and line.endswith("}"):
      try:
        payload = json.loads(line)
        if isinstance(payload, dict):
          entries.append({k: str(v) for k, v in payload.items()})
      except json.JSONDecodeError:
        pass
      continue
    if ":" in line:
      key, value = line.split(":", 1)
      current[key.strip()] = value.strip()
      continue
    if "note" in current:
      current["note"] = f"{current['note']} {line}"

  flush()
  return entries


def _print_experiment_note(experiment: str, run_dir: str) -> None:
  note_path = Path("logs") / "log.txt"
  if not note_path.exists():
    return
  entries = _load_log_entries(note_path)
  for payload in reversed(entries):
    if (
      payload.get("experiment") == experiment
      and payload.get("run_dir") == run_dir
      and payload.get("note")
    ):
      note = payload["note"].replace("\\n", "\n")
      print(f"[INFO] Experiment note: {note}")
      return


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  if cfg.residual_enabled:
    agent_cfg.residual.enabled = True
  if cfg.residual_base_checkpoint_path is not None:
    agent_cfg.residual.base_checkpoint_path = cfg.residual_base_checkpoint_path
  if cfg.residual_action_scale is not None:
    agent_cfg.residual.action_scale = cfg.residual_action_scale
  if agent_cfg.residual.enabled:
    if "twist" not in env_cfg.commands:
      raise ValueError(
        "Residual play mode is currently supported only for velocity tasks."
      )
    from mjlab.tasks.velocity.rl.runner import configure_velocity_residual_env

    configure_velocity_residual_env(env_cfg, agent_cfg.residual)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
      # Check if the registry name includes alias, if not, append ":latest".
      registry_name = cfg.registry_name
      if ":" not in registry_name:
        registry_name = registry_name + ":latest"
      import wandb

      api = wandb.Api()
      artifact = api.artifact(registry_name)
      motion_cmd.motion_file = str(Path(artifact.download()) / "motion.npz")
    else:
      if cfg.motion_file is not None:
        print(f"[INFO]: Using motion file from CLI: {cfg.motion_file}")
        motion_cmd.motion_file = str(f"/home/user/wwa/mjlab/dataset/motion_npz/{cfg.motion_file}.npz")
      else:
        pass
        # import wandb

        # api = wandb.Api()
        # if cfg.wandb_run_path is None and cfg.checkpoint_file is not None:
        #   raise ValueError(
        #     "Tracking tasks require `motion_file` when using `checkpoint_file`, "
        #     "or provide `wandb_run_path` so the motion artifact can be resolved."
        #   )
        # if cfg.wandb_run_path is not None:
        #   wandb_run = api.run(str(cfg.wandb_run_path))
        #   art = next(
        #     (a for a in wandb_run.used_artifacts() if a.type == "motions"), None
        #   )
        #   if art is None:
        #     raise RuntimeError("No motion artifact found in the run.")
        #   motion_cmd.motion_file = str(Path(art.download()) / "motion.npz")

  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.run_path is None:
        raise ValueError(
          "`run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_play_checkpoint_path(
        log_root_path, Path(cfg.run_path), checkpoint_name=cfg.checkpoint_name
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent
    _print_experiment_note(agent_cfg.experiment_name, log_dir.name)

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  env = _PlayStatsWrapper(env)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or OnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)
    if cfg.export_onnx:
      if log_dir is None:
        raise RuntimeError("export_onnx requires a resolved log_dir.")
      export_dir = log_dir / "exported"
      export_dir.mkdir(parents=True, exist_ok=True)
      filename = f"{resume_path.stem}.onnx"
      if hasattr(runner, "export_policy_to_onnx"):
        runner.export_policy_to_onnx(str(export_dir), filename=filename)
        onnx_path = export_dir / filename
        metadata = get_base_metadata(env.unwrapped, "local")
        attach_metadata_to_onnx(str(onnx_path), metadata)
        print(f"[INFO]: Exported ONNX to {onnx_path}")
      else:
        print("[WARN]: Runner does not support ONNX export; skipping.")

  policy = _maybe_wrap_saya_wrist_reference_policy(task_id, env, policy)

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    viewer = NativeMujocoViewer(env, policy)
  elif resolved_viewer == "viser":
    viewer = ViserPlayViewer(env, policy)
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  try:
    viewer.run()
  except KeyboardInterrupt:
    print("[INFO] Play interrupted; printing summary.")
  finally:
    env.print_summary()

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
