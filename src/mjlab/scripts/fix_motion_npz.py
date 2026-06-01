from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tyro

import mjlab

REQUIRED_MOTION_KEYS = (
  "joint_pos",
  "joint_vel",
  "body_pos_w",
  "body_quat_w",
  "body_lin_vel_w",
  "body_ang_vel_w",
)


@dataclass(frozen=True)
class MotionStabilityAnalysis:
  frame_count: int
  fps: float | None
  search_start: int
  search_end: int
  stable_frame: int
  top_candidates: tuple[int, ...]
  score: np.ndarray
  smoothed_score: np.ndarray


@dataclass(frozen=True)
class FixMotionNpzConfig:
  input_path: str
  output_path: str | None = None
  stable_frame: int | None = None
  overwrite_until: int | None = None
  search_start: int = 0
  search_end: int | None = None
  search_window_s: float | None = 3.0
  score_window: int = 9
  root_body_index: int = 0
  root_lin_vel_weight: float = 2.0
  root_ang_vel_weight: float = 1.5
  joint_vel_weight: float = 1.0
  joint_step_weight: float = 1.0
  root_height_step_weight: float = 0.5
  inplace: bool = False
  dry_run: bool = False
  preview: Literal["none", "original", "fixed", "both"] = "fixed"
  viewer: Literal["auto", "native", "viser"] = "auto"
  device: str | None = None


class _ZeroPolicy:
  def __init__(self, action_shape: tuple[int, ...], device: str):
    self._action_shape = action_shape
    self._device = device

  def __call__(self, obs):
    del obs
    return np_to_torch_zeros(self._action_shape, self._device)


def np_to_torch_zeros(shape: tuple[int, ...], device: str):
  import torch

  return torch.zeros(shape, device=device)


def load_motion_npz(path: Path) -> dict[str, np.ndarray]:
  with np.load(path, allow_pickle=True) as data:
    return {key: np.array(data[key], copy=True) for key in data.files}


def get_frame_count(motion: dict[str, np.ndarray]) -> int:
  if "joint_pos" not in motion:
    raise ValueError("motion NPZ is missing required key: joint_pos")
  joint_pos = motion["joint_pos"]
  if joint_pos.ndim != 2:
    raise ValueError(f"joint_pos must have shape (T, J), got {joint_pos.shape}")
  return int(joint_pos.shape[0])


def get_motion_fps(motion: dict[str, np.ndarray]) -> float | None:
  fps = motion.get("fps")
  if fps is None or fps.size == 0:
    return None
  return float(np.asarray(fps).reshape(-1)[0])


def validate_motion_npz(motion: dict[str, np.ndarray], root_body_index: int) -> int:
  frame_count = get_frame_count(motion)
  for key in REQUIRED_MOTION_KEYS:
    if key not in motion:
      raise ValueError(f"motion NPZ is missing required key: {key}")
    if motion[key].shape[0] != frame_count:
      raise ValueError(
        f"{key} has inconsistent frame count {motion[key].shape[0]} != {frame_count}"
      )

  body_pos_w = motion["body_pos_w"]
  if body_pos_w.ndim != 3:
    raise ValueError(f"body_pos_w must have shape (T, B, 3), got {body_pos_w.shape}")
  num_bodies = int(body_pos_w.shape[1])
  if not 0 <= root_body_index < num_bodies:
    raise ValueError(
      f"root_body_index={root_body_index} out of range for {num_bodies} bodies"
    )
  return frame_count


def smooth_signal(signal: np.ndarray, window: int) -> np.ndarray:
  if window <= 1:
    return signal.astype(np.float64, copy=True)
  window = int(window)
  kernel = np.ones(window, dtype=np.float64) / float(window)
  pad_left = window // 2
  pad_right = window - 1 - pad_left
  padded = np.pad(signal.astype(np.float64), (pad_left, pad_right), mode="edge")
  return np.convolve(padded, kernel, mode="valid")


def _robust_normalize(values: np.ndarray) -> np.ndarray:
  scale = float(np.percentile(np.abs(values), 95))
  if scale < 1e-8:
    scale = 1.0
  return values / scale


def compute_stability_score(
  motion: dict[str, np.ndarray],
  *,
  root_body_index: int,
  root_lin_vel_weight: float,
  root_ang_vel_weight: float,
  joint_vel_weight: float,
  joint_step_weight: float,
  root_height_step_weight: float,
) -> np.ndarray:
  joint_pos = motion["joint_pos"].astype(np.float64)
  joint_vel = motion["joint_vel"].astype(np.float64)
  body_pos_w = motion["body_pos_w"].astype(np.float64)
  body_lin_vel_w = motion["body_lin_vel_w"].astype(np.float64)
  body_ang_vel_w = motion["body_ang_vel_w"].astype(np.float64)

  root_lin_speed = np.linalg.norm(body_lin_vel_w[:, root_body_index], axis=-1)
  root_ang_speed = np.linalg.norm(body_ang_vel_w[:, root_body_index], axis=-1)
  joint_vel_mag = np.linalg.norm(joint_vel, axis=-1) / np.sqrt(joint_vel.shape[1])

  joint_step = np.zeros(joint_pos.shape[0], dtype=np.float64)
  joint_step[1:] = np.linalg.norm(np.diff(joint_pos, axis=0), axis=-1) / np.sqrt(
    joint_pos.shape[1]
  )

  root_height_step = np.zeros(joint_pos.shape[0], dtype=np.float64)
  root_height_step[1:] = np.abs(np.diff(body_pos_w[:, root_body_index, 2]))

  score = (
    root_lin_vel_weight * _robust_normalize(root_lin_speed)
    + root_ang_vel_weight * _robust_normalize(root_ang_speed)
    + joint_vel_weight * _robust_normalize(joint_vel_mag)
    + joint_step_weight * _robust_normalize(joint_step)
    + root_height_step_weight * _robust_normalize(root_height_step)
  )
  return score.astype(np.float64)


def analyze_motion_stability(
  motion: dict[str, np.ndarray],
  *,
  stable_frame: int | None,
  search_start: int,
  search_end: int | None,
  search_window_s: float | None,
  score_window: int,
  root_body_index: int,
  root_lin_vel_weight: float,
  root_ang_vel_weight: float,
  joint_vel_weight: float,
  joint_step_weight: float,
  root_height_step_weight: float,
) -> MotionStabilityAnalysis:
  frame_count = validate_motion_npz(motion, root_body_index=root_body_index)
  fps = get_motion_fps(motion)

  if stable_frame is not None:
    if not 0 <= stable_frame < frame_count:
      raise ValueError(
        f"stable_frame={stable_frame} out of range for {frame_count} frames"
      )

  if not 0 <= search_start < frame_count:
    raise ValueError(
      f"search_start={search_start} out of range for {frame_count} frames"
    )

  if search_end is None:
    if fps is not None and search_window_s is not None:
      search_end = min(frame_count - 1, int(round(fps * search_window_s)))
    else:
      search_end = min(frame_count - 1, max(search_start + 1, frame_count // 10))
  if not search_start <= search_end < frame_count:
    raise ValueError(
      f"invalid search range [{search_start}, {search_end}] for {frame_count} frames"
    )

  score = compute_stability_score(
    motion,
    root_body_index=root_body_index,
    root_lin_vel_weight=root_lin_vel_weight,
    root_ang_vel_weight=root_ang_vel_weight,
    joint_vel_weight=joint_vel_weight,
    joint_step_weight=joint_step_weight,
    root_height_step_weight=root_height_step_weight,
  )
  smoothed_score = smooth_signal(score, window=score_window)

  search_scores = smoothed_score[search_start : search_end + 1]
  top_rel = np.argsort(search_scores)[: min(5, search_scores.shape[0])]
  top_candidates = tuple(int(search_start + idx) for idx in top_rel)

  selected_frame = stable_frame
  if selected_frame is None:
    selected_frame = int(search_start + int(np.argmin(search_scores)))

  return MotionStabilityAnalysis(
    frame_count=frame_count,
    fps=fps,
    search_start=search_start,
    search_end=search_end,
    stable_frame=selected_frame,
    top_candidates=top_candidates,
    score=score,
    smoothed_score=smoothed_score,
  )


def overwrite_leading_frames(
  motion: dict[str, np.ndarray],
  *,
  stable_frame: int,
  overwrite_until: int,
) -> dict[str, np.ndarray]:
  frame_count = get_frame_count(motion)
  if not 0 <= stable_frame < frame_count:
    raise ValueError(f"stable_frame={stable_frame} out of range for {frame_count} frames")
  if not 0 <= overwrite_until <= frame_count:
    raise ValueError(
      f"overwrite_until={overwrite_until} out of range for {frame_count} frames"
    )

  fixed: dict[str, np.ndarray] = {}
  for key, value in motion.items():
    arr = np.array(value, copy=True)
    if arr.ndim >= 1 and arr.shape[0] == frame_count and overwrite_until > 0:
      arr[:overwrite_until] = arr[stable_frame]
    fixed[key] = arr
  return fixed


def resolve_output_path(cfg: FixMotionNpzConfig, input_path: Path) -> Path:
  if cfg.inplace:
    return input_path
  if cfg.output_path is not None:
    return Path(cfg.output_path)
  return input_path.with_name(f"{input_path.stem}_stabilized{input_path.suffix}")


def save_motion_npz(path: Path, motion: dict[str, np.ndarray]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp.npz")
  np.savez(tmp_path, **motion)
  tmp_path.replace(path)


def print_analysis(analysis: MotionStabilityAnalysis, overwrite_until: int) -> None:
  print(f"[INFO] Total frames: {analysis.frame_count}")
  if analysis.fps is not None:
    print(f"[INFO] FPS: {analysis.fps:.2f}")
    print(
      f"[INFO] Selected stable frame: {analysis.stable_frame} "
      f"({analysis.stable_frame / analysis.fps:.3f}s)"
    )
  else:
    print(f"[INFO] Selected stable frame: {analysis.stable_frame}")
  print(f"[INFO] Search range: [{analysis.search_start}, {analysis.search_end}]")
  print(f"[INFO] Top candidate frames: {list(analysis.top_candidates)}")
  print(f"[INFO] Frames to overwrite: [0, {overwrite_until})")
  print(
    f"[INFO] Stability score at selected frame: "
    f"{analysis.smoothed_score[analysis.stable_frame]:.6f}"
  )


def preview_motion_npz(
  motion_path: Path,
  *,
  viewer: Literal["auto", "native", "viser"],
  device: str | None,
) -> None:
  import torch

  import mjlab.tasks  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.scripts.play import _PlayStatsWrapper, _ReferenceJointOverridePolicy
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.tasks.tracking.mdp import MotionCommandCfg
  from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

  resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg("Mjlab-Tracking-Flat-Saya-29DoF", play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.terminations = {}
  motion_cmd = env_cfg.commands["motion"]
  if not isinstance(motion_cmd, MotionCommandCfg):
    raise RuntimeError("Saya29 play env is missing the motion command")
  motion_cmd.motion_file = str(motion_path)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=resolved_device)
  env = RslRlVecEnvWrapper(env, clip_actions=None)
  env = _PlayStatsWrapper(env)

  action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
  policy = _ReferenceJointOverridePolicy(_ZeroPolicy(action_shape, env.unwrapped.device), env, (r".*",))

  if viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    viewer_backend = "native" if has_display else "viser"
  else:
    viewer_backend = viewer

  if viewer_backend == "native":
    viewer_impl = NativeMujocoViewer(env, policy)
  elif viewer_backend == "viser":
    viewer_impl = ViserPlayViewer(env, policy)
  else:
    raise RuntimeError(f"Unsupported viewer backend: {viewer_backend}")

  try:
    viewer_impl.run()
  except KeyboardInterrupt:
    print("[INFO] Preview interrupted.")
  finally:
    env.close()


def run(cfg: FixMotionNpzConfig) -> None:
  input_path = Path(cfg.input_path)
  if not input_path.exists():
    raise FileNotFoundError(f"Input NPZ not found: {input_path}")

  motion = load_motion_npz(input_path)
  analysis = analyze_motion_stability(
    motion,
    stable_frame=cfg.stable_frame,
    search_start=cfg.search_start,
    search_end=cfg.search_end,
    search_window_s=cfg.search_window_s,
    score_window=cfg.score_window,
    root_body_index=cfg.root_body_index,
    root_lin_vel_weight=cfg.root_lin_vel_weight,
    root_ang_vel_weight=cfg.root_ang_vel_weight,
    joint_vel_weight=cfg.joint_vel_weight,
    joint_step_weight=cfg.joint_step_weight,
    root_height_step_weight=cfg.root_height_step_weight,
  )

  overwrite_until = cfg.overwrite_until
  if overwrite_until is None:
    overwrite_until = analysis.stable_frame
  print_analysis(analysis, overwrite_until=overwrite_until)

  output_path = resolve_output_path(cfg, input_path)
  fixed_motion = overwrite_leading_frames(
    motion,
    stable_frame=analysis.stable_frame,
    overwrite_until=overwrite_until,
  )

  if cfg.dry_run:
    print("[INFO] Dry run enabled; NPZ not written.")
  else:
    save_motion_npz(output_path, fixed_motion)
    if output_path == input_path:
      print(f"[INFO] Overwrote input NPZ in place: {output_path}")
    else:
      print(f"[INFO] Wrote stabilized NPZ to: {output_path}")

  if cfg.preview == "none":
    return
  if cfg.preview == "original":
    print(f"[INFO] Previewing original motion: {input_path}")
    preview_motion_npz(input_path, viewer=cfg.viewer, device=cfg.device)
    return

  preview_target = output_path if not cfg.dry_run else input_path
  if cfg.preview == "fixed":
    print(f"[INFO] Previewing stabilized motion: {preview_target}")
    preview_motion_npz(preview_target, viewer=cfg.viewer, device=cfg.device)
    return

  print(f"[INFO] Previewing original motion: {input_path}")
  preview_motion_npz(input_path, viewer=cfg.viewer, device=cfg.device)
  print(f"[INFO] Previewing stabilized motion: {preview_target}")
  preview_motion_npz(preview_target, viewer=cfg.viewer, device=cfg.device)


def main() -> None:
  cfg = tyro.cli(FixMotionNpzConfig, config=mjlab.TYRO_FLAGS)
  run(cfg)


if __name__ == "__main__":
  main()
