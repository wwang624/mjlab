import numpy as np

from mjlab.scripts.fix_motion_npz import (
  analyze_motion_stability,
  overwrite_leading_frames,
)


def _make_motion() -> dict[str, np.ndarray]:
  frames = 8
  joints = 3
  bodies = 1
  joint_pos = np.array(
    [
      [0.0, 0.0, 0.0],
      [0.4, -0.3, 0.2],
      [0.7, -0.5, 0.3],
      [0.72, -0.49, 0.31],
      [0.72, -0.49, 0.31],
      [0.75, -0.45, 0.35],
      [0.9, -0.2, 0.6],
      [1.1, 0.1, 0.9],
    ],
    dtype=np.float32,
  )
  joint_vel = np.array(
    [
      [2.0, 1.5, 1.0],
      [1.5, 1.0, 0.8],
      [0.9, 0.7, 0.5],
      [0.1, 0.1, 0.1],
      [0.0, 0.0, 0.0],
      [0.2, 0.2, 0.2],
      [0.7, 0.7, 0.7],
      [1.2, 1.0, 1.0],
    ],
    dtype=np.float32,
  )
  body_pos_w = np.zeros((frames, bodies, 3), dtype=np.float32)
  body_pos_w[:, 0, 2] = np.array([0.82, 0.81, 0.805, 0.8005, 0.8005, 0.81, 0.85, 0.9])
  body_quat_w = np.zeros((frames, bodies, 4), dtype=np.float32)
  body_quat_w[:, 0, 0] = 1.0
  body_lin_vel_w = np.zeros((frames, bodies, 3), dtype=np.float32)
  body_lin_vel_w[:, 0, 0] = np.array([1.5, 1.1, 0.6, 0.05, 0.0, 0.1, 0.5, 1.0])
  body_ang_vel_w = np.zeros((frames, bodies, 3), dtype=np.float32)
  body_ang_vel_w[:, 0, 2] = np.array([1.2, 0.9, 0.6, 0.05, 0.0, 0.1, 0.5, 0.8])
  return {
    'fps': np.array([50.0]),
    'joint_pos': joint_pos,
    'joint_vel': joint_vel,
    'body_pos_w': body_pos_w,
    'body_quat_w': body_quat_w,
    'body_lin_vel_w': body_lin_vel_w,
    'body_ang_vel_w': body_ang_vel_w,
  }


def test_analyze_motion_stability_finds_early_stable_frame() -> None:
  motion = _make_motion()
  analysis = analyze_motion_stability(
    motion,
    stable_frame=None,
    search_start=0,
    search_end=5,
    search_window_s=None,
    score_window=1,
    root_body_index=0,
    root_lin_vel_weight=2.0,
    root_ang_vel_weight=1.5,
    joint_vel_weight=1.0,
    joint_step_weight=1.0,
    root_height_step_weight=0.5,
  )

  assert analysis.stable_frame == 4
  assert analysis.top_candidates[0] == 4


def test_overwrite_leading_frames_copies_selected_frame() -> None:
  motion = _make_motion()
  fixed = overwrite_leading_frames(motion, stable_frame=4, overwrite_until=4)

  np.testing.assert_allclose(
    fixed['joint_pos'][:4],
    np.broadcast_to(motion['joint_pos'][4], fixed['joint_pos'][:4].shape),
  )
  np.testing.assert_allclose(
    fixed['joint_vel'][:4],
    np.broadcast_to(motion['joint_vel'][4], fixed['joint_vel'][:4].shape),
  )
  np.testing.assert_allclose(
    fixed['body_pos_w'][:4],
    np.broadcast_to(motion['body_pos_w'][4], fixed['body_pos_w'][:4].shape),
  )
  np.testing.assert_allclose(fixed['joint_pos'][4:], motion['joint_pos'][4:])
  np.testing.assert_allclose(fixed['fps'], motion['fps'])
