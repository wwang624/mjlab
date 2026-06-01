from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


MJLAB_SRC_PATH = Path(__file__).resolve().parents[1]
DEFAULT_MOTION_PATH = MJLAB_SRC_PATH / "dataset" /"motion_npz" / "fall_up_soma.npz"
DEFAULT_SCENE_XML_PATH = (
  MJLAB_SRC_PATH
  / "src"
  / "mjlab"
  / "asset_zoo"
  / "robots"
  / "saya_12dof"
  / "v1.1_Whole_u3.0_0303"
  / "urdf"
  / "v1.1_u3.0_0303_v0_29dof_scene.xml"
)
DEFAULT_ROBOT_XML_PATH = (
  MJLAB_SRC_PATH
  / "src"
  / "mjlab"
  / "asset_zoo"
  / "robots"
  / "saya_12dof"
  / "v1.1_Whole_u3.0_0303"
  / "urdf"
  / "v1.1_u3.0_0303_v0_29dof_floating.xml"
)

# Edit these in code when you want to smooth one or more joints.
# Optional keys:
# - start_frame: defaults to 0
# - end_frame: defaults to the last frame
# - start_pose: defaults to the original joint value at start_frame
# - target_pos: defaults to the original joint value at end_frame
JOINT_SMOOTHING_EDITS: tuple[dict[str, int | float | str], ...] = (
  # {
  #   "joint_name": "right_wrist_yaw_joint",
  #   "end_frame": 120,
  #   "target_pos": 1.7,
  # },
  # {
  #   "joint_name": "right_wrist_yaw_joint",
  #   "start_frame": 120,
  #   "end_frame": 200,
  #   "start_pose": 1.7,
  # },
  # {
  #   "joint_name": "left_wrist_yaw_joint",
  #   "end_frame": 120,
  #   "target_pos": -1.5,
  # },
  # {
  #   "joint_name": "left_wrist_yaw_joint",
  #   "start_frame": 120,
  #   "end_frame": 200,
  #   "start_pose": -1.5,
  # },
  # {
  #   "joint_name": "left_wrist_roll_joint",
  #   "end_frame": 120,
  #   "target_pos": -1.,
  # },
  # {
  #   "joint_name": "left_wrist_roll_joint",
  #   "start_frame": 120,
  #   "end_frame": 200,
  #   "start_pose": -1.,
  # },

  {
    "joint_name": "waist_pitch_joint",
    # "end_frame": 120,
    "start_pose": -0.,
    "target_pos": -0.0,
  },
  {
    "joint_name": "waist_pitch_joint",
    # "start_frame": 120,
    "start_pose": -0.,
    "target_pos": -0.0,
  },


)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Visualize a retargeted motion npz with MuJoCo."
  )
  parser.add_argument("--motion", type=Path, default=DEFAULT_MOTION_PATH)
  parser.add_argument("--xml", type=Path, default=DEFAULT_SCENE_XML_PATH)
  parser.add_argument(
    "--robot-xml",
    type=Path,
    default=DEFAULT_ROBOT_XML_PATH,
    help="Robot-only XML used to validate qpos layout.",
  )
  parser.add_argument("--speed", type=float, default=1.0)
  parser.add_argument(
    "--fps",
    type=float,
    default=None,
    help="Override playback FPS. Defaults to the npz fps field.",
  )
  parser.add_argument(
    "--loop",
    action="store_true",
    default=True,
    help="Loop the playback. If not set, the last frame is held.",
  )
  parser.add_argument(
    "--freeze",
    action="store_true",
    help="Zero gravity for playback so the pose stays purely kinematic.",
  )
  parser.add_argument(
    "--root-body-index",
    type=int,
    default=0,
    help=(
      "Which body in body_pos_w/body_quat_w to use as the freejoint root pose. "
      "For the current retarget data, pelvis is index 0."
    ),
  )
  return parser.parse_args()


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(quat)
  if norm < 1e-8:
    return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
  return quat / norm


def _load_motion(npz_path: Path) -> dict[str, np.ndarray]:
  motion = np.load(npz_path)
  return {key: motion[key] for key in motion.files}


def _motion_fps(motion: dict[str, np.ndarray], fps_override: float | None) -> float:
  if fps_override is not None:
    return fps_override
  fps_arr = motion.get("fps")
  if fps_arr is None:
    raise ValueError("Motion npz does not contain 'fps'; please pass --fps.")
  return float(np.asarray(fps_arr).reshape(-1)[0])


def _validate_motion_against_model(
  motion: dict[str, np.ndarray], robot_model: mujoco.MjModel
) -> None:
  joint_pos = motion["joint_pos"]
  if joint_pos.ndim != 2:
    raise ValueError(f"Expected joint_pos to be 2D, got shape {joint_pos.shape}.")

  actuated_qpos_dim = robot_model.nq - 7
  if joint_pos.shape[1] != actuated_qpos_dim:
    raise ValueError(
      "joint_pos width does not match the 29DoF model: "
      f"{joint_pos.shape[1]} vs expected {actuated_qpos_dim}."
    )

  if "body_pos_w" in motion and "body_quat_w" in motion:
    body_count = motion["body_pos_w"].shape[1]
    if body_count not in (robot_model.nbody - 1, robot_model.nbody):
      raise ValueError(
        "body_pos_w body count does not match the model body count: "
        f"{body_count} vs expected {robot_model.nbody - 1} (without world) "
        f"or {robot_model.nbody} (with world)."
      )


def _extract_root_pose_from_motion(
  motion: dict[str, np.ndarray], root_body_index: int
) -> tuple[np.ndarray, np.ndarray]:
  if "body_pos_w" not in motion or "body_quat_w" not in motion:
    raise ValueError(
      "Motion npz must contain body_pos_w and body_quat_w to drive the freejoint."
    )
  body_pos_w = np.asarray(motion["body_pos_w"], dtype=np.float64)
  body_quat_w = np.asarray(motion["body_quat_w"], dtype=np.float64)
  if root_body_index < 0 or root_body_index >= body_pos_w.shape[1]:
    raise ValueError(
      f"root_body_index={root_body_index} is out of range for {body_pos_w.shape[1]} bodies."
    )
  root_pos = body_pos_w[:, root_body_index]
  root_quat = np.stack(
    [_normalize_quat(quat) for quat in body_quat_w[:, root_body_index]], axis=0
  )
  return root_pos, root_quat


def _build_qpos_frames(
  motion: dict[str, np.ndarray], robot_model: mujoco.MjModel, root_body_index: int
) -> np.ndarray:
  joint_pos = np.asarray(motion["joint_pos"], dtype=np.float64)
  num_frames = joint_pos.shape[0]
  qpos_frames = np.repeat(robot_model.qpos0[None, :], num_frames, axis=0).astype(
    np.float64
  )

  root_pos, root_quat = _extract_root_pose_from_motion(motion, root_body_index)
  qpos_frames[:, 0:3] = root_pos
  qpos_frames[:, 3:7] = root_quat
  qpos_frames[:, 7:] = joint_pos
  return qpos_frames


def _smoothstep(alpha: np.ndarray) -> np.ndarray:
  return alpha * alpha * (3.0 - 2.0 * alpha)


def _apply_joint_smoothing_edits(
  qpos_frames: np.ndarray,
  robot_model: mujoco.MjModel,
) -> np.ndarray:
  if not JOINT_SMOOTHING_EDITS:
    return qpos_frames

  edited_qpos_frames = qpos_frames.copy()
  num_frames = len(edited_qpos_frames)

  for edit in JOINT_SMOOTHING_EDITS:
    joint_name = str(edit["joint_name"])
    start_frame = int(edit.get("start_frame", 0))
    end_frame = int(edit.get("end_frame", num_frames - 1))

    joint_id = mujoco.mj_name2id(robot_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
      raise ValueError(f"Joint '{joint_name}' not found in robot model.")
    if joint_id == 0:
      raise ValueError("Joint smoothing does not support the floating base joint.")
    if start_frame < 0 or end_frame < start_frame or end_frame >= num_frames:
      raise ValueError(
        "Invalid frame range for joint smoothing edit: "
        f"{joint_name}, start={start_frame}, end={end_frame}, total={num_frames}."
      )

    joint_qpos_adr = robot_model.jnt_qposadr[joint_id]
    original_start_pos = float(qpos_frames[start_frame, joint_qpos_adr])
    original_end_pos = float(qpos_frames[end_frame, joint_qpos_adr])
    start_pose = float(edit.get("start_pose", original_start_pos))
    target_pos = float(edit.get("target_pos", original_end_pos))

    if start_frame == end_frame:
      edited_qpos_frames[start_frame, joint_qpos_adr] = target_pos
    else:
      alpha = np.linspace(0.0, 1.0, end_frame - start_frame + 1, dtype=np.float64)
      alpha = _smoothstep(alpha)
      edited_qpos_frames[start_frame : end_frame + 1, joint_qpos_adr] = (
        (1.0 - alpha) * start_pose + alpha * target_pos
      )

  return edited_qpos_frames


def _modified_output_path(npz_path: Path) -> Path:
  return npz_path.with_name(f"{npz_path.stem}_modified{npz_path.suffix}")


def _compute_qvel_frames(
  model: mujoco.MjModel, qpos_frames: np.ndarray, fps: float
) -> np.ndarray:
  qvel_frames = np.zeros((len(qpos_frames), model.nv), dtype=np.float64)
  dt = 1.0 / fps
  for frame_idx in range(len(qpos_frames) - 1):
    mujoco.mj_differentiatePos(
      model,
      qvel_frames[frame_idx],
      dt,
      qpos_frames[frame_idx],
      qpos_frames[frame_idx + 1],
    )
  if len(qpos_frames) > 1:
    qvel_frames[-1] = qvel_frames[-2]
  return qvel_frames


def _export_motion_npz(
  robot_model: mujoco.MjModel,
  qpos_frames: np.ndarray,
  fps: float,
  output_path: Path,
) -> None:
  data = mujoco.MjData(robot_model)
  qvel_frames = _compute_qvel_frames(robot_model, qpos_frames, fps)

  num_frames = len(qpos_frames)
  num_bodies = robot_model.nbody - 1
  joint_pos = qpos_frames[:, 7:].astype(np.float32)
  joint_vel = qvel_frames[:, 6:].astype(np.float32)
  body_pos_w = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)
  body_quat_w = np.zeros((num_frames, num_bodies, 4), dtype=np.float32)
  body_lin_vel_w = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)
  body_ang_vel_w = np.zeros((num_frames, num_bodies, 3), dtype=np.float32)

  velocity_buf = np.zeros(6, dtype=np.float64)
  for frame_idx in range(num_frames):
    data.qpos[:] = qpos_frames[frame_idx]
    data.qvel[:] = qvel_frames[frame_idx]
    mujoco.mj_forward(robot_model, data)

    body_pos_w[frame_idx] = data.xpos[1:]
    body_quat_w[frame_idx] = data.xquat[1:]

    for body_id in range(1, robot_model.nbody):
      mujoco.mj_objectVelocity(
        robot_model,
        data,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
        velocity_buf,
        0,
      )
      body_ang_vel_w[frame_idx, body_id - 1] = velocity_buf[:3]
      body_lin_vel_w[frame_idx, body_id - 1] = velocity_buf[3:]

  np.savez(
    output_path,
    fps=np.array([fps], dtype=np.float64),
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    body_pos_w=body_pos_w,
    body_quat_w=body_quat_w,
    body_lin_vel_w=body_lin_vel_w,
    body_ang_vel_w=body_ang_vel_w,
  )


def _render_frame(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  qpos_frame: np.ndarray,
) -> None:
  data.qpos[:] = qpos_frame
  data.qvel[:] = 0.0
  if model.nu > 0:
    data.ctrl[:] = 0.0
  mujoco.mj_forward(model, data)


def _format_progress_line(
  frame_idx: int,
  total_frames: int,
  paused: bool,
  *,
  bar_width: int = 32,
) -> str:
  current_frame = min(max(frame_idx + 1, 1), total_frames)
  filled = int(bar_width * current_frame / max(total_frames, 1))
  bar = "#" * filled + "-" * (bar_width - filled)
  status = "PAUSED" if paused else "PLAYING"
  return f"\r[{bar}] {current_frame}/{total_frames} {status}"


def main() -> None:
  args = _parse_args()

  scene_xml_path = args.xml.resolve()
  robot_xml_path = args.robot_xml.resolve()
  motion_path = args.motion.resolve()

  scene_model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
  robot_model = mujoco.MjModel.from_xml_path(str(robot_xml_path))
  data = mujoco.MjData(scene_model)

  motion = _load_motion(motion_path)
  _validate_motion_against_model(motion, robot_model)

  qpos_frames = _build_qpos_frames(motion, robot_model, args.root_body_index)
  qpos_frames = _apply_joint_smoothing_edits(qpos_frames, robot_model)
  # qpos_frames[0:, 34] = 0.3
  # qpos_frames[0:, 27] = 0.25
  fps = _motion_fps(motion, args.fps)
  if fps <= 0.0:
    raise ValueError(f"FPS must be positive, got {fps}.")

  output_path = _modified_output_path(motion_path)
  _export_motion_npz(robot_model, qpos_frames, fps, output_path)

  if args.freeze:
    scene_model.opt.gravity[:] = 0.0

  print(f"motion: {motion_path}")
  print(f"scene xml: {scene_xml_path}")
  print(f"robot xml: {robot_xml_path}")
  print(f"saved modified motion: {output_path}")
  total_frames = len(qpos_frames)
  print(f"frames: {total_frames}")
  print(f"fps: {fps}")
  print(f"loop: {args.loop}")
  print(f"joint smoothing edits: {len(JOINT_SMOOTHING_EDITS)}")
  print("controls: space pause/resume")

  frame_dt = 1.0 / fps
  playback_state = {"paused": False}

  def _key_callback(keycode: int) -> None:
    if keycode == mujoco.viewer.glfw.KEY_SPACE:
      playback_state["paused"] = not playback_state["paused"]

  with mujoco.viewer.launch_passive(
    scene_model,
    data,
    key_callback=_key_callback,
  ) as viewer:
    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True
    viewer.opt.geomgroup[:] = 1

    playback_elapsed = 0.0
    last_wall_time = time.perf_counter()

    try:
      while viewer.is_running():
        now = time.perf_counter()
        wall_dt = max(now - last_wall_time, 0.0)
        last_wall_time = now

        if not playback_state["paused"]:
          playback_elapsed += wall_dt * args.speed

        frame_idx = int(playback_elapsed / frame_dt)
        if args.loop:
          frame_idx %= total_frames
        else:
          if frame_idx >= total_frames:
            frame_idx = total_frames - 1
            playback_elapsed = frame_idx * frame_dt

        _render_frame(scene_model, data, qpos_frames[frame_idx])
        viewer.sync()

        sys.stdout.write(
          _format_progress_line(frame_idx, total_frames, playback_state["paused"])
        )
        sys.stdout.flush()

        if playback_state["paused"]:
          time.sleep(0.02)
        else:
          time.sleep(min(frame_dt / max(args.speed, 1e-8), 0.02))
    finally:
      sys.stdout.write("\n")
      sys.stdout.flush()


if __name__ == "__main__":
  main()
