from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROBOT_XML_PATH = (
  REPO_ROOT
  / "src"
  / "mjlab"
  / "asset_zoo"
  / "robots"
  / "saya_12dof"
  / "v1.1_Whole_u3.0_0303"
  / "urdf"
  / "v1.1_u3.0_0303_v0_29dof_floating_stable_collision.xml"
)

CONTACT_NAMES = (
  "left_hand",
  "right_hand",
  "left_foot",
  "right_foot",
  "left_knee",
  "right_knee",
)
CONTACT_DTYPE = np.bool_


@dataclass(frozen=True)
class ContactGroup:
  name: str
  patterns: tuple[str, ...]
  color: tuple[float, float, float, float]
  geom_ids: tuple[int, ...] = ()


CONTACT_GROUPS = (
  ContactGroup(
    name="left_hand",
    patterns=(
      r"^left_hand_support_collision$",
      r"^left_wrist_yaw_support_collision$",
    ),
    color=(0.1, 0.8, 1.0, 1.0),
  ),
  ContactGroup(
    name="right_hand",
    patterns=(
      r"^right_hand_support_collision$",
      r"^right_wrist_yaw_support_collision$",
    ),
    color=(1.0, 0.45, 0.15, 1.0),
  ),
  ContactGroup(
    name="left_foot",
    patterns=(r"^left_foot_collision.*$", r"^left_ankle_roll_link_geom_\d+$"),
    color=(0.2, 1.0, 0.3, 1.0),
  ),
  ContactGroup(
    name="right_foot",
    patterns=(r"^right_foot_collision.*$", r"^right_ankle_roll_link_geom_\d+$"),
    color=(1.0, 0.2, 0.8, 1.0),
  ),
  ContactGroup(
    name="left_knee",
    patterns=(r"^left_knee_support_collision$",),
    color=(0.9, 0.9, 0.15, 1.0),
  ),
  ContactGroup(
    name="right_knee",
    patterns=(r"^right_knee_support_collision$",),
    color=(0.7, 0.35, 1.0, 1.0),
  ),
)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Append reference hand/foot contact masks to a motion NPZ by replaying it "
      "in the Saya 29DoF MuJoCo model."
    )
  )
  parser.add_argument("input", type=Path, help="Input motion .npz path.")
  parser.add_argument("output", type=Path, help="Output motion .npz path.")
  parser.add_argument(
    "--robot-xml",
    type=Path,
    default=DEFAULT_ROBOT_XML_PATH,
    help="Robot XML used for replay and contact detection.",
  )
  parser.add_argument(
    "--root-body-index",
    type=int,
    default=0,
    help="Root body index in body_pos_w/body_quat_w used for the free joint.",
  )
  parser.add_argument(
    "--smooth-gap",
    type=int,
    default=2,
    help="Fill false gaps of at most this many frames inside a contact segment.",
  )
  parser.add_argument(
    "--smooth-min-length",
    type=int,
    default=2,
    help="Remove true contact segments shorter than this many frames.",
  )
  parser.add_argument(
    "--no-smooth",
    action="store_true",
    help="Save raw contact masks without temporal smoothing.",
  )
  parser.add_argument(
    "--use-existing-mask",
    action="store_true",
    help=(
      "Use ref_contact_mask already stored in the input NPZ as the edit base "
      "instead of regenerating it from MuJoCo contacts."
    ),
  )
  parser.add_argument(
    "--print-intervals",
    action="store_true",
    default=True,
    help="Print contact intervals after generation.",
  )
  parser.add_argument(
    "--preview",
    action="store_true",
    help="Open a MuJoCo viewer to inspect the generated contact mask.",
  )
  parser.add_argument(
    "--keep-interval",
    action="append",
    default=[],
    metavar="CONTACT:START-END[,START-END...]",
    help=(
      "For a contact channel, keep only the listed inclusive frame intervals. "
      "Can be repeated. Example: --keep-interval right_foot:455- "
      "--keep-interval left_foot:510-"
    ),
  )
  parser.add_argument(
    "--add-interval",
    action="append",
    default=[],
    metavar="CONTACT:START-END[,START-END...]",
    help=(
      "Set a contact channel to true on the listed inclusive frame intervals. "
      "Can be repeated."
    ),
  )
  parser.add_argument(
    "--remove-interval",
    action="append",
    default=[],
    metavar="CONTACT:START-END[,START-END...]",
    help=(
      "Set a contact channel to false on the listed inclusive frame intervals. "
      "Can be repeated."
    ),
  )
  parser.add_argument(
    "--speed",
    type=float,
    default=1.0,
    help="Preview playback speed multiplier.",
  )
  parser.add_argument(
    "--fps",
    type=float,
    default=None,
    help="Override preview FPS. Defaults to the motion npz fps field.",
  )
  return parser.parse_args()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
  with np.load(path, allow_pickle=True) as data:
    return {key: np.array(data[key], copy=True) for key in data.files}


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + ".tmp.npz")
  np.savez(tmp_path, **arrays)
  tmp_path.replace(path)


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
  norm = np.linalg.norm(quat)
  if norm < 1e-8:
    return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
  return quat / norm


def _motion_fps(motion: dict[str, np.ndarray], fps_override: float | None) -> float:
  if fps_override is not None:
    return fps_override
  fps = motion.get("fps")
  if fps is None:
    return 50.0
  return float(np.asarray(fps).reshape(-1)[0])


def _validate_motion(motion: dict[str, np.ndarray], model: mujoco.MjModel) -> int:
  for key in ("joint_pos", "body_pos_w", "body_quat_w"):
    if key not in motion:
      raise ValueError(f"Input NPZ is missing required key: {key}")
  joint_pos = motion["joint_pos"]
  if joint_pos.ndim != 2:
    raise ValueError(f"joint_pos must have shape (T, J), got {joint_pos.shape}")
  expected_joints = model.nq - 7
  if joint_pos.shape[1] != expected_joints:
    raise ValueError(
      "joint_pos width does not match model actuated qpos dimension: "
      f"{joint_pos.shape[1]} vs {expected_joints}"
    )
  frame_count = int(joint_pos.shape[0])
  if motion["body_pos_w"].shape[0] != frame_count:
    raise ValueError("body_pos_w frame count does not match joint_pos")
  if motion["body_quat_w"].shape[0] != frame_count:
    raise ValueError("body_quat_w frame count does not match joint_pos")
  return frame_count


def _build_qpos_frames(
  motion: dict[str, np.ndarray],
  model: mujoco.MjModel,
  root_body_index: int,
) -> np.ndarray:
  frame_count = _validate_motion(motion, model)
  body_pos_w = np.asarray(motion["body_pos_w"], dtype=np.float64)
  body_quat_w = np.asarray(motion["body_quat_w"], dtype=np.float64)
  if root_body_index < 0 or root_body_index >= body_pos_w.shape[1]:
    raise ValueError(
      f"root_body_index={root_body_index} out of range for body_pos_w shape "
      f"{body_pos_w.shape}"
    )

  qpos = np.repeat(model.qpos0[None, :], frame_count, axis=0).astype(np.float64)
  qpos[:, 0:3] = body_pos_w[:, root_body_index]
  qpos[:, 3:7] = np.stack(
    [_normalize_quat(q) for q in body_quat_w[:, root_body_index]], axis=0
  )
  qpos[:, 7:] = np.asarray(motion["joint_pos"], dtype=np.float64)
  return qpos


def _validate_existing_mask(motion: dict[str, np.ndarray], frame_count: int) -> np.ndarray:
  if "ref_contact_mask" not in motion:
    raise ValueError("--use-existing-mask requires input NPZ key: ref_contact_mask")
  mask = np.asarray(motion["ref_contact_mask"], dtype=CONTACT_DTYPE)
  expected_shape = (frame_count, len(CONTACT_NAMES))
  if mask.shape != expected_shape:
    raise ValueError(
      "Existing ref_contact_mask shape does not match current contact layout: "
      f"{mask.shape} vs expected {expected_shape}. "
      f"Contact names are: {', '.join(CONTACT_NAMES)}"
    )
  return mask


def _add_floor(xml_path: Path) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(xml_path))
  _name_unnamed_geoms(spec)
  floor = spec.worldbody.add_geom()
  floor.name = "floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size[:] = np.array((0.0, 0.0, 0.05), dtype=np.float64)
  return spec.compile()


def _name_unnamed_geoms(spec: mujoco.MjSpec) -> None:
  per_body_count: dict[str, int] = {}
  for geom in spec.geoms:
    if geom.name:
      continue
    body_name = geom.parent.name if geom.parent is not None else "world"
    idx = per_body_count.get(body_name, 0)
    geom.name = f"{body_name}_geom_{idx}"
    per_body_count[body_name] = idx + 1


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
  return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""


def _resolve_groups(model: mujoco.MjModel) -> tuple[ContactGroup, ...]:
  names = [_geom_name(model, i) for i in range(model.ngeom)]
  resolved: list[ContactGroup] = []
  for group in CONTACT_GROUPS:
    regexes = [re.compile(pattern) for pattern in group.patterns]
    ids = tuple(
      geom_id
      for geom_id, geom_name in enumerate(names)
      if any(regex.match(geom_name) for regex in regexes)
    )
    if not ids:
      print(
        f"[WARNING] No geoms matched contact group '{group.name}' "
        f"patterns={group.patterns}"
      )
    else:
      matched = ", ".join(names[i] for i in ids)
      print(f"[INFO] {group.name}: {matched}")
    resolved.append(
      ContactGroup(
        name=group.name,
        patterns=group.patterns,
        color=group.color,
        geom_ids=ids,
      )
    )
  return tuple(resolved)


def _compute_qvel_frames(
  model: mujoco.MjModel, qpos_frames: np.ndarray, fps: float
) -> np.ndarray:
  qvel = np.zeros((len(qpos_frames), model.nv), dtype=np.float64)
  dt = 1.0 / fps
  for i in range(len(qpos_frames) - 1):
    mujoco.mj_differentiatePos(model, qvel[i], dt, qpos_frames[i], qpos_frames[i + 1])
  if len(qpos_frames) > 1:
    qvel[-1] = qvel[-2]
  return qvel


def _raw_contact_mask(
  model: mujoco.MjModel,
  qpos_frames: np.ndarray,
  fps: float,
  groups: tuple[ContactGroup, ...],
) -> np.ndarray:
  data = mujoco.MjData(model)
  qvel_frames = _compute_qvel_frames(model, qpos_frames, fps)
  floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
  if floor_id < 0:
    raise ValueError("Compiled model does not contain a 'floor' geom")

  masks = np.zeros((len(qpos_frames), len(groups)), dtype=CONTACT_DTYPE)
  group_geom_ids = [set(group.geom_ids) for group in groups]
  for frame_idx, qpos in enumerate(qpos_frames):
    data.qpos[:] = qpos
    data.qvel[:] = qvel_frames[frame_idx]
    mujoco.mj_forward(model, data)

    for contact_idx in range(data.ncon):
      contact = data.contact[contact_idx]
      geom1 = int(contact.geom1)
      geom2 = int(contact.geom2)
      if geom1 != floor_id and geom2 != floor_id:
        continue
      other = geom2 if geom1 == floor_id else geom1
      for group_idx, geom_ids in enumerate(group_geom_ids):
        if other in geom_ids:
          masks[frame_idx, group_idx] = True
  return masks


def _fill_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
  if max_gap <= 0:
    return mask
  out = mask.copy()
  n = len(out)
  i = 0
  while i < n:
    if out[i]:
      i += 1
      continue
    start = i
    while i < n and not out[i]:
      i += 1
    end = i
    if start > 0 and end < n and end - start <= max_gap:
      out[start:end] = True
  return out


def _remove_short_segments(mask: np.ndarray, min_length: int) -> np.ndarray:
  if min_length <= 1:
    return mask
  out = mask.copy()
  n = len(out)
  i = 0
  while i < n:
    if not out[i]:
      i += 1
      continue
    start = i
    while i < n and out[i]:
      i += 1
    end = i
    if end - start < min_length:
      out[start:end] = False
  return out


def _smooth_mask(mask: np.ndarray, max_gap: int, min_length: int) -> np.ndarray:
  smoothed = mask.copy()
  for col in range(smoothed.shape[1]):
    smoothed[:, col] = _fill_short_gaps(smoothed[:, col], max_gap)
    smoothed[:, col] = _remove_short_segments(smoothed[:, col], min_length)
  return smoothed


def _parse_interval_token(token: str, frame_count: int) -> tuple[int, int]:
  if "-" not in token:
    start = end = int(token)
  else:
    start_text, end_text = token.split("-", 1)
    start = 0 if start_text == "" else int(start_text)
    end = frame_count - 1 if end_text == "" else int(end_text)
  if start < 0 or end < start or end >= frame_count:
    raise ValueError(
      f"Invalid interval '{token}' for motion with {frame_count} frames"
    )
  return start, end


def _parse_interval_edit(
  edit: str, frame_count: int
) -> tuple[int, list[tuple[int, int]]]:
  if ":" not in edit:
    raise ValueError(
      f"Invalid interval edit '{edit}'. Expected CONTACT:START-END[,START-END...]"
    )
  name, ranges_text = edit.split(":", 1)
  name = name.strip()
  if name not in CONTACT_NAMES:
    raise ValueError(
      f"Unknown contact '{name}'. Valid contacts: {', '.join(CONTACT_NAMES)}"
    )
  if not ranges_text.strip():
    raise ValueError(f"Interval edit '{edit}' has no frame intervals")
  intervals = [
    _parse_interval_token(token.strip(), frame_count)
    for token in ranges_text.split(",")
    if token.strip()
  ]
  return CONTACT_NAMES.index(name), intervals


def _apply_interval_edits(
  mask: np.ndarray,
  *,
  keep: list[str],
  add: list[str],
  remove: list[str],
) -> np.ndarray:
  edited = mask.copy()
  frame_count = edited.shape[0]

  for spec in keep:
    channel, intervals = _parse_interval_edit(spec, frame_count)
    kept = np.zeros(frame_count, dtype=CONTACT_DTYPE)
    for start, end in intervals:
      kept[start : end + 1] = edited[start : end + 1, channel]
    edited[:, channel] = kept

  for spec in add:
    channel, intervals = _parse_interval_edit(spec, frame_count)
    for start, end in intervals:
      edited[start : end + 1, channel] = True

  for spec in remove:
    channel, intervals = _parse_interval_edit(spec, frame_count)
    for start, end in intervals:
      edited[start : end + 1, channel] = False

  return edited


def _intervals(mask: np.ndarray) -> list[tuple[int, int]]:
  intervals: list[tuple[int, int]] = []
  i = 0
  n = len(mask)
  while i < n:
    if not mask[i]:
      i += 1
      continue
    start = i
    while i < n and mask[i]:
      i += 1
    intervals.append((start, i - 1))
  return intervals


def _print_intervals(mask: np.ndarray, fps: float) -> None:
  print("[INFO] Contact intervals:")
  for idx, name in enumerate(CONTACT_NAMES):
    intervals = _intervals(mask[:, idx])
    if not intervals:
      print(f"  {name}: none")
      continue
    formatted = [
      f"{start}-{end} ({start / fps:.2f}s-{end / fps:.2f}s)"
      for start, end in intervals
    ]
    print(f"  {name}: {', '.join(formatted)}")


def _set_frame(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  qpos: np.ndarray,
) -> None:
  data.qpos[:] = qpos
  data.qvel[:] = 0.0
  if model.nu > 0:
    data.ctrl[:] = 0.0
  mujoco.mj_forward(model, data)


def _geom_center(model: mujoco.MjModel, data: mujoco.MjData, geom_ids: tuple[int, ...]):
  if not geom_ids:
    return None
  return np.mean(data.geom_xpos[list(geom_ids)], axis=0)


def _add_contact_markers(
  viewer: mujoco.viewer.Handle,
  model: mujoco.MjModel,
  data: mujoco.MjData,
  groups: tuple[ContactGroup, ...],
  mask_row: np.ndarray,
) -> None:
  for group_idx, active in enumerate(mask_row):
    if not active:
      continue
    group = groups[group_idx]
    pos = _geom_center(model, data, group.geom_ids)
    if pos is None:
      continue
    viewer.user_scn.ngeom += 1
    geom = viewer.user_scn.geoms[viewer.user_scn.ngeom - 1]
    mujoco.mjv_initGeom(
      geom,
      mujoco.mjtGeom.mjGEOM_SPHERE,
      np.array((0.045, 0.0, 0.0), dtype=np.float64),
      pos,
      np.eye(3).reshape(-1),
      np.array(group.color, dtype=np.float32),
    )


def _preview(
  model: mujoco.MjModel,
  qpos_frames: np.ndarray,
  mask: np.ndarray,
  groups: tuple[ContactGroup, ...],
  fps: float,
  speed: float,
  motion: dict[str, np.ndarray],
  output_path: Path,
) -> None:
  data = mujoco.MjData(model)
  frame_dt = 1.0 / fps
  edit_mask = mask.copy()
  state = {"paused": False, "frame": 0, "saved": True}

  def save_current_mask() -> None:
    motion["ref_contact_mask"] = edit_mask.astype(CONTACT_DTYPE)
    motion["ref_contact_names"] = np.asarray(CONTACT_NAMES)
    _save_npz(output_path, motion)
    state["saved"] = True
    print(f"\n[INFO] saved: {output_path}")

  def key_callback(keycode: int) -> None:
    if keycode == mujoco.viewer.glfw.KEY_SPACE:
      state["paused"] = not state["paused"]
    elif keycode in (
      mujoco.viewer.glfw.KEY_LEFT,
      mujoco.viewer.glfw.KEY_RIGHT,
      mujoco.viewer.glfw.KEY_COMMA,
      mujoco.viewer.glfw.KEY_PERIOD,
    ):
      state["paused"] = True
      delta = (
        -1
        if keycode in (mujoco.viewer.glfw.KEY_LEFT, mujoco.viewer.glfw.KEY_COMMA)
        else 1
      )
      state["frame"] = int((state["frame"] + delta) % len(qpos_frames))
    elif mujoco.viewer.glfw.KEY_1 <= keycode <= mujoco.viewer.glfw.KEY_6:
      channel = keycode - mujoco.viewer.glfw.KEY_1
      if channel < edit_mask.shape[1]:
        edit_mask[state["frame"], channel] = ~edit_mask[state["frame"], channel]
        state["paused"] = True
        state["saved"] = False
        print(
          f"\n[INFO] toggled {CONTACT_NAMES[channel]} at frame {state['frame']} "
          f"to {bool(edit_mask[state['frame'], channel])}"
        )
    elif keycode == mujoco.viewer.glfw.KEY_S:
      save_current_mask()

  print("[INFO] Preview controls: space pause/resume, left/right step, 1-6 toggle contacts, S save")
  last_time = time.time()
  with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=True
  ) as viewer:
    while viewer.is_running():
      now = time.time()
      if not state["paused"] and now - last_time >= frame_dt / max(speed, 1e-6):
        state["frame"] = int((state["frame"] + 1) % len(qpos_frames))
        last_time = now

      frame = int(state["frame"])
      _set_frame(model, data, qpos_frames[frame])
      viewer.user_scn.ngeom = 0
      _add_contact_markers(viewer, model, data, groups, edit_mask[frame])
      active = [name for name, flag in zip(CONTACT_NAMES, edit_mask[frame]) if flag]
      viewer.set_texts(
        (
          mujoco.mjtFontScale.mjFONTSCALE_150,
          mujoco.mjtGridPos.mjGRID_TOPLEFT,
          "contact mask",
          f"frame {frame}/{len(qpos_frames) - 1} "
          f"contact={','.join(active) if active else 'none'} "
          f"{'saved' if state['saved'] else 'UNSAVED'}",
        )
      )
      viewer.sync()
      time.sleep(0.001)


def main() -> None:
  args = _parse_args()
  input_path = args.input.resolve()
  output_path = args.output.resolve()
  robot_xml = args.robot_xml.resolve()
  if not input_path.exists():
    raise FileNotFoundError(f"Input NPZ not found: {input_path}")
  if not robot_xml.exists():
    raise FileNotFoundError(f"Robot XML not found: {robot_xml}")

  print(f"[INFO] input: {input_path}")
  print(f"[INFO] output: {output_path}")
  print(f"[INFO] robot xml: {robot_xml}")

  model = _add_floor(robot_xml)
  groups = _resolve_groups(model)
  motion = _load_npz(input_path)
  fps = _motion_fps(motion, args.fps)
  if fps <= 0.0:
    raise ValueError(f"FPS must be positive, got {fps}")
  qpos_frames = _build_qpos_frames(motion, model, args.root_body_index)

  if args.use_existing_mask:
    mask = _validate_existing_mask(motion, len(qpos_frames))
    print("[INFO] Using existing ref_contact_mask as edit base.")
  else:
    raw_mask = _raw_contact_mask(model, qpos_frames, fps, groups)
    mask = (
      raw_mask
      if args.no_smooth
      else _smooth_mask(raw_mask, args.smooth_gap, args.smooth_min_length)
    )
  final_mask = _apply_interval_edits(
    mask,
    keep=args.keep_interval,
    add=args.add_interval,
    remove=args.remove_interval,
  )

  motion["ref_contact_mask"] = final_mask.astype(CONTACT_DTYPE)
  motion["ref_contact_names"] = np.asarray(CONTACT_NAMES)
  _save_npz(output_path, motion)
  print(f"[INFO] saved: {output_path}")

  if args.print_intervals:
    if args.keep_interval or args.add_interval or args.remove_interval:
      print("[INFO] Contact mask intervals before review edits:")
      _print_intervals(mask, fps)
      print("[INFO] Reviewed contact mask intervals after review edits:")
    _print_intervals(final_mask, fps)

  if args.preview:
    _preview(
      model, qpos_frames, final_mask, groups, fps, args.speed, motion, output_path
    )


if __name__ == "__main__":
  main()
