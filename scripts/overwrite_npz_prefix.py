from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Overwrite all frames before a target frame with that target frame in a motion NPZ."
    )
  )
  parser.add_argument('input', type=Path, help='Input .npz file path')
  parser.add_argument(
    '--frame',
    type=int,
    default=95,
    help='Reference frame index used to overwrite earlier frames (default: 95)',
  )
  parser.add_argument(
    '--output',
    type=Path,
    default=None,
    help='Output .npz path. Defaults to <input>_prefix95.npz',
  )
  parser.add_argument(
    '--inplace',
    action='store_true',
    help='Overwrite the input file in place',
  )
  return parser.parse_args()


def _default_output_path(input_path: Path, frame_idx: int) -> Path:
  return input_path.with_name(f"{input_path.stem}_prefix{frame_idx}{input_path.suffix}")


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = path.with_suffix(path.suffix + '.tmp.npz')
  np.savez(tmp_path, **arrays)
  tmp_path.replace(path)


def main() -> None:
  args = _parse_args()
  input_path = args.input.resolve()
  if not input_path.exists():
    raise FileNotFoundError(f'Input NPZ not found: {input_path}')

  with np.load(input_path, allow_pickle=True) as data:
    arrays = {key: np.array(data[key], copy=True) for key in data.files}

  if 'joint_pos' not in arrays:
    raise ValueError("Input NPZ must contain 'joint_pos' to infer frame count")

  frame_count = int(arrays['joint_pos'].shape[0])
  frame_idx = int(args.frame)
  if not 0 <= frame_idx < frame_count:
    raise ValueError(
      f'frame={frame_idx} out of range for motion with {frame_count} frames'
    )

  for key, value in arrays.items():
    if value.ndim >= 1 and value.shape[0] == frame_count:
      value[:frame_idx] = value[frame_idx]

  if args.inplace:
    output_path = input_path
  else:
    output_path = args.output.resolve() if args.output is not None else _default_output_path(input_path, frame_idx)

  _save_npz(output_path, arrays)
  print(f'[INFO] Input: {input_path}')
  print(f'[INFO] Frame count: {frame_count}')
  print(f'[INFO] Overwrote frames [0, {frame_idx}) with frame {frame_idx}')
  print(f'[INFO] Saved: {output_path}')


if __name__ == '__main__':
  main()
