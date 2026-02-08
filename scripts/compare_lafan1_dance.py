#!/usr/bin/env python3
"""Compare real vs MuJoCo lafan1 dance logs and visualize differences.

Outputs several plots to help understand tracking error and vibration sources:
  - joint position time-series (real vs sim)
  - velocity time-series
  - torque time-series
  - per-joint RMS tracking error (cmd vs measured) for real and sim
  - per-joint RMS difference between real-world and sim measured positions
  - velocity jerk (d/dt of velocity) RMS to highlight high-frequency content
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


# Unitree G1 29 关节的自然顺序（与 MJCF/日志一致）。
JOINT_NAMES: tuple[str, ...] = (
  "左髋俯仰",
  "左髋滚转",
  "左髋偏航",
  "左膝",
  "左踝俯仰",
  "左踝滚转",
  "右髋俯仰",
  "右髋滚转",
  "右髋偏航",
  "右膝",
  "右踝俯仰",
  "右踝滚转",
  "腰偏航",
  "腰滚转",
  "腰俯仰",
  "左肩俯仰",
  "左肩滚转",
  "左肩偏航",
  "左肘",
  "左腕滚转",
  "左腕俯仰",
  "左腕偏航",
  "右肩俯仰",
  "右肩滚转",
  "右肩偏航",
  "右肘",
  "右腕滚转",
  "右腕俯仰",
  "右腕偏航",
)


def setup_fonts() -> str | None:
  """Prefer a CJK字体 to avoid缺字; return chosen name or None."""
  preferred = (
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "SimHei",
    "WenQuanYi Micro Hei",
    "Microsoft YaHei",
    "PingFang SC",
  )
  for name in preferred:
    try:
      font_manager.findfont(name, fallback_to_default=False)
    except Exception:
      continue
    plt.rcParams["font.sans-serif"] = [name] + plt.rcParams.get("font.sans-serif", [])
    plt.rcParams["axes.unicode_minus"] = False
    return name
  plt.rcParams["axes.unicode_minus"] = False
  return None


def load_log(path: Path) -> dict[str, np.ndarray]:
  data = json.loads(path.read_text())
  if not isinstance(data, list) or not data:
    raise ValueError(f"{path} has no data")

  time = np.asarray([row["time"] for row in data], dtype=float)
  time = time - time[0]  # start at 0 for easier alignment

  def stack(field: str) -> np.ndarray:
    return np.asarray([row[field][0] for row in data], dtype=float)

  return {
    "time": time,
    "pos_cmd": stack("joint_pos_cmd"),
    "pos_real": stack("joint_pos_real"),
    "vel": stack("joint_vel"),
    "tau": stack("joint_tau"),
  }


def resample_to(log: dict[str, np.ndarray], t_target: np.ndarray) -> dict[str, np.ndarray]:
  def interp(matrix: np.ndarray) -> np.ndarray:
    return np.column_stack(
      [np.interp(t_target, log["time"], matrix[:, j]) for j in range(matrix.shape[1])]
    )

  return {
    "time": t_target,
    "pos_cmd": interp(log["pos_cmd"]),
    "pos_real": interp(log["pos_real"]),
    "vel": interp(log["vel"]),
    "tau": interp(log["tau"]),
  }


def align_logs(
  real_log: dict[str, np.ndarray],
  sim_log: dict[str, np.ndarray],
  target_hz: float = 50.0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
  end = min(real_log["time"][-1], sim_log["time"][-1])
  dt = 1.0 / target_hz
  t_common = np.arange(0.0, end, dt)
  return resample_to(real_log, t_common), resample_to(sim_log, t_common), t_common


def rms_along_time(arr: np.ndarray) -> np.ndarray:
  return np.sqrt(np.mean(np.square(arr), axis=0))


def plot_joint_grid(
  t: np.ndarray,
  a: np.ndarray,
  b: np.ndarray,
  joint_names: Iterable[str],
  labels: tuple[str, str],
  ylabel: str,
  xlabel: str,
  title: str,
  outfile: Path,
  xticks: np.ndarray | None = None,
) -> None:
  joint_names = list(joint_names)
  n = len(joint_names)
  ncols = min(5, n)
  nrows = math.ceil(n / ncols)

  fig, axes = plt.subplots(
    nrows=nrows,
    ncols=ncols,
    figsize=(4.0 * ncols, 2.2 * nrows),
    sharex=True,
  )
  axes = np.array(axes).reshape(-1)

  for j, name in enumerate(joint_names):
    ax = axes[j]
    ax.plot(t, a[:, j], label=labels[0], linewidth=1.0)
    ax.plot(t, b[:, j], label=labels[1], linewidth=1.0, alpha=0.85)
    ax.set_title(name, fontsize=9)
    if xticks is not None:
      ax.set_xticks(xticks)

  for ax in axes[n:]:
    ax.axis("off")

  fig.supxlabel(xlabel)
  fig.supylabel(ylabel)
  handles, legend_labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, legend_labels, loc="upper right")
  fig.suptitle(title)
  fig.tight_layout(rect=[0, 0, 1, 0.96])
  outfile.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(outfile, dpi=200)
  plt.close(fig)


def plot_bar(
  values: np.ndarray,
  joint_names: Iterable[str],
  title: str,
  ylabel: str,
  outfile: Path,
  other: np.ndarray | None = None,
  other_label: str | None = None,
) -> None:
  joint_names = list(joint_names)
  idx = np.arange(len(joint_names))
  width = 0.35 if other is not None else 0.6
  fig, ax = plt.subplots(figsize=(max(10, len(joint_names) * 0.4), 4))
  ax.bar(idx - width / 2, values, width, label="real" if other is not None else ylabel)
  if other is not None:
    ax.bar(idx + width / 2, other, width, label=other_label or "sim")
  ax.set_title(title)
  ax.set_ylabel(ylabel)
  ax.set_xticks(idx, joint_names, rotation=60, ha="right")
  ax.grid(axis="y", linestyle="--", alpha=0.5)
  ax.legend()
  fig.tight_layout()
  outfile.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(outfile, dpi=200)
  plt.close(fig)


def torque_fft(
  tau: np.ndarray,
  dt: float,
  smooth_hz: float | None = None,
  max_freq: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """返回频率向量及幅值谱（逐关节），支持平滑/限频。

  - 先去直流并乘 Hann 窗，降低泄漏。
  - 可按 smooth_hz 做移动平均平滑，弱化高频毛刺。
  - 可用 max_freq 截断频段。
  """
  tau_centered = tau - np.mean(tau, axis=0, keepdims=True)
  window = np.hanning(tau.shape[0])[:, None]
  tau_win = tau_centered * window

  fft = np.fft.rfft(tau_win, axis=0)
  freq = np.fft.rfftfreq(tau_win.shape[0], dt)
  amp = np.abs(fft) / np.sum(window)

  if smooth_hz and len(freq) > 1:
    df = freq[1] - freq[0]
    kernel_size = max(1, int(round(smooth_hz / df)))
    if kernel_size > 1:
      kernel = np.ones(kernel_size) / kernel_size
      amp = np.apply_along_axis(lambda x: np.convolve(x, kernel, mode="same"), 0, amp)

  if max_freq is not None:
    mask = freq <= max_freq
    freq = freq[mask]
    amp = amp[mask]

  return freq, amp


def main() -> None:
  parser = argparse.ArgumentParser(
    description="对比实机 vs MuJoCo 的 lafan1 舞蹈日志并生成可视化（含频谱）。",
  )
  parser.add_argument(
    "--real",
    type=Path,
    default=Path("src/mjlab/scripts/lafan1_dance_0_25_scale_real.json"),
    help="Path to real robot JSON log.",
  )
  parser.add_argument(
    "--sim",
    type=Path,
    default=Path("src/mjlab/scripts/lafan1_dance_0_25_scale_mujoco.json"),
    help="Path to MuJoCo JSON log.",
  )
  parser.add_argument(
    "--outdir",
    type=Path,
    default=Path("logs/lafan1_dance_compare"),
    help="Directory to store plots.",
  )
  parser.add_argument(
    "--hz",
    type=float,
    default=50.0,
    help="Resample rate (Hz) for alignment (default: 50).",
  )
  parser.add_argument(
    "--fft-max-freq",
    type=float,
    default=60.0,
    help="频谱显示的最高频率（Hz），默认 60Hz。",
  )
  parser.add_argument(
    "--fft-smooth-hz",
    type=float,
    default=1.0,
    help="频谱平滑窗口带宽（Hz，移动平均），默认 1Hz，设为 0 关闭。",
  )
  args = parser.parse_args()
  font_used = setup_fonts()
  if font_used:
    print(f"使用字体: {font_used}")
  else:
    print("未找到中文字体，可能会出现缺字警告，可安装 Noto Sans CJK / SimHei 等。")

  real_log = load_log(args.real)
  sim_log = load_log(args.sim)
  if real_log["pos_real"].shape[1] != sim_log["pos_real"].shape[1]:
    raise ValueError("Joint count differs between logs.")

  joint_names = JOINT_NAMES
  real_aligned, sim_aligned, t = align_logs(real_log, sim_log, target_hz=args.hz)

  # Position comparison.
  plot_joint_grid(
    t,
    real_aligned["pos_real"],
    sim_aligned["pos_real"],
    joint_names,
    labels=("实机测量", "仿真测量"),
    ylabel="关节位置 [rad]",
    xlabel="时间 [秒]",
    title="关节实际位置对比",
    outfile=args.outdir / "positions_real_vs_sim.png",
  )

  # Velocity comparison.
  plot_joint_grid(
    t,
    real_aligned["vel"],
    sim_aligned["vel"],
    joint_names,
    labels=("实机测量", "仿真测量"),
    ylabel="关节速度 [rad/s]",
    xlabel="时间 [秒]",
    title="关节速度对比",
    outfile=args.outdir / "velocities_real_vs_sim.png",
  )

  # Torque comparison.
  plot_joint_grid(
    t,
    real_aligned["tau"],
    sim_aligned["tau"],
    joint_names,
    labels=("实机力矩", "仿真力矩"),
    ylabel="关节力矩 [Nm]",
    xlabel="时间 [秒]",
    title="关节力矩对比",
    outfile=args.outdir / "torques_real_vs_sim.png",
  )

  # Tracking error within each run (cmd vs measured).
  real_track_err = real_aligned["pos_real"] - real_aligned["pos_cmd"]
  sim_track_err = sim_aligned["pos_real"] - sim_aligned["pos_cmd"]
  plot_bar(
    rms_along_time(real_track_err),
    joint_names,
    title="跟踪 RMS 误差（指令 vs 实测）",
    ylabel="RMS 位置误差 [rad]",
    outfile=args.outdir / "tracking_rms_cmd_vs_measured.png",
    other=rms_along_time(sim_track_err),
    other_label="仿真",
  )

  # Difference between real-world measured and sim measured.
  plot_bar(
    rms_along_time(real_aligned["pos_real"] - sim_aligned["pos_real"]),
    joint_names,
    title="实测 vs 仿真实测 RMS 差异",
    ylabel="RMS 位置差 [rad]",
    outfile=args.outdir / "rms_real_vs_sim_gap.png",
  )

  # Velocity jerk (helps spot vibration/high-frequency content).
  dt = 1.0 / args.hz
  real_jerk = np.gradient(real_aligned["vel"], dt, axis=0)
  sim_jerk = np.gradient(sim_aligned["vel"], dt, axis=0)
  plot_bar(
    rms_along_time(real_jerk),
    joint_names,
    title="速度 jerk RMS（高频振动指标）",
    ylabel="jerk RMS [rad/s^2]",
    outfile=args.outdir / "velocity_jerk_rms.png",
    other=rms_along_time(sim_jerk),
    other_label="仿真",
  )

  # Torque frequency spectrum (helps identify振动主频).
  freq, real_tau_fft = torque_fft(
    real_aligned["tau"],
    dt,
    smooth_hz=args.fft_smooth_hz if args.fft_smooth_hz > 0 else None,
    max_freq=args.fft_max_freq,
  )
  _, sim_tau_fft = torque_fft(
    sim_aligned["tau"],
    dt,
    smooth_hz=args.fft_smooth_hz if args.fft_smooth_hz > 0 else None,
    max_freq=args.fft_max_freq,
  )
  # 在频谱图横轴标出频率刻度。
  freq_ticks = np.linspace(0, freq[-1], num=6) if len(freq) else None
  plot_joint_grid(
    freq,
    real_tau_fft,
    sim_tau_fft,
    joint_names,
    labels=("实机力矩频谱", "仿真力矩频谱"),
    ylabel="力矩幅值",
    xlabel="频率 [Hz]",
    title="关节力矩频谱对比",
    outfile=args.outdir / "torque_fft_real_vs_sim.png",
    xticks=freq_ticks,
  )

  print(f"Plots saved to {args.outdir}")


if __name__ == "__main__":
  main()
