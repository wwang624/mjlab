"""B1 robot constants and entity configuration.

Aligns with G1 style: create MuJoCo built-in <position> actuators programmatically,
so policy outputs joint position targets and MuJoCo's PD handles the torques.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

##
# MJCF and assets.
##

B1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "b1" / "v1.1_1125_woUI_V2.xml"
)
assert B1_XML.exists()


def get_assets(meshdir: str | None) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  meshdir_norm = meshdir.rstrip("/") if meshdir else None
  mesh_path = B1_XML.parent / (meshdir_norm or "")
  update_assets(assets, mesh_path, meshdir_norm)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(B1_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Initial state.
##

KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0, 0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.2,
    ".*_elbow_joint": 1.28,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
  },
  joint_vel={".*": 0.0},
)


##
# Actuator config.
##

# PD gains (kp/kd) applied via MuJoCo built-in position actuators. Tune as needed.
B1_ACTUATOR_HIP_PITCH_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint", ".*_hip_roll_joint"),
  stiffness=277.033,
  damping=17.6365,
  effort_limit=127.5,
)
B1_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=123.894,
  damping=7.88732,
  effort_limit=76.5,
)
B1_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=277.033,
  damping=17.6365,
  effort_limit=127.5,
)
B1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
  stiffness=319.837,
  damping=20.3614,
  effort_limit=45.9,
)
B1_ACTUATOR_WAIST_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_yaw_joint",),
  stiffness=123.894,
  damping=7.88732,
  effort_limit=76.5,
)
B1_ACTUATOR_WAIST_PITCH_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=253.93,
  damping=16.1657,
  effort_limit=51.0,
)
B1_ACTUATOR_SHOULDER = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
  ),
  stiffness=409.312,
  damping=26.0576,
  effort_limit=68.0,
)
B1_ACTUATOR_SHOULDER_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_yaw_joint",
  ),
  stiffness=284.245,
  damping=18.0956,
  effort_limit=68.0,
)
B1_ACTUATOR_ELBOW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_elbow_joint",),
  stiffness=284.245,
  damping=18.0956,
  effort_limit=68.0,
)
B1_ACTUATOR_WRIST = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_roll_joint", ".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
  stiffness=63.1655,
  damping=4.02124,
  effort_limit=9.775,
)

B1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    B1_ACTUATOR_HIP_PITCH_ROLL,
    B1_ACTUATOR_HIP_YAW,
    B1_ACTUATOR_KNEE,
    B1_ACTUATOR_ANKLE,
    B1_ACTUATOR_WAIST_YAW,
    B1_ACTUATOR_WAIST_PITCH_ROLL,
    B1_ACTUATOR_SHOULDER,
    B1_ACTUATOR_SHOULDER_YAW,
    B1_ACTUATOR_ELBOW,
    B1_ACTUATOR_WRIST,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_b1_robot_cfg() -> EntityCfg:
  """Get a fresh B1 robot configuration instance."""
  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    spec_fn=get_spec,
    articulation=B1_ARTICULATION,
  )


# Default: no per-joint scaling (keep consistent with other tracking configs).
B1_ACTION_SCALE: dict[str, float] = {".*": 1.0}
