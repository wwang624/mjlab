"""Saya 29DoF constants for full-body tracking."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

##
# MJCF and assets.
##

SAYA_29DOF_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "robots"
  / "saya_12dof"
  / "v1.1_Whole_u3.0_0303"
  / "urdf"
  / "v1.1_u3.0_0303_v0_29dof_floating.xml"
)
assert SAYA_29DOF_XML.exists()


def _normalize_meshdir(meshdir: str | None) -> str | None:
  if meshdir is None:
    return None
  meshdir = meshdir.rstrip("/\\")
  return meshdir or None


def get_assets(meshdir: str | None) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  meshdir = _normalize_meshdir(meshdir)
  mesh_path = SAYA_29DOF_XML.parent / (meshdir or "")
  update_assets(assets, mesh_path, meshdir)
  return assets


def _ensure_floating_base(spec: mujoco.MjSpec) -> None:
  if any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in spec.joints):
    return
  raise ValueError(
    "Saya 29DoF model has no free joint. Please use the floating-base XML."
  )


def _validate_required_sites_and_sensors(spec: mujoco.MjSpec) -> None:
  site_names = {site.name for site in spec.sites}
  sensor_names = {sensor.name for sensor in spec.sensors}
  required_sites = {"imu_in_pelvis"}
  required_sensors = {"imu_ang_vel", "imu_lin_vel"}
  missing_sites = sorted(required_sites - site_names)
  missing_sensors = sorted(required_sensors - sensor_names)
  if missing_sites or missing_sensors:
    raise ValueError(
      "Saya 29DoF XML missing required sensor definitions: "
      f"sites={missing_sites}, sensors={missing_sensors}."
    )


def _name_unnamed_geoms(spec: mujoco.MjSpec) -> None:
  """Assign deterministic names to unnamed geoms for regex-based config matching."""
  per_body_count: dict[str, int] = {}
  for geom in spec.geoms:
    if geom.name:
      continue
    body_name = geom.parent.name if geom.parent is not None else "world"
    idx = per_body_count.get(body_name, 0)
    geom.name = f"{body_name}_geom_{idx}"
    per_body_count[body_name] = idx + 1


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(SAYA_29DOF_XML))
  meshdir = _normalize_meshdir(spec.meshdir)
  if meshdir is not None:
    spec.meshdir = meshdir
  spec.assets = get_assets(meshdir)
  _ensure_floating_base(spec)
  _validate_required_sites_and_sensors(spec)
  _name_unnamed_geoms(spec)
  return spec


##
# Actuator config.
##

SAYA29_ACT_HIP_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=120.0,
  damping=8.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.5,
)
SAYA29_ACT_HIP_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=120.0,
  damping=8.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.2,
)
SAYA29_ACT_HIP_YAW = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=70.0,
  damping=4.0,
  effort_limit=90.0,
  armature=0.0486,
  frictionloss=0.5,
)
SAYA29_ACT_KNEE = IdealPdActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=180.0,
  damping=10.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.5,
)
SAYA29_ACT_ANKLE_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=80.0,
  damping=5.0,
  effort_limit=54.0,
  armature=0.02462,
  frictionloss=0.6,
)
SAYA29_ACT_ANKLE_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=80.0,
  damping=5.0,
  effort_limit=54.0,
  armature=0.02462,
  frictionloss=0.4,
)
SAYA29_ACT_WAIST = IdealPdActuatorCfg(
  target_names_expr=("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"),
  stiffness=100.0,
  damping=6.0,
  effort_limit=90.0,
  armature=0.02,
  frictionloss=0.3,
)
SAYA29_ACT_SHOULDER = IdealPdActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
  ),
  stiffness=80.0,
  damping=5.0,
  effort_limit=80.0,
  armature=0.01,
  frictionloss=0.2,
)
SAYA29_ACT_ELBOW = IdealPdActuatorCfg(
  target_names_expr=(".*_elbow_joint",),
  stiffness=80.0,
  damping=5.0,
  effort_limit=80.0,
  armature=0.01,
  frictionloss=0.2,
)
SAYA29_ACT_WRIST = IdealPdActuatorCfg(
  target_names_expr=(
    ".*_wrist_roll_joint",
    ".*_wrist_yaw_joint",
    ".*_wrist_pitch_joint",
  ),
  stiffness=30.0,
  damping=1.5,
  effort_limit=11.5,
  armature=0.002,
  frictionloss=0.1,
)

##
# Keyframe config.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.2,
    ".*_elbow_joint": 1.28,
  },
  joint_vel={".*": 0.0},
)

##
# Final config.
##

SAYA_29DOF_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    SAYA29_ACT_HIP_PITCH,
    SAYA29_ACT_HIP_ROLL,
    SAYA29_ACT_HIP_YAW,
    SAYA29_ACT_KNEE,
    SAYA29_ACT_ANKLE_PITCH,
    SAYA29_ACT_ANKLE_ROLL,
    SAYA29_ACT_WAIST,
    SAYA29_ACT_SHOULDER,
    SAYA29_ACT_ELBOW,
    SAYA29_ACT_WRIST,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_saya_29dof_robot_cfg() -> EntityCfg:
  """Get a fresh Saya 29DoF robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=SAYA_29DOF_ARTICULATION,
  )


SAYA_29DOF_ACTION_SCALE: dict[str, float] = {
  r".*_hip_pitch_joint": 0.25,
  r".*_hip_roll_joint": 0.25,
  r".*_hip_yaw_joint": 0.25,
  r".*_knee_joint": 0.25,
  r".*_ankle_pitch_joint": 0.25,
  r".*_ankle_roll_joint": 0.25,
  r"waist_yaw_joint": 0.25,
  r"waist_roll_joint": 0.25,
  r"waist_pitch_joint": 0.25,
  r".*_shoulder_pitch_joint": 0.25,
  r".*_shoulder_roll_joint": 0.25,
  r".*_shoulder_yaw_joint": 0.25,
  r".*_elbow_joint": 0.25,
  r".*_wrist_roll_joint": 0.25,
  r".*_wrist_yaw_joint": 0.25,
  r".*_wrist_pitch_joint": 0.25,
}


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_saya_29dof_robot_cfg())

  viewer.launch(robot.spec.compile())
