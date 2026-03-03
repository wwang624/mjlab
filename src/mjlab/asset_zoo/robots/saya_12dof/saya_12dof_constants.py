"""Saya 12DoF constants."""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

##
# MJCF and assets.
##

SAYA_12DOF_MJCF: Path = Path(
  "/home/user/wwa/saya_12dof/TienKung-Lab-zq-0211/legged_lab/assets/"
  "v1_1_29dof/urdf/v1.1_Whole_u3.0_0122_v2_12dof.xml"
)
assert SAYA_12DOF_MJCF.exists()


def _normalize_meshdir(meshdir: str | None) -> str | None:
  if meshdir is None:
    return None
  meshdir = meshdir.rstrip("/\\")
  return meshdir or None


def get_assets(meshdir: str | None) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  meshdir = _normalize_meshdir(meshdir)
  if meshdir is None:
    mesh_path = SAYA_12DOF_MJCF.parent / "meshes"
  else:
    mesh_path = SAYA_12DOF_MJCF.parent / meshdir
  update_assets(assets, mesh_path, meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(SAYA_12DOF_MJCF))
  _remove_builtin_actuators(spec)
  meshdir = _normalize_meshdir(spec.meshdir)
  if meshdir is not None:
    spec.meshdir = meshdir
  spec.assets = get_assets(meshdir)
  spec = _ensure_floating_base(spec)
  _add_sites_and_sensors(spec)
  return spec


def _ensure_floating_base(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  # Ensure the robot is floating-base; add a free joint if missing.
  for joint in spec.joints:
    if joint.type == mujoco.mjtJoint.mjJNT_FREE:
      return spec

  base = spec.body("base_link")
  if base is None:
    raise ValueError("base_link not found in XML; cannot add floating base joint.")
  base.add_freejoint(name="floating_base_joint")
  return spec


def _has_site(spec: mujoco.MjSpec, name: str) -> bool:
  return any(site.name == name for site in spec.sites)


def _has_sensor(spec: mujoco.MjSpec, name: str) -> bool:
  return any(sensor.name == name for sensor in spec.sensors)


def _remove_builtin_actuators(spec: mujoco.MjSpec) -> None:
  # Rename actuators defined in the source XML to avoid name collisions.
  if hasattr(spec, "actuators"):
    for act in spec.actuators:
      if act.name and not act.name.startswith("xml_"):
        act.name = f"xml_{act.name}"


def _add_sites_and_sensors(spec: mujoco.MjSpec) -> None:
  # Ensure IMU site exists (some XMLs already include it).
  if not _has_site(spec, "imu_in_pelvis"):
    base = spec.body("base_link")
    base.add_site(
      name="imu_in_pelvis",
      pos=(0.04525, 0.0, -0.08339),
      size=(0.01, 0.01, 0.01),
    )

  # Ensure foot contact sites exist (used by rewards/observations).
  if not _has_site(spec, "left_foot_contact_force_site"):
    left_foot = spec.body("left_ankle_roll_link")
    left_foot.add_site(
      name="left_foot_contact_force_site",
      pos=(0.0, 0.0, 0.0),
      size=(0.001, 0.001, 0.001),
    )

  if not _has_site(spec, "right_foot_contact_force_site"):
    right_foot = spec.body("right_ankle_roll_link")
    right_foot.add_site(
      name="right_foot_contact_force_site",
      pos=(0.0, 0.0, 0.0),
      size=(0.001, 0.001, 0.001),
    )

  # Add alias sensors expected by mjlab configs if missing.
  if not _has_sensor(spec, "imu_ang_vel"):
    imu_ang = spec.add_sensor(name="imu_ang_vel")
    imu_ang.type = mujoco.mjtSensor.mjSENS_GYRO
    imu_ang.objtype = mujoco.mjtObj.mjOBJ_SITE
    imu_ang.objname = "imu_in_pelvis"

  if not _has_sensor(spec, "imu_lin_vel"):
    imu_lin = spec.add_sensor(name="imu_lin_vel")
    imu_lin.type = mujoco.mjtSensor.mjSENS_VELOCIMETER
    imu_lin.objtype = mujoco.mjtObj.mjOBJ_SITE
    imu_lin.objname = "imu_in_pelvis"


##
# Actuator config.
##

SAYA_ACT_HIP_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=120.0,
  damping=8.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.5,
)
SAYA_ACT_HIP_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=120.0,
  damping=8.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.2,
)
SAYA_ACT_HIP_YAW = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=70.0,
  damping=4.0,
  effort_limit=90.0,
  armature=0.0486,
  frictionloss=0.5,
)
SAYA_ACT_KNEE = IdealPdActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=180.0,
  damping=10.0,
  effort_limit=150.0,
  armature=0.06984,
  frictionloss=0.5,
)
SAYA_ACT_ANKLE_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=80.0,
  damping=5.0,
  effort_limit=54.0,
  armature=0.02462,
  frictionloss=0.6,
)
SAYA_ACT_ANKLE_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=80.0,
  damping=5.0,
  effort_limit=54.0,
  armature=0.02462,
  frictionloss=0.4,
)

##
# Keyframe config.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.86),
  joint_pos={
    ".*_hip_pitch_joint": -0.36,
    "left_hip_yaw_joint": -0.27,
    "right_hip_yaw_joint": 0.27,
    ".*_knee_joint": 0.4,
    ".*_ankle_pitch_joint": -0.15,
  },
  # joint_pos={
  #   ".*_hip_pitch_joint": -0.1,
  #   ".*_hip_roll_joint": 0.0,
  #   ".*_hip_yaw_joint": 0.0,

  #   ".*_knee_joint": 0.24,
  #   ".*_ankle_pitch_joint": -0.14,
  # },
  joint_vel={".*": 0.0},
)

##
# Final config.
##

SAYA_12DOF_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    SAYA_ACT_HIP_PITCH,
    SAYA_ACT_HIP_ROLL,
    SAYA_ACT_HIP_YAW,
    SAYA_ACT_KNEE,
    SAYA_ACT_ANKLE_PITCH,
    SAYA_ACT_ANKLE_ROLL,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_saya_12dof_robot_cfg() -> EntityCfg:
  """Get a fresh Saya 12DoF robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=SAYA_12DOF_ARTICULATION,
  )


SAYA_12DOF_ACTION_SCALE: dict[str, float] = {
  r".*_hip_pitch_joint": 0.25,
  r".*_hip_roll_joint": 0.25,
  r".*_hip_yaw_joint": 0.25,
  r".*_knee_joint": 0.25,
  r".*_ankle_pitch_joint": 0.25,
  r".*_ankle_roll_joint": 0.25,
}
