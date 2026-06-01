"""Saya 29DoF constants for full-body tracking."""

from pathlib import Path
import re
import sys

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import ElectricActuator, reflected_inertia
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

def _kg_mm2_to_kg_m2(inertia_kg_mm2: float) -> float:
  return inertia_kg_mm2 * 1e-6


def _kg_cm2_to_kg_m2(inertia_kg_cm2: float) -> float:
  return inertia_kg_cm2 * 1e-4


ROTOR_INERTIA_EC_A10020_P1_12 = _kg_mm2_to_kg_m2(485.5)
ROTOR_INERTIA_EC_A8112_P1_18 = _kg_mm2_to_kg_m2(149.22)
ROTOR_INERTIA_EC_A6408_P2_25 = _kg_mm2_to_kg_m2(62.4)
ROTOR_INERTIA_EC_A4310_P2_36 = _kg_mm2_to_kg_m2(18.6)

ARMATURE_EC_A10020_P1_12 = reflected_inertia(ROTOR_INERTIA_EC_A10020_P1_12, 12)
ARMATURE_EC_A8112_P1_18 = reflected_inertia(ROTOR_INERTIA_EC_A8112_P1_18, 18)
ARMATURE_EC_A6408_P2_25 = reflected_inertia(ROTOR_INERTIA_EC_A6408_P2_25, 25)
ARMATURE_EC_A4310_P2_36 = reflected_inertia(ROTOR_INERTIA_EC_A4310_P2_36, 36)

ROTOR_INERTIA_17_SERIES = _kg_cm2_to_kg_m2(0.072)
ROTOR_INERTIA_SHD11 = _kg_cm2_to_kg_m2(0.016)

ARMATURE_17_SERIES_120 = reflected_inertia(ROTOR_INERTIA_17_SERIES, 120)
ARMATURE_17_SERIES_100 = reflected_inertia(ROTOR_INERTIA_17_SERIES, 100)
ARMATURE_SHD11_100 = reflected_inertia(ROTOR_INERTIA_SHD11, 100)

SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN = ElectricActuator(
  reflected_inertia=ARMATURE_EC_A10020_P1_12,
  velocity_limit=13.4041,
  effort_limit=150.0,
)
SAYA29_ELECTRIC_ACTUATOR_YAW = ElectricActuator(
  reflected_inertia=ARMATURE_EC_A8112_P1_18,
  velocity_limit=16.1268,
  effort_limit=90.0,
)
SAYA29_ELECTRIC_ACTUATOR_ANKLE = ElectricActuator(
  reflected_inertia=ARMATURE_EC_A4310_P2_36,
  velocity_limit=8.0634,
  effort_limit=54.0,
)
SAYA29_ELECTRIC_ACTUATOR_WAIST_RP = ElectricActuator(
  reflected_inertia=ARMATURE_EC_A6408_P2_25,
  velocity_limit=13.1947,
  effort_limit=90.0,
)
SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL = ElectricActuator(
  reflected_inertia=ARMATURE_17_SERIES_120,
  velocity_limit=2.618,
  effort_limit=80.0,
)
SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW = ElectricActuator(
  reflected_inertia=ARMATURE_17_SERIES_100,
  velocity_limit=3.1416,
  effort_limit=80.0,
)
SAYA29_ELECTRIC_ACTUATOR_WRIST = ElectricActuator(
  reflected_inertia=ARMATURE_SHD11_100,
  velocity_limit=3.1416,
  effort_limit=11.5,
)

NATURAL_FREQ = 7 * 2.0 * 3.1415926535
DAMPING_RATIO = 1.3

STIFFNESS_SAYA29_LEG_MAIN = (
  SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.reflected_inertia * NATURAL_FREQ**2
)
STIFFNESS_SAYA29_YAW = SAYA29_ELECTRIC_ACTUATOR_YAW.reflected_inertia * NATURAL_FREQ**2
STIFFNESS_SAYA29_ANKLE = (
  SAYA29_ELECTRIC_ACTUATOR_ANKLE.reflected_inertia * NATURAL_FREQ**2
)
STIFFNESS_SAYA29_WAIST_RP = (
  SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.reflected_inertia * NATURAL_FREQ**2
)
STIFFNESS_SAYA29_SHOULDER_PITCH_ROLL = (
  SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.reflected_inertia * NATURAL_FREQ**2
)
STIFFNESS_SAYA29_SHOULDER_YAW_ELBOW = (
  SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.reflected_inertia * NATURAL_FREQ**2
)
STIFFNESS_SAYA29_WRIST = (
  SAYA29_ELECTRIC_ACTUATOR_WRIST.reflected_inertia * NATURAL_FREQ**2
)

DAMPING_SAYA29_LEG_MAIN = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.reflected_inertia
  * NATURAL_FREQ
)
DAMPING_SAYA29_YAW = (
  2.0 * DAMPING_RATIO * SAYA29_ELECTRIC_ACTUATOR_YAW.reflected_inertia * NATURAL_FREQ
)
DAMPING_SAYA29_ANKLE = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_ANKLE.reflected_inertia
  * NATURAL_FREQ
)
DAMPING_SAYA29_WAIST_RP = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.reflected_inertia
  * NATURAL_FREQ
)
DAMPING_SAYA29_SHOULDER_PITCH_ROLL = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.reflected_inertia
  * NATURAL_FREQ
)
DAMPING_SAYA29_SHOULDER_YAW_ELBOW = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.reflected_inertia
  * NATURAL_FREQ
)
DAMPING_SAYA29_WRIST = (
  2.0
  * DAMPING_RATIO
  * SAYA29_ELECTRIC_ACTUATOR_WRIST.reflected_inertia
  * NATURAL_FREQ
)

SAYA29_ACT_HIP_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint",),
  stiffness=STIFFNESS_SAYA29_LEG_MAIN,
  damping=DAMPING_SAYA29_LEG_MAIN,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_HIP_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_roll_joint",),
  stiffness=STIFFNESS_SAYA29_LEG_MAIN,
  damping=DAMPING_SAYA29_LEG_MAIN,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_HIP_YAW = IdealPdActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=STIFFNESS_SAYA29_YAW,
  damping=DAMPING_SAYA29_YAW,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_YAW.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_YAW.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_KNEE = IdealPdActuatorCfg(
  target_names_expr=(".*_knee_joint",),
  stiffness=STIFFNESS_SAYA29_LEG_MAIN,
  damping=DAMPING_SAYA29_LEG_MAIN,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_LEG_MAIN.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_ANKLE_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=STIFFNESS_SAYA29_ANKLE * 2,
  damping=DAMPING_SAYA29_ANKLE * 2,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_ANKLE.effort_limit * 2,
  armature=SAYA29_ELECTRIC_ACTUATOR_ANKLE.reflected_inertia * 2,
  frictionloss=0.05,
)
SAYA29_ACT_ANKLE_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=STIFFNESS_SAYA29_ANKLE * 2,
  damping=DAMPING_SAYA29_ANKLE * 2,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_ANKLE.effort_limit * 2,
  armature=SAYA29_ELECTRIC_ACTUATOR_ANKLE.reflected_inertia * 2,
  frictionloss=0.05,
)
SAYA29_ACT_WAIST_YAW = IdealPdActuatorCfg(
  target_names_expr=("waist_yaw_joint",),
  stiffness=STIFFNESS_SAYA29_YAW,
  damping=DAMPING_SAYA29_YAW,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_YAW.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_YAW.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_WAIST_ROLL = IdealPdActuatorCfg(
  target_names_expr=("waist_roll_joint",),
  stiffness=2.0 * STIFFNESS_SAYA29_WAIST_RP,
  damping=2.0 * DAMPING_SAYA29_WAIST_RP,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.effort_limit * 2.0,
  armature=SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.reflected_inertia * 2.0,
  frictionloss=0.05,
)
SAYA29_ACT_WAIST_PITCH = IdealPdActuatorCfg(
  target_names_expr=("waist_pitch_joint",),
  stiffness=2.0 * STIFFNESS_SAYA29_WAIST_RP,
  damping=2.0 * DAMPING_SAYA29_WAIST_RP,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.effort_limit * 2.0,
  armature=SAYA29_ELECTRIC_ACTUATOR_WAIST_RP.reflected_inertia * 2.0,
  frictionloss=0.05,
)
SAYA29_ACT_SHOULDER_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint",),
  stiffness=STIFFNESS_SAYA29_SHOULDER_PITCH_ROLL,
  damping=DAMPING_SAYA29_SHOULDER_PITCH_ROLL,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_SHOULDER_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_shoulder_roll_joint",),
  stiffness=STIFFNESS_SAYA29_SHOULDER_PITCH_ROLL,
  damping=DAMPING_SAYA29_SHOULDER_PITCH_ROLL,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_PITCH_ROLL.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_SHOULDER_YAW = IdealPdActuatorCfg(
  target_names_expr=(".*_shoulder_yaw_joint",),
  stiffness=STIFFNESS_SAYA29_SHOULDER_YAW_ELBOW,
  damping=DAMPING_SAYA29_SHOULDER_YAW_ELBOW,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_ELBOW = IdealPdActuatorCfg(
  target_names_expr=(".*_elbow_joint",),
  stiffness=STIFFNESS_SAYA29_SHOULDER_YAW_ELBOW,
  damping=DAMPING_SAYA29_SHOULDER_YAW_ELBOW,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_SHOULDER_YAW_ELBOW.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_WRIST_ROLL = IdealPdActuatorCfg(
  target_names_expr=(".*_wrist_roll_joint",),
  stiffness=STIFFNESS_SAYA29_WRIST,
  damping=DAMPING_SAYA29_WRIST,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_WRIST.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_WRIST.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_WRIST_YAW = IdealPdActuatorCfg(
  target_names_expr=(".*_wrist_yaw_joint",),
  stiffness=STIFFNESS_SAYA29_WRIST,
  damping=DAMPING_SAYA29_WRIST,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_WRIST.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_WRIST.reflected_inertia,
  frictionloss=0.05,
)
SAYA29_ACT_WRIST_PITCH = IdealPdActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint",),
  stiffness=STIFFNESS_SAYA29_WRIST,
  damping=DAMPING_SAYA29_WRIST,
  effort_limit=SAYA29_ELECTRIC_ACTUATOR_WRIST.effort_limit,
  armature=SAYA29_ELECTRIC_ACTUATOR_WRIST.reflected_inertia,
  frictionloss=0.05,
)

##
# Keyframe config.
##

# INIT_STATE = EntityCfg.InitialStateCfg(
#   pos=(0.0, 0.0, 0.76),
#   joint_pos={
#     ".*_hip_pitch_joint": -0.1,
#     ".*_knee_joint": 0.24,
#     ".*_ankle_pitch_joint": -0.14,
#     ".*_elbow_joint": 0.87,
#     "left_shoulder_roll_joint": 0.18,
#     "left_shoulder_pitch_joint": 0.35,
#     "right_shoulder_roll_joint": -0.18,
#     "right_shoulder_pitch_joint": 0.35,
#     "left_wrist_roll_joint": 0.15,
#     "right_wrist_roll_joint": -0.15,
#   },
#   joint_vel={".*": 0.0},
# )

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.8),
  joint_pos={
    ".*_hip_pitch_joint": -0.11,
    ".*_knee_joint": 0.25,
    ".*_ankle_pitch_joint": -0.14,
    "left_shoulder_roll_joint": 0.15,
    "right_shoulder_roll_joint": -0.15,
    ".*_shoulder_pitch_joint": 0.15,
    ".*_elbow_joint": 1.10,
    "left_wrist_roll_joint": 0.15,
    "right_wrist_roll_joint": -0.15,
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
    SAYA29_ACT_WAIST_YAW,
    SAYA29_ACT_WAIST_ROLL,
    SAYA29_ACT_WAIST_PITCH,
    SAYA29_ACT_SHOULDER_PITCH,
    SAYA29_ACT_SHOULDER_ROLL,
    SAYA29_ACT_SHOULDER_YAW,
    SAYA29_ACT_ELBOW,
    SAYA29_ACT_WRIST_ROLL,
    SAYA29_ACT_WRIST_YAW,
    SAYA29_ACT_WRIST_PITCH,
  ),
  soft_joint_pos_limit_factor=1.0,
)


def get_saya_29dof_robot_cfg() -> EntityCfg:
  """Get a fresh Saya 29DoF robot configuration instance."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=SAYA_29DOF_ARTICULATION,
  )


SAYA_29DOF_ACTION_SCALE: dict[str, float] = {}
for actuator_cfg in SAYA_29DOF_ARTICULATION.actuators:
  assert isinstance(actuator_cfg, IdealPdActuatorCfg)
  for target_name_expr in actuator_cfg.target_names_expr:
    SAYA_29DOF_ACTION_SCALE[target_name_expr] = (
      0.25 * actuator_cfg.effort_limit / actuator_cfg.stiffness
    )

# SAYA_29DOF_ACTION_SCALE: dict[str, float] = {
#   r".*_hip_pitch_joint": 0.4,
#   r".*_hip_roll_joint": 0.4,
#   r".*_hip_yaw_joint": 0.4,
#   r".*_knee_joint": 0.4,
#   r".*_ankle_pitch_joint": 0.3,
#   r".*_ankle_roll_joint": 0.3,
#   r"waist_yaw_joint": 0.25,
#   r"waist_roll_joint": 0.25,
#   r"waist_pitch_joint": 0.25,
#   r".*_shoulder_pitch_joint": 0.25,
#   r".*_shoulder_roll_joint": 0.25,
#   r".*_shoulder_yaw_joint": 0.25,
#   r".*_elbow_joint": 0.25,
#   r".*_wrist_roll_joint": 0.25,
#   r".*_wrist_yaw_joint": 0.25,
#   r".*_wrist_pitch_joint": 0.25,
# }


if __name__ == "__main__":
  from mjlab.entity.entity import Entity

  def _fmt_float(value: float) -> str:
    return f"{value:.6g}"

  def _print_joint_parameter_table(robot: Entity) -> None:
    joint_to_row: dict[str, dict[str, float | str]] = {}
    for actuator_cfg in SAYA_29DOF_ARTICULATION.actuators:
      assert isinstance(actuator_cfg, IdealPdActuatorCfg)
      for joint_name in robot.joint_names:
        if not any(
          re.fullmatch(expr, joint_name) for expr in actuator_cfg.target_names_expr
        ):
          continue
        scale = 0.25 * actuator_cfg.effort_limit / actuator_cfg.stiffness
        joint_to_row[joint_name] = {
          "joint": joint_name,
          "kp": actuator_cfg.stiffness,
          "kd": actuator_cfg.damping,
          "armature": actuator_cfg.armature,
          "scale": scale,
          "effort": actuator_cfg.effort_limit,
          "expr": ", ".join(actuator_cfg.target_names_expr),
        }

    rows = [joint_to_row[name] for name in robot.joint_names if name in joint_to_row]
    headers = ("joint", "kp", "kd", "armature", "scale", "effort", "matched_expr")
    formatted_rows = [
      (
        str(row["joint"]),
        _fmt_float(float(row["kp"])),
        _fmt_float(float(row["kd"])),
        _fmt_float(float(row["armature"])),
        _fmt_float(float(row["scale"])),
        _fmt_float(float(row["effort"])),
        str(row["expr"]),
      )
      for row in rows
    ]
    widths = [
      max(len(headers[col]), *(len(row[col]) for row in formatted_rows))
      for col in range(len(headers))
    ]

    print("Saya 29DoF actuator parameters")
    print(f"NATURAL_FREQ = {_fmt_float(NATURAL_FREQ)} rad/s")
    print(f"DAMPING_RATIO = {_fmt_float(DAMPING_RATIO)}")
    print(f"Actuated joints = {len(rows)} / model joints = {len(robot.joint_names)}")
    print()
    print("  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in formatted_rows:
      print(
        "  ".join(
          value.ljust(widths[i]) if i in (0, 6) else value.rjust(widths[i])
          for i, value in enumerate(row)
        )
      )

    missing = [name for name in robot.joint_names if name not in joint_to_row]
    if missing:
      print()
      print("Unactuated/non-matched joints:")
      for name in missing:
        print(f"  {name}")

  robot = Entity(get_saya_29dof_robot_cfg())
  _print_joint_parameter_table(robot)

  if "--viewer" in sys.argv[1:]:
    import mujoco.viewer as viewer

    viewer.launch(robot.spec.compile())
