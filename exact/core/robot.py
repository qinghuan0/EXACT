"""Canonical Unitree G1 control metadata used by inference clients."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

JOINT_DOF = 29
G1_ACTION_SCALE_FACTOR = 0.25
CONTROL_ATOL = 1e-5

CANONICAL_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

JOINT_SOFT_LIMIT_FACTOR = 0.9
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425
NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2
DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

CONTROL_PROFILES = {
    "default": {},
    "waist_stiff_v20": {
        "waist_yaw_joint": (80.0, 4.0),
        "waist_roll_joint": (70.0, 6.0),
        "waist_pitch_joint": (70.0, 6.0),
    },
}

G1_DEFAULT_JOINT_POSITIONS = {
    "left_hip_pitch_joint": -0.312,
    "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_elbow_joint": 0.6,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_elbow_joint": 0.6,
}

ANKLE_JOINTS = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)
ANKLE_DOF_INDICES = tuple(CANONICAL_JOINTS.index(name) for name in ANKLE_JOINTS)

TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
WRIST_TRACKED_INDICES = tuple(
    TRACKED_BODIES.index(f"{side}_wrist_yaw_link") for side in ("left", "right")
)
ANKLE_TRACKED_INDICES = tuple(
    TRACKED_BODIES.index(f"{side}_ankle_roll_link") for side in ("left", "right")
)
G1_SOLE_CENTER_M = (0.04, 0.0, -0.037)
EE_TRACKED_INDICES = WRIST_TRACKED_INDICES + ANKLE_TRACKED_INDICES

G1_ACTION_BOUNDS = (-1.0, 1.0)


@dataclass(frozen=True)
class Endpoint:
    width: int
    input_name: str
    goal: str


ENDPOINTS = {
    "motion": Endpoint(
        670,
        "motion_goal",
        "t+1 preview: absolute q,dq; root-relative rot6d and linear velocity",
    ),
    "velocity": Endpoint(3, "velocity", "heading-local vx,vy; world wz"),
    "three_point": Endpoint(
        30,
        "three_point",
        "LH,RH,head: positions9,rot6d18; nav vx,vy,wz",
    ),
    "five_point": Endpoint(
        52,
        "five_point",
        "LH,RH,head,L ankle,R ankle: positions15,rot6d30; "
        "root vx,vy,wz,height,roll,pitch,yaw_error",
    ),
}
INTERFACES = tuple(ENDPOINTS)
DEFAULT_INTERFACES = ("motion",)


def endpoint_width(name: str, *, gait_clock: bool = False) -> int:
    endpoint = ENDPOINTS[name]
    return endpoint.width + (2 if gait_clock and name in ("velocity", "three_point") else 0)


def selected_interfaces(names) -> tuple[str, ...]:
    names = tuple(names)
    if not names or len(set(names)) != len(names) or set(names) - ENDPOINTS.keys():
        raise ValueError(f"Unsupported or repeated policy interfaces: {names}")
    return names


def g1_default_joint_position() -> np.ndarray:
    return np.asarray(
        [G1_DEFAULT_JOINT_POSITIONS.get(name, 0.0) for name in CANONICAL_JOINTS],
        dtype=np.float64,
    )


def g1_body_armatures() -> np.ndarray:
    by_axis = {
        "hip_pitch": ARMATURE_7520_14,
        "hip_roll": ARMATURE_7520_22,
        "hip_yaw": ARMATURE_7520_14,
        "knee": ARMATURE_7520_22,
        "ankle_pitch": 2.0 * ARMATURE_5020,
        "ankle_roll": 2.0 * ARMATURE_5020,
        "waist_yaw": ARMATURE_7520_14,
        "waist_roll": 2.0 * ARMATURE_5020,
        "waist_pitch": 2.0 * ARMATURE_5020,
        "shoulder_pitch": ARMATURE_5020,
        "shoulder_roll": ARMATURE_5020,
        "shoulder_yaw": ARMATURE_5020,
        "elbow": ARMATURE_5020,
        "wrist_roll": ARMATURE_5020,
        "wrist_pitch": ARMATURE_4010,
        "wrist_yaw": ARMATURE_4010,
    }
    axes = (
        name.removeprefix("left_").removeprefix("right_").removesuffix("_joint")
        for name in CANONICAL_JOINTS
    )
    return np.asarray([by_axis[axis] for axis in axes], dtype=np.float64)


def _apply_hardware_hip_calibration(*values: np.ndarray) -> None:
    for side in ("left", "right"):
        pitch = CANONICAL_JOINTS.index(f"{side}_hip_pitch_joint")
        yaw = CANONICAL_JOINTS.index(f"{side}_hip_yaw_joint")
        for item in values:
            item[pitch] = item[yaw]


def g1_control_parameters(
    control_profile: str = "default",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if control_profile not in CONTROL_PROFILES:
        raise ValueError(f"Unknown G1 control_profile: {control_profile!r}")
    stiffness = np.empty(JOINT_DOF, dtype=np.float64)
    damping = np.empty(JOINT_DOF, dtype=np.float64)
    effort = np.empty(JOINT_DOF, dtype=np.float64)
    for index, name in enumerate(CANONICAL_JOINTS):
        if any(part in name for part in ("hip_pitch", "hip_roll", "knee")):
            stiffness[index] = STIFFNESS_7520_22
            damping[index] = DAMPING_7520_22
            effort[index] = 139.0
        elif "hip_yaw" in name or name == "waist_yaw_joint":
            stiffness[index] = STIFFNESS_7520_14
            damping[index] = DAMPING_7520_14
            effort[index] = 88.0
        elif "ankle" in name or name in ("waist_roll_joint", "waist_pitch_joint"):
            stiffness[index] = 2.0 * STIFFNESS_5020
            damping[index] = 2.0 * DAMPING_5020
            effort[index] = 50.0
        elif "wrist_pitch" in name or "wrist_yaw" in name:
            stiffness[index] = STIFFNESS_4010
            damping[index] = DAMPING_4010
            effort[index] = 5.0
        else:
            stiffness[index] = STIFFNESS_5020
            damping[index] = DAMPING_5020
            effort[index] = 25.0
    for name, gains in CONTROL_PROFILES[control_profile].items():
        index = CANONICAL_JOINTS.index(name)
        stiffness[index], damping[index] = gains
    return stiffness, damping, effort


def g1_body_control_parameters(
    control_profile: str = "default",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kp, kd, effort = g1_control_parameters(control_profile)
    _apply_hardware_hip_calibration(kp, kd, effort)
    return kp, kd, effort


def g1_body_gains(control_profile: str = "default") -> np.ndarray:
    kp, kd, _ = g1_body_control_parameters(control_profile)
    return np.asarray((kp, kd))


def g1_control_profile(kp, kd, *, atol: float = CONTROL_ATOL) -> str:
    gains = np.asarray((kp, kd))
    for profile in CONTROL_PROFILES:
        if np.allclose(gains, g1_body_gains(profile), rtol=0, atol=atol):
            return profile
    raise ValueError(
        "G1 kp/kd do not match a registered control_profile: "
        + ", ".join(CONTROL_PROFILES)
    )


def _finite_tuple(name: str, values, length: int = JOINT_DOF) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if len(result) != length or not all(math.isfinite(value) for value in result):
        raise ValueError(f"Robot control {name} must contain {length} finite values")
    return result


@dataclass(frozen=True)
class RobotControl:
    joint_names: tuple[str, ...]
    nominal: tuple[float, ...]
    action_scale: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    effort: tuple[float, ...]
    armature: tuple[float, ...]
    action_lower: tuple[float, ...]
    action_upper: tuple[float, ...]
    hard_lower: tuple[float, ...] | None = None
    hard_upper: tuple[float, ...] | None = None

    def __post_init__(self):
        names = tuple(self.joint_names)
        if len(names) != JOINT_DOF or len(set(names)) != JOINT_DOF or not all(names):
            raise ValueError("Robot control needs 29 distinct, named body joints")
        object.__setattr__(self, "joint_names", names)
        if (self.hard_lower is None) != (self.hard_upper is None):
            raise ValueError("Robot hard limits must specify both lower and upper positions")
        hard_fields = () if self.hard_lower is None else ("hard_lower", "hard_upper")
        for name in (
            "nominal",
            "action_scale",
            "kp",
            "kd",
            "effort",
            "armature",
            "action_lower",
            "action_upper",
            *hard_fields,
        ):
            object.__setattr__(self, name, _finite_tuple(name, getattr(self, name)))
        if any(value <= 0 for value in self.action_scale):
            raise ValueError("Action scales must be positive")
        if any(value <= 0 for value in self.kp) or any(value <= 0 for value in self.effort):
            raise ValueError("Joint stiffness and effort limits must be positive")
        if any(value < 0 for value in (*self.kd, *self.armature)):
            raise ValueError("Joint damping and armature must be nonnegative")
        if any(value >= 0 for value in self.action_lower) or any(
            value <= 0 for value in self.action_upper
        ):
            raise ValueError("Action bounds must contain zero strictly")
        if self.hard_lower is not None and any(
            low >= high or not low <= nominal <= high
            for low, nominal, high in zip(
                self.hard_lower, self.nominal, self.hard_upper, strict=True
            )
        ):
            raise ValueError("Hard joint limits must be ordered and contain the nominal pose")

    @property
    def body_default(self) -> tuple[float, ...]:
        return self.nominal

    @property
    def nominal_position(self) -> tuple[float, ...]:
        return self.nominal

    @property
    def stiffness(self) -> tuple[float, ...]:
        return self.kp

    @property
    def damping(self) -> tuple[float, ...]:
        return self.kd

    @property
    def effort_limit(self) -> tuple[float, ...]:
        return self.effort

    def require_hard_limits(self) -> None:
        if self.hard_lower is None:
            raise ValueError("Deployment requires hard joint limits from the bound robot asset")

    def validate_g1(self) -> str:
        if self.joint_names != CANONICAL_JOINTS:
            raise ValueError("Policy and physical robot use different joint ordering")
        profile = g1_control_profile(self.kp, self.kd)
        _, _, rated = g1_body_control_parameters(profile)
        effort = np.asarray(self.effort)
        if np.any(effort > rated):
            raise ValueError("Policy effort exceeds the rated G1 motor effort")
        if not np.array_equal(
            np.asarray(self.armature, dtype=np.float32), g1_body_armatures().astype(np.float32)
        ):
            raise ValueError("Policy armature differs from the physical G1 hardware")
        expected_scale = G1_ACTION_SCALE_FACTOR * effort / np.asarray(self.kp)
        if not np.allclose(self.action_scale, expected_scale, rtol=0, atol=CONTROL_ATOL):
            raise ValueError("Policy action_scale differs from 0.25 * effort / kp")
        return profile
