"""Structural dimensions for exported interaction-estimate inputs."""

from __future__ import annotations

from exact.core.robot import CANONICAL_JOINTS

ROOT_FORCE_DIM = 6
ESTIMATOR_WRENCH_DIM = 6
ESTIMATOR_VEL_DIM = 3
ESTIMATOR_TORQUE_DIM = len(CANONICAL_JOINTS)
ESTIMATOR_DIM = ESTIMATOR_WRENCH_DIM + ESTIMATOR_VEL_DIM + ESTIMATOR_TORQUE_DIM
ESTIMATOR_WRENCH = slice(0, ESTIMATOR_WRENCH_DIM)
ESTIMATOR_VEL = slice(ESTIMATOR_WRENCH.stop, ESTIMATOR_WRENCH.stop + ESTIMATOR_VEL_DIM)
ESTIMATOR_TORQUE = slice(ESTIMATOR_VEL.stop, ESTIMATOR_DIM)

POLICY_MASKED_CHANNELS = {
    "all": (),
    "none": (slice(None),),
    "vel_only": (ESTIMATOR_WRENCH, ESTIMATOR_TORQUE),
    "no_joint_torque": (ESTIMATOR_TORQUE,),
    "no_root_wrench": (ESTIMATOR_WRENCH,),
}
ESTIMATOR_STD_FLOORS = (
    (2.0,) * 3 + (0.5,) * 3 + (0.1,) * ESTIMATOR_VEL_DIM + (0.5,) * ESTIMATOR_TORQUE_DIM
)
# Compatibility identifier used by exported bundle manifests.
ESTIMATOR_SCHEMA = "hilac.causal_root_wrench6_velocity3_joint_torque29.v1"


def estimator_std_floors(
    root_force_floor: float | None = None,
    root_torque_floor: float | None = None,
    joint_torque_floor: float | None = None,
) -> tuple[float, ...]:
    force = ESTIMATOR_STD_FLOORS[:3] if root_force_floor is None else (root_force_floor,) * 3
    torque = ESTIMATOR_STD_FLOORS[3:6] if root_torque_floor is None else (root_torque_floor,) * 3
    velocity = ESTIMATOR_STD_FLOORS[6:9]
    joints = (
        ESTIMATOR_STD_FLOORS[9:]
        if joint_torque_floor is None
        else (joint_torque_floor,) * ESTIMATOR_TORQUE_DIM
    )
    return force + torque + velocity + joints


def resolve_policy_force_mask(mode: str | None, zero_policy_force: bool) -> str:
    if mode is None:
        return "none" if zero_policy_force else "all"
    if (
        not isinstance(mode, str)
        or mode not in POLICY_MASKED_CHANNELS
        or (zero_policy_force and mode not in ("all", "none"))
    ):
        raise ValueError(
            f"Invalid policy_force_mask={mode!r} with zero_policy_force={zero_policy_force}"
        )
    return "none" if zero_policy_force else mode
