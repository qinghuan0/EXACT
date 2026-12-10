"""Inference-only sim2real observations for the public motion endpoint.

Place this module on ``PYTHONPATH`` when running the generated policy YAML.
"""

from pathlib import Path

import numpy as np
import torch
from any4hdmi.dataset.interpolation import interpolate_qpos_qvel_packed_torch
from any4hdmi.dataset.loading import resolve_dataset_context, resolve_source_fps

from sim2real.rl_policy.observations.base import Observation


def _inverse_rotate(root, vectors):
    axis = -root[1:]
    cross = np.cross(axis, vectors)
    return vectors + 2 * (root[0] * cross + np.cross(axis, cross))


def _relative_rot6d(root, reference):
    left_scalar, left_axis = root[0], -root[1:]
    right_scalar, right_axis = reference[:, :1], reference[:, 1:]
    scalar = (left_scalar * right_scalar - (left_axis * right_axis).sum(-1, keepdims=True))[:, 0]
    axis_x, axis_y, axis_z = (
        left_scalar * right_axis
        + right_scalar * left_axis
        + np.cross(left_axis, right_axis)
    ).T
    return np.stack(
        (
            1 - 2 * (axis_y**2 + axis_z**2),
            2 * (axis_x * axis_y - scalar * axis_z),
            2 * (axis_x * axis_y + scalar * axis_z),
            1 - 2 * (axis_x**2 + axis_z**2),
            2 * (axis_x * axis_z - scalar * axis_y),
            2 * (axis_y * axis_z + scalar * axis_x),
        ),
        axis=-1,
    )


def _free_root_velocity(state):
    clip = Path(state.motion_config["motion_path"])
    context = resolve_dataset_context([clip])
    if context.manifest["qpos_names"][:3] != ["root_tx", "root_ty", "root_tz"]:
        raise ValueError(f"Unexpected free-joint translation order: {clip}")
    source_fps = resolve_source_fps(context.manifest)
    with np.load(clip, allow_pickle=False) as data:
        xyz = np.ascontiguousarray(data["qpos"][:, :3], dtype=np.float32)
    velocity = np.zeros_like(xyz)
    if len(xyz) > 1:
        velocity[:-1] = np.diff(xyz.astype(np.float64), axis=0) * source_fps
        velocity[-1] = velocity[-2]
    _, resampled, lengths = interpolate_qpos_qvel_packed_torch(
        [torch.from_numpy(xyz)],
        [torch.from_numpy(velocity)],
        source_fps=source_fps,
        target_fps=state.motion_target_fps,
    )
    if lengths != [state.motion_length]:
        raise ValueError(f"Reference lengths differ: {clip}")
    return resampled.numpy()


class BodyHistory(Observation, namespace="exact_md"):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        names = self.env.policy_joint_names
        self.indices = [self.state_processor.joint_names.index(name) for name in names]
        self.nominal = np.asarray(self.env.default_dof_angles[self.indices], dtype=np.float32)
        self.down = np.array([0, 0, -1], dtype=np.float32)
        self.history = np.zeros((1, 50, 93), dtype=np.float32)

    def reset(self):
        self.history.fill(0)

    def update(self, data):
        state = self.state_processor
        self.history[:, :-1] = self.history[:, 1:]
        self.history[0, -1] = np.concatenate(
            (
                state.joint_pos[self.indices] - self.nominal,
                state.joint_vel[self.indices],
                state.root_ang_vel_b,
                _inverse_rotate(state.root_quat_w, self.down),
                data["action"],
            )
        )

    def compute(self):
        return self.history


class ValidHistory(Observation, namespace="exact_md"):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.valid = np.zeros((1, 50), dtype=np.bool_)

    def reset(self):
        self.valid.fill(False)

    def update(self, data):
        self.valid[:, :-1] = self.valid[:, 1:]
        self.valid[:, -1] = True

    def compute(self):
        return self.valid


class MotionGoal(Observation, namespace="exact_md"):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        state = self.state_processor
        self.indices = [state.motion_joint_names.index(name) for name in self.env.policy_joint_names]
        self.pelvis = state.motion_body_names.index("pelvis")
        self.root_velocity = _free_root_velocity(state)

    def compute(self):
        state = self.state_processor
        preview = state.motion_data
        times = np.minimum(state.motion_t[0] + state.motion_future_steps, state.motion_length - 1)
        joints = np.concatenate(
            (preview.joint_pos[0][:, self.indices], preview.joint_vel[0][:, self.indices]),
            axis=-1,
        )
        rotation = _relative_rot6d(
            state.root_quat_w,
            preview.body_quat_w[0, :, self.pelvis].astype(np.float32),
        )
        velocity = _inverse_rotate(state.root_quat_w, self.root_velocity[times])
        return np.concatenate((joints.ravel(), rotation.ravel(), velocity.ravel())).astype(
            np.float32
        )[None]
