"""Inference-time motion-reference layouts and root-relative feature assembly."""

from __future__ import annotations

import torch

from exact.core.math import (
    conjugate,
    matrix_from_quaternion,
    multiply,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    rotation_6d,
)

# These identifiers are stored in exported manifests.
MOTION_GOAL_STANDARD = "exact_motion_goal_standard"
MOTION_GOAL_MULTISCALE = "exact_motion_goal_multiscale"
MOTION_GOALS = (MOTION_GOAL_STANDARD, MOTION_GOAL_MULTISCALE)
MULTISCALE_OFFSETS = (1, 2, 4, 6, 8, 11, 16, 23, 33, 46)
_PREVIEW_OFFSETS = {
    MOTION_GOAL_STANDARD: tuple(range(0, 50, 5)),
    MOTION_GOAL_MULTISCALE: tuple(step - 1 for step in MULTISCALE_OFFSETS),
}


def preview_offsets(layout: str) -> tuple[int, ...]:
    try:
        return _PREVIEW_OFFSETS[layout]
    except KeyError:
        raise ValueError(f"Unknown motion preview: {layout}") from None


def reference_frame_offsets(device, layout: str = MOTION_GOAL_STANDARD) -> torch.Tensor:
    if layout == MOTION_GOAL_STANDARD:
        return 5 * torch.arange(10, device=device)
    if layout == MOTION_GOAL_MULTISCALE:
        return torch.tensor(preview_offsets(layout), device=device)
    raise ValueError(f"Unknown motion preview: {layout}")


def _encode_preview(future: torch.Tensor, root_quat: torch.Tensor, pitch_bias_rad=None) -> torch.Tensor:
    relative = multiply(conjugate(root_quat.float())[..., None, :], future[..., 3:7])
    if pitch_bias_rad is not None:
        half = pitch_bias_rad.float() * 0.5
        zero = torch.zeros_like(half)
        pitch = torch.stack((half.cos(), zero, half.sin(), zero), -1)
        relative = multiply(relative, pitch[..., None, :])
    joints = torch.cat((future[..., 7:36], future[..., 42:71]), -1).flatten(-2)
    orientation = rotation_6d(relative).flatten(-2)
    velocity = quat_apply_inverse(root_quat.float()[..., None, :], future[..., 36:39]).flatten(-2)
    return torch.cat((joints, orientation, velocity), -1)


def motion_goal(
    frames,
    clip: torch.Tensor,
    frame: torch.Tensor,
    root_quat: torch.Tensor,
    layout: str = MOTION_GOAL_STANDARD,
    *,
    pitch_bias_rad=None,
) -> torch.Tensor:
    """Encode upcoming reference rows as absolute joints and root-relative pose."""
    with torch.autocast(device_type=root_quat.device.type, enabled=False):
        indices = frame[..., None] + 1 + reference_frame_offsets(frame.device, layout)
        future = frames(clip[..., None].expand_as(indices), indices)
        return _encode_preview(future, root_quat, pitch_bias_rad)


def preview_goal(
    future: torch.Tensor,
    root_quat: torch.Tensor,
    *,
    pitch_bias_rad=None,
) -> torch.Tensor:
    """Encode reference rows relative to a measured or simulated root attitude."""
    with torch.autocast(device_type=root_quat.device.type, enabled=False):
        return _encode_preview(future, root_quat, pitch_bias_rad)


def pack_points(
    position_w: torch.Tensor,
    quaternion_wxyz: torch.Tensor,
    pelvis_pose7: torch.Tensor,
) -> torch.Tensor:
    """Flatten pelvis-local positions followed by row-major rotation-6D blocks."""
    inverse = conjugate(pelvis_pose7[..., None, 3:7]).expand_as(quaternion_wxyz)
    local = quat_apply(inverse, position_w - pelvis_pose7[..., None, :3])
    rotation = rotation_6d(multiply(inverse, quaternion_wxyz))
    return torch.cat((local.flatten(-2), rotation.flatten(-2)), -1)


def motion_features(
    reference: torch.Tensor,
    heading_delta: torch.Tensor,
    body93: torch.Tensor,
) -> torch.Tensor:
    """Apply measured tilt and heading to a 670D root-relative motion preview."""
    with torch.autocast(device_type=reference.device.type, enabled=False):
        gravity = body93[..., 61:64].float()
        roll = torch.atan2(-gravity[..., 1], -gravity[..., 2])
        pitch = torch.atan2(gravity[..., 0], gravity[..., 1:].norm(dim=-1))
        delta = heading_delta.float()
        cr, sr = (roll / 2).cos(), (roll / 2).sin()
        cp, sp = (pitch / 2).cos(), (pitch / 2).sin()
        inverse_tilt = torch.stack((cp * cr, -cp * sr, -sp * cr, sp * sr), -1)
        zero = torch.zeros_like(delta)
        q_delta = torch.stack(((delta / 2).cos(), zero, zero, (delta / 2).sin()), -1)
        anchor = matrix_from_quaternion(quat_mul(inverse_tilt, q_delta))
        joints, orientation, velocity = reference.float().split((580, 60, 30), dim=-1)
        rotations = anchor[..., None, :, :] @ orientation.unflatten(-1, (10, 3, 2))
        speeds = velocity.unflatten(-1, (10, 3)) @ anchor.transpose(-1, -2)
        return torch.cat((joints, rotations.flatten(-3), speeds.flatten(-2)), -1)
