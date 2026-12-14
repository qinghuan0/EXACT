"""Quaternion geometry and heading-frame inference utilities."""

import torch

# Heading geometry and public navigation helpers.
#
# The robot state keeps the body-frame angular velocity (``state[..., 39:42]``).
# Production velocity commands use the world-frame angular velocity's z component,
# ``(R @ omega_body)[..., 2]``; reference-derived commands average that quantity
# over the reference window.
#
# The ``heading_rate`` utility below instead computes the derivative of the
# projected forward-axis heading. For a root rotation ``R``, the forward axis is
# ``f = R e_x`` and its rate is ``df = R (omega_body x e_x)``, so
#
#     heading_rate = (f_x * df_y - f_y * df_x) / (f_x^2 + f_y^2)
#
# This equals world ``omega_z`` when the robot is upright, but can differ when
# tilted. Near a vertical forward axis the quotient is undefined and reports
# ``valid=False`` with zero rate.


# Below this squared horizontal norm of ``R e_x`` the heading axis is treated as
# vertical and the rate is reported as undefined instead of a huge number.
HEADING_EPS = 1e-6


def rotate(quaternion, vector):
    """Rotate ``vector`` by a wxyz quaternion, both ``[..., 3/4]``."""
    scalar = quaternion[..., :1]
    axis = quaternion[..., 1:]
    cross = torch.cross(axis, vector, dim=-1)
    return vector + 2 * (scalar * cross + torch.cross(axis, cross, dim=-1))


def heading_rate(quaternion, body_omega):
    """Projected heading derivative, distinct from production world ``omega_z``.

    Takes a root orientation and body-frame angular velocity, returning
    ``(rate, valid)``. ``rate`` is finite everywhere; where ``valid`` is
    false the heading axis is vertical and ``rate`` is zero by definition of the
    caller's contract, not a clamped approximation.
    """
    axis = torch.zeros(*quaternion.shape[:-1], 3, device=quaternion.device, dtype=quaternion.dtype)
    axis[..., 0] = 1.0
    forward = rotate(quaternion, axis)
    turning = rotate(quaternion, torch.cross(body_omega, axis, dim=-1))
    horizontal = forward[..., 0].square() + forward[..., 1].square()
    valid = horizontal > HEADING_EPS
    rate = (forward[..., 0] * turning[..., 1] - forward[..., 1] * turning[..., 0]) / (
        horizontal.clamp_min(HEADING_EPS)
    )
    return torch.where(valid, rate, torch.zeros_like(rate)), valid


def advance_imu_heading(yaw, body93, dt):
    """Integrate yaw from body93, holding it when the gravity roll plane vanishes."""
    gravity, gyro = body93[..., 61:64], body93[..., 58:61]
    lateral_gravity = gravity[..., 1:]
    lateral_sq = lateral_gravity.square().sum(-1)
    lateral_norm = lateral_sq.clamp_min(HEADING_EPS).sqrt()
    cosine_pitch = lateral_norm / gravity.norm(dim=-1).clamp_min(1e-8)
    yaw_gyro = -(lateral_gravity * gyro[..., 1:]).sum(-1) / lateral_norm
    rate = torch.where(lateral_sq > HEADING_EPS, yaw_gyro / cosine_pitch.clamp_min(1e-3), 0.0)
    return (yaw + dt * rate + torch.pi) % (2 * torch.pi) - torch.pi


def conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    real = first[..., :1] * second[..., :1] - (first[..., 1:] * second[..., 1:]).sum(
        -1, keepdim=True
    )
    vector = (
        first[..., :1] * second[..., 1:]
        + second[..., :1] * first[..., 1:]
        + torch.linalg.cross(first[..., 1:], second[..., 1:], dim=-1)
    )
    return torch.cat((real, vector), dim=-1)


def projected_gravity(q: torch.Tensor) -> torch.Tensor:
    gravity = q.new_zeros(3)
    gravity[2].fill_(-1.0)
    return rotate(conjugate(q), gravity.expand_as(q[..., 1:]))


def heading_yaw(q: torch.Tensor) -> torch.Tensor:
    forward_axis = q.new_zeros(3)
    forward_axis[0].fill_(1.0)
    forward = rotate(q, forward_axis.expand_as(q[..., 1:]))
    return torch.atan2(forward[..., 1], forward[..., 0])


def yaw_quaternion(q: torch.Tensor) -> torch.Tensor:
    half = heading_yaw(q) / 2
    zero = torch.zeros_like(half)
    return torch.stack((half.cos(), zero, zero, half.sin()), dim=-1)


def relative_heading(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """World-Z twist as (cos, sin), independent of quaternion sign and absolute pitch.

    Only a *relative* half-turn around a horizontal axis has undefined twist.
    Below squared twist norm 0.01 (last ~11 degrees of swing), blend the XY
    operator toward identity. The reciprocal's tangent matches at the join;
    even the exactly antipodal swing has finite first derivatives.
    """
    relative = multiply(actual, conjugate(reference))
    scalar, vertical = relative[..., 0], relative[..., 3]
    norm_sq = scalar.square() + vertical.square()
    band = 0.01
    inverse = torch.where(
        norm_sq < band, (2 - norm_sq / band) / band, norm_sq.clamp_min(band).reciprocal()
    )
    return torch.stack((1 - 2 * vertical.square() * inverse, 2 * scalar * vertical * inverse), -1)


def align_heading(heading: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Apply a relative XY operator to world vectors; Z is unchanged."""
    cosine, sine = heading.unbind(-1)
    forward, lateral, height = vectors.unbind(-1)
    return torch.stack(
        (cosine * forward - sine * lateral, sine * forward + cosine * lateral, height), -1
    )


def matrix_from_quaternion(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y.square() + z.square()),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x.square() + z.square()),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x.square() + y.square()),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))


def rotation_6d(quaternion: torch.Tensor) -> torch.Tensor:
    """First two matrix columns, flattened in row-major order for motion and XR goals."""
    scalar, axis_x, axis_y, axis_z = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (axis_y.square() + axis_z.square()),
            2 * (axis_x * axis_y - scalar * axis_z),
            2 * (axis_x * axis_y + scalar * axis_z),
            1 - 2 * (axis_x.square() + axis_z.square()),
            2 * (axis_x * axis_z - scalar * axis_y),
            2 * (axis_y * axis_z + scalar * axis_x),
        ),
        dim=-1,
    )


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return (angle + torch.pi) % (2 * torch.pi) - torch.pi


def quat_from_angle_axis(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    half = angle[..., None] * 0.5
    return torch.cat((half.cos(), half.sin() * axis), -1)


def quat_from_rotvec(vector: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    # sinc keeps both value and derivative finite at a zero rotation.
    return torch.cat((torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * torch.pi)) * vector), -1)


def quat_apply_inverse(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return rotate(conjugate(quaternion), vector)


quat_apply = rotate
quat_mul = multiply
matrix_from_quat = matrix_from_quaternion


def heading_local(vector, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y, z = vector.unbind(-1)
    return torch.stack((c * x + s * y, -s * x + c * y, z), -1)


def motion_features(reference, heading_delta, body93):
    """Transform the ten reference rotations using public tilt and IMU yaw.

    heading_delta is reference heading minus public integrated heading (radians).
    """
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
