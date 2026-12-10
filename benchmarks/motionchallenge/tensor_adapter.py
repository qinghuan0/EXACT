"""Standalone batched tensor adapter for EXACT / MotionChallenge MJWarp.

This file is intentionally self-contained (PyTorch + Python stdlib only) so it
can be copied directly into a standalone MotionChallenge submission repository
without requiring training packages or internal dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch


def _rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    scalar = quaternion[..., :1]
    axis = quaternion[..., 1:]
    cross = torch.cross(axis, vector, dim=-1)
    return vector + 2 * (scalar * cross + torch.cross(axis, cross, dim=-1))


def _conjugate(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def _multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    real = first[..., :1] * second[..., :1] - (first[..., 1:] * second[..., 1:]).sum(
        -1, keepdim=True
    )
    vector = (
        first[..., :1] * second[..., 1:]
        + second[..., :1] * first[..., 1:]
        + torch.linalg.cross(first[..., 1:], second[..., 1:], dim=-1)
    )
    return torch.cat((real, vector), dim=-1)


def _quat_apply_inverse(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return _rotate(_conjugate(quaternion), vector)


def _projected_gravity(q: torch.Tensor) -> torch.Tensor:
    gravity = q.new_zeros(3)
    gravity[2].fill_(-1.0)
    return _rotate(_conjugate(q), gravity.expand_as(q[..., 1:]))


def _matrix_from_quaternion(q: torch.Tensor) -> torch.Tensor:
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


class ExactMotionPolicy:
    """Batched 50 Hz G1 motion policy conforming to no-position-no-linear-velocity-v1."""

    def __init__(self, root, runtime, joint_names, slots, device, weights):
        root_dir = Path(root)
        weights_dir = Path(weights)
        manifest_path = weights_dir / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = root_dir / runtime["inference_config"]
        manifest = json.loads(manifest_path.read_text())

        timing = manifest["timing"]
        period = float(timing["physics_period_s"]) * int(timing["substeps"])
        motion_ep = manifest["endpoints"]["motion"]
        if "preview_offsets" in motion_ep:
            offsets = [int(step) - 1 for step in motion_ep["preview_offsets"]]
        else:
            offsets = list(range(0, 50, 5))
        preview = [(step + 1) * period for step in offsets]
        if abs(float(runtime["control_period_s"]) - period) > 1e-12 or any(
            abs(float(a) - float(b)) > 1e-12
            for a, b in zip(runtime["reference_offsets_s"], preview, strict=True)
        ):
            raise ValueError("MotionChallenge reference times differ from the exported preview")

        robot = manifest["robot"]
        policy_joints = list(robot["joint_names"])
        if len(joint_names) != len(policy_joints) or set(joint_names) != set(policy_joints):
            raise ValueError("MotionChallenge and policy joint names differ")

        self.to_policy = [joint_names.index(name) for name in policy_joints]
        self.to_sim = [policy_joints.index(name) for name in joint_names]

        policy_path = weights_dir / manifest.get("policy_file", "policy.ts")
        if not policy_path.is_file():
            ts_files = sorted(weights_dir.glob("*.ts"))
            if len(ts_files) != 1:
                raise FileNotFoundError(f"Expected policy TorchScript file in {weights_dir}")
            policy_path = ts_files[0]
        self.policy = torch.jit.load(str(policy_path), map_location=device).eval()

        self.history = torch.zeros(slots, 50, 93, dtype=torch.float32, device=device)
        self.valid = torch.zeros(slots, 50, dtype=torch.bool, device=device)
        self.previous_clean = torch.zeros(slots, len(policy_joints), dtype=torch.float32, device=device)
        self.nominal = torch.tensor(robot["nominal"], dtype=torch.float32, device=device)
        self.action_scale = torch.tensor(robot["action_scale"], dtype=torch.float32, device=device)

        self.commands = torch.zeros(slots, 5, len(joint_names), dtype=torch.float32, device=device)
        self.commands[:, 2] = self.commands.new_tensor(robot["kp"], dtype=torch.float32)[self.to_sim]
        self.commands[:, 3] = self.commands.new_tensor(robot["kd"], dtype=torch.float32)[self.to_sim]

    def reset(self, slots):
        self.history[slots] = 0
        self.valid[slots] = False
        self.previous_clean[slots] = 0

    @torch.no_grad()
    def act(self, state, reference):
        root = state.root_orientation_xyzw[:, [3, 0, 1, 2]].float()
        q = state.joint_position_rad[:, self.to_policy].float()
        dq = state.joint_velocity_rad_s[:, self.to_policy].float()
        gyro = _quat_apply_inverse(root, state.root_angular_velocity_world_rad_s.float())
        gravity = _projected_gravity(root)

        frame = torch.cat((q - self.nominal, dq, gyro, gravity, self.previous_clean), dim=-1)
        history = torch.cat((self.history[:, 1:], frame[:, None]), dim=1)
        valid = torch.cat((self.valid[:, 1:], torch.ones_like(self.valid[:, :1])), dim=1)

        joints = torch.cat(
            (
                reference.joint_position_rad[..., self.to_policy],
                reference.joint_velocity_rad_s[..., self.to_policy],
            ),
            dim=-1,
        )
        ref_quat = reference.root_orientation_xyzw[..., [3, 0, 1, 2]].float()
        relative = _multiply(_conjugate(root)[:, None], ref_quat)
        rot6d = _matrix_from_quaternion(relative)[..., :2].flatten(1)
        velocity = _quat_apply_inverse(
            root[:, None], reference.root_linear_velocity_world_m_s.float()
        )
        goal = torch.cat((joints.float().flatten(1), rot6d, velocity.flatten(1)), dim=1)

        clean = self.policy.motion(history, valid, goal)
        target = self.nominal + self.action_scale * clean
        if not torch.isfinite(target).all():
            raise RuntimeError("Policy returned non-finite action or joint target")

        self.history = history
        self.valid = valid
        self.previous_clean.copy_(clean)
        self.commands[:, 0] = target[:, self.to_sim]
        return self.commands


HiLACMotionPolicy = ExactMotionPolicy
