"""Tests for the root MotionChallenge adapter."""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import torch

from exact.core.math import (
    conjugate,
    matrix_from_quaternion,
    multiply,
    projected_gravity,
    quat_apply_inverse,
)
from exact.runtime.controller import BodyObservation, PolicyController
from tests.test_inference_parity import (
    export_synthetic_bundle,
    make_g1_robot_control,
    make_synthetic_policy,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from convert_weights import convert  # noqa: E402
from tensor_adapter import ExactMotionPolicy  # noqa: E402
from validate_inference import validate_full_batch, validate_parity  # noqa: E402
from verify_sources import verify  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_adapter_matches_public_controller(tmp_path: Path):
    robot = make_g1_robot_control()
    policy = make_synthetic_policy(robot, seed=23)
    bundle_dir = export_synthetic_bundle(tmp_path / "bundle", policy, robot)

    parity = validate_parity(ROOT, bundle_dir, ticks=55, slots=2, seed=4817)
    assert parity["max_abs_target_rad"] < 1e-6
    batch = validate_full_batch(ROOT, bundle_dir, slots=64, steps=4)
    assert batch["output_shape"] == [64, 5, 29]
    assert batch["reset_slot_isolation_passed"] is True

    runtime = json.loads((ROOT / "runtime.mjwarp.json").read_text())
    adapter = ExactMotionPolicy(ROOT, runtime, robot.joint_names, 2, "cpu", bundle_dir)
    controller = PolicyController(policy, robot, batch_size=2, device="cpu")
    gen = torch.Generator().manual_seed(777)
    max_error = 0.0
    for step in range(55):
        if step in (18, 51):
            slots = torch.tensor([int(step == 51)], dtype=torch.long)
            adapter.reset(slots)
            controller.reset(slots)
        q = torch.randn(2, 29, generator=gen) * 0.3
        dq = torch.randn(2, 29, generator=gen)
        root_xyzw = torch.randn(2, 4, generator=gen)
        root_xyzw = root_xyzw / root_xyzw.norm(dim=-1, keepdim=True)
        gyro = torch.randn(2, 3, generator=gen) * 0.5
        ref_q = torch.randn(2, 10, 29, generator=gen) * 0.3
        ref_dq = torch.randn(2, 10, 29, generator=gen)
        ref_xyzw = torch.randn(2, 10, 4, generator=gen)
        ref_xyzw = ref_xyzw / ref_xyzw.norm(dim=-1, keepdim=True)
        ref_lv = torch.randn(2, 10, 3, generator=gen) * 0.5

        commands = adapter.act(
            SimpleNamespace(
                joint_position_rad=q,
                joint_velocity_rad_s=dq,
                root_orientation_xyzw=root_xyzw,
                root_angular_velocity_world_rad_s=gyro,
            ),
            SimpleNamespace(
                joint_position_rad=ref_q,
                joint_velocity_rad_s=ref_dq,
                root_orientation_xyzw=ref_xyzw,
                root_linear_velocity_world_m_s=ref_lv,
            ),
        )
        root_wxyz = root_xyzw[:, [3, 0, 1, 2]]
        observation = BodyObservation(
            q, dq, quat_apply_inverse(root_wxyz, gyro), projected_gravity(root_wxyz)
        )
        joints = torch.cat((ref_q, ref_dq), dim=-1)
        relative = multiply(conjugate(root_wxyz)[:, None], ref_xyzw[..., [3, 0, 1, 2]])
        rot6d = matrix_from_quaternion(relative)[..., :2].flatten(1)
        velocity = quat_apply_inverse(root_wxyz[:, None], ref_lv)
        goal = torch.cat((joints.flatten(1), rot6d, velocity.flatten(1)), dim=1)
        action = controller.step_motion(observation, goal)
        max_error = max(max_error, float((commands[:, 0] - action.joint_target).abs().max()))
    assert max_error < 1e-6


def test_public_adapter_digests_and_archive_conversion(tmp_path: Path):
    verify(ROOT)
    runtime = json.loads((ROOT / "runtime.mjwarp.json").read_text())
    admission = json.loads((ROOT / "admission.mjwarp.json").read_text())
    assert runtime["weights_url"].startswith("https://github.com/qinghuan0/MotionChallenge-exact/releases/")
    assert runtime["weights_sha256"] == json.loads((ROOT / "provenance.json").read_text())["checkpoint_sha256"]
    assert runtime["inference_config_sha256"] == _sha256(ROOT / "policy.json")
    assert runtime["observation_contract"]["admission_sha256"] == _sha256(ROOT / "admission.mjwarp.json")
    assert admission["actual_global_position"] is False
    assert admission["actual_linear_velocity"] is False
    assert admission["external_velocity_estimator"] is False

    policy = make_synthetic_policy(make_g1_robot_control(), seed=31)
    bundle = export_synthetic_bundle(tmp_path / "bundle", policy, make_g1_robot_control())
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        output.add(bundle / "policy.ts", arcname="bundle/policy.ts")
        output.add(bundle / "manifest.json", arcname="bundle/manifest.json")
    local_runtime = {**runtime, "weights_sha256": _sha256(archive)}
    destination = tmp_path / "converted"
    convert(ROOT, local_runtime, archive, destination, None, "cpu")
    assert (destination / "policy.ts").read_bytes() == (bundle / "policy.ts").read_bytes()
    assert (destination / "manifest.json").is_file()
