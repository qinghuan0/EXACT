"""Tests for the standalone MotionChallenge submission kit and repo builder."""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from exact.core.math import (
    conjugate,
    matrix_from_quaternion,
    multiply,
    projected_gravity,
    quat_apply_inverse,
)
from exact.runtime.bundle import load_bundle
from exact.runtime.controller import BodyObservation, PolicyController
from tests.test_inference_parity import (
    export_synthetic_bundle,
    make_g1_robot_control,
    make_synthetic_policy,
)

MC_KIT_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "motionchallenge"
if str(MC_KIT_DIR) not in sys.path:
    sys.path.insert(0, str(MC_KIT_DIR))

from build_standalone_repo import build_standalone_repo  # noqa: E402
from convert_weights import convert  # noqa: E402
from tensor_adapter import ExactMotionPolicy  # noqa: E402
from validate_inference import validate_full_batch, validate_parity  # noqa: E402
from verify_sources import verify  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_standalone_adapter_matches_exact_controller(tmp_path: Path):
    robot = make_g1_robot_control()
    policy = make_synthetic_policy(robot, seed=23)
    bundle_dir = export_synthetic_bundle(tmp_path / "bundle", policy, robot)
    repo_dir = build_standalone_repo(
        tmp_path / "MotionChallenge-exact",
        bundle_dir,
        display_name="exact",
        organization="UCAS",
    )

    parity = validate_parity(repo_dir, bundle_dir, ticks=55, slots=2, seed=4817)
    assert parity["max_abs_target_rad"] < 1e-6

    batch = validate_full_batch(repo_dir, bundle_dir, slots=64, steps=4)
    assert batch["output_shape"] == [64, 5, 29]
    assert batch["reset_slot_isolation_passed"] is True

    # Cross-check ExactMotionPolicy directly against exact.runtime.controller.PolicyController.
    runtime = json.loads((repo_dir / "runtime.mjwarp.json").read_text())
    loaded = load_bundle(bundle_dir, device="cpu")
    gen = torch.Generator().manual_seed(777)
    perm = torch.randperm(29, generator=gen).tolist()
    sim_joints = [robot.joint_names[i] for i in perm]
    to_policy = [sim_joints.index(n) for n in robot.joint_names]
    to_sim = [robot.joint_names.index(n) for n in sim_joints]

    adapter = ExactMotionPolicy(repo_dir, runtime, sim_joints, 2, "cpu", bundle_dir)
    ctrl = PolicyController(loaded.policy, loaded.robot, batch_size=2, device="cpu")
    max_err = 0.0
    for step in range(55):
        if step in (18, 51):
            idx = torch.tensor([int(step == 51)], dtype=torch.long)
            adapter.reset(idx)
            ctrl.reset(idx)
        q_sim = torch.randn(2, 29, generator=gen) * 0.3
        dq_sim = torch.randn(2, 29, generator=gen) * 1.0
        root_xyzw = torch.randn(2, 4, generator=gen)
        root_xyzw = root_xyzw / root_xyzw.norm(dim=-1, keepdim=True)
        ang_w = torch.randn(2, 3, generator=gen) * 0.5
        ref_q = torch.randn(2, 10, 29, generator=gen) * 0.3
        ref_dq = torch.randn(2, 10, 29, generator=gen) * 1.0
        ref_xyzw = torch.randn(2, 10, 4, generator=gen)
        ref_xyzw = ref_xyzw / ref_xyzw.norm(dim=-1, keepdim=True)
        ref_lv = torch.randn(2, 10, 3, generator=gen) * 0.5

        cmds = adapter.act(
            SimpleNamespace(
                joint_position_rad=q_sim,
                joint_velocity_rad_s=dq_sim,
                root_orientation_xyzw=root_xyzw,
                root_angular_velocity_world_rad_s=ang_w,
            ),
            SimpleNamespace(
                joint_position_rad=ref_q,
                joint_velocity_rad_s=ref_dq,
                root_orientation_xyzw=ref_xyzw,
                root_linear_velocity_world_m_s=ref_lv,
            ),
        )
        root_wxyz = root_xyzw[:, [3, 0, 1, 2]]
        obs = BodyObservation(
            q_sim[:, to_policy],
            dq_sim[:, to_policy],
            quat_apply_inverse(root_wxyz, ang_w),
            projected_gravity(root_wxyz),
        )
        joints = torch.cat((ref_q[..., to_policy], ref_dq[..., to_policy]), dim=-1)
        rel = multiply(conjugate(root_wxyz)[:, None], ref_xyzw[..., [3, 0, 1, 2]])
        rot6d = matrix_from_quaternion(rel)[..., :2].flatten(1)
        vel = quat_apply_inverse(root_wxyz[:, None], ref_lv)
        goal = torch.cat((joints.flatten(1), rot6d, vel.flatten(1)), dim=1)
        act = ctrl.step_motion(obs, goal)
        max_err = max(max_err, float((cmds[:, 0] - act.joint_target[:, to_sim]).abs().max()))
    assert max_err < 1e-6


def test_build_standalone_repo_digests_and_convert_weights(tmp_path: Path):
    robot = make_g1_robot_control()
    policy = make_synthetic_policy(robot, seed=31)
    bundle_dir = export_synthetic_bundle(tmp_path / "bundle", policy, robot)

    archive_path = tmp_path / "exact-bundle.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(bundle_dir / "policy.ts", arcname="bundle/policy.ts")
        tf.add(bundle_dir / "manifest.json", arcname="bundle/manifest.json")

    repo_dir = build_standalone_repo(
        tmp_path / "MotionChallenge-exact",
        bundle_dir,
        display_name="exact",
        organization="UCAS",
        checkpoint_path=archive_path,
        init_git=True,
    )

    verify(repo_dir)

    runtime = json.loads((repo_dir / "runtime.mjwarp.json").read_text())
    admission = json.loads((repo_dir / "admission.mjwarp.json").read_text())
    provenance = json.loads((repo_dir / "provenance.json").read_text())
    model_card = json.loads((repo_dir / "model.json").read_text())

    assert model_card["display_name"] == "exact"
    assert model_card["organization"] == "UCAS"
    assert model_card["author_source"] == "https://github.com/qinghuan0/EXACT"
    assert provenance["model"] == "exact"
    assert provenance["organization"] == "UCAS"
    assert runtime["weights"] == "exact-bundle.tar.gz"
    assert runtime["weights_sha256"] == _sha256_file(archive_path)
    assert runtime["inference_config_sha256"] == _sha256_file(repo_dir / "policy.json")
    assert runtime["observation_contract"]["admission_sha256"] == _sha256_file(
        repo_dir / "admission.mjwarp.json"
    )
    assert admission["actual_global_position"] is False
    assert admission["actual_linear_velocity"] is False
    assert admission["external_velocity_estimator"] is False

    cache_out = tmp_path / "converted_cache"
    convert(repo_dir, runtime, archive_path, cache_out, None, "cpu")
    assert (cache_out / "policy.ts").read_bytes() == (bundle_dir / "policy.ts").read_bytes()
    assert (cache_out / "manifest.json").is_file()

    # Default raw .ts mode: runtime["weights"] and weights_url match policy.ts.
    raw_repo = build_standalone_repo(tmp_path / "MotionChallenge-raw", bundle_dir)
    verify(raw_repo)
    raw_runtime = json.loads((raw_repo / "runtime.mjwarp.json").read_text())
    assert raw_runtime["weights"] == "policy.ts"
    assert raw_runtime["weights_url"].endswith("exact-v1.0.0-policy.ts")
    assert raw_runtime["weights_sha256"] == _sha256_file(bundle_dir / "policy.ts")
    raw_cache = tmp_path / "raw_cache"
    convert(raw_repo, raw_runtime, bundle_dir / "policy.ts", raw_cache, None, "cpu")
    assert (raw_cache / "policy.ts").read_bytes() == (bundle_dir / "policy.ts").read_bytes()

    # Packaged archive mode: deterministic tar.gz created and pinned to weights_sha256.
    pkg_repo = build_standalone_repo(tmp_path / "MotionChallenge-pkg", bundle_dir, package_archive=True)
    verify(pkg_repo)
    pkg_runtime = json.loads((pkg_repo / "runtime.mjwarp.json").read_text())
    pkg_archive = pkg_repo / pkg_runtime["weights"]
    assert pkg_archive.name == "exact-v1.0.0-bundle.tar.gz"
    assert pkg_archive.is_file()
    assert pkg_runtime["weights_url"].endswith("exact-v1.0.0-bundle.tar.gz")
    assert pkg_runtime["weights_sha256"] == _sha256_file(pkg_archive)
    pkg_cache = tmp_path / "pkg_cache"
    convert(pkg_repo, pkg_runtime, pkg_archive, pkg_cache, None, "cpu")
    assert (pkg_cache / "policy.ts").read_bytes() == (bundle_dir / "policy.ts").read_bytes()

    # Tampering must fail verify() and convert().
    (repo_dir / "tensor_adapter.py").write_text("# tampered\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify(repo_dir)
    bad_archive = tmp_path / "bad.tar.gz"
    bad_archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        convert(repo_dir, runtime, bad_archive, tmp_path / "bad_out", None, "cpu")
