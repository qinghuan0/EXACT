"""Verify consistency of deploy/sim2real contracts and checked-in MotionDecode receipts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from exact.core.reference import MULTISCALE_OFFSETS
from exact.core.robot import (
    CANONICAL_JOINTS,
    G1_ACTION_SCALE_FACTOR,
    g1_body_control_parameters,
    g1_default_joint_position,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = REPO_ROOT / "deploy" / "sim2real"
RESULTS_DIR = REPO_ROOT / "results" / "motiondecode"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_sim2real_deploy_contract_matches_robot_and_manifest():
    manifest = json.loads((DEPLOY_DIR / "manifest.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load((DEPLOY_DIR / "policy.yaml").read_text(encoding="utf-8"))
    motion_io = json.loads((DEPLOY_DIR / "motion.json").read_text(encoding="utf-8"))

    assert manifest["upstream"] == "https://github.com/qinghuan0/EXACT"
    assert manifest["files"]["policy.yaml"]["sha256"] == _sha256(DEPLOY_DIR / "policy.yaml")
    assert manifest["files"]["motion.json"]["sha256"] == _sha256(DEPLOY_DIR / "motion.json")
    assert motion_io == {"in_keys": ["history", "valid", "goal"], "out_keys": ["action"]}

    assert policy["model_path"] == "motion.onnx"
    assert tuple(policy["policy_joint_names"]) == CANONICAL_JOINTS
    assert tuple(policy["joint_names_simulation"]) == CANONICAL_JOINTS
    # sim2real advances motion_t by 1 before policy inference, so 0-based future_steps
    # shift MULTISCALE_OFFSETS by -1: (1, 2, ..., 46) -> (0, 1, ..., 45).
    assert tuple(policy["motion"]["future_steps"]) == tuple(step - 1 for step in MULTISCALE_OFFSETS)

    kp, kd, effort = g1_body_control_parameters("waist_stiff_v20")
    nominal = g1_default_joint_position()
    expected_scale = G1_ACTION_SCALE_FACTOR * effort / kp

    for idx, name in enumerate(CANONICAL_JOINTS):
        assert math.isclose(policy["joint_kp"][name], float(kp[idx]), rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(policy["joint_kd"][name], float(kd[idx]), rel_tol=0.0, abs_tol=1e-5)
        assert math.isclose(
            policy["default_joint_pos"][name], float(nominal[idx]), rel_tol=0.0, abs_tol=1e-6
        )
        assert math.isclose(
            policy["action_scale"][idx], float(expected_scale[idx]), rel_tol=0.0, abs_tol=1e-6
        )


def test_motiondecode_receipts_are_consistent():
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    with (RESULTS_DIR / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["dataset"]: row for row in csv.DictReader(handle)}

    expected_counts = {"locomotion": 80, "manipulation": 48, "ground": 60, "dance": 40}
    assert set(rows) == set(expected_counts)

    for split, count in expected_counts.items():
        per_policy = summary["splits"][split]["per_policy"]["exact"]
        row = rows[split]
        assert int(row["count"]) == count == int(per_policy["count"])
        assert row["root_error_convention"] == "initial_xy_yaw_aligned_endpoint_xyz_v1"
        assert math.isclose(
            float(row["body_pos_m"]), float(per_policy["local_body_tracking_error_mean"])
        )
        assert math.isclose(
            float(row["tracking_return"]), float(per_policy["normalized_tracking_return_mean"])
        )
        assert math.isclose(float(row["progress"]), float(per_policy["progress_mean"]))
        if split == "locomotion":
            assert math.isclose(
                float(row["global_root_m"]), float(per_policy["root_final_error_norm_mean"])
            )
        else:
            assert row["global_root_m"] == ""
