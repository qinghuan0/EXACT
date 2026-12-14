"""Minimal inference CLI for inspecting and verifying exported EXACT bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from exact.core.robot import endpoint_width
from exact.runtime.bundle import load_measured_bundle
from exact.runtime.controller import BodyObservation, OnnxPolicyController, PolicyController


def inspect_bundle(bundle_dir: Path) -> dict:
    bundle, digest = load_measured_bundle(bundle_dir, device="cpu")
    return {
        "bundle_dir": str(bundle_dir),
        "measured_sha256": digest,
        "interfaces": list(bundle.interfaces),
        "hidden": list(bundle.hidden),
        "motion_goal": bundle.motion_goal,
        "gait_clock": bundle.gait_clock,
        "control_period_s": bundle.timing.control_period_s,
        "source_step": bundle.source.step,
        "source_variant": bundle.source.variant,
    }


def verify_onnx_parity(
    bundle_dir: Path,
    onnx_path: Path,
    *,
    branch: str = "motion",
    steps: int = 53,
    seed: int = 0,
) -> dict:
    bundle, digest = load_measured_bundle(bundle_dir, device="cpu")
    if branch not in bundle.interfaces:
        raise ValueError(f"Bundle does not provide endpoint {branch!r}")
    ts_ctrl = PolicyController(
        bundle.policy,
        bundle.robot,
        batch_size=1,
        device="cpu",
        gait_clock=bundle.gait_clock,
        dt=bundle.timing.control_period_s,
    )
    ort_ctrl = OnnxPolicyController(
        onnx_path,
        bundle.robot,
        batch_size=1,
        device="cpu",
        gait_clock=bundle.gait_clock,
        dt=bundle.timing.control_period_s,
        providers=["CPUExecutionProvider"],
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nominal = torch.tensor(bundle.robot.nominal, dtype=torch.float32)
    width = endpoint_width(branch, gait_clock=False)
    max_clean_diff = 0.0
    max_target_diff = 0.0
    for _ in range(steps):
        obs = BodyObservation(
            joint_position=nominal + 0.05 * torch.randn(29, generator=gen),
            joint_velocity=0.2 * torch.randn(29, generator=gen),
            gyro=0.1 * torch.randn(3, generator=gen),
            gravity=torch.tensor([0.0, 0.0, -1.0]) + 0.02 * torch.randn(3, generator=gen),
        )
        goal = 0.1 * torch.randn(width, generator=gen)
        a_ts = ts_ctrl.step(branch, obs, goal)
        a_ort = ort_ctrl.step(branch, obs, goal)
        max_clean_diff = max(max_clean_diff, float((a_ts.clean - a_ort.clean).abs().max()))
        max_target_diff = max(
            max_target_diff, float((a_ts.joint_target - a_ort.joint_target).abs().max())
        )
    return {
        "bundle_sha256": digest,
        "onnx_path": str(onnx_path),
        "branch": branch,
        "steps": steps,
        "max_abs_clean_error": max_clean_diff,
        "max_abs_target_error_rad": max_target_diff,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="exact", description="EXACT G1 inference CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-bundle", help="Inspect an exported TorchScript bundle")
    p_inspect.add_argument("bundle_dir", type=Path)

    p_parity = sub.add_parser("verify-parity", help="Compare TorchScript vs ONNX sequential output")
    p_parity.add_argument("bundle_dir", type=Path)
    p_parity.add_argument("onnx_path", type=Path)
    p_parity.add_argument("--branch", default="motion")
    p_parity.add_argument("--steps", type=int, default=53)
    p_parity.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "inspect-bundle":
        print(json.dumps(inspect_bundle(args.bundle_dir), indent=2))
        return 0
    if args.command == "verify-parity":
        print(
            json.dumps(
                verify_onnx_parity(
                    args.bundle_dir,
                    args.onnx_path,
                    branch=args.branch,
                    steps=args.steps,
                    seed=args.seed,
                ),
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
