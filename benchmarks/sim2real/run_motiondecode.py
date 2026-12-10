"""Build a reproducible sim2real MotionDecode command.

The kit does not embed a private checkout or dataset path. Pass those paths at
run time and use ``--print-only`` to review the exact command before executing.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def command(
    *,
    sim2real_root: Path,
    policy_config: Path,
    motion_path: Path,
    python: str = "python",
    inference_backend: str = "onnx-cpu",
    rl_rate: int = 50,
) -> list[str]:
    if rl_rate != 50:
        raise ValueError("MotionDecode submission protocol requires rl_rate=50")
    return [
        python,
        "-m",
        "sim2real.rl_policy.tracking",
        "--robot",
        "g1",
        "--policy_config",
        str(policy_config),
        "--motion_path",
        str(motion_path),
        "--inference_backend",
        inference_backend,
        "--rl-rate",
        str(rl_rate),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim2real-root", type=Path, required=True)
    parser.add_argument("--policy-config", type=Path, required=True)
    parser.add_argument("--motion-path", type=Path, required=True)
    parser.add_argument("--python", default="python")
    parser.add_argument("--inference-backend", default="onnx-cpu", choices=("onnx-cpu", "onnx-gpu"))
    parser.add_argument("--rl-rate", type=int, default=50)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.policy_config.is_file():
        raise FileNotFoundError(args.policy_config)
    if not args.motion_path.is_file():
        raise FileNotFoundError(args.motion_path)
    argv_out = command(
        sim2real_root=args.sim2real_root,
        policy_config=args.policy_config,
        motion_path=args.motion_path,
        python=args.python,
        inference_backend=args.inference_backend,
        rl_rate=args.rl_rate,
    )
    if args.print_only:
        print("PYTHONPATH=" + str(args.policy_config.parent) + " " + " ".join(argv_out))
        return
    import os

    env = os.environ.copy()
    package_root = str(args.policy_config.parent)
    env["SIM2REAL_EXACT_ADAPTER"] = "1"
    env["PYTHONPATH"] = package_root + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    subprocess.run(argv_out, cwd=args.sim2real_root, check=True, env=env)


if __name__ == "__main__":
    main()
