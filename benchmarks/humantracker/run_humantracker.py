"""Validate the HumanTracker test split and build an exact evaluation command."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

EXPECTED_COUNTS = {
    "Daily": 974,
    "Highly Dynamic": 268,
    "Interaction": 1094,
    "Ground": 164,
}
TOTAL_CLIPS = sum(EXPECTED_COUNTS.values())


def _records(raw: Any) -> Iterable[dict[str, Any]]:
    if isinstance(raw, list):
        return (record for record in raw if isinstance(record, dict))
    if isinstance(raw, dict):
        for key in ("clips", "motions", "test", "records", "items"):
            value = raw.get(key)
            if isinstance(value, list):
                return (record for record in value if isinstance(record, dict))
    raise ValueError("test.json must contain a list of clip records")


def _category(record: dict[str, Any]) -> str | None:
    value = record.get("category") or record.get("motion_family") or record.get("family")
    if isinstance(value, str):
        value = value.replace("_", " ").strip().lower()
        aliases = {
            "daily": "Daily",
            "highlydynamic": "Highly Dynamic",
            "highly dynamic": "Highly Dynamic",
            "interaction": "Interaction",
            "ground": "Ground",
        }
        return aliases.get(value)
    filename = str(record.get("file_name") or record.get("filename") or record.get("name") or "")
    for category in EXPECTED_COUNTS:
        if filename.lower().startswith(category.lower().replace(" ", "")):
            return category
    return None


def validate_test_split(test_json: Path) -> dict[str, int]:
    raw = json.loads(test_json.read_text())
    counts = {category: 0 for category in EXPECTED_COUNTS}
    for record in _records(raw):
        category = _category(record)
        if category in counts:
            counts[category] += 1
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Expected HumanTracker test split {EXPECTED_COUNTS}, got {counts}")
    return counts


def evaluation_command(
    *,
    humantracker_root: Path,
    dataset_root: Path,
    test_json: Path,
    policy_package: Path,
    output_json: Path,
    motion_view: Path | None = None,
    workers: int = 20,
    device: str = "cpu",
    reward_device: str = "cpu",
    python: str = "python",
) -> list[str]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if device != "cpu" or reward_device != "cpu":
        raise ValueError("The reproducible inclusion protocol uses CPU policy and HumanScore")
    command = [
        python,
        "-m",
        "benchmarks.humantracker.run_humantracker",
        "--humantracker-root",
        str(humantracker_root),
        "--dataset-root",
        str(dataset_root),
        "--test-json",
        str(test_json),
        "--policy-package",
        str(policy_package),
        "--output-json",
        str(output_json),
        "--termination-metric",
        "whole_body",
        "--device",
        device,
        "--reward-device",
        reward_device,
        "--workers",
        str(workers),
    ]
    if motion_view is not None:
        command.extend(("--motion-view", str(motion_view)))
    return command


def _stage_package(package: Path, root: Path) -> Path:
    destination = root / "checkpoints" / "exact"
    destination.mkdir(parents=True)
    for source in package.iterdir():
        target = destination / source.name
        if source.is_file():
            shutil.copy2(source, target)
    return destination


def _run_evaluator(args) -> None:
    source_root = args.humantracker_root / "src"
    if source_root.is_dir():
        sys.path.insert(0, str(source_root))
    package = args.policy_package.resolve()
    counts = validate_test_split(args.test_json)
    with tempfile.TemporaryDirectory(prefix="exact-humantracker-") as temporary:
        sim2real_root = Path(temporary)
        _stage_package(package, sim2real_root)
        os.environ["SIM2REAL_EXACT_ADAPTER"] = "1"
        os.environ["PYTHONPATH"] = str(package) + (
            os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
        )
        sys.path.insert(0, str(package))
        __import__("exact_md_adapter")
        from humantracker.eval import backends

        backends.SIM2REAL_POLICIES["exact"] = "exact"
        backends.BACKEND_MODULES["exact"] = "humantracker.eval.backends.sim2real"
        backends.BACKEND_NAMES = tuple(backends.BACKEND_MODULES)
        from humantracker.eval import eval_parallel_tracker

        sys.argv = [
            "humantracker.eval.eval_parallel_tracker",
            "--tracker",
            "exact",
            "--mocap_path",
            str(args.dataset_root),
            "--test_json",
            str(args.test_json),
            "--termination_metric",
            args.termination_metric,
            "--sim2real_root",
            str(sim2real_root),
            "--motion_view",
            str(args.motion_view),
            "--inference_backend",
            "onnx-cpu",
            "--device",
            args.device,
            "--rm_device",
            args.reward_device,
            "--workers",
            str(args.workers),
            "--seed",
            "0",
            "--output_json",
            str(args.output_json),
        ]
        print(f"validated {sum(counts.values())} clips: {counts}")
        eval_parallel_tracker.main()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humantracker-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--test-json", type=Path, required=True)
    parser.add_argument("--policy-package", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--motion-view", type=Path)
    parser.add_argument("--termination-metric", default="whole_body", choices=("whole_body", "trunk"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    parser.add_argument("--reward-device", default="cpu", choices=("cpu",))
    parser.add_argument("--python", default="python")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.test_json.is_file():
        raise FileNotFoundError(args.test_json)
    if not args.policy_package.is_dir():
        raise FileNotFoundError(args.policy_package)
    validate_test_split(args.test_json)
    if args.print_only:
        print(
            " ".join(
                evaluation_command(
                    humantracker_root=args.humantracker_root,
                    dataset_root=args.dataset_root,
                    test_json=args.test_json,
                    policy_package=args.policy_package,
                    output_json=args.output_json,
                    motion_view=args.motion_view,
                    workers=args.workers,
                    device=args.device,
                    reward_device=args.reward_device,
                    python=args.python,
                )
            )
        )
        return
    if args.motion_view is None or not args.motion_view.is_dir():
        raise FileNotFoundError("Pass --motion-view created by HumanTracker prepare_motion_view")
    _run_evaluator(args)


if __name__ == "__main__":
    main()
