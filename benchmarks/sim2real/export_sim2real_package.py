"""Build an inference-only policy package for EGalahad/sim2real.

The generated directory contains only deployment metadata and the supplied ONNX
file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

POLICY_KEY = "exact"
DISPLAY_NAME = "exact"
ORGANIZATION = "UCAS"
UPSTREAM_URL = "https://github.com/qinghuan0/MotionChallenge-exact"
FUTURE_STEPS = (0, 1, 3, 5, 7, 10, 15, 22, 32, 45)
LOOKAHEAD_FRAMES = 46
CONTROL_PERIOD_S = 0.02

JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

BODY_NAMES = (
    "pelvis",
    "left_hip_pitch_link",
    "right_hip_pitch_link",
    "waist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "waist_roll_link",
    "left_hip_yaw_link",
    "right_hip_yaw_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_ankle_roll_link",
    "left_toe_link",
    "right_ankle_roll_link",
    "right_toe_link",
    "left_shoulder_yaw_link",
    "right_shoulder_yaw_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_roll_link",
    "right_wrist_roll_link",
    "left_wrist_pitch_link",
    "right_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

KP = (
    40.179237365722656,
    99.09842681884766,
    40.179237365722656,
    99.09842681884766,
    28.501245498657227,
    28.501245498657227,
    40.179237365722656,
    99.09842681884766,
    40.179237365722656,
    99.09842681884766,
    28.501245498657227,
    28.501245498657227,
    80.0,
    70.0,
    70.0,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    16.77832794189453,
    16.77832794189453,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    14.250622749328613,
    16.77832794189453,
    16.77832794189453,
)

KD = (
    2.557889699935913,
    6.308801651000977,
    2.557889699935913,
    6.308801651000977,
    1.8144457340240479,
    1.8144457340240479,
    2.557889699935913,
    6.308801651000977,
    2.557889699935913,
    6.308801651000977,
    1.8144457340240479,
    1.8144457340240479,
    4.0,
    6.0,
    6.0,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    1.0681414604187012,
    1.0681414604187012,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    0.9072228670120239,
    1.0681414604187012,
    1.0681414604187012,
)

DEFAULT_JOINT_POS = (
    -0.31200000643730164,
    0.0,
    0.0,
    0.6690000295639038,
    -0.3630000054836273,
    0.0,
    -0.31200000643730164,
    0.0,
    0.0,
    0.6690000295639038,
    -0.3630000054836273,
    0.0,
    0.0,
    0.0,
    0.0,
    0.20000000298023224,
    0.20000000298023224,
    0.0,
    0.6000000238418579,
    0.0,
    0.0,
    0.0,
    0.20000000298023224,
    -0.20000000298023224,
    0.0,
    0.6000000238418579,
    0.0,
    0.0,
    0.0,
)

ACTION_SCALE = (
    0.5475465059280396,
    0.3506614565849304,
    0.5475465059280396,
    0.3506614565849304,
    0.4385773241519928,
    0.4385773241519928,
    0.5475465059280396,
    0.3506614565849304,
    0.5475465059280396,
    0.3506614565849304,
    0.4385773241519928,
    0.4385773241519928,
    0.2750000059604645,
    0.1785714328289032,
    0.1785714328289032,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.07450086623430252,
    0.07450086623430252,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.4385773241519928,
    0.07450086623430252,
    0.07450086623430252,
)


def _named(values: tuple[float, ...]) -> dict[str, float]:
    if len(values) != len(JOINT_NAMES):
        raise ValueError(f"Expected {len(JOINT_NAMES)} joint values, got {len(values)}")
    return dict(zip(JOINT_NAMES, values))


def policy_config(*, model_path: str = "motion.onnx") -> dict[str, Any]:
    """Return the public G1 deployment contract used by the EXACT adapter."""
    return {
        "model_path": model_path,
        "observation": {
            "history": {"history": {"_target_": "exact_md.BodyHistory"}},
            "valid": {"valid": {"_target_": "exact_md.ValidHistory"}},
            "goal": {"goal": {"_target_": "exact_md.MotionGoal"}},
        },
        "joint_names_simulation": list(JOINT_NAMES),
        "body_names_simulation": list(BODY_NAMES),
        "joint_kp": _named(KP),
        "joint_kd": _named(KD),
        "default_joint_pos": _named(DEFAULT_JOINT_POS),
        "policy_joint_names": list(JOINT_NAMES),
        "action_scale": list(ACTION_SCALE),
        "motion": {
            "future_steps": list(FUTURE_STEPS),
            "joint_names": list(JOINT_NAMES),
            "body_names": list(BODY_NAMES),
            "root_body_name": "pelvis",
            "anchor_body_name": "pelvis",
            "motion_backend": "npz",
            "motion_end_behavior": "hold",
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(
    *,
    source: Path,
    output: Path,
    display_name: str,
    organization: str,
    upstream_url: str,
    huggingface_url: str | None,
) -> dict[str, Any]:
    motion_path = output / "motion.onnx"
    return {
        "format": "exact_sim2real_package_v1",
        "policy": {
            "key": POLICY_KEY,
            "display_name": display_name,
            "organization": organization,
            "upstream_url": upstream_url,
            "huggingface_url": huggingface_url,
        },
        "runtime": {
            "inputs": ["history", "valid", "goal"],
            "outputs": ["action"],
            "history_shape": [1, 50, 93],
            "valid_shape": [1, 50],
            "goal_shape": [1, 670],
            "action_shape": [1, 29],
            "control_period_s": CONTROL_PERIOD_S,
            "future_steps": list(FUTURE_STEPS),
            "preview_lookahead_s": LOOKAHEAD_FRAMES * CONTROL_PERIOD_S,
        },
        "artifacts": {
            "policy_yaml": {
                "path": "policy.yaml",
                "sha256": _sha256(output / "policy.yaml"),
            },
            "motion_onnx": {
                "path": "motion.onnx",
                "sha256": _sha256(motion_path),
            },
            "motion_json": {
                "path": "motion.json",
                "sha256": _sha256(output / "motion.json"),
            },
            "adapter": {
                "path": "exact_md_adapter.py",
                "sha256": _sha256(output / "exact_md_adapter.py"),
            },
            "sitecustomize": {
                "path": "sitecustomize.py",
                "sha256": _sha256(output / "sitecustomize.py"),
            },
        },
        "source": {
            "filename": source.name,
            "sha256": _sha256(source),
        },
    }


def export_package(
    source: Path,
    output: Path,
    *,
    display_name: str = DISPLAY_NAME,
    organization: str = ORGANIZATION,
    upstream_url: str = UPSTREAM_URL,
    huggingface_url: str | None = None,
) -> dict[str, Any]:
    """Copy one ONNX endpoint and write a clean, relocatable package."""
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() != ".onnx":
        raise ValueError(f"Expected an ONNX file, got {source}")
    output.mkdir(parents=True, exist_ok=True)
    motion_path = output / "motion.onnx"
    shutil.copyfile(source, motion_path)
    shutil.copyfile(Path(__file__).with_name("exact_md_adapter.py"), output / "exact_md_adapter.py")
    shutil.copyfile(Path(__file__).with_name("sitecustomize.py"), output / "sitecustomize.py")
    (output / "policy.yaml").write_text(
        yaml.safe_dump(policy_config(), sort_keys=False, allow_unicode=False)
    )
    (output / "motion.json").write_text(
        json.dumps({"in_keys": ["history", "valid", "goal"], "out_keys": ["action"]}, indent=2)
        + "\n"
    )
    manifest = _metadata(
        source=source,
        output=output,
        display_name=display_name,
        organization=organization,
        upstream_url=upstream_url,
        huggingface_url=huggingface_url,
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True, help="source motion endpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--display-name", default=DISPLAY_NAME)
    parser.add_argument("--organization", default=ORGANIZATION)
    parser.add_argument("--upstream-url", default=UPSTREAM_URL)
    parser.add_argument("--huggingface-url")
    args = parser.parse_args(argv)
    manifest = export_package(
        args.onnx,
        args.output,
        display_name=args.display_name,
        organization=args.organization,
        upstream_url=args.upstream_url,
        huggingface_url=args.huggingface_url,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
