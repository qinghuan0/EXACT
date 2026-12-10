"""Export a standalone MotionChallenge-compatible submission repository."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

DEFAULT_CORE_URL = "https://github.com/MotionChallenge-Project/MotionChallenge-Core.git"
DEFAULT_CORE_COMMIT = "83be9235ce9c7e407dc4c6c300a1067b40fa1525"
_KIT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> str:
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return sha256_file(path)


def package_bundle_archive(archive_path: Path, bundle_dir: Path) -> Path:
    """Create a deterministic tar.gz bundle containing manifest.json and policy.ts."""
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    files = [("bundle/manifest.json", bundle_dir / "manifest.json"), ("bundle/policy.ts", bundle_dir / "policy.ts")]
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                for arcname, src in files:
                    info = tf.gettarinfo(src, arcname=arcname)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    with src.open("rb") as handle:
                        tf.addfile(info, handle)
    return archive_path


def build_standalone_repo(
    output_dir: Path,
    bundle_dir: Path,
    *,
    display_name: str = "exact",
    version: str = "v1.0.0",
    organization: str = "UCAS",
    upstream_url: str = "https://github.com/qinghuan0/EXACT",
    project_url: str = "https://github.com/qinghuan0/EXACT",
    adapter_repo_url: str = "https://github.com/qinghuan0/MotionChallenge-exact",
    weights_url: str | None = None,
    checkpoint_path: Path | None = None,
    package_archive: bool = False,
    training_overlap: tuple[str, ...] = ("LAFAN1", "BONES-SEED"),
    core_commit: str = DEFAULT_CORE_COMMIT,
    submission_url: str = "TBD",
    init_git: bool = False,
    clone_submodule: bool = False,
) -> Path:
    if checkpoint_path is not None and package_archive:
        raise ValueError("checkpoint_path and package_archive cannot both be set")
    output_dir = Path(output_dir)
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    policy_ts_path = bundle_dir / "policy.ts"
    if not manifest_path.is_file() or not policy_ts_path.is_file():
        raise FileNotFoundError(f"Expected manifest.json and policy.ts in {bundle_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation").mkdir(parents=True, exist_ok=True)

    for filename in (
        "tensor_adapter.py",
        "convert_weights.py",
        "verify_sources.py",
        "evaluate.py",
        "validate_inference.py",
    ):
        shutil.copy2(_KIT_DIR / filename, output_dir / filename)

    repo_root = _KIT_DIR.parent.parent
    for doc_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        src_doc = repo_root / doc_name
        if src_doc.is_file():
            shutil.copy2(src_doc, output_dir / doc_name)

    shutil.copy2(manifest_path, output_dir / "policy.json")
    manifest = json.loads(manifest_path.read_text())

    timing = manifest["timing"]
    period = float(timing["physics_period_s"]) * int(timing["substeps"])
    motion_ep = manifest["endpoints"]["motion"]
    offsets = (
        [int(step) - 1 for step in motion_ep["preview_offsets"]]
        if "preview_offsets" in motion_ep
        else list(range(0, 50, 5))
    )
    reference_offsets_s = [round((step + 1) * period, 6) for step in offsets]

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        weights_name = checkpoint_path.name
        weights_sha256 = sha256_file(checkpoint_path)
    elif package_archive:
        archive_path = package_bundle_archive(output_dir / f"{display_name}-{version}-bundle.tar.gz", bundle_dir)
        weights_name = archive_path.name
        weights_sha256 = sha256_file(archive_path)
    else:
        weights_name = "policy.ts"
        weights_sha256 = sha256_file(policy_ts_path)
    if weights_url is None:
        default_file = (
            weights_name
            if weights_name.startswith(f"{display_name}-{version}-")
            else f"{display_name}-{version}-{weights_name}"
        )
        weights_url = f"https://huggingface.co/UCAS-EXACT/exact/resolve/main/motionchallenge/{default_file}"
    policy_json_sha = sha256_file(output_dir / "policy.json")

    checkpoint_origin = {
        "model": display_name,
        "version": version,
        "organization": organization,
        "upstream": upstream_url,
        "source_commit": manifest.get("source", {}).get("git_commit", "unknown"),
        "source_step": manifest.get("source", {}).get("step"),
        "source_variant": manifest.get("source", {}).get("variant"),
        "weights_url": weights_url,
        "weights_sha256": weights_sha256,
        "bundle_policy_ts_sha256": sha256_file(policy_ts_path),
    }
    origin_sha = _write_json(output_dir / "validation" / "checkpoint-origin.json", checkpoint_origin)

    evidence = [
        {"path": "validate_inference.py", "sha256": sha256_file(output_dir / "validate_inference.py")},
        {"path": "validation/checkpoint-origin.json", "sha256": origin_sha},
    ]
    for existing in ("parity.json", "full-batch-4096.json"):
        src_ev = _KIT_DIR / "validation" / existing
        if src_ev.is_file():
            dst_ev = output_dir / "validation" / existing
            shutil.copy2(src_ev, dst_ev)
            evidence.append({"path": f"validation/{existing}", "sha256": sha256_file(dst_ev)})

    admission = {
        "status": "inference_verified",
        "state_access": "proprioceptive-no-position-no-linear-velocity-v1",
        "checkpoint_sha256": weights_sha256,
        "actual_global_position": False,
        "actual_linear_velocity": False,
        "external_velocity_estimator": False,
        "observation_sources": [
            "joint_position",
            "joint_velocity",
            "root_orientation",
            "root_angular_velocity",
            "previous_actions",
            "root_joint_motion_reference",
        ],
        "notes": (
            "Inputs obey proprioceptive-no-position-no-linear-velocity-v1 with zero "
            "global position, zero actual linear velocity, and zero external velocity estimator. "
            "An internal subnetwork processes causal body-93 proprioceptive history only."
        ),
        "evidence": evidence,
    }
    admission_sha = _write_json(output_dir / "admission.mjwarp.json", admission)

    runtime = {
        "id": f"{display_name}-{version}",
        "history": int(manifest["input"]["history"][0]),
        "state_access": "proprioceptive-no-position-no-linear-velocity-v1",
        "control_period_s": period,
        "reference_offsets_s": reference_offsets_s,
        "tensor_entrypoint": "tensor_adapter:ExactMotionPolicy",
        "tensor_conversion": "convert_weights:convert",
        "weights": weights_name,
        "weights_sha256": weights_sha256,
        "weights_url": weights_url,
        "inference_config": "policy.json",
        "inference_config_sha256": policy_json_sha,
        "observation_contract": {"admission_sha256": admission_sha},
        "tensor_assets_sha256": {
            "tensor_adapter.py": sha256_file(output_dir / "tensor_adapter.py"),
            "convert_weights.py": sha256_file(output_dir / "convert_weights.py"),
        },
    }
    runtime_sha = _write_json(output_dir / "runtime.mjwarp.json", runtime)

    provenance = {
        "model": display_name,
        "organization": organization,
        "upstream": upstream_url,
        "source_commit": manifest.get("source", {}).get("git_commit", "unknown"),
        "checkpoint_sha256": weights_sha256,
        "checkpoint_origin": "validation/checkpoint-origin.json",
        "benchmark_core_commit": core_commit,
        "source_manifest": "native-sources.json",
        "source_distribution": "Standalone PyTorch tensor adapter for MotionChallenge",
        "training_data_overlap": list(training_overlap),
        "submission": submission_url,
    }
    _write_json(output_dir / "provenance.json", provenance)

    model_card = {
        "organization": organization,
        "organization_source": upstream_url,
        "version": version,
        "version_kind": "author checkpoint",
        "family": display_name,
        "display_name": display_name,
        "controller_type": {
            "id": "dense",
            "label": "Dense",
            "description": (
                f"50 Hz causal proprioceptive history policy ({manifest['model']['hidden']}, "
                f"{manifest['model'].get('activation', 'gelu')}) with multiscale motion preview."
            ),
            "source": f"{upstream_url}/blob/main/exact/policy/actor.py",
        },
        "project_url": project_url,
        "adapter_repository": adapter_repo_url,
        "author_source": upstream_url,
        "description": (
            f"{display_name} ({organization}) 50 Hz whole-body motion tracking policy for Unitree G1."
        ),
        "training_data": {
            "description": (
                "Training corpus overlaps with " + ", ".join(training_overlap) + "."
                if training_overlap
                else "No disclosed benchmark training overlap."
            ),
            "source": f"{upstream_url}/blob/main/README.md",
        },
        "submission_url": submission_url,
    }
    _write_json(output_dir / "model.json", model_card)

    native_sources = {
        "files": {
            "tensor_adapter.py": sha256_file(output_dir / "tensor_adapter.py"),
            "convert_weights.py": sha256_file(output_dir / "convert_weights.py"),
            "validate_inference.py": sha256_file(output_dir / "validate_inference.py"),
            "policy.json": policy_json_sha,
            "admission.mjwarp.json": admission_sha,
            "runtime.mjwarp.json": runtime_sha,
        }
    }
    _write_json(output_dir / "native-sources.json", native_sources)

    (output_dir / "pyproject.toml").write_text(
        f"""[project]
name = "motionchallenge-{display_name}"
version = "0.1.0"
description = "MotionChallenge adapter for {display_name} ({organization})"
requires-python = ">=3.12,<3.14"
dependencies = ["motion-challenge"]

[tool.uv.sources]
motion-challenge = {{ path = "MotionChallenge-Core", editable = true }}
"""
    )

    (output_dir / ".gitmodules").write_text(
        f"""[submodule "MotionChallenge-Core"]
\tpath = MotionChallenge-Core
\turl = {DEFAULT_CORE_URL}
"""
    )

    (output_dir / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n*.pt\n*.ts\n*.tar.gz\nresults/\ncache/\n.venv/\n"
    )

    (output_dir / "README.md").write_text(
        f"""# MotionChallenge-{display_name}

Official MotionChallenge adapter for **{display_name}** (**{organization}**).

- Inference Repository: <{upstream_url}>
- Pinned `MotionChallenge-Core`: `{core_commit}`

## Evaluate

```bash
git clone --recurse-submodules {adapter_repo_url}
cd MotionChallenge-{display_name}
uv sync
uv run python evaluate.py --dataset lafan --data /path/to/lafan --output results/lafan
uv run python evaluate.py --dataset seed --data /path/to/seed/g1.tar.gz --output results/seed
```

## Verify & Reproduce

```bash
uv run motionchallenge-verify results/lafan/result.json --jobs 8
uv run motionchallenge-reproduce results/lafan results/lafan-repeat --output reproduction.json
```
"""
    )

    if init_git:
        subprocess.run(["git", "-C", str(output_dir), "init", "-b", "main"], check=True)
        if clone_submodule:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(output_dir),
                    "submodule",
                    "add",
                    DEFAULT_CORE_URL,
                    "MotionChallenge-Core",
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(output_dir),
                    "-C",
                    "MotionChallenge-Core",
                    "checkout",
                    core_commit,
                ],
                check=True,
            )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone MotionChallenge submission repo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--display-name", default="exact")
    parser.add_argument("--version", default="v1.0.0")
    parser.add_argument("--organization", default="UCAS")
    parser.add_argument("--upstream", default="https://github.com/qinghuan0/EXACT")
    parser.add_argument("--project-url", default="https://github.com/qinghuan0/EXACT")
    parser.add_argument("--adapter-repo-url", default="https://github.com/qinghuan0/MotionChallenge-exact")
    parser.add_argument("--weights-url", default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--package-archive", action="store_true")
    parser.add_argument("--training-overlap", default="LAFAN1,BONES-SEED")
    parser.add_argument("--core-commit", default=DEFAULT_CORE_COMMIT)
    parser.add_argument("--submission-url", default="TBD")
    parser.add_argument("--init-git", action="store_true")
    parser.add_argument("--clone-submodule", action="store_true")
    args = parser.parse_args(argv)

    overlap = tuple(item.strip() for item in args.training_overlap.split(",") if item.strip())
    build_standalone_repo(
        args.output,
        args.bundle_dir,
        display_name=args.display_name,
        version=args.version,
        organization=args.organization,
        upstream_url=args.upstream,
        project_url=args.project_url,
        adapter_repo_url=args.adapter_repo_url,
        weights_url=args.weights_url,
        checkpoint_path=args.checkpoint_path,
        package_archive=args.package_archive,
        training_overlap=overlap,
        core_commit=args.core_commit,
        submission_url=args.submission_url,
        init_git=args.init_git,
        clone_submodule=args.clone_submodule,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
