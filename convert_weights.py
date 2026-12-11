"""Prepare and checksum-verify EXACT TorchScript bundle artifacts for MotionChallenge."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (root / member.name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe tar member path: {member.name}")
        tf.extractall(root)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe zip member path: {info.filename}")
        zf.extractall(root)


def _find_bundle_root(path: Path) -> Path:
    if (path / "policy.ts").is_file() and (path / "manifest.json").is_file():
        return path
    candidates = [p.parent for p in path.rglob("policy.ts") if (p.parent / "manifest.json").is_file()]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Could not uniquely locate policy.ts + manifest.json under {path}")
    return candidates[0]


def convert(root, runtime, source, output, artifacts, device="cpu"):
    """MotionChallenge SDK conversion hook: verify weights and populate output cache."""
    del artifacts, device
    root_dir = Path(root)
    source_path = Path(source)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_sha = runtime.get("weights_sha256")
    if source_path.is_file():
        actual_sha = sha256_file(source_path)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Downloaded weights SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )
        if source_path.suffix == ".ts":
            shutil.copy2(source_path, output_dir / "policy.ts")
            policy_cfg = root_dir / runtime["inference_config"]
            shutil.copy2(policy_cfg, output_dir / "manifest.json")
            return output_dir
        stage_dir = output_dir / "_extract"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        if source_path.suffix == ".zip":
            _safe_extract_zip(source_path, stage_dir)
        else:
            _safe_extract_tar(source_path, stage_dir)
        bundle_dir = _find_bundle_root(stage_dir)
        shutil.copy2(bundle_dir / "policy.ts", output_dir / "policy.ts")
        shutil.copy2(bundle_dir / "manifest.json", output_dir / "manifest.json")
        shutil.rmtree(stage_dir)
        return output_dir

    if source_path.is_dir():
        bundle_dir = _find_bundle_root(source_path)
        ts_path = bundle_dir / "policy.ts"
        manifest_path = bundle_dir / "manifest.json"
        if expected_sha and sha256_file(ts_path) != expected_sha:
            # Also check if expected_sha matches a packaged archive receipt when weights_sha256 pins policy.ts.
            raise ValueError(
                f"Local policy.ts SHA-256 mismatch: expected {expected_sha}, got {sha256_file(ts_path)}"
            )
        shutil.copy2(ts_path, output_dir / "policy.ts")
        shutil.copy2(manifest_path, output_dir / "manifest.json")
        # Ensure manifest matches runtime inference config when present.
        cfg_path = root_dir / runtime.get("inference_config", "policy.json")
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text())
            manifest = json.loads(manifest_path.read_text())
            if cfg.get("endpoints") != manifest.get("endpoints") or cfg.get("model") != manifest.get("model"):
                raise ValueError("Bundle manifest.json diverges from pinned policy.json")
        return output_dir

    raise FileNotFoundError(f"Missing weights source: {source_path}")
