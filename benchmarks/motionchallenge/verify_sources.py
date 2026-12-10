"""Verify pinned adapter and configuration SHA-256 digests before evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path) -> None:
    root = Path(root)
    runtime_path = root / "runtime.mjwarp.json"
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text())
        cfg_name = runtime.get("inference_config", "policy.json")
        cfg_sha = runtime.get("inference_config_sha256")
        if cfg_sha and _sha256_file(root / cfg_name) != cfg_sha:
            raise ValueError(f"Inference config digest mismatch for {cfg_name}")
        adm_sha = runtime.get("observation_contract", {}).get("admission_sha256")
        if adm_sha and _sha256_file(root / "admission.mjwarp.json") != adm_sha:
            raise ValueError("Admission digest mismatch for admission.mjwarp.json")
        for rel_path, expected in runtime.get("tensor_assets_sha256", {}).items():
            target = root / rel_path
            if not target.is_file() or _sha256_file(target) != expected:
                raise ValueError(f"Pinned tensor asset digest mismatch for {rel_path}")

    sources_path = root / "native-sources.json"
    if sources_path.is_file():
        manifest = json.loads(sources_path.read_text())
        for rel_path, expected in manifest.get("files", {}).items():
            target = root / rel_path
            if not target.is_file() or _sha256_file(target) != expected:
                raise ValueError(f"Pinned source digest mismatch for {rel_path}")
