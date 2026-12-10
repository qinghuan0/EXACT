"""Automated audit ensuring no training code or private infra paths leak into EXACT."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = [
    re.compile(r"\bworld_model\b", re.IGNORECASE),
    re.compile(r"\bGenCoordWorld\b"),
    re.compile(r"\bbptt\b", re.IGNORECASE),
    re.compile(r"\bppo\b", re.IGNORECASE),
    re.compile(r"\bcurriculum\b", re.IGNORECASE),
    re.compile(r"\bcounterfactual\b", re.IGNORECASE),
    re.compile(r"\breplay_buffer\b", re.IGNORECASE),
    re.compile(r"\blpai\b", re.IGNORECASE),
    re.compile(r"\blixiang\b", re.IGNORECASE),
    re.compile(r"nexus-train", re.IGNORECASE),
    re.compile(r"HiLAC-storage", re.IGNORECASE),
    re.compile(r"/mnt/volumes"),
    re.compile(r"chenshengqian", re.IGNORECASE),
    re.compile(r"torch\.distributed"),
    re.compile(r"\ball_reduce\b"),
    re.compile(r"\bcritic_lr\b"),
    re.compile(r"\btraining_loop\b"),
    re.compile(r"hilac[/\\.]training"),
    re.compile(r"hilac[/\\.]core"),
    re.compile(r"hilac[/\\.]policy"),
    re.compile(r"hilac[/\\.]runtime"),
    re.compile(r"hilac[/\\.]simulation"),
    re.compile(r"hilac[/\\.]world_model"),
    re.compile(r"hilac/config/recipes"),
]

# Narrow compatibility allowlist:
# - bundle/reference/schema compatibility format identifiers embedded in exported PolicyBundles
# - optional cross-repo parity test in tests/test_inference_parity.py
ALLOWLIST_FRAGMENTS = (
    "hilac_policy_bundle_v13",
    "hilac_release_v11",
    "hilac_gencoord_vel_goal_v",
    "hilac_gencoord_vel_goal_v3",
    "hilac.causal_root_wrench6_velocity3_joint_torque29.v1",
)

CROSS_REPO_PARITY_ALLOWLIST = {
    "tests/test_inference_parity.py": (
        "hilac.policy.actor",
        "hilac.runtime.bundle",
        "hilac.runtime.control",
        "hilac.runtime.export",
        "hilac.policy",
        "hilac.core.robot",
        "hilac.world_model.estimator",
    )
}


def _iter_repo_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "dist", "build"}
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(part in skip_dirs for part in path.relative_to(REPO_ROOT).parts):
            continue
        if rel == "tests/test_no_private_or_training_leaks.py":
            continue
        yield rel, path


def test_no_private_or_training_leaks():
    findings: list[str] = []
    for rel, path in _iter_repo_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            masked = line
            for frag in ALLOWLIST_FRAGMENTS:
                masked = masked.replace(frag, "<COMPAT_ID>")
            for frag in CROSS_REPO_PARITY_ALLOWLIST.get(rel, ()):
                masked = masked.replace(frag, "<CROSS_REPO_TEST>")
            for pat in FORBIDDEN_PATTERNS:
                if pat.search(masked):
                    findings.append(f"{rel}:{lineno}: matched {pat.pattern!r} in {line.strip()!r}")
    assert not findings, "Leakage audit found forbidden references:\n" + "\n".join(findings)
