"""Automated audit ensuring no training code, internal codenames, or private paths leak."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = [
    re.compile(r"\bworld_model\b", re.IGNORECASE),
    re.compile(r"\btraining_loop\b", re.IGNORECASE),
    re.compile(r"\breplay_buffer\b", re.IGNORECASE),
    re.compile(r"\btorch\.distributed\b", re.IGNORECASE),
    re.compile(r"\bcritic_lr\b", re.IGNORECASE),
    re.compile(r"\ball_reduce\b"),
    re.compile(r"\bhilac\b", re.IGNORECASE),
    re.compile(r"/" + "mnt/volumes"),
    re.compile(r"/" + "lpai/"),
    re.compile(r"/" + "Users/"),
]


def _iter_repo_files():
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "dist", "build"}
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if any(part in skip_dirs for part in path.relative_to(REPO_ROOT).parts):
            continue
        if rel == "tests/test_no_leaks.py":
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
            for pat in FORBIDDEN_PATTERNS:
                if pat.search(line):
                    findings.append(f"{rel}:{lineno}: matched {pat.pattern!r} in {line.strip()!r}")
    assert not findings, "Leakage audit found forbidden references:\n" + "\n".join(findings)
