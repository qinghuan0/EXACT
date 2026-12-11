import json
from pathlib import Path

import pytest

from benchmarks.humantracker.format_readme_table import markdown_row
from benchmarks.humantracker.run_humantracker import (
    EXPECTED_COUNTS,
    evaluation_command,
    validate_test_split,
)
from benchmarks.sim2real import sitecustomize
from benchmarks.sim2real.export_sim2real_package import (
    FUTURE_STEPS,
    export_package,
)
from benchmarks.sim2real.generate_leaderboard_entry import leaderboard_entry


def _motiondecode_fixture():
    values = {
        "Locomotion-80": (0.95, 0.03, 1.8),
        "Manipulation-48": (0.90, 0.04, 1.7),
        "Ground-60": (0.80, 0.08, 1.4),
        "Dance-40": (0.85, 0.05, 1.5),
    }
    return {
        name: {
            "global": {
                "count": count,
                "progress": {"mean": progress},
                "local_body_tracking_error": {"mean": body},
                "local_body_orientation_error": {"mean": 0.1},
                "wrist_tracking_error": {"mean": body + 0.005},
                "wrist_orientation_error": {"mean": 0.2},
                "normalized_tracking_return": {"mean": ret},
            }
        }
        for name, (progress, body, ret), count in zip(
            values, values.values(), (80, 48, 60, 40)
        )
    }


def test_export_package_is_relocatable_and_hashed(tmp_path: Path):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"onnx-fixture")
    output = tmp_path / "package"
    manifest = export_package(source, output)

    assert (output / "motion.onnx").read_bytes() == source.read_bytes()
    assert (output / "policy.yaml").is_file()
    assert (output / "exact_md_adapter.py").is_file()
    assert (output / "sitecustomize.py").is_file()
    assert manifest["policy"]["key"] == "exact"
    assert manifest["policy"]["organization"] == "UCAS"
    assert manifest["policy"]["upstream_url"] == "https://github.com/qinghuan0/MotionChallenge-exact"
    assert manifest["runtime"]["preview_lookahead_s"] == 0.92
    assert manifest["runtime"]["future_steps"] == list(FUTURE_STEPS)
    assert manifest["artifacts"]["motion_onnx"]["sha256"]
    assert manifest["artifacts"]["adapter"]["sha256"]
    assert manifest["artifacts"]["sitecustomize"]["sha256"]
    assert str(tmp_path) not in (output / "manifest.json").read_text()


def test_leaderboard_entry_uses_exact_upstream_schema():
    entry, gpu, readme = leaderboard_entry(_motiondecode_fixture(), gpu_hours=12.5)

    assert set(entry) == {"key", "name", "url", "metrics"}
    assert entry["key"] == "exact"
    assert entry["metrics"]["progress"]["datasets"]["locomotion"] == 95.0
    assert entry["metrics"]["bodyPos"]["datasets"]["ground"] == 80.0
    assert entry["metrics"]["gpuHours"]["mean"] == 12.5
    assert gpu["status"] == "reported"
    assert readme["lookahead_latency_s"] == 0.92
    assert readme["organization"] == "UCAS"


def test_humantracker_table_row_has_sixteen_metric_cells():
    raw = {
        "category_summaries": [
            {
                "category": category,
                "success_rate": 0.92,
                "MPJPE": 0.0400,
                "score": 0.512,
                "joint_jerk_mean": 180.0,
            }
            for category in ("Daily", "Highly Dynamic", "Interaction", "Ground")
        ]
    }
    row = markdown_row(raw)
    assert row.startswith("| exact |")
    assert len(row.strip("|").split("|")) == 17
    assert "92.0" in row
    assert "51.20" in row


def test_humantracker_split_and_command(tmp_path: Path):
    records = []
    for category, count in EXPECTED_COUNTS.items():
        records.extend({"category": category} for _ in range(count))
    test_json = tmp_path / "test.json"
    test_json.write_text(json.dumps(records))
    assert validate_test_split(test_json) == EXPECTED_COUNTS

    command = evaluation_command(
        humantracker_root=tmp_path,
        dataset_root=tmp_path / "motions",
        test_json=test_json,
        policy_package=tmp_path / "exact",
        output_json=tmp_path / "result.json",
    )
    assert command[command.index("--termination-metric") + 1] == "whole_body"
    assert "benchmarks.humantracker.run_humantracker" in command
    assert command[command.index("--workers") + 1] == "20"


def test_humantracker_split_rejects_wrong_counts(tmp_path: Path):
    test_json = tmp_path / "test.json"
    test_json.write_text(json.dumps([{"category": "Daily"}]))
    with pytest.raises(ValueError, match="Expected HumanTracker test split"):
        validate_test_split(test_json)


def test_sitecustomize_ignores_helper_python_processes(monkeypatch):
    monkeypatch.setenv("SIM2REAL_EXACT_ADAPTER", "1")
    monkeypatch.setattr("sys.argv", ["-c"])
    assert not sitecustomize._should_load_adapter()

    monkeypatch.setattr("sys.argv", ["-m", "--headless"])
    assert sitecustomize._should_load_adapter()
