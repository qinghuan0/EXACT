"""Convert MotionDecode subset summaries to sim2real submission records.

The input is intentionally small and public-facing. It can be a mapping from
subset names to summaries, a ``{"subsets": ...}`` wrapper, or a list of records.
Each subset must provide progress, body position error, tracking return, and
optionally body orientation, wrist position, and wrist orientation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

POLICY_KEY = "exact"
DISPLAY_NAME = "exact"
ORGANIZATION = "UCAS"
UPSTREAM_URL = "https://github.com/qinghuan0/MotionChallenge-exact"
SUBSETS = ("locomotion", "manipulation", "ground", "dance")
LEADERBOARD_DATASETS = (*SUBSETS, "lafan", "phuma", "root90")
SUBSET_ALIASES = {
    "locomotion": "locomotion",
    "locomotion-80": "locomotion",
    "md_locomotion": "locomotion",
    "manipulation": "manipulation",
    "manipulation-48": "manipulation",
    "md_manipulation": "manipulation",
    "ground": "ground",
    "ground-60": "ground",
    "md_ground": "ground",
    "dance": "dance",
    "dance-40": "dance",
    "md_dance": "dance",
}
COUNTS = {"locomotion": 80, "manipulation": 48, "ground": 60, "dance": 40}
LOOKAHEAD_S = 46 * 0.02


def _number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    return float(value)


def _find(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _metric(summary: Mapping[str, Any], *keys: str) -> float | None:
    value = _find(summary, *keys)
    if isinstance(value, Mapping):
        value = _find(value, "mean", "value")
    if value is not None:
        return _number(value, name="/".join(keys))
    for wrapper in ("global", "summary"):
        nested = summary.get(wrapper)
        if isinstance(nested, Mapping):
            value = _find(nested, *keys)
            if isinstance(value, Mapping):
                value = _find(value, "mean", "value")
            if value is not None:
                return _number(value, name="/".join(keys))
    return None


def _unwrap_policy(summary: Mapping[str, Any], policy_key: str) -> Mapping[str, Any]:
    per_policy = summary.get("per_policy")
    if not isinstance(per_policy, Mapping):
        return summary
    if policy_key in per_policy and isinstance(per_policy[policy_key], Mapping):
        return per_policy[policy_key]
    if len(per_policy) == 1:
        only = next(iter(per_policy.values()))
        if isinstance(only, Mapping):
            return only
    raise ValueError(f"Cannot select policy {policy_key!r} from per_policy")


def _subset_mapping(raw: Any) -> dict[str, Mapping[str, Any]]:
    if isinstance(raw, list):
        records = raw
    elif isinstance(raw, Mapping):
        records = raw.get("subsets", raw)
    else:
        raise ValueError("MotionDecode input must be a JSON object or list")
    if isinstance(records, Mapping):
        result: dict[str, Mapping[str, Any]] = {}
        for key, value in records.items():
            if not isinstance(value, Mapping):
                continue
            canonical = SUBSET_ALIASES.get(str(key).lower())
            if canonical:
                result[canonical] = value
        return result
    if not isinstance(records, list):
        raise ValueError("subsets must be an object or list")
    result = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Each subset record must be an object")
        name = _find(record, "subset", "name", "dataset")
        if not isinstance(name, str) or name.lower() not in SUBSET_ALIASES:
            raise ValueError(f"Unknown subset record {name!r}")
        result[SUBSET_ALIASES[name.lower()]] = record
    return result


def _extract(raw: Mapping[str, Any], *, policy_key: str) -> dict[str, dict[str, float | None]]:
    subsets = _subset_mapping(raw)
    missing = [name for name in SUBSETS if name not in subsets]
    if missing:
        raise ValueError(f"Missing MotionDecode subsets: {', '.join(missing)}")
    result = {}
    for name in SUBSETS:
        summary = _unwrap_policy(subsets[name], policy_key)
        progress = _metric(summary, "progress_mean", "progress", "Prog")
        body_pos = _metric(
            summary,
            "mpjpe_mean",
            "mpjpe",
            "local_body_tracking_error_mean",
            "local_body_tracking_error",
            "bodyPos",
            "BodyPos",
        )
        tracking_return = _metric(
            summary,
            "normalized_tracking_return_mean",
            "normalized_tracking_return",
            "trackingReturn",
            "Ret",
        )
        if progress is None or body_pos is None or tracking_return is None:
            raise ValueError(f"{name} needs progress, body position, and tracking return")
        result[name] = {
            "progress": progress,
            "body_pos_mm": body_pos * 1000.0 if body_pos < 1.0 else body_pos,
            "body_ori_rad": _metric(
                summary,
                "local_body_orientation_error_mean",
                "local_body_orientation_error",
                "bodyOri",
            ),
            "wrist_pos_mm": (
                lambda value: value * 1000.0 if value is not None and value < 1.0 else value
            )(
                _metric(summary, "wrist_tracking_error_mean", "wrist_tracking_error", "wristPos")
            ),
            "wrist_ori_rad": _metric(
                summary, "wrist_orientation_error_mean", "wrist_orientation_error", "wristOri"
            ),
            "tracking_return": tracking_return,
        }
    return result


def leaderboard_entry(
    raw: Mapping[str, Any],
    *,
    policy_key: str = POLICY_KEY,
    display_name: str = DISPLAY_NAME,
    organization: str = ORGANIZATION,
    upstream_url: str = UPSTREAM_URL,
    huggingface_url: str | None = None,
    gpu_hours: float | None = None,
    gpu_hours_source_url: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    metrics = _extract(raw, policy_key=policy_key)
    weighted = {
        key: sum(COUNTS[name] * float(values[key]) for name, values in metrics.items()) / 228.0
        for key in ("progress", "body_pos_mm", "tracking_return")
    }
    def aligned(key: str) -> dict[str, float | None]:
        values = {
            subset: (
                None
                if metrics[subset][key] is None
                else float(metrics[subset][key])
                * (100.0 if key == "progress" else 1.0)
            )
            for subset in SUBSETS
        }
        return {dataset: values.get(dataset) for dataset in LEADERBOARD_DATASETS}
    entry = {
        "key": policy_key,
        "name": display_name,
        "url": upstream_url,
        "metrics": {
            "bodyPos": {"datasets": aligned("body_pos_mm")},
            "bodyOri": {"datasets": aligned("body_ori_rad")},
            "globalRoot": {"datasets": {dataset: None for dataset in LEADERBOARD_DATASETS}},
            "gpuHours": {
                "mean": gpu_hours,
                "sourceUrl": gpu_hours_source_url,
            },
            "wristPos": {"datasets": aligned("wrist_pos_mm")},
            "wristOri": {"datasets": aligned("wrist_ori_rad")},
            "trackingReturn": {"datasets": aligned("tracking_return")},
            "progress": {"datasets": aligned("progress")},
        },
    }
    gpu = {
        "display_name": display_name,
        "value_gpu_hours": gpu_hours,
        "status": "reported" if gpu_hours is not None else "not_reported",
        "confidence": "user_supplied" if gpu_hours is not None else "unknown",
        "policy_family_match": "exact inference release",
        "authoritative_sources": (
            [{"kind": "user_supplied", "url": gpu_hours_source_url, "fact": "GPU-hours supplied for this release."}]
            if gpu_hours is not None
            else []
        ),
        "derivation": "user-supplied compute or evaluation record" if gpu_hours is not None else None,
        "notes": "Inference package metadata contains no private paths.",
    }
    readme = {
        "policy": display_name,
        "lookahead_latency_s": LOOKAHEAD_S,
        "markdown": f"| Motion-lookahead latency | {LOOKAHEAD_S:.2f} s |",
    }
    return entry, gpu, {
        **readme,
        "organization": organization,
        "huggingface_url": huggingface_url,
        "seed": 0,
        "initial_pause_s": 0.0,
        "clip_count": 228,
        "weighted_progress_percent": weighted["progress"] * 100.0,
        "weighted_body_pos_mm": weighted["body_pos_mm"],
        "weighted_tracking_return": weighted["tracking_return"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--policy-key", default=POLICY_KEY)
    parser.add_argument("--display-name", default=DISPLAY_NAME)
    parser.add_argument("--organization", default=ORGANIZATION)
    parser.add_argument("--upstream-url", default=UPSTREAM_URL)
    parser.add_argument("--huggingface-url")
    parser.add_argument("--gpu-hours", type=float)
    parser.add_argument("--gpu-hours-source-url")
    args = parser.parse_args(argv)
    raw = json.loads(args.input.read_text())
    entry, gpu, readme = leaderboard_entry(
        raw,
        policy_key=args.policy_key,
        display_name=args.display_name,
        organization=args.organization,
        upstream_url=args.upstream_url,
        huggingface_url=args.huggingface_url,
        gpu_hours=args.gpu_hours,
        gpu_hours_source_url=args.gpu_hours_source_url,
    )
    payload = {
        "leaderboard_entry": entry,
        "gpu_hours_entry": gpu,
        "readme_latency_entry": readme,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
