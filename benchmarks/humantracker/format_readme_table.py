"""Format one HumanTracker JSON result as the 16-metric README row."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

CATEGORIES = ("Daily", "Highly Dynamic", "Interaction", "Ground")
CATEGORY_ALIASES = {
    "daily": "Daily",
    "highlydynamic": "Highly Dynamic",
    "highly dynamic": "Highly Dynamic",
    "interaction": "Interaction",
    "ground": "Ground",
}


def _summary_rows(raw: Any) -> dict[str, Mapping[str, Any]]:
    if isinstance(raw, Mapping):
        summaries = raw.get("category_summaries")
        if isinstance(summaries, list):
            return {
                CATEGORY_ALIASES.get(str(row["category"]).lower(), str(row["category"])): row
                for row in summaries
                if isinstance(row, Mapping) and "category" in row
            }
        if isinstance(summaries, Mapping):
            return {
                CATEGORY_ALIASES.get(str(key).lower(), str(key)): value
                for key, value in summaries.items()
                if isinstance(value, Mapping)
            }
    raise ValueError("Evaluation JSON needs category_summaries")


def _value(row: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        if key in row:
            value = row[key]
            if isinstance(value, Mapping):
                value = value.get("mean", value.get("value"))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    raise ValueError(f"Missing metric {keys!r}")


def _percent(value: float) -> float:
    return value * 100.0 if value <= 1.0 else value


def _score(value: float) -> float:
    return value * 100.0 if value <= 1.0 else value


def markdown_row(raw: Any, *, method: str = "exact") -> str:
    rows = _summary_rows(raw)
    missing = [category for category in CATEGORIES if category not in rows]
    if missing:
        raise ValueError(f"Missing categories: {', '.join(missing)}")
    cells = [method]
    for category in CATEGORIES:
        row = rows[category]
        cells.extend(
            (
                f"{_percent(_value(row, 'success_rate', 'Succ')):.1f}",
                f"{_value(row, 'MPJPE', 'mpjpe'):.4f}",
                f"{_score(_value(row, 'score', 'HumanScore', 'humanscore')):.2f}",
                f"{_value(row, 'joint_jerk_mean', 'Jerk', 'joint_jerk'):.1f}",
            )
        )
    return "| " + " | ".join(cells) + " |"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--method", default="exact")
    args = parser.parse_args(argv)
    print(markdown_row(json.loads(args.input.read_text()), method=args.method))


if __name__ == "__main__":
    main()
