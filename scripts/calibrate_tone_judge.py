#!/usr/bin/env python3
"""Compare paired human and LLM tone ratings from a JSONL calibration file.

Each line must contain `human` (HumanToneRating fields) and `judge` (ToneJudgment fields).
This reports descriptive agreement only; it does not establish evaluator validity.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from emi_agent.evaluation.judge import HumanToneRating, ToneJudgment

DIMENSIONS = (
    "respect",
    "empathy",
    "concision",
    "natural_spoken_style",
    "language_fit",
    "responsiveness",
    "clarity",
)


def weighted_kappa(pairs: list[tuple[int, int]], maximum: int = 5) -> float | None:
    if not pairs:
        return None
    observed: Counter[tuple[int, int]] = Counter(pairs)
    human: Counter[int] = Counter(left for left, _ in pairs)
    judge: Counter[int] = Counter(right for _, right in pairs)
    total = len(pairs)
    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for left in range(1, maximum + 1):
        for right in range(1, maximum + 1):
            weight = ((left - right) / (maximum - 1)) ** 2
            observed_disagreement += weight * observed[(left, right)] / total
            expected_disagreement += weight * human[left] * judge[right] / (total * total)
    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else None
    return round(1 - observed_disagreement / expected_disagreement, 4)


def load_pairs(path: Path) -> tuple[dict[str, list[tuple[int, int]]], int, int]:
    pairs = {name: [] for name in DIMENSIONS}
    eligible = 0
    abstentions = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item: dict[str, Any] = json.loads(line)
            human = HumanToneRating.model_validate(item["human"])
            judge_payload = {k: v for k, v in item["judge"].items() if k != "status"}
            if item["judge"].get("status") not in (None, "scored"):
                raise ValueError("judge row is unscored")
            judge = ToneJudgment.model_validate(judge_payload)
        except Exception as exc:
            raise ValueError(f"invalid calibration row at line {line_number}: {exc}") from exc
        if (human.call_id, human.case_id, human.language) != (
            item.get("call_id"),
            item.get("case_id"),
            item.get("language"),
        ):
            raise ValueError(f"human/judge identity mismatch at line {line_number}")
        eligible += 1
        if judge.abstain:
            abstentions += 1
            continue
        for name in DIMENSIONS:
            pairs[name].append((getattr(human, name), getattr(judge, name).score))
    return pairs, eligible, abstentions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path, help="JSONL containing paired human and judge rows")
    args = parser.parse_args()
    pairs, eligible, abstentions = load_pairs(args.ratings)
    report = {
        "n_human_rated": eligible,
        "n_judge_abstained": abstentions,
        "judge_coverage": (eligible - abstentions) / eligible if eligible else None,
        "agreement_type": "quadratic_weighted_cohen_kappa_descriptive",
        "dimensions": {
            name: {
                "n": len(values),
                "weighted_kappa": weighted_kappa(values),
                "exact_agreement": round(
                    sum(left == right for left, right in values) / len(values), 4
                )
                if values
                else None,
                "mean_absolute_score_difference": round(
                    sum(abs(left - right) for left, right in values) / len(values), 3
                )
                if values
                else None,
            }
            for name, values in pairs.items()
        },
        "limitations": "Small calibration samples are descriptive and do not prove judge validity.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
