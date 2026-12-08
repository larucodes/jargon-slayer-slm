"""Evaluate base vs. LoRA predictions on the unseen Hinglish textile test set.

Computes:
- Exact Match (%) = 100 * fully correct JSON records / N
- JSON Validity Rate (%) and Exact Key-Set Rate (%)
- Per-field accuracy (%) for: item, quantity, unit, color, intent
- Detailed error diffs between outputs/base and outputs/lora

Usage:
  python scripts/evaluate.py --base outputs/base/predictions.jsonl --lora outputs/lora/predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_KEYS = ("item", "quantity", "unit", "color", "intent")
SCHEMA_KEY_SET = set(SCHEMA_KEYS)
ALLOWED_UNITS = {"m", "kg", "rolls", "than", "pcs"}
ALLOWED_INTENTS = {"price_check", "order", "availability", "other"}


@dataclass
class RecordEval:
    record_id: str
    input_text: str
    gold: dict[str, Any]
    raw_output: str
    valid_json: bool
    exact_keys: bool
    exact_match: bool
    parsed: dict[str, Any] | None
    field_correct: dict[str, bool]
    errors: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate structured JSON extraction outputs (base vs LoRA)."
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("outputs/base/predictions.jsonl"),
        help="Base model predictions JSONL path.",
    )
    parser.add_argument(
        "--lora",
        type=Path,
        default=Path("outputs/lora/predictions.jsonl"),
        help="LoRA model predictions JSONL path.",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("data/test_20.jsonl"),
        help="Gold test JSONL path (used if prediction rows omit 'target').",
    )
    parser.add_argument(
        "--report_dir",
        type=Path,
        default=Path("report"),
        help="Directory to write eval_summary.json and eval_report.md.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
    return rows


def _normalize_str(val: str) -> str:
    return " ".join(val.strip().lower().split())


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_field(field: str, pred_val: Any, gold_val: Any) -> tuple[bool, str | None]:
    if field == "quantity":
        if gold_val is None:
            if pred_val is None:
                return True, None
            return False, f"quantity: expected null, got {pred_val!r}"
        if not _is_number(pred_val):
            return False, f"quantity: expected int/float {gold_val!r}, got {type(pred_val).__name__} ({pred_val!r})"
        if float(pred_val) != float(gold_val):
            return False, f"quantity: expected {gold_val!r}, got {pred_val!r}"
        return True, None

    # String-or-null fields: item, unit, color, intent
    if gold_val is None:
        if pred_val is None:
            return True, None
        return False, f"{field}: expected null, got {pred_val!r}"

    if not isinstance(pred_val, str):
        return False, f"{field}: expected string {gold_val!r}, got {type(pred_val).__name__} ({pred_val!r})"

    norm_pred = _normalize_str(pred_val)
    norm_gold = _normalize_str(str(gold_val))
    if not norm_pred:
        return False, f"{field}: expected {norm_gold!r}, got empty string"

    if field == "unit" and norm_pred not in ALLOWED_UNITS:
        return False, f"unit: invalid value {norm_pred!r} (expected {norm_gold!r})"
    if field == "intent" and norm_pred not in ALLOWED_INTENTS:
        return False, f"intent: invalid value {norm_pred!r} (expected {norm_gold!r})"

    if norm_pred != norm_gold:
        return False, f"{field}: expected {norm_gold!r}, got {norm_pred!r}"
    return True, None


def evaluate_record(
    record_id: str,
    input_text: str,
    gold: dict[str, Any],
    raw_output: str,
) -> RecordEval:
    field_correct = {k: False for k in SCHEMA_KEYS}
    errors: list[str] = []

    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError) as exc:
        return RecordEval(
            record_id=record_id,
            input_text=input_text,
            gold=gold,
            raw_output=raw_output,
            valid_json=False,
            exact_keys=False,
            exact_match=False,
            parsed=None,
            field_correct=field_correct,
            errors=[f"invalid_json: {exc}"],
        )

    if not isinstance(parsed, dict):
        return RecordEval(
            record_id=record_id,
            input_text=input_text,
            gold=gold,
            raw_output=raw_output,
            valid_json=False,
            exact_keys=False,
            exact_match=False,
            parsed=None,
            field_correct=field_correct,
            errors=[f"expected JSON object, got {type(parsed).__name__}"],
        )

    pred_keys = set(parsed.keys())
    exact_keys = pred_keys == SCHEMA_KEY_SET
    missing_keys = sorted(SCHEMA_KEY_SET - pred_keys)
    extra_keys = sorted(pred_keys - SCHEMA_KEY_SET)
    if missing_keys:
        errors.append(f"missing_keys: {missing_keys}")
    if extra_keys:
        errors.append(f"extra_keys: {extra_keys}")

    for field in SCHEMA_KEYS:
        if field not in parsed:
            field_correct[field] = False
            continue
        ok, err = _check_field(field, parsed[field], gold.get(field))
        field_correct[field] = ok
        if err:
            errors.append(err)

    exact_match = exact_keys and all(field_correct.values())
    return RecordEval(
        record_id=record_id,
        input_text=input_text,
        gold=gold,
        raw_output=raw_output,
        valid_json=True,
        exact_keys=exact_keys,
        exact_match=exact_match,
        parsed=parsed,
        field_correct=field_correct,
        errors=errors,
    )


def _extract_raw_output(row: dict[str, Any]) -> str:
    for key in ("raw_output", "prediction", "output"):
        if key in row and row[key] is not None:
            return str(row[key])
    return ""


def _resolve_gold_map(gold_path: Path | None) -> dict[str, dict[str, Any]]:
    if gold_path is None or not gold_path.exists():
        return {}
    gold_rows = load_jsonl(gold_path)
    gold_map: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(gold_rows):
        rid = str(row.get("id", f"row_{idx:03d}"))
        if "target" in row and isinstance(row["target"], dict):
            gold_map[rid] = row["target"]
    return gold_map


def evaluate_file(pred_path: Path, gold_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = load_jsonl(pred_path)
    results: list[RecordEval] = []
    for idx, row in enumerate(rows):
        rid = str(row.get("id", f"row_{idx:03d}"))
        gold = row.get("target")
        if not isinstance(gold, dict):
            gold = gold_map.get(rid)
        if not isinstance(gold, dict):
            raise ValueError(f"Missing target for record {rid} in {pred_path} and --gold")
        results.append(
            evaluate_record(
                record_id=rid,
                input_text=str(row.get("input", "")),
                gold=gold,
                raw_output=_extract_raw_output(row),
            )
        )

    n = len(results)
    pct = (lambda c: round(100.0 * c / n, 2) if n else 0.0)
    exact_matches = sum(1 for r in results if r.exact_match)
    valid_json_count = sum(1 for r in results if r.valid_json)
    exact_keys_count = sum(1 for r in results if r.exact_keys)
    per_field = {
        field: {
            "correct": sum(1 for r in results if r.field_correct[field]),
            "total": n,
            "accuracy_pct": pct(sum(1 for r in results if r.field_correct[field])),
        }
        for field in SCHEMA_KEYS
    }

    return {
        "path": str(pred_path),
        "total": n,
        "exact_match_count": exact_matches,
        "exact_match_pct": pct(exact_matches),
        "valid_json_count": valid_json_count,
        "valid_json_pct": pct(valid_json_count),
        "exact_keys_count": exact_keys_count,
        "exact_keys_pct": pct(exact_keys_count),
        "per_field": per_field,
        "records": results,
    }


def _print_single_summary(label: str, metrics: dict[str, Any]) -> None:
    n = metrics["total"]
    print(f"\n=== {label} ({metrics['path']}) ===")
    print(
        f"Exact Match: {metrics['exact_match_count']}/{n} ({metrics['exact_match_pct']:.2f}%)"
    )
    print(
        f"Valid JSON : {metrics['valid_json_count']}/{n} ({metrics['valid_json_pct']:.2f}%)"
    )
    print(
        f"Exact Keys : {metrics['exact_keys_count']}/{n} ({metrics['exact_keys_pct']:.2f}%)"
    )
    print("Per-field accuracy:")
    for field in SCHEMA_KEYS:
        stats = metrics["per_field"][field]
        print(f"  - {field:<8}: {stats['correct']:>2}/{stats['total']} ({stats['accuracy_pct']:6.2f}%)")


def _build_diff_buckets(
    base_metrics: dict[str, Any],
    lora_metrics: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    base_by_id = {r.record_id: r for r in base_metrics["records"]}
    lora_by_id = {r.record_id: r for r in lora_metrics["records"]}
    ordered_ids = [r.record_id for r in lora_metrics["records"]]
    for rid in base_by_id:
        if rid not in lora_by_id:
            ordered_ids.append(rid)

    wins: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    both_failed: list[dict[str, Any]] = []
    both_passed: list[dict[str, Any]] = []

    for rid in ordered_ids:
        b = base_by_id.get(rid)
        l = lora_by_id.get(rid)
        if b is None or l is None:
            continue
        entry = {
            "id": rid,
            "input": l.input_text or b.input_text,
            "gold": l.gold,
            "base_raw": b.raw_output,
            "base_errors": b.errors,
            "lora_raw": l.raw_output,
            "lora_errors": l.errors,
        }
        if not b.exact_match and l.exact_match:
            wins.append(entry)
        elif b.exact_match and not l.exact_match:
            regressions.append(entry)
        elif not b.exact_match and not l.exact_match:
            both_failed.append(entry)
        else:
            both_passed.append(entry)

    return {
        "lora_wins": wins,
        "regressions": regressions,
        "both_failed": both_failed,
        "both_passed": both_passed,
    }


def _print_comparison(base_metrics: dict[str, Any], lora_metrics: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    print("\n" + "=" * 72)
    print("BASE vs LoRA EVALUATION COMPARISON")
    print("=" * 72)
    print(f"{'Metric':<20} {'Base':>14} {'LoRA':>14} {'Delta':>14}")
    print("-" * 72)

    def _row(name: str, b_val: float, l_val: float) -> None:
        diff = l_val - b_val
        sign = "+" if diff >= 0 else ""
        print(f"{name:<20} {b_val:>13.2f}% {l_val:>13.2f}% {sign + f'{diff:.2f}%':>14}")

    _row("Exact Match", base_metrics["exact_match_pct"], lora_metrics["exact_match_pct"])
    _row("Valid JSON", base_metrics["valid_json_pct"], lora_metrics["valid_json_pct"])
    _row("Exact Keys", base_metrics["exact_keys_pct"], lora_metrics["exact_keys_pct"])
    print("-" * 72)
    for field in SCHEMA_KEYS:
        _row(
            f"Field: {field}",
            base_metrics["per_field"][field]["accuracy_pct"],
            lora_metrics["per_field"][field]["accuracy_pct"],
        )

    buckets = _build_diff_buckets(base_metrics, lora_metrics)
    print("\n" + "=" * 72)
    print(
        f"ERROR DIFF SUMMARY | Both Passed: {len(buckets['both_passed'])} | "
        f"LoRA Wins: {len(buckets['lora_wins'])} | "
        f"Regressions: {len(buckets['regressions'])} | "
        f"Both Failed: {len(buckets['both_failed'])}"
    )
    print("=" * 72)

    for title, items in [
        ("LORA WINS (Base failed -> LoRA passed)", buckets["lora_wins"]),
        ("REGRESSIONS (Base passed -> LoRA failed)", buckets["regressions"]),
        ("BOTH FAILED", buckets["both_failed"]),
    ]:
        print(f"\n--- {title} ({len(items)}) ---")
        if not items:
            print("  (none)")
            continue
        for item in items:
            print(f"\n[{item['id']}] Input: {item['input']!r}")
            print(f"  Gold      : {json.dumps(item['gold'], ensure_ascii=False)}")
            print(f"  Base out  : {item['base_raw']!r}")
            if item["base_errors"]:
                print(f"  Base errs : {', '.join(item['base_errors'])}")
            print(f"  LoRA out  : {item['lora_raw']!r}")
            if item["lora_errors"]:
                print(f"  LoRA errs : {', '.join(item['lora_errors'])}")

    return buckets


def _serialize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "records"}


def _write_reports(
    report_dir: Path,
    base_metrics: dict[str, Any] | None,
    lora_metrics: dict[str, Any] | None,
    buckets: dict[str, list[dict[str, Any]]] | None,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "base": _serialize_metrics(base_metrics) if base_metrics else None,
        "lora": _serialize_metrics(lora_metrics) if lora_metrics else None,
        "diff_counts": (
            {k: len(v) for k, v in buckets.items()} if buckets is not None else None
        ),
        "diffs": buckets,
    }
    (report_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = ["# Jargon Slayer SLM Evaluation Report", ""]
    if base_metrics and lora_metrics:
        lines.extend(
            [
                "| Metric | Base | LoRA | Delta |",
                "| --- | ---: | ---: | ---: |",
                (
                    f"| **Exact Match** | {base_metrics['exact_match_pct']:.2f}% "
                    f"({base_metrics['exact_match_count']}/{base_metrics['total']}) | "
                    f"{lora_metrics['exact_match_pct']:.2f}% "
                    f"({lora_metrics['exact_match_count']}/{lora_metrics['total']}) | "
                    f"{lora_metrics['exact_match_pct'] - base_metrics['exact_match_pct']:+.2f}% |"
                ),
                (
                    f"| Valid JSON | {base_metrics['valid_json_pct']:.2f}% | "
                    f"{lora_metrics['valid_json_pct']:.2f}% | "
                    f"{lora_metrics['valid_json_pct'] - base_metrics['valid_json_pct']:+.2f}% |"
                ),
                (
                    f"| Exact Keys | {base_metrics['exact_keys_pct']:.2f}% | "
                    f"{lora_metrics['exact_keys_pct']:.2f}% | "
                    f"{lora_metrics['exact_keys_pct'] - base_metrics['exact_keys_pct']:+.2f}% |"
                ),
            ]
        )
        for field in SCHEMA_KEYS:
            b_acc = base_metrics["per_field"][field]["accuracy_pct"]
            l_acc = lora_metrics["per_field"][field]["accuracy_pct"]
            lines.append(
                f"| Field: `{field}` | {b_acc:.2f}% | {l_acc:.2f}% | {l_acc - b_acc:+.2f}% |"
            )

        assert buckets is not None
        lines.extend(
            [
                "",
                "## Error Diff Summary",
                f"- Both Passed: **{len(buckets['both_passed'])}**",
                f"- LoRA Wins: **{len(buckets['lora_wins'])}**",
                f"- Regressions: **{len(buckets['regressions'])}**",
                f"- Both Failed: **{len(buckets['both_failed'])}**",
            ]
        )
        for section, key in [
            ("LoRA Wins", "lora_wins"),
            ("Regressions", "regressions"),
            ("Both Failed", "both_failed"),
        ]:
            lines.extend(["", f"### {section} ({len(buckets[key])})"])
            for item in buckets[key]:
                lines.extend(
                    [
                        f"- **{item['id']}**: `{item['input']}`",
                        f"  - Gold: `{json.dumps(item['gold'], ensure_ascii=False)}`",
                        f"  - Base (`{', '.join(item['base_errors']) or 'ok'}`): `{item['base_raw']}`",
                        f"  - LoRA (`{', '.join(item['lora_errors']) or 'ok'}`): `{item['lora_raw']}`",
                    ]
                )
    else:
        single = lora_metrics or base_metrics
        assert single is not None
        lines.extend(
            [
                f"Evaluated `{single['path']}`:",
                f"- Exact Match: **{single['exact_match_pct']:.2f}%** ({single['exact_match_count']}/{single['total']})",
                f"- Valid JSON: **{single['valid_json_pct']:.2f}%**",
                f"- Exact Keys: **{single['exact_keys_pct']:.2f}%**",
            ]
        )

    (report_dir / "eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    gold_map = _resolve_gold_map(args.gold)

    base_exists = args.base.exists()
    lora_exists = args.lora.exists()
    if not base_exists and not lora_exists:
        raise FileNotFoundError(
            f"Neither base predictions ({args.base}) nor LoRA predictions ({args.lora}) exist."
        )

    base_metrics = evaluate_file(args.base, gold_map) if base_exists else None
    lora_metrics = evaluate_file(args.lora, gold_map) if lora_exists else None

    if base_metrics:
        _print_single_summary("BASE MODEL", base_metrics)
    if lora_metrics:
        _print_single_summary("LORA MODEL", lora_metrics)

    buckets = None
    if base_metrics and lora_metrics:
        buckets = _print_comparison(base_metrics, lora_metrics)

    _write_reports(args.report_dir, base_metrics, lora_metrics, buckets)
    print(f"\nSaved evaluation reports to {args.report_dir}/eval_summary.json and {args.report_dir}/eval_report.md")


if __name__ == "__main__":
    main()
