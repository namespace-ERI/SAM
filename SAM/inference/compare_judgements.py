#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            data["_line_no"] = line_no
            records.append(data)
    return records


def index_by_question(records: list[dict]) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = {}
    for rec in records:
        q = rec.get("question")
        if not isinstance(q, str):
            continue
        index.setdefault(q, []).append(rec)
    return index


def compare_records(
    file_a: Path,
    file_b: Path,
    label_a: str,
    label_b: str,
) -> tuple[list[dict], dict]:
    recs_a = load_jsonl(file_a)
    recs_b = load_jsonl(file_b)
    idx_a = index_by_question(recs_a)
    idx_b = index_by_question(recs_b)

    all_questions = sorted(set(idx_a.keys()) | set(idx_b.keys()))
    comparisons: list[dict] = []

    for q in all_questions:
        list_a = idx_a.get(q, [])
        list_b = idx_b.get(q, [])
        max_len = max(len(list_a), len(list_b))

        for i in range(max_len):
            a = list_a[i] if i < len(list_a) else None
            b = list_b[i] if i < len(list_b) else None

            if a and b:
                a_j = a.get("judgement")
                b_j = b.get("judgement")
                status = "same" if a_j == b_j else "different"
            elif a and not b:
                a_j = a.get("judgement")
                b_j = None
                status = f"missing_in_{label_b}"
            else:
                a_j = None
                b_j = b.get("judgement") if b else None
                status = f"missing_in_{label_a}"

            comparisons.append(
                {
                    "question": q,
                    "occurrence": i + 1,
                    f"{label_a}_judgement": a_j,
                    f"{label_b}_judgement": b_j,
                    f"{label_a}_confidence": a.get("confidence") if a else None,
                    f"{label_b}_confidence": b.get("confidence") if b else None,
                    f"{label_a}_answer": a.get("answer") if a else None,
                    f"{label_b}_answer": b.get("answer") if b else None,
                    f"{label_a}_line": a.get("_line_no") if a else None,
                    f"{label_b}_line": b.get("_line_no") if b else None,
                    "status": status,
                }
            )

    summary = {
        "total_compared_rows": len(comparisons),
        "same_judgement": sum(1 for x in comparisons if x["status"] == "same"),
        "different_judgement": sum(1 for x in comparisons if x["status"] == "different"),
        "missing_rows": sum(1 for x in comparisons if x["status"].startswith("missing_in_")),
        "unique_questions_file_a": len(idx_a),
        "unique_questions_file_b": len(idx_b),
    }
    return comparisons, summary


def print_summary(summary: dict) -> None:
    print("=== Comparison Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


def print_rows(rows: list[dict], label_a: str, label_b: str, limit: int) -> None:
    print("\n=== Row-Level Comparison ===")
    shown = 0
    for r in rows:
        shown += 1
        q = r["question"].replace("\n", " ")
        if len(q) > 120:
            q = q[:117] + "..."
        print(
            f"[{shown}] status={r['status']} | "
            f"{label_a}={r.get(f'{label_a}_judgement')} | "
            f"{label_b}={r.get(f'{label_b}_judgement')} | "
            f"question={q}"
        )
        if limit > 0 and shown >= limit:
            break

    if limit > 0 and len(rows) > limit:
        print(f"... ({len(rows) - limit} more rows not shown)")


def _clip(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def print_diff_table(rows: list[dict], label_a: str, label_b: str, limit: int = 0) -> None:
    diff_rows = [r for r in rows if r.get("status") == "different"]
    if not diff_rows:
        print("\n=== Different Judgement Table ===")
        print("(no rows with different judgements)")
        return

    col_q = "question"
    col_a = f"{label_a}_judgement"
    col_b = f"{label_b}_judgement"

    # Keep question column readable in terminal output.
    w_q = 100
    w_a = max(len(col_a), max(len(str(r.get(col_a, ""))) for r in diff_rows))
    w_b = max(len(col_b), max(len(str(r.get(col_b, ""))) for r in diff_rows))

    if limit > 0:
        shown_rows = diff_rows[:limit]
    else:
        shown_rows = diff_rows

    sep = f"+-{'-' * w_q}-+-{'-' * w_a}-+-{'-' * w_b}-+"
    print("\n=== Different Judgement Table ===")
    print(sep)
    print(f"| {col_q:<{w_q}} | {col_a:<{w_a}} | {col_b:<{w_b}} |")
    print(sep)
    for r in shown_rows:
        q = _clip(str(r.get("question", "")).replace("\n", " "), w_q)
        a = str(r.get(col_a, ""))
        b = str(r.get(col_b, ""))
        print(f"| {q:<{w_q}} | {a:<{w_a}} | {b:<{w_b}} |")
    print(sep)
    if limit > 0 and len(diff_rows) > limit:
        print(f"(showing {limit}/{len(diff_rows)} rows)")
    else:
        print(f"(total different rows: {len(diff_rows)})")


def save_output(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare judgement results between two scored JSONL files by question."
    )
    parser.add_argument("--file-a", required=True, help="Path to first scored JSONL")
    parser.add_argument("--file-b", required=True, help="Path to second scored JSONL")
    parser.add_argument("--label-a", default="file_a", help="Short label for file A")
    parser.add_argument("--label-b", default="file_b", help="Short label for file B")
    parser.add_argument(
        "--only-diff",
        action="store_true",
        help="Show/export only rows whose judgement differs or rows missing in one file",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max number of rows to print (0 means print all)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional output JSONL path for row-level comparison",
    )
    args = parser.parse_args()

    file_a = Path(args.file_a).expanduser().resolve()
    file_b = Path(args.file_b).expanduser().resolve()
    if not file_a.is_file():
        raise FileNotFoundError(f"File not found: {file_a}")
    if not file_b.is_file():
        raise FileNotFoundError(f"File not found: {file_b}")

    rows, summary = compare_records(file_a, file_b, args.label_a, args.label_b)

    if args.only_diff:
        rows = [r for r in rows if r["status"] != "same"]

    print_summary(summary)
    print_rows(rows, args.label_a, args.label_b, args.limit)
    print_diff_table(rows, args.label_a, args.label_b, args.limit)

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        save_output(rows, output_path)
        print(f"\nSaved comparison rows to: {output_path}")


if __name__ == "__main__":
    main()
