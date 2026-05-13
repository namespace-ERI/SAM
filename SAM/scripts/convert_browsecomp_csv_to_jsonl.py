#!/usr/bin/env python3
"""Convert encrypted BrowseComp CSV into SAM-style eval JSONL."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

SAM_ROOT = Path(__file__).resolve().parents[1]


def derive_key(password: str, length: int) -> bytes:
    hasher = hashlib.sha256()
    hasher.update(password.encode())
    key = hasher.digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    decrypted = bytes(a ^ b for a, b in zip(encrypted, key))
    return decrypted.decode()


def convert_csv_to_jsonl(input_path: Path, output_path: Path, limit: int | None = None) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with input_path.open("r", encoding="utf-8") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        required_fields = {"problem", "answer", "canary"}
        missing_fields = required_fields.difference(reader.fieldnames or [])
        if missing_fields:
            missing_str = ", ".join(sorted(missing_fields))
            raise ValueError(f"Missing required CSV columns: {missing_str}")

        for row_idx, row in enumerate(reader):
            if limit is not None and row_idx >= limit:
                break

            password = row["canary"]
            question = decrypt(row["problem"], password)
            answer = decrypt(row["answer"], password)

            record = {
                "id": str(row_idx),
                "question": question,
                "golden_answers": answer,
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(SAM_ROOT / "data" / "BrowseComp" / "browse_comp_test_set.csv"),
        help="Path to the encrypted BrowseComp CSV file.",
    )
    parser.add_argument(
        "--output",
        default=str(SAM_ROOT / "data" / "BrowseComp" / "eval_full.jsonl"),
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of rows to export.",
    )
    args = parser.parse_args()

    written = convert_csv_to_jsonl(
        input_path=Path(args.input),
        output_path=Path(args.output),
        limit=args.limit,
    )
    print(f"Wrote {written} records to {args.output}")


if __name__ == "__main__":
    main()
