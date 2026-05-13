#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/pretty_jsonl.sh <input.jsonl> [mode] [output]

Modes:
  view   Pretty-print to terminal with pager (default)
  jsonl  Write formatted JSONL to output file
  json   Write a single JSON array to output file

Examples:
  bash scripts/pretty_jsonl.sh data/results.jsonl
  bash scripts/pretty_jsonl.sh data/results.jsonl jsonl
  bash scripts/pretty_jsonl.sh data/results.jsonl json /tmp/results.pretty.json
EOF
}

format_jsonl_with_python() {
  local input_file="$1"
  python3 - "$input_file" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except Exception as exc:
            raise SystemExit(f"Invalid JSON at line {line_no}: {exc}")
        sys.stdout.write(json.dumps(obj, ensure_ascii=False, indent=2))
        sys.stdout.write("\n")
PY
}

format_json_array_with_python() {
  local input_file="$1"
  python3 - "$input_file" <<'PY'
import json
import sys

path = sys.argv[1]
items = []
with open(path, "r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        text = line.strip()
        if not text:
            continue
        try:
            items.append(json.loads(text))
        except Exception as exc:
            raise SystemExit(f"Invalid JSON at line {line_no}: {exc}")

json.dump(items, sys.stdout, ensure_ascii=False, indent=2)
sys.stdout.write("\n")
PY
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

INPUT="${1:-}"
MODE="${2:-view}"
OUTPUT="${3:-}"

if [[ -z "$INPUT" ]]; then
  usage
  exit 1
fi

if [[ ! -f "$INPUT" ]]; then
  echo "Input file not found: $INPUT" >&2
  exit 1
fi

BACKEND=""
if command -v jq >/dev/null 2>&1; then
  BACKEND="jq"
elif command -v python3 >/dev/null 2>&1; then
  BACKEND="python3"
else
  echo "Neither jq nor python3 is available. Please install one of them." >&2
  exit 127
fi

if [[ "$INPUT" == *.jsonl ]]; then
  BASE="${INPUT%.jsonl}"
else
  BASE="$INPUT"
fi

case "$MODE" in
  view)
    if [[ "$BACKEND" == "jq" ]]; then
      jq -C . "$INPUT" | less -R
    else
      format_jsonl_with_python "$INPUT" | less
    fi
    ;;
  jsonl)
    if [[ -z "$OUTPUT" ]]; then
      OUTPUT="${BASE}.pretty.jsonl"
    fi
    if [[ "$BACKEND" == "jq" ]]; then
      jq . "$INPUT" >"$OUTPUT"
    else
      format_jsonl_with_python "$INPUT" >"$OUTPUT"
    fi
    echo "Wrote formatted JSONL to: $OUTPUT"
    ;;
  json)
    if [[ -z "$OUTPUT" ]]; then
      OUTPUT="${BASE}.pretty.json"
    fi
    if [[ "$BACKEND" == "jq" ]]; then
      jq -s . "$INPUT" >"$OUTPUT"
    else
      format_json_array_with_python "$INPUT" >"$OUTPUT"
    fi
    echo "Wrote JSON array to: $OUTPUT"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    usage
    exit 1
    ;;
esac
