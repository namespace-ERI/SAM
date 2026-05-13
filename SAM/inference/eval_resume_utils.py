"""
eval_resume_utils.py — Shared helpers for resumable evaluation runners.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterable, Optional


def load_jsonl(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_completed_ids(
    result_path: str,
    *,
    id_key: str = "id",
) -> tuple[set[str], int, int]:
    completed_ids: set[str] = set()
    existing_records = 0
    malformed_lines = 0

    if not os.path.exists(result_path):
        return completed_ids, existing_records, malformed_lines

    with open(result_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue

            existing_records += 1
            item_id = record.get(id_key)
            if item_id is None:
                continue
            completed_ids.add(str(item_id))

    return completed_ids, existing_records, malformed_lines


def filter_pending_items(
    items: Iterable[dict],
    completed_ids: set[str],
    *,
    id_key: str = "id",
) -> tuple[list[dict], int]:
    pending_items: list[dict] = []
    skipped_count = 0

    for item in items:
        item_id = item.get(id_key)
        if item_id is not None and str(item_id) in completed_ids:
            skipped_count += 1
            continue
        pending_items.append(item)

    return pending_items, skipped_count


def prepare_resume(
    eval_data: list[dict],
    result_path: str,
    *,
    resume: bool,
    id_key: str = "id",
) -> dict:
    if not resume:
        return {
            "file_mode": "w",
            "pending_items": list(eval_data),
            "skipped_count": 0,
            "existing_records": 0,
            "completed_ids": set(),
            "malformed_lines": 0,
        }

    completed_ids, existing_records, malformed_lines = load_completed_ids(
        result_path,
        id_key=id_key,
    )
    pending_items, skipped_count = filter_pending_items(
        eval_data,
        completed_ids,
        id_key=id_key,
    )

    return {
        "file_mode": "a" if os.path.exists(result_path) else "w",
        "pending_items": pending_items,
        "skipped_count": skipped_count,
        "existing_records": existing_records,
        "completed_ids": completed_ids,
        "malformed_lines": malformed_lines,
    }


def _run_meta_path(result_path: str) -> str:
    return f"{result_path}.run_meta.json"


def _load_run_meta(meta_path: str) -> dict:
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _write_run_meta(
    meta_path: str,
    *,
    result_path: str,
    log_dir: str,
    run_tag: str,
    run_prefix: str,
    resume: bool,
) -> None:
    payload = _load_run_meta(meta_path)
    payload.update(
        {
            "result_path": result_path,
            "log_dir": log_dir,
            "run_tag": run_tag,
            "run_prefix": run_prefix,
            "resume": bool(resume),
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _find_latest_matching_log_dir(logs_base_dir: str, run_prefix: str) -> Optional[str]:
    if not os.path.isdir(logs_base_dir):
        return None

    candidates = []
    prefix = f"{run_prefix}_"
    for name in os.listdir(logs_base_dir):
        path = os.path.join(logs_base_dir, name)
        if not os.path.isdir(path):
            continue
        if not name.startswith(prefix):
            continue
        candidates.append(name)

    if not candidates:
        return None

    latest = sorted(candidates)[-1]
    return os.path.join(logs_base_dir, latest)


def resolve_log_dir(
    logs_base_dir: str,
    result_path: str,
    *,
    run_prefix: str,
    resume: bool,
) -> dict:
    os.makedirs(logs_base_dir, exist_ok=True)

    meta_path = _run_meta_path(result_path)
    result_exists = os.path.exists(result_path)
    log_dir = ""
    source = "new"

    if resume and result_exists:
        meta = _load_run_meta(meta_path)
        candidate = str(meta.get("log_dir") or "").strip()
        if candidate:
            log_dir = candidate
            source = "meta"
        else:
            latest = _find_latest_matching_log_dir(logs_base_dir, run_prefix)
            if latest:
                log_dir = latest
                source = "scan"

    if not log_dir:
        run_tag = f"{run_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
        log_dir = os.path.join(logs_base_dir, run_tag)
        source = "new"
    else:
        run_tag = os.path.basename(log_dir.rstrip(os.sep))

    os.makedirs(log_dir, exist_ok=True)
    _write_run_meta(
        meta_path,
        result_path=result_path,
        log_dir=log_dir,
        run_tag=run_tag,
        run_prefix=run_prefix,
        resume=resume,
    )

    return {
        "log_dir": log_dir,
        "run_tag": run_tag,
        "meta_path": meta_path,
        "source": source,
        "reused_existing": source != "new",
    }
