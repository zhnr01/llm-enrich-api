"""
Stage 3's quarantine, and Stage 4's cost log. Two append-only JSONL files.

logs/calls.jsonl       one line per model call - the cost log
logs/quarantine.jsonl  one line per answer that failed validation twice

Why JSONL and not a database: one JSON object per line is greppable with the tools
already on the machine, appends can never corrupt the previous line, and it is the
format every log pipeline already eats. Twelve-Factor says log to stdout and let the
environment route it, so the cost log goes to **both** - stdout for the platform,
a file so I can compute an eval-run total without scraping a terminal.

The quarantine file is the important one. When a model's answer is rejected, the
worst thing you can do is throw it away: the raw text is the only evidence of what
actually went wrong, and "we returned a 422 and nobody knows why" is not an
incident report. Bad output is set aside with its input, its error and its prompt
version - never dropped, never allowed near the database.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import LOGS_DIR

CALLS_LOG = LOGS_DIR / "calls.jsonl"
QUARANTINE_LOG = LOGS_DIR / "quarantine.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _append(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON object as one line. Never raise into the request path."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:  # pragma: no cover - disk full, permissions, etc.
        # A failure to log is not a failure to serve. Say so on stderr and move on.
        print(f"[log-error] could not write {path.name}: {exc}", file=sys.stderr)


def log_call(
    *,
    prompt_version: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    duration_ms: int,
    repairs: int,
    outcome: str,
    attempts: int = 1,
    source: str = "live",
    cached: bool = False,
) -> dict[str, Any]:
    """
    Stage 4's cost log: one structured line per call, with everything needed to
    answer "what does this cost at ten thousand a day?"

    Deliberately includes `repairs` and `attempts`. A repair is a *second billed
    call*, and provider-level retries are billed too, so a cost model built only
    from successful first attempts will under-count - which is precisely how a
    surprise invoice happens.
    """
    record = {
        "ts": _now(),
        "event": "llm_call",
        "prompt_version": prompt_version,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "duration_ms": duration_ms,
        "repairs": repairs,
        "attempts": attempts,
        "outcome": outcome,  # ok | repaired | rejected | timeout | rate_limited | error
        "source": source,  # live | stub | fallback | cache
        "cached": cached,
    }
    # stdout for the platform (Twelve-Factor), file for my own arithmetic.
    print(json.dumps(record, ensure_ascii=False))
    _append(CALLS_LOG, record)
    return record


def quarantine(
    *,
    prompt_version: str,
    model: str,
    stage: str,
    error: str,
    raw_output: str,
    request_payload: dict[str, Any],
    repairs: int,
) -> None:
    """
    Set aside one answer that could not be made valid, with everything needed to
    understand it later: the input, the raw text, the exact error, the prompt
    version and how many repairs were attempted.

    `raw_output` is truncated at 4,000 characters - enough to diagnose any real
    failure, small enough that one pathological response cannot fill a disk.
    """
    _append(
        QUARANTINE_LOG,
        {
            "ts": _now(),
            "event": "quarantine",
            "prompt_version": prompt_version,
            "model": model,
            "failed_at": stage,  # parse | validate
            "error": error,
            "repairs": repairs,
            "input": request_payload,
            "raw_output": raw_output[:4000],
        },
    )
