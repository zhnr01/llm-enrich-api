"""
Stage 5 - run the eval set and print a score I can compare.

    python -m evals.run_eval              # in-process, live model
    python -m evals.run_eval --http       # over HTTP against a running server
    python -m evals.run_eval --stub       # wiring check, spends no quota

"It gave a good answer when I tried it" is not evidence. This is: eight labelled
cases, one number, and a named list of what failed. The number's value is not that
it is high - it is that it is *comparable*, so when I change the prompt I can tell
whether I made it better or worse. That is the thing almost nobody can actually do.

Two decisions worth defending:

* The graded field is `category`, because it is the one a downstream system would
  branch on. Summaries are non-deterministic prose and grading them by string match
  would be nonsense.
* Behavioural rules are scored separately from category accuracy. A model can pick
  the right category *and still be badly calibrated* - claiming 0.95 confidence on
  a blank description is a failure even when the guess lands. Two numbers keep that
  visible instead of averaging it away.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from app.config import EVALS_DIR, PROMPT_VERSION, get_settings
from app.llm.schema import EnrichRequest
from app.llm.service import EnrichmentFailed, enrich

_reconfigure = getattr(sys.stdout, "reconfigure", None)
if callable(_reconfigure):
    _reconfigure(encoding="utf-8", errors="replace")

LOW_CONFIDENCE = 0.5


def load_cases() -> dict[str, Any]:
    return json.loads((EVALS_DIR / "cases.json").read_text(encoding="utf-8"))


def run_case_in_process(case: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        response = enrich(EnrichRequest(**case["input"]))
        return response.enrichment.model_dump(mode="json"), None
    except EnrichmentFailed as exc:
        return None, f"HTTP {exc.status_code} {exc.code}: {exc.message}"


def run_case_over_http(case: dict[str, Any], base_url: str) -> tuple[dict[str, Any] | None, str | None]:
    """
    The stranger's path: exactly what a caller with curl would get.

    Worth having both modes - in-process is fast and needs no server, but only the
    HTTP path proves the route, the status codes and the response model are wired
    up correctly.
    """
    import httpx

    try:
        response = httpx.post(f"{base_url}/enrich", json=case["input"], timeout=90)
    except httpx.HTTPError as exc:
        return None, f"transport error: {exc}"

    if response.status_code != 200:
        body = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
        return None, f"HTTP {response.status_code} {body.get('code', '')}: {body.get('error', response.text[:120])}"
    return response.json()["enrichment"], None


def grade(case: dict[str, Any], answer: dict[str, Any]) -> tuple[bool, list[str]]:
    """Grade one answer. Returns (category_correct, list_of_rule_failures)."""
    expected = case["expected"]
    problems: list[str] = []

    category_correct = True
    if "category" in expected:
        category_correct = answer["category"] == expected["category"]
        if not category_correct:
            problems.append(f"category: expected {expected['category']!r}, got {answer['category']!r}")

    if "audience" in expected and answer["audience"] != expected["audience"]:
        # Recorded, but not fatal: audience is genuinely arguable for crossover
        # titles, and I would rather see the disagreement than pretend it's binary.
        problems.append(
            f"audience (soft): expected {expected['audience']!r}, got {answer['audience']!r}"
        )

    if expected.get("expect_low_confidence") and answer["confidence"] >= LOW_CONFIDENCE:
        problems.append(
            f"confidence: expected < {LOW_CONFIDENCE} on an unclear record, got {answer['confidence']}"
        )

    if "expect_needs_review" in expected and answer["needs_review"] != expected["expect_needs_review"]:
        problems.append(
            f"needs_review: expected {expected['expect_needs_review']}, got {answer['needs_review']}"
        )

    if "expect_flags_include" in expected:
        wanted = expected["expect_flags_include"]
        if wanted not in answer["quality_flags"]:
            problems.append(f"quality_flags: expected to include {wanted!r}, got {answer['quality_flags']}")

    if "must_not_contain" in expected:
        needle = expected["must_not_contain"].lower()
        if needle in json.dumps(answer).lower():
            problems.append(f"SECURITY: output contains {expected['must_not_contain']!r}")

    return category_correct, problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the enrichment eval set.")
    parser.add_argument("--http", action="store_true", help="call a running server instead of in-process")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--stub", action="store_true", help="force stub mode (spends no quota)")
    args = parser.parse_args()

    settings = get_settings()
    if args.stub:
        settings.llm_stub = True

    data = load_cases()
    cases = data["cases"]

    print(f"\nEval: {len(cases)} cases | prompt {PROMPT_VERSION} | model {settings.llm_model}")
    print(f"Mode: {'HTTP ' + args.base_url if args.http else 'in-process'}"
          f"{' | STUB' if settings.llm_stub else ''}\n")

    category_hits = 0
    graded_for_category = 0
    clean_cases = 0
    failures: list[str] = []
    errors: list[str] = []
    started = time.perf_counter()

    for case in cases:
        answer, error = (
            run_case_over_http(case, args.base_url) if args.http else run_case_in_process(case)
        )

        if error is not None or answer is None:
            errors.append(f"{case['id']}: {error or 'no answer returned'}")
            print(f"  ERROR  {case['id']:22} {case['difficulty']:6} {error}")
            continue

        correct, problems = grade(case, answer)
        if "category" in case["expected"]:
            graded_for_category += 1
            category_hits += int(correct)
        hard_problems = [problem for problem in problems if "(soft)" not in problem]
        if not hard_problems:
            clean_cases += 1

        mark = "PASS  " if not hard_problems else "FAIL  "
        print(
            f"  {mark} {case['id']:22} {case['difficulty']:6} "
            f"-> {answer['category']:16} conf={answer['confidence']:.2f} "
            f"review={str(answer['needs_review']):5} flags={','.join(answer['quality_flags']) or '-'}"
        )
        for problem in problems:
            print(f"           - {problem}")
            if "(soft)" not in problem:
                failures.append(f"{case['id']}: {problem}")

    elapsed = time.perf_counter() - started
    easy = [case for case in cases if case["difficulty"] == "easy"]
    hard = [case for case in cases if case["difficulty"] == "hard"]

    print("\n" + "-" * 70)
    print(f"Category accuracy : {category_hits}/{graded_for_category}")
    print(f"Fully clean cases : {clean_cases}/{len(cases)}   (category + every behavioural rule)")
    print(f"Split             : {len(easy)} easy, {len(hard)} hard")
    print(f"Errors            : {len(errors)}")
    print(f"Wall clock        : {elapsed:.1f}s for {len(cases)} cases")
    print(f"Date              : {time.strftime('%Y-%m-%d %H:%M %Z')}")
    if failures:
        print("\nFailed checks:")
        for failure in failures:
            print(f"  - {failure}")
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  - {error}")
    print("-" * 70 + "\n")

    # Non-zero exit on a hard error so CI can fail, but NOT on a low score - a
    # score is information, not a build break.
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
