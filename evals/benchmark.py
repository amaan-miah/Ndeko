"""Retrieval benchmark for the Ndeko SOP corpus.

Runs a small fixed test set of queries against tools.search_manuals and
checks whether the expected keywords appear in the retrieved content. Prints
per-test pass/fail and an overall pass rate.

Run:
    python evals/benchmark.py
"""

import sys
from pathlib import Path

# Allow running from the project root or from the evals/ directory.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import search_manuals  # noqa: E402


TESTS = [
    {
        "name": "generator overload",
        "query": "Diesel generator is running above 90 percent rated load with high exhaust temperature",
        "expect_any": ["generator", "overload", "exhaust"],
    },
    {
        "name": "battery charging",
        "query": "Rectifier is in current limit and battery float voltage is drifting",
        "expect_any": ["battery", "rectifier", "float"],
    },
    {
        "name": "unauthorized load",
        "query": "Site is drawing 30 percent more than baseline with no scheduled work order",
        "expect_any": ["unauthorized", "tamper", "manifest"],
    },
    {
        "name": "hybrid bypass",
        "query": "Solar contribution dropped to zero and diesel runtime jumped overnight",
        "expect_any": ["hybrid", "bypass", "renewable"],
    },
    {
        "name": "emergency shutdown",
        "query": "Smoke seen from generator enclosure and arcing audible at AC panel",
        "expect_any": ["emergency", "shutdown", "evacuate"],
    },
]


def keyword_hit(results: list[dict], keywords: list[str]) -> bool:
    blob = " ".join(
        f"{r.get('title', '')} {r.get('content', '')}".lower() for r in results
    )
    return any(kw.lower() in blob for kw in keywords)


def main() -> int:
    passed = 0
    for i, test in enumerate(TESTS, start=1):
        try:
            results = search_manuals(test["query"], top_k=3)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}] {test['name']:24s}  FAIL (exception: {e})")
            continue

        ok = keyword_hit(results, test["expect_any"])
        passed += int(ok)
        verdict = "PASS" if ok else "FAIL"
        top_title = results[0]["title"] if results else "(no results)"
        print(f"[{i}] {test['name']:24s}  {verdict}   top: {top_title}")

    total = len(TESTS)
    pct = (passed / total) * 100.0 if total else 0.0
    print()
    print(f"Pass rate: {passed}/{total} ({pct:.1f}%)")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
