"""Check explicit CI counts in visible review answers. No model, no timing.

The task asks for a diagnosis. Keep this check separate from its grade.
An "omitted" result means the parser found no explicit total pair.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

_TEST = re.compile(r"^(PASS|FAIL) test_\d+ input_tokens=\d+ cached_tokens=\d+ prompt_ms=\d+ got=\d+ expected=\d+$", re.M)
# Require a pair of categories. A lone number such as a test ID, rate, or line
# number next to FAIL should never be treated as a tally.
_NUMBER = r"(?<![\d.])(\d{1,6})\s*(?:个|条|项|例)?\s*(?:用例)?\s*(FAIL|PASS|失败|通过)(?![A-Za-z0-9_])"
_LABEL = r"(?<![A-Za-z0-9_])(FAIL|PASS|失败|通过)\s*[:：]?\s*(\d{1,6})(?![\d.])\s*(?:个|条|项|例)?"
_JOIN = r"[\s,，、/和与]+"
_COUNTS = re.compile(_NUMBER + _JOIN + _NUMBER, re.I)
_LABELS = re.compile(_LABEL + _JOIN + _LABEL, re.I)


def _pairs(text):
    yield from _COUNTS.findall(text)
    for left, a, right, b in _LABELS.findall(text):
        yield a, left, b, right


def audit(prompt, content):
    totals = Counter(_TEST.findall(prompt.replace("\r\n", "\n")))
    if not totals:
        raise ValueError("No synthetic CI test rows found")
    expected = {k: totals[k] for k in ("FAIL", "PASS")}
    claims = []
    for a, left, b, right in _pairs(content.replace("*", "").replace("`", "")):
        pair = {"FAIL" if k.upper() in ("失败", "FAIL") else "PASS": int(v)
                for k, v in ((left, a), (right, b))}
        if len(pair) == 2 and pair not in claims:
            claims.append(pair)
    verdict = "omitted"
    if claims:
        verdict = "match" if claims == [expected] else "mismatch"
    return dict(verdict=verdict, expected=expected, claims=claims)


def aggregate(rows):
    tally = Counter(row["verdict"] for row in rows.values())
    return dict(counts={k: tally[k] for k in ("match", "mismatch", "omitted")}, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("answer", type=Path)
    args = parser.parse_args()
    finding = audit(args.prompt.read_text(encoding="utf-8-sig"), args.answer.read_text(encoding="utf-8-sig"))
    print(json.dumps(finding, indent=2))
    return 2 if finding["verdict"] == "mismatch" else 0


if __name__ == "__main__":
    raise SystemExit(main())
