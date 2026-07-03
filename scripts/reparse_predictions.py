#!/usr/bin/env python3
"""Re-parse prediction files whose `predicted` failed json.loads at eval time.

The base model (no adapter, guided-decoding off) wraps JSON in ```json fences or
adds preamble, so the eval's bare json.loads fell back to {"raw": ...}. The raw
text is valid JSON — this strips fences / extracts the outer object and rewrites
`predicted` in place. Idempotent; only touches rows where `predicted` lacks
"trials". Reports how many rows were recovered per file.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(raw: str) -> dict | None:
    if not raw:
        return None
    s = FENCE.sub("", raw).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # fall back to outermost {...}
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j != -1 and j > i:
        try:
            return json.loads(s[i : j + 1])
        except json.JSONDecodeError:
            return None
    return None


def reparse_file(path: Path) -> tuple[int, int]:
    rows = []
    recovered = total = 0
    for line in path.read_text().strip().split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        pred = r.get("predicted") or {}
        if "trials" not in pred:
            total += 1
            fixed = extract_json(r.get("raw_response", ""))
            if fixed and "trials" in fixed:
                r["predicted"] = fixed
                recovered += 1
        rows.append(r)
    if recovered:
        path.write_text("\n".join(json.dumps(r) for r in rows))
    return recovered, total


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/derived/eval_canonical")
    files = sorted(root.glob("*_predictions.jsonl"))
    grand_rec = grand_tot = 0
    for f in files:
        rec, tot = reparse_file(f)
        grand_rec += rec
        grand_tot += tot
        if tot:
            print(f"  {f.name}: recovered {rec}/{tot} unparsed rows")
    print(f"\nTOTAL recovered {grand_rec}/{grand_tot} previously-unparsed rows across {len(files)} files")


if __name__ == "__main__":
    main()
