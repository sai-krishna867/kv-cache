"""Mean score per method, by benchmark, split and context length.

python -m analysis.tables results/*.jsonl
RULER and LongBench: 0-100, higher is better. PG-19: NLL per token, lower is better.
"""

import json
import sys
from collections import defaultdict
from statistics import mean


def read_rows(paths):
    """Ok rows only; if a (case, method) appears twice, the last one wins."""
    rows = {}
    for path in paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["status"] == "ok":
                rows[(r["example_id"], r["method"])] = r
    return list(rows.values())


def table(rows, methods):
    cells = defaultdict(lambda: defaultdict(list))  # (split, length) -> method -> scores
    for r in rows:
        for split in ("all", r["split"]):
            for length in ("all", r["length"]):
                cells[(split, length)][r["method"]].append(r["score"])
    order = sorted(cells, key=lambda c: (c[0] != "all", c[0], c[1] == "all", str(c[1])))
    lines = ["split  length  " + "".join(f"{m:>8}" for m in methods) + "       n"]
    for split, length in order:
        by_method = cells[(split, length)]
        n = max(len(v) for v in by_method.values())
        scores = "".join(f"{mean(by_method[m]):8.2f}" if by_method[m] else f"{'-':>8}" for m in methods)
        lines.append(f"{split:<6} {str(length):>6}  {scores}{n:8d}")
    return "\n".join(lines)


def main(paths):
    rows = read_rows(paths)
    seen = []
    for r in rows:
        if r["method"] not in seen:
            seen.append(r["method"])
    for bench in sorted({r["benchmark"] for r in rows}):
        part = [r for r in rows if r["benchmark"] == bench]
        bits = {r["method"]: r["bits"] for r in part}
        print(f"\n== {bench} ==  bits: " + ", ".join(f"{m} {bits[m]:.3f}" for m in seen if m in bits))
        print(table(part, [m for m in seen if m in bits]))


if __name__ == "__main__":
    main(sys.argv[1:])
