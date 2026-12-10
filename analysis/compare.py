"""Paired comparisons: method A minus method B on the same cases, with a 95% range and Holm correction.

python -m analysis.compare results/*.jsonl --split test --pairs Q82b3:U2g32 S82:U3 Q82:U3 Q82:R82 S82:R82
The range resamples whole source documents (cases from one document move together), 10,000 times.
For PG-19 (NLL) a negative difference means A is better.
"""

import argparse
from collections import defaultdict

import numpy as np

from analysis.tables import read_rows

RESAMPLES, SEED = 10_000, 0


def paired(rows, a, b):
    """Per source document: list of (A - B) differences over cases both methods finished."""
    by_case = defaultdict(dict)
    for r in rows:
        by_case[r["example_id"]][r["method"]] = r
    diffs = defaultdict(list)
    for case in by_case.values():
        if a in case and b in case:
            diffs[case[a]["source_id"]].append(case[a]["score"] - case[b]["score"])
    return diffs


def bootstrap(diffs):
    """(mean difference, low, high, p) with sources resampled as whole clusters."""
    groups = list(diffs.values())
    sums, counts = np.array([sum(g) for g in groups]), np.array([len(g) for g in groups])
    pick = np.random.default_rng(SEED).integers(0, len(groups), size=(RESAMPLES, len(groups)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return sums.sum() / counts.sum(), *np.percentile(boot, [2.5, 97.5]), max(p, 1 / RESAMPLES)


def holm(ps):
    """Holm-adjusted p-values, same order as given."""
    order, adjusted, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--split", default="test", help="test, dev or all")
    p.add_argument("--pairs", nargs="+", default=["Q82b3:U2g32", "S82:U3", "Q82:U3", "Q82:R82", "S82:R82"])
    args = p.parse_args()
    rows = [r for r in read_rows(args.paths) if args.split == "all" or r["split"] == args.split]
    for bench in sorted({r["benchmark"] for r in rows}):
        part, results = [r for r in rows if r["benchmark"] == bench], []
        for pair in args.pairs:
            a, b = pair.split(":")
            diffs = paired(part, a, b)
            if len(diffs) >= 2:
                results.append((a, b, sum(map(len, diffs.values())), *bootstrap(diffs)))
        print(f"\n== {bench} ({args.split}) ==")
        for (a, b, n, d, lo, hi, pv), ph in zip(results, holm([r[-1] for r in results])):
            print(f"{a:>6} vs {b:<6} diff {d:+8.3f}  [{lo:+.3f}, {hi:+.3f}]  p {pv:.4f}  p_holm {ph:.4f}  cases {n}")


if __name__ == "__main__":
    main()
