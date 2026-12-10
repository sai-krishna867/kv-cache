"""Test-split-only tables and declared comparisons for the 50k A100 run, plus the overlap with the Mac study.

python scripts/study50k/test_only.py results/study50k_merged results/final_test/<run_dir>

The merged run holds 1,117 cases labelled dev (RULER 895, LongBench 170, PG-19 52). The repo's
summary.json / final_50k.json pool them with test; this script keeps split == "test" only.
Comparisons: mean paired difference, 95% bootstrap range resampling whole source documents
(10,000 resamples, seed 0), two-sided p, Holm per benchmark. PG-19 score = NLL per scored token.
"""

import glob
import json
import sys
from collections import defaultdict

import numpy as np

METHODS = ["B0", "U8", "U4", "U3", "U2g32", "Q82", "S82", "R82", "Q82b3"]
PAIRS = [("Q82b3", "U2g32"), ("S82", "U3"), ("Q82", "U3"), ("Q82", "R82"), ("S82", "R82")]


def score(r):
    return r["nll_sum"] / r["n_scored_tokens"] if r["benchmark"] == "pg19" else r["score"]


def records(run_dir):
    out = {}
    for path in glob.glob(f"{run_dir}/methods/*/results.jsonl"):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["status"] == "ok":
                out[(r["method_id"], r["example_id"])] = r
    return out


def bootstrap(diffs):
    groups = list(diffs.values())
    sums, counts = np.array([sum(g) for g in groups]), np.array([len(g) for g in groups])
    pick = np.random.default_rng(0).integers(0, len(groups), size=(10_000, len(groups)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    p = max(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())), 1e-4)
    return sums.sum() / counts.sum(), *np.percentile(boot, [2.5, 97.5]), p


def holm(ps):
    order, adjusted, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def main(a100_dir, mac_dir):
    a100 = records(a100_dir)
    test = {k: r for k, r in a100.items() if r["split"] == "test"}
    for bench in ("ruler", "longbench", "pg19"):
        part = {k: r for k, r in test.items() if r["benchmark"] == bench}
        cells = defaultdict(lambda: defaultdict(list))
        for (m, _), r in part.items():
            for length in (r["context_length"], "all"):
                cells[length][m].append(score(r))
        print(f"\n== {bench}, test split ==\n| length | " + " | ".join(METHODS) + " | n |")
        for length in sorted(cells, key=lambda x: (x == "all", str(x).zfill(6))):
            c = cells[length]
            print(f"| {length} | " + " | ".join(f"{np.mean(c[m]):.2f}" for m in METHODS) + f" | {len(c['B0'])} |")
        results = []
        for a, b in PAIRS:
            diffs = defaultdict(list)
            for (m, eid), r in part.items():
                if m == a and (b, eid) in part:
                    diffs[r["source_id"]].append(score(r) - score(part[(b, eid)]))
            results.append((a, b, sum(map(len, diffs.values())), *bootstrap(diffs)))
        for (a, b, n, d, lo, hi, p), ph in zip(results, holm([r[-1] for r in results])):
            print(f"{a} vs {b}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p_holm {ph:.4f}  cases {n}")
    mac = records(mac_dir)
    shared = [k for k in mac if k in a100 and mac[k]["references"] == a100[k]["references"]]
    print(f"\n== Mac study cases also in the A100 run: {len(shared)} of {len(mac)} Mac runs (same id and references) ==")
    print("| benchmark | method | cases | Mac | A100 | same prediction |")
    agg = defaultdict(lambda: [0.0, 0.0, 0, 0])
    for k in shared:
        g = agg[(mac[k]["benchmark"], k[0])]
        g[0] += score(mac[k]); g[1] += score(a100[k]); g[2] += 1
        g[3] += mac[k]["prediction"] == a100[k]["prediction"]
    for (bench, m), (s_mac, s_a, n, same) in sorted(agg.items(), key=lambda x: (x[0][0], METHODS.index(x[0][1]))):
        same_txt = f"{100 * same / n:.0f}%" if bench != "pg19" else "-"
        print(f"| {bench} | {m} | {n} | {s_mac / n:.2f} | {s_a / n:.2f} | {same_txt} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
