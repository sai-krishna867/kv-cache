"""Split the 50k-study manifests into K shards (one config each) plus a small timing sample.

Usage: python make_shards_50k.py K
Writes data/manifests/study50k/<bench>_<tag>.jsonl and configs/study50k_<tag>.yaml,
where tag is "s{i}of{K}" for shards and "timing" for the sample (2 cases per cell).
Cases are dealt round-robin within each (benchmark, task, length) cell so every
shard gets the same mix of short and long contexts.
"""

import collections
import json
import re
import sys
from pathlib import Path

K = int(sys.argv[1])
ROOT = Path(__file__).resolve().parents[2]  # repo root
M = ROOT / "data/manifests"
OUT = M / "study50k"
OUT.mkdir(exist_ok=True)
SOURCES = {
    "ruler": M / "ruler_qwen3-4b_50k_s42",
    "longbench": M / "longbench_qwen3-4b",
    "pg19": M / "pg19_qwen3-4b_s42",
}
final = (ROOT / "configs/final_test.yaml").read_text(encoding="utf-8")
header = final.split("benchmarks:")[0]
methods = "methods:" + final.split("methods:", 1)[1]


def cell(r):
    m = r.get("metadata", {})
    return (r["task"], m.get("context_length"))


def bench_block(name, path):
    p = path.relative_to(ROOT).as_posix()
    if name == "ruler":
        return (f"  - name: ruler\n    split_manifest: {p}\n"
                "    tasks: [vt, niah_multivalue, niah_multiquery, qa_1, qa_2]\n"
                "    context_lengths: [4096, 8192, 16384]\n    max_new_tokens: 128\n")
    if name == "longbench":
        return (f"  - name: longbench\n    split_manifest: {p}\n"
                "    tasks: [hotpotqa, 2wikimqa, multifieldqa_en, qasper]\n"
                "    context_lengths: [4096, 8192, 16384]\n")
    if name == "lb16":
        # musique and narrativeqa only have 16K cases, and a config may name longbench once,
        # so they run as their own config.
        return (f"  - name: longbench\n    split_manifest: {p}\n"
                "    tasks: [musique, narrativeqa]\n    context_lengths: [16384]\n")
    return (f"  - name: pg19\n    split_manifest: {p}\n"
            "    context_lengths: [4096, 8192, 16384]\n    continuation_tokens: 512\n")


def write(tag, parts, split=True):
    parts = dict(parts)
    extra = parts.pop("lb16", None) if split else None
    n = write(f"lb16_{tag}", {"lb16": extra}, split=False) if extra else 0
    blocks = []
    for name, rows in parts.items():
        path = OUT / f"{name}_{tag}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        blocks.append(bench_block(name, path))
    head = re.sub(r"^name: .*$", f"name: study50k_{tag}", header, flags=re.M)
    cfg = head + "benchmarks:\n" + "\n".join(blocks) + "\n" + methods
    (ROOT / f"configs/study50k_{tag}.yaml").write_text(cfg, encoding="utf-8", newline="\n")
    return n + sum(len(v) for v in parts.values())


shards = [collections.defaultdict(list) for _ in range(K)]
timing = collections.defaultdict(list)
for name, src in SOURCES.items():
    cells = collections.defaultdict(list)
    for f in sorted(src.glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            cells[cell(r)].append(r)
    for key in sorted(cells, key=str):
        rows = cells[key]
        part = name
        if name == "longbench" and key[0] in ("musique", "narrativeqa"):
            if key[1] != 16384:
                print(f"dropped {key}: {len(rows)} cases")
                continue
            part = "lb16"
        timing[part].extend(rows[:2])
        for i, r in enumerate(rows):
            shards[i % K][part].append(r)

total = 0
for i, s in enumerate(shards):
    n = write(f"s{i + 1}of{K}", s)
    total += n
    print(f"shard {i + 1}/{K}: {n} cases")
print(f"timing: {write('timing', timing)} cases; all shards: {total} cases = {total * 9} runs")
