"""Configs for the 50k-study cases not yet run by all 9 methods (second Runpod session).

Usage: python make_rest_50k.py <results dir with pod_*/kv-cache/results> K
Reads every finished record from the first session, keeps the study's cases (the shard
manifests in data/manifests/study50k, musique@8192 already dropped) that any method is
still missing, deals them round-robin per (benchmark, task, length) cell into K workers,
and writes one config per (worker, benchmark, task) whose context_lengths are only the
lengths that worker holds, so no config names an empty cell. Order per worker:
LongBench, PG-19, then RULER (niah_multiquery, qa_1, qa_2), so the benchmarks with no
results yet come first if money runs out. Writes configs/rest_order_w<i>.txt per worker.
"""

import collections
import glob
import json
import re
import sys
from pathlib import Path

prev, K = Path(sys.argv[1]), int(sys.argv[2])
ROOT = Path(__file__).resolve().parents[2]  # repo root
SRC = ROOT / "data/manifests/study50k"
OUT = SRC / "rest"
OUT.mkdir(exist_ok=True)
METHODS = ["B0", "U8", "U4", "U3", "U2g32", "Q82", "R82", "S82", "Q82b3"]

done = collections.defaultdict(set)
for f in glob.glob(str(prev / "pod_*/kv-cache/results/study50k_*/*/methods/*/results.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["status"] == "ok":
            done[r["example_id"]].add(r["method_id"])

cases = {}
for f in sorted(SRC.glob("*_s*of6.jsonl")):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        cases[r["example_id"]] = r
todo = [r for eid, r in cases.items() if not set(METHODS) <= done[eid]]
print(f"study cases {len(cases)}, complete {len(cases) - len(todo)}, to run {len(todo)} = {len(todo) * 9} runs (upper bound)")

cells = collections.defaultdict(list)
for r in todo:
    cells[(r["benchmark"], r["task"], r["metadata"]["context_length"])].append(r)
workers = [collections.defaultdict(list) for _ in range(K)]
i = 0
for key in sorted(cells, key=str):
    for r in cells[key]:
        workers[i % K][(key[0], key[1])].append(r)
        i += 1

final = (ROOT / "configs/final_test.yaml").read_text(encoding="utf-8")
header = final.split("benchmarks:")[0]
methods = "methods:" + final.split("methods:", 1)[1]
EXTRA = {"ruler": "    max_new_tokens: 128\n", "pg19": "    continuation_tokens: 512\n", "longbench": ""}
RANK = {"longbench": 0, "pg19": 1, "ruler": 2}
RULER_ORDER = ["niah_multiquery", "qa_1", "qa_2", "vt", "niah_multivalue"]

for w, groups in enumerate(workers, 1):
    order = []
    keys = sorted(groups, key=lambda k: (RANK[k[0]], RULER_ORDER.index(k[1]) if k[0] == "ruler" else 0, k[1]))
    for bench, task in keys:
        rows = groups[(bench, task)]
        tag = f"{bench}_{task}_w{w}"
        path = OUT / f"{tag}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lengths = sorted({r["metadata"]["context_length"] for r in rows})
        block = f"  - name: {bench}\n    split_manifest: {path.relative_to(ROOT).as_posix()}\n"
        if bench != "pg19":
            block += f"    tasks: [{task}]\n"
        block += f"    context_lengths: [{', '.join(map(str, lengths))}]\n" + EXTRA[bench]
        name = f"study50k_rest_{tag}"
        head = re.sub(r"^name: .*$", f"name: {name}", header, flags=re.M)
        (ROOT / f"configs/{name}.yaml").write_text(head + "benchmarks:\n" + block + "\n" + methods, encoding="utf-8", newline="\n")
        order.append(name)
    (ROOT / f"configs/rest_order_w{w}.txt").write_text(" ".join(order) + "\n", encoding="utf-8", newline="\n")
    print(f"worker {w}: {sum(len(v) for v in groups.values())} cases in {len(order)} configs")
