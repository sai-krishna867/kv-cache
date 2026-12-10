"""Run every case x method of one benchmark, appending one JSON row per run. Rerun the same command to resume.

python -m study.run --backend hf --bench ruler --cases data/.../ruler_test.jsonl --out results/ruler_hf.jsonl
"""

import argparse
import importlib
import json
import os
import platform
import time
from importlib import metadata

from benchmarks.load import load
from methods.all import METHODS, PACKED
from runners.common import MODEL, REVISION, run_case


def finished(out):
    """(example_id, method) pairs already done ok; cuts a half-written last line from a crash."""
    if not os.path.exists(out):
        return set()
    with open(out, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    return {(r["example_id"], r["method"]) for r in rows if r["status"] == "ok"}


def versions():
    found = {}
    for package in ("mlx", "mlx-lm", "torch", "transformers"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mlx", "hf"], required=True)
    p.add_argument("--bench", choices=["ruler", "longbench", "pg19"], required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--lengths", nargs="*", type=int)
    p.add_argument("--per-cell", type=int)
    p.add_argument("--methods", nargs="*", help="default: METHODS in methods/all.py; PACKED ones by name")
    args = p.parse_args()

    backend = importlib.import_module(f"runners.{args.backend}_runner")
    bench = importlib.import_module(f"benchmarks.{args.bench}")
    methods = {m: {**METHODS, **PACKED}[m] for m in args.methods} if args.methods else METHODS
    cases = load(args.cases, args.tasks, args.lengths, args.per_cell)
    done = finished(args.out)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".info.jsonl", "a", encoding="utf-8") as f:  # one line per start or resume
        info = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": MODEL, "revision": REVISION,
                "machine": platform.platform(), "python": platform.python_version(), "packages": versions(), **vars(args)}
        f.write(json.dumps(info) + "\n")

    model, tokenizer = backend.load_model()
    for i, case in enumerate(cases, 1):
        todo = {n: m for n, m in methods.items() if (case["example_id"], n) not in done}
        if not todo:
            continue
        try:
            rows = [dict(r, status="ok") for r in run_case(backend, model, tokenizer, bench, case, todo)]
        except Exception as e:  # recorded as failed, never as a score of 0; rerun retries it
            rows = [{"example_id": case["example_id"], "method": n, "status": "failed", "error": repr(e)} for n in todo]
        with open(args.out, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"[{i}/{len(cases)}] {case['example_id']}: " + " ".join(f"{r['method']}={r.get('score')}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
