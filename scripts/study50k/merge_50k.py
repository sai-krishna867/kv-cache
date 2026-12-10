"""Merge the 50k-study shard run directories into one run directory and analyze it.

Usage: python merge_50k.py <out dir> <results root> [<results root> ...]
Each <results root> holds study50k_*/<run_id>/ directories (main shards, lbpg, lb16, hq, rest configs).
The merged directory gets shard 1's manifest and resolved config, every method's
results.jsonl concatenated across shards, and then the repo's own analysis
(summarize_run -> summary.json + report.html, plot_run, compare_declared with the
frozen final comparisons). A shard_index.json records which run directory each
record came from.
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from kvstudy.analysis.compare import compare_declared, summarize_run
from kvstudy.analysis.plots import plot_run
from kvstudy.config import load_comparison_config

out, roots = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
runs = sorted((p for root in roots for p in root.glob("study50k_*/*")
               if (p / "manifest.json").exists() and "timing" not in p.parent.name), key=lambda p: (p.parent.name, p.name))
base = next(p for p in runs if p.parent.name == "study50k_s1of6")
out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
manifest["run_id"] = "study50k_merged"
manifest["merged_from"] = [f"{p.parent.name}/{p.name}" for p in runs]
(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
shutil.copy(base / "resolved_config.yaml", out / "resolved_config.yaml")

index, seen, status = {}, {}, Counter()
for method_id, rel in manifest["methods"].items():
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(dest, "w", encoding="utf-8", newline="\n") as f:
        for run in runs:
            src = run / rel
            if not src.exists():
                continue
            for line in open(src, encoding="utf-8"):
                r = json.loads(line)
                # The lbpg/lb16 side runs can overlap a main shard that reached LongBench too:
                # an example belongs to the first run directory that has it (all of that run's
                # attempts are kept, so latest_attempts still applies); later copies are skipped.
                key = (method_id, r["example_id"])
                if seen.setdefault(key, run) != run:
                    status[(method_id, "duplicate_skipped")] += 1
                    continue
                status[(method_id, r["status"])] += 1
                f.write(line if line.endswith("\n") else line + "\n")
                n += 1
        index[method_id] = n
(out / "shard_index.json").write_text(json.dumps({"runs": manifest["merged_from"], "records_per_method": index}, indent=2), encoding="utf-8")
print("records per method:", index)
print("status:", dict(status))

summarize_run(out)
for p in plot_run(out):
    print("wrote", p)
cfg_text = Path("configs/comparison_final.yaml").read_text(encoding="utf-8")
cfg_path = out / "comparison_final_50k.yaml"
cfg_path.write_text(cfg_text.replace("results/final_test/2026-12-05T211917Z_9e61de81", out.as_posix()).replace("name: final", "name: final_50k"), encoding="utf-8")
compare_declared(load_comparison_config(cfg_path))
print("done:", out)
