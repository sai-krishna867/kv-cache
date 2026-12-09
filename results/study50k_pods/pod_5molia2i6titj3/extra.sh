#!/bin/bash
# usage: extra.sh <shard>; runs the shard's LongBench+PG-19 (no RULER) and the 16K extra configs
# in parallel with the main worker, so every benchmark is covered if RULER runs out of time.
s=$1
unset LD_LIBRARY_PATH; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
cd /workspace/kv-cache
python3 - "$s" <<'PY'
import re, sys
s = sys.argv[1]
src = open(f"configs/study50k_s{s}of6.yaml").read()
head, rest = src.split("benchmarks:", 1)
blocks, meth = rest.split("methods:", 1)
keep = [b for b in re.split(r"\n(?=  - name: )", blocks) if "name: ruler" not in b]
head = re.sub(r"^name: .*$", f"name: study50k_lbpg_s{s}of6", head, flags=re.M)
open(f"configs/study50k_lbpg_s{s}of6.yaml", "w").write(head + "benchmarks:" + "\n".join(keep).rstrip() + "\n\nmethods:" + meth)
PY
.venv/bin/kvstudy validate configs/study50k_lbpg_s${s}of6.yaml | tail -2
extra="study50k_lbpg_s${s}of6 study50k_lb16_s${s}of6"; [ "$s" = 6 ] && extra="$extra study50k_hq_s6of6"
sed -i 's/for cfg in study50k_s${s}of6 study50k_lb16_s${s}of6; do/for cfg in ${CFGS:-study50k_s${s}of6 study50k_lb16_s${s}of6}; do/' /workspace/worker.sh
CFGS="$extra" bash /workspace/worker.sh $s
