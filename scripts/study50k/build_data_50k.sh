#!/usr/bin/env bash
# Builds the ~5,560-example dataset for the 50k-run study inside a Linux container.
# Order: LongBench and PG-19 (fixed sizes) first, then RULER sized to fill the rest.
set -euo pipefail
cd /work
export HF_HOME=/work/.hfcache UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
command -v uv >/dev/null || pip install -q uv
uv sync --all-groups -q && VIRTUAL_ENV=/opt/venv uv pip install -q "mlx[cpu]"
PY=/opt/venv/bin/python; KV=/opt/venv/bin/kvstudy
MODEL="--model-id Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c"
/opt/venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c > /dev/null
M=data/manifests
TARGET=${TARGET:-5560}
mkdir -p data/upstream

echo "STEP longbench $(date -u +%T)"
[ -d data/upstream/LongBench ] || git clone -q https://github.com/THUDM/LongBench data/upstream/LongBench
git -C data/upstream/LongBench checkout -q 2e00731f8d0bff23dc4325161044d0ed8af94c1e
/opt/venv/bin/hf download THUDM/LongBench data.zip --repo-type dataset --revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 > /dev/null
[ -f $M/longbench_qwen3-4b/longbench_test.jsonl ] || $KV prepare longbench $MODEL \
  --tasks hotpotqa 2wikimqa musique multifieldqa_en qasper narrativeqa \
  --lengths 4096 8192 16384 --out-dir $M/longbench_qwen3-4b

echo "STEP pg19 $(date -u +%T)"
[ -f $M/pg19_qwen3-4b_s42/pg19_test.jsonl ] || $KV prepare pg19 $MODEL --pg19-split test \
  --lengths 4096 8192 16384 --continuation-tokens 512 --num-books 100 --seed 42 --out-dir $M/pg19_qwen3-4b_s42

count() { cat "$@" 2>/dev/null | wc -l; }
LB=$(count $M/longbench_qwen3-4b/*.jsonl); PG=$(count $M/pg19_qwen3-4b_s42/*.jsonl)
NEED=$(( TARGET - LB - PG ))
PER_CELL=$(( (NEED + 14) / 15 ))   # 5 tasks x 3 lengths
echo "COUNTS longbench=$LB pg19=$PG ruler_needed=$NEED per_cell=$PER_CELL"

echo "STEP ruler $(date -u +%T)"
[ -d data/upstream/RULER ] || git clone -q https://github.com/NVIDIA/RULER data/upstream/RULER
git -C data/upstream/RULER checkout -q db43f92ff634bbce1c33d1fb15858aec4bba509a
J=data/upstream/RULER/scripts/data/synthetic/json
[ -f $J/PaulGrahamEssays.json ] || (cd $J && uv run --project /work --with html2text==2024.2.26 --with beautifulsoup4==4.12.3 python download_paulgraham_essay.py)
[ -f $J/squad.json ] || curl -sSfL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o $J/squad.json
[ -f $J/hotpotqa.json ] || curl -sSfL https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json -o $J/hotpotqa.json
$KV prepare ruler $MODEL --tasks vt niah_multivalue niah_multiquery qa_1 qa_2 \
  --lengths 4096 8192 16384 --num-samples $PER_CELL --seed 42 --out-dir $M/ruler_qwen3-4b_50k_s42 \
  --disjoint-from $M/ruler_qwen3-4b_s42/ruler_dev.jsonl $M/ruler_qwen3-4b_s42/ruler_test.jsonl

RU=$(count $M/ruler_qwen3-4b_50k_s42/*.jsonl)
echo "TOTAL ruler=$RU longbench=$LB pg19=$PG all=$(( RU + LB + PG )) runs_x9=$(( (RU + LB + PG) * 9 ))"
echo BUILD_DONE
