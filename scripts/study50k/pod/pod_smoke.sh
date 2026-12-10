#!/usr/bin/env bash
# Runs on the RunPod pod: install kv-cache with MLX's CUDA build, then time the smoke run.
set -euo pipefail
cd /workspace
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
[ -d kv-cache ] || git clone https://github.com/sai-krishna867/kv-cache.git
cd kv-cache
export HF_HOME=/workspace/hf
uv sync --all-groups
uv pip install "mlx[cuda12]"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv/bin/python -c "import mlx.core as mx; print('device:', mx.default_device()); print(mx.array([1,2])+1)"
.venv/bin/python scripts/verify_datasets.py
.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
.venv/bin/kvstudy validate configs/smoke.yaml
start=$(date +%s)
.venv/bin/kvstudy run configs/smoke.yaml 2>&1 | tee /workspace/smoke.log
echo "SMOKE_SECONDS=$(( $(date +%s) - start ))"
