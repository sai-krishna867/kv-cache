#!/bin/bash
# usage: pipeline2.sh <runpodctl code> <worker> <worker>  (second session: remaining cases only)
CODE=$1; shift; WS="$*"
set -x
T0=$(date +%s)
# hard stop for the $19 cap: at T0+5100 s stop all runs and pack what exists
(sleep 5100; touch /workspace/out/STOPPED_AT_DEADLINE; pkill -f 'worker[.]sh'; pkill -f 'bin/[k]vstudy'; sleep 5; bash /workspace/pack2.sh) > /workspace/deadline.log 2>&1 &
unset LD_LIBRARY_PATH
mkdir -p /workspace/out/logs; cd /workspace
date -u +%FT%TZ > /workspace/out/logs/setup_start.txt
pip install -q uv huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/workspace/hf
(hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c > /workspace/out/logs/download.log 2>&1) &
git clone -q -b fix/dequantize-float32-rounding https://github.com/saiharsha03/kv-cache
cd kv-cache
uv sync --all-groups -q
uv pip install -q 'mlx[cuda12]==0.32.4'
runpodctl receive "$CODE"
tar xzf study50k_rest.tgz
wait
{ echo "utc: $(date -u +%FT%TZ)"; echo "pod: $RUNPOD_POD_ID dc: $RUNPOD_DC_ID workers: $WS"
  nvidia-smi; nvidia-smi -q | sed -n 1,80p; uname -a; cat /etc/os-release; lscpu | sed -n 1,25p; free -g; df -h /workspace
  echo "repo: $(git remote get-url origin) $(git rev-parse --abbrev-ref HEAD) $(git rev-parse HEAD)"; git status --porcelain | head -40
  .venv/bin/python -c "import mlx.core as mx, sys; print('mlx', mx.__version__, mx.default_device(), 'python', sys.version)"
  echo "--- uv pip freeze"; VIRTUAL_ENV=.venv uv pip freeze
  echo "--- model snapshot"; ls -la /workspace/hf/hub/models--Qwen--Qwen3-4B/snapshots/*/
} > /workspace/out/env.txt 2>&1
date -u +%FT%TZ > /workspace/out/logs/setup_end.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm --format=csv -l 15 > /workspace/out/logs/gpu.csv 2>&1 &
PIDS=""
for w in $WS; do CFGS="$(cat configs/rest_order_w$w.txt)" bash /workspace/worker.sh $w > /workspace/out/logs/worker_w$w.log 2>&1 & PIDS="$PIDS $!"; sleep 15; done
wait $PIDS
echo ALLDONE $(date -u +%FT%TZ) > /workspace/out/ALLDONE
bash /workspace/pack2.sh
