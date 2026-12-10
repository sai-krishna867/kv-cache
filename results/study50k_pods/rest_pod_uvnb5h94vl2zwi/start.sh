unset LD_LIBRARY_PATH; cd /workspace/kv-cache
{ echo "utc: $(date -u +%FT%TZ)"; echo "pod: $RUNPOD_POD_ID dc: $RUNPOD_DC_ID workers: $*"; nvidia-smi; nvidia-smi -q | sed -n 1,80p; uname -a; cat /etc/os-release; lscpu | sed -n 1,25p; free -g
  echo "repo: $(git rev-parse --abbrev-ref HEAD) $(git rev-parse HEAD)"; .venv/bin/python -c "import mlx.core as mx, sys; print('mlx', mx.__version__, mx.default_device(), sys.version)"; echo '--- uv pip freeze'; VIRTUAL_ENV=.venv uv pip freeze; ls -la /workspace/hf/hub/models--Qwen--Qwen3-4B/snapshots/*/; } > /workspace/out/env.txt 2>&1
date -u +%FT%TZ > /workspace/out/logs/setup_end.txt
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm --format=csv -l 15 > /workspace/out/logs/gpu.csv 2>&1 &
PIDS=""
for w in "$@"; do CFGS="$(cat configs/rest_order_w$w.txt)" bash /workspace/worker.sh $w > /workspace/out/logs/worker_w$w.log 2>&1 & PIDS="$PIDS $!"; sleep 15; done
wait $PIDS
echo ALLDONE $(date -u +%FT%TZ) > /workspace/out/ALLDONE
bash /workspace/pack2.sh
