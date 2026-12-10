#!/bin/bash
# usage: worker.sh <shard>; runs the shard's main config then its LongBench-16K config,
# resuming after MLX-CUDA segfaults until the run directory is complete.
s=$1
unset LD_LIBRARY_PATH; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
cd /workspace/kv-cache
for cfg in ${CFGS:-study50k_s${s}of6 study50k_lb16_s${s}of6}; do
  echo "START $cfg $(date -u +%FT%TZ) $(date +%s)"
  .venv/bin/kvstudy run configs/$cfg.yaml; rc=$?
  echo "RUN EXIT $rc $(date +%s)"
  i=0
  while [ $rc -ne 0 ] && [ $i -lt 100 ]; do
    i=$((i+1)); dir=$(ls -d results/$cfg/*/ 2>/dev/null | tail -1)
    if [ -z "$dir" ]; then .venv/bin/kvstudy run configs/$cfg.yaml; else .venv/bin/kvstudy resume "$dir"; fi
    rc=$?; echo "RESUME $i EXIT $rc $(date +%s)"
  done
  echo "END $cfg rc=$rc restarts=$i $(date -u +%FT%TZ) $(date +%s)"
done
echo WORKERDONE $(date +%s)
