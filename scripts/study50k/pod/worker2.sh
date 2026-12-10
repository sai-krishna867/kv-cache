#!/bin/bash
# usage: CFGS="cfg ..." worker.sh <worker>; runs each config, resuming after MLX-CUDA segfaults.
w=$1
unset LD_LIBRARY_PATH; export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
cd /workspace/kv-cache
for cfg in $CFGS; do
  echo "START $cfg $(date -u +%FT%TZ) $(date +%s)"
  .venv/bin/kvstudy run configs/$cfg.yaml; rc=$?
  echo "RUN EXIT $rc $(date +%s)"
  i=0
  while [ $rc -ne 0 ] && [ $i -lt 20 ]; do
    i=$((i+1)); dir=$(ls -d results/$cfg/*/ 2>/dev/null | tail -1)
    [ -z "$dir" ] && break
    .venv/bin/kvstudy resume "$dir"; rc=$?; echo "RESUME $i EXIT $rc $(date +%s)"
  done
  echo "END $cfg rc=$rc restarts=$i $(date -u +%FT%TZ) $(date +%s)"
done
echo WORKERDONE $(date +%s)
