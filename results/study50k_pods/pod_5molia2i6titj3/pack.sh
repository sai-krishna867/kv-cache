while [ $(cat /workspace/out/logs/worker_s?.log | grep -c WORKERDONE) -lt 2 ]; do sleep 20; done
cd /workspace; cp /workspace/*.sh /workspace/pipeline.log out/ 2>/dev/null; cp /workspace/killtimer.log out/logs/ 2>/dev/null
tar czf /workspace/final_$RUNPOD_POD_ID.tgz out kv-cache/results kv-cache/configs kv-cache/data/manifests/study50k && date -u +%FT%TZ > /workspace/PACKED
