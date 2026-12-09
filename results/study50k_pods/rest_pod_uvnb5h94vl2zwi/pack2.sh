#!/bin/bash
[ -f /workspace/PACKED ] && exit 0
cd /workspace; cp /workspace/*.sh /workspace/pipeline.log /workspace/deadline.log out/ 2>/dev/null; cp /workspace/killtimer.log out/logs/ 2>/dev/null
tar czf /workspace/final2_$RUNPOD_POD_ID.tgz out kv-cache/results kv-cache/configs kv-cache/data/manifests/study50k/rest && date -u +%FT%TZ > /workspace/PACKED
