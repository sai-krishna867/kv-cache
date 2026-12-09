E1=1796846880; while [ $(date +%s) -lt $E1 ] && [ ! -f /workspace/PACKED ]; do sleep 10; done
[ -f /workspace/PACKED ] || { touch /workspace/out/STOPPED_AT_DEADLINE; pkill -f "start[.]sh"; pkill -f "worker[.]sh"; pkill -f "bin/[k]vstudy"; sleep 5; bash /workspace/pack2.sh; }
E2=1796847300; while [ $(date +%s) -lt $E2 ]; do sleep 10; done; runpodctl remove pod $RUNPOD_POD_ID
