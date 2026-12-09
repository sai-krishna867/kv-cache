E1=1796845920; while [ $(date +%s) -lt $E1 ]; do sleep 10; done
touch /workspace/out/STOPPED_AT_DEADLINE; pkill -f "start[.]sh"; pkill -f "worker[.]sh"; pkill -f "bin/[k]vstudy"; sleep 5; bash /workspace/pack2.sh
E2=1796846640; while [ $(date +%s) -lt $E2 ]; do sleep 10; done; runpodctl remove pod $RUNPOD_POD_ID
