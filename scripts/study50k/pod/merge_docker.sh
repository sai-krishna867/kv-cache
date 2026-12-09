set -e
pip install -q uv
cd /work
export UV_PROJECT_ENVIRONMENT=/opt/venv
uv sync --all-groups -q
VIRTUAL_ENV=/opt/venv uv pip install -q "mlx[cpu]==0.32.4"
roots=$(ls -d /res/pod_*/kv-cache/results /res/rest_pod_*/kv-cache/results 2>/dev/null || true)
/opt/venv/bin/python scripts/study50k/merge_50k.py "$OUT" $roots
