#!/bin/bash
# GPU check of packed storage: packed methods must give the same answers as the fake ones, with stored_bytes.
cd /workspace/kv
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
pip install -q "transformers==5.27.0" "mlx[cuda12]==0.32.4" "mlx-lm==0.32.2" huggingface_hub numpy 2>&1 | tail -1
python -c "from huggingface_hub import snapshot_download;from runners.common import MODEL,REVISION;snapshot_download(MODEL,revision=REVISION)" 2>&1 | tail -1
echo "== checks.packed hf"; python -m checks.packed hf
echo "== checks.packed mlx"; (unset LD_LIBRARY_PATH; python -m checks.packed mlx)
M="B0 U8 P-U8 U4 P-U4 U3 P-U3 U2g32 P-U2g32 Q82 P-Q82 A82 P-A82 S82 P-S82 R82 P-R82 Q82b3 P-Q82b3"
mkdir -p results
for b in ruler pg19; do
  echo "== hf $b $(date)"; python -m study.run --backend hf --bench $b --cases small/$b.jsonl --per-cell 1 --out results/p_${b}_hf.jsonl --methods $M 2>&1 | grep '^\['
  echo "== mlx $b $(date)"; (unset LD_LIBRARY_PATH; python -m study.run --backend mlx --bench $b --cases small/$b.jsonl --per-cell 1 --out results/p_${b}_mlx.jsonl --methods $M 2>&1 | grep '^\[')
done
echo "== DONE $(date)"
