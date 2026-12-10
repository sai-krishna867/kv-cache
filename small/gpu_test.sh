#!/bin/bash
# GPU smoke test of the rewrite: rounding check, then every benchmark x method on both backends.
cd /workspace/kv
export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
echo "== install $(date)"
pip install -q "transformers>=5" "mlx[cuda12]==0.32.4" "mlx-lm==0.32.2" huggingface_hub numpy 2>&1 | tail -3
python -c "import transformers,torch;print('transformers',transformers.__version__,'torch',torch.__version__,torch.cuda.is_available())"
echo "== model $(date)"
python -c "from huggingface_hub import snapshot_download;from runners.common import MODEL,REVISION;print(snapshot_download(MODEL,revision=REVISION))"
echo "== rounding $(date)"
(unset LD_LIBRARY_PATH; python -m checks.rounding)
mkdir -p results
for b in ruler longbench pg19; do
  echo "== hf $b $(date)"
  python -m study.run --backend hf --bench $b --cases small/$b.jsonl --out results/${b}_hf.jsonl 2>&1 | tail -15
  echo "== mlx $b $(date)"
  (unset LD_LIBRARY_PATH; python -m study.run --backend mlx --bench $b --cases small/$b.jsonl --out results/${b}_mlx.jsonl 2>&1 | tail -15)
done
echo "== tables $(date)"
python -m analysis.tables results/*_hf.jsonl
(unset LD_LIBRARY_PATH; python -m analysis.tables results/*_mlx.jsonl)
echo "== DONE $(date)"
