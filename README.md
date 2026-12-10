# KV-cache precision study (simple version)

Does a language model still answer correctly when the numbers it remembers about the text it has read
(its KV cache) are stored with fewer bits? Model: Qwen3-4B. Benchmarks: RULER, LongBench, PG-19.

The same code runs on two libraries:
- **MLX** (`--backend mlx`): fast on a Mac; runs on NVIDIA through `mlx[cuda12]`.
- **Hugging Face / PyTorch** (`--backend hf`): NVIDIA, Mac (MPS) or CPU.

## Folders

| folder | what is in it |
|---|---|
| `runners/` | load the model, read the context once, copy the cache, answer or score (`common.py` is shared) |
| `ops/` | the few cache operations the methods need, once per library, with the same names |
| `methods/` | one file per technique; `all.py` lists every method by name |
| `packed/` | the same methods really stored small (see below) |
| `benchmarks/` | read cases, build prompts, score answers; `official/` holds the benchmarks' own scoring code |
| `study/run.py` | run every case × method, one JSON row per run; rerun the same command to resume |
| `analysis/` | `tables.py` (means) and `compare.py` (paired differences, 95% range, Holm) |
| `checks/` | `rounding.py` (MLX and PyTorch round the same) and `packed.py` (packed = fake, and how small) |
| `small/` | 10 test cases and the script used for the GPU smoke test |

## Methods

| name | what it does | bits per number |
|---|---|---|
| B0 | nothing (BF16) | 16 |
| U8, U4, U3 | every token rounded to 8 / 4 / 3 bits, groups of 64 | 8.5 / 4.5 / 3.5 |
| U2g32 | every token at 2 bits, groups of 32 | 3.0 |
| Q82 | 16.4% of tokens per head at 8 bits, the rest at 2; picked by rounding error (`residual.py`) | 3.494 |
| A82 | same, picked by how much attention the last 32 context tokens pay them (`attention.py`) | 3.494 |
| S82 | same, picked as the first 4 tokens plus the most recent ones (`sinks_recency.py`) | 3.494 |
| R82 | same, picked at random (the control, `random_pick.py`) | 3.494 |
| Q82b3 | like Q82 with 8.2% kept | 2.997 |

New tokens (the question and the answer) are rounded to 8 bits; the newest 512 stay there and older
ones drop to the method's low bits (`methods/window.py`).

## Fake (simulated) and packed (real) storage

`methods/` round the numbers and put them back in the normal BF16 cache ("fake quantization"): quality
is exactly what low-bit storage gives, but no memory is saved. `packed/` stores the same numbers as
real packed codes and unpacks them just before each attention step. The answers are identical
(`checks/packed.py` checks this number for number); the cache really shrinks, and each row gets
`stored_bytes`. Packed names start with `P-` (`P-U4`, `P-Q82`, ...) and run only when named with `--methods`.
Unpacking every step is slower than BF16; it shows the memory saving, not a fast kernel.

## Run

```
python -m study.run --backend hf --bench ruler --cases small/ruler.jsonl --out results/ruler_hf.jsonl
python -m study.run --backend hf --bench ruler --cases small/ruler.jsonl --out results/ruler_hf.jsonl --methods U4 P-U4
python -m analysis.tables results/*.jsonl
python -m analysis.compare results/*.jsonl --split test
python -m checks.rounding   # MLX on CPU + PyTorch
python -m checks.packed hf  # or mlx
```

MLX on NVIDIA: `pip install "mlx[cuda12]==0.32.4" "mlx-lm==0.32.2"` and `unset LD_LIBRARY_PATH` first.
Case files (one JSON case per line, with `split` dev/test) are built from the upstream benchmarks; they are
not in the repo (see `.gitignore`), except the 10 cases in `small/`.
