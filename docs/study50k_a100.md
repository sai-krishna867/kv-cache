# KV-cache quantization vs selective precision — 50k-run replication on NVIDIA A100 (MLX-CUDA)

Run 2026-12-09 on Runpod. Code: sai-krishna867/kv-cache with the 8-bit dequantize fix
(PR #1, `src/kvstudy/kv/quantize.py`).
All numbers below come from `results/study50k_merged/comparisons/summary.json` and `results/study50k_merged/comparisons/final_50k.json`,
produced by the repo's own analysis (`summarize_run`, `compare_declared`) on the merged records.

## 1. What was run

- Model: Qwen/Qwen3-4B, revision 1cfa9a7208912126459214e8b04321603b3df60c, BF16, greedy decoding.
- Protocol: the repo's `post_prefill_conversion/v1` (prefill in BF16, convert the context KV cache, then decode).
- Methods (unchanged from `configs/final_test.yaml`, effective bits per element as logged):

| id | what | bits |
|---|---|---|
| B0 | BF16 reference, no conversion | 16 |
| U8 / U4 / U3 | uniform 8/4/3-bit, group 64 | 8.5 / 4.5 / 3.5 |
| U2g32 | uniform 2-bit, group 32 | 3.0 |
| Q82 | selective: top tokens 8-bit, rest 2-bit (score-selected) | 3.494 |
| S82 | selective 8/2: attention sinks + recency window | 3.494 |
| R82 | selective 8/2: random token selection (control) | 3.494 |
| Q82b3 | residual 8/2 at the 3.0-bit budget | 2.997 |

- Data, built locally from pinned upstream sources (`scripts/study50k/build_data_50k.sh`), disjoint from the repo's bundled dev/test splits:
  - RULER (commit db43f92): vt, niah_multivalue, niah_multiquery, qa_1, qa_2 × 4K/8K/16K × 300 = 4,500 cases, seed 42.
  - LongBench (data rev 5e628be): hotpotqa, 2wikimqa, musique, multifieldqa_en, qasper, narrativeqa, bucketed at 4K/8K/16K = 774 cases.
  - PG-19 test split, 100 books, seed 42, 512 continuation tokens = 285 cases.
- **5,559 cases × 9 methods = 50,031 runs. All 50,031 finished with status ok; every case has all 9 methods.**
  (The original Mac study: 12,366 runs on the bundled test split.)

## 2. Hardware and execution

- NVIDIA A100-SXM4-80GB, Runpod Secure Cloud, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`,
  Python 3.12.3, mlx 0.32.4 with the CUDA 12 backend (`mlx[cuda12]`), mlx-lm 0.32.2, transformers 5.22.2.
  Full `pip freeze`, `nvidia-smi -q`, OS and model file list per pod: `results/study50k_pods/*/env.txt`.
- Two copies of the runner per GPU (≈1.75× one copy's throughput; GPU at 94–100%, ~30 GB of 80 GB used).
- Session 1 (started 16:55Z, about 64 min billed per pod): 3 pods, 6 shards, 18,405 runs, stopped early to stay in budget.
- Session 2 (started 18:11Z, about 84 min billed per pod): 3 pods, the 3,519 cases not yet run by all 9 methods (`scripts/study50k/make_rest_50k.py`), 31,671 runs.
- Mean timed seconds per run as logged (prefill + conversion + decode, with 2 copies sharing a GPU;
  the repo labels these "quality_simulated wall-clock; not a systems measurement"):

| | 4K | 8K | 16K |
|---|---|---|---|
| RULER | 1.03 | 1.61 | 3.18 |
| LongBench | 0.94 | 1.19 | 2.32 |
| PG-19 | 0.54 | 0.96 | 2.26 |

- Aggregate throughput: about 1.4–2.3 runs/s per A100 depending on the mix (RULER 16K slowest).
- Cost: Runpod pod billing shows $16.23 for the 6 study pods ($7.01 session 1, $9.22 session 2) and $0.56 for 4 short test pods, $16.79 in total. The account balance fell $18.46 ($19.84 → $1.38); the $1.67 gap is not itemised in pod billing and was not traced.
- Stability: 9 segmentation faults inside MLX-CUDA across 7.4 billed A100-hours (3 × 1.06 h + 3 × 1.40 h). Each was recovered with the repo's
  `kvstudy resume`, which reran only the in-flight run. No record has a non-ok status.

## 3. Results (test split, all lengths pooled unless stated)

RULER, string match 0–100, higher is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 85.38 | 85.05 | 84.95 | 81.12 | 62.75 | 75.91 | 77.19 | 67.85 | 73.51 | 1500 |
| 8K | 83.20 | 82.92 | 82.40 | 80.38 | 56.81 | 73.16 | 68.04 | 64.92 | 70.71 | 1500 |
| 16K | 81.94 | 81.87 | 80.86 | 78.76 | 52.23 | 70.03 | 61.90 | 61.46 | 67.34 | 1500 |
| all | 83.51 | 83.28 | 82.74 | 80.09 | 57.26 | 73.03 | 69.04 | 64.74 | 70.52 | 4500 |

RULER per task (all lengths): vt, niah_multiquery stay ≥ 96 for everything except U2g32, S82, R82;
qa_1 and qa_2 are where every 3-bit-and-below method loses most (see `docs/study50k_tables.txt`).

LongBench, F1 0–100, higher is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 50.54 | 50.21 | 50.74 | 51.99 | 28.75 | 37.80 | 39.82 | 38.27 | 35.18 | 132 |
| 8K | 48.51 | 48.62 | 47.85 | 46.19 | 26.94 | 34.07 | 39.70 | 33.84 | 33.07 | 305 |
| 16K | 42.90 | 42.62 | 43.39 | 40.86 | 26.98 | 32.63 | 35.09 | 31.40 | 30.22 | 337 |
| all | 46.41 | 46.28 | 46.40 | 44.86 | 27.27 | 34.08 | 37.71 | 33.53 | 32.19 | 774 |

PG-19, mean NLL in nats per scored token, lower is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 2.78 | 2.78 | 2.79 | 2.84 | 2.96 | 2.87 | 2.81 | 2.91 | 2.88 | 99 |
| 8K | 2.74 | 2.74 | 2.76 | 2.81 | 2.95 | 2.89 | 2.76 | 3.03 | 2.97 | 95 |
| 16K | 2.78 | 2.78 | 2.80 | 2.83 | 3.09 | 2.95 | 2.84 | 2.99 | 2.98 | 91 |
| all | 2.77 | 2.77 | 2.78 | 2.83 | 3.00 | 2.90 | 2.80 | 2.97 | 2.94 | 285 |

### Declared comparisons (frozen in `configs/comparison_final.yaml`; paired by case, 95% bootstrap CI clustered by source document, Holm-corrected per benchmark)

| comparison | RULER diff [CI] | LongBench diff [CI] | PG-19 NLL diff [CI] |
|---|---|---|---|
| Q82b3 vs U2g32 (3.0 bits) | +13.26 [+12.27, +14.25] | +4.92 [+2.93, +6.95] | −0.057 [−0.067, −0.046] |
| S82 vs U3 (3.5 bits) | −11.05 [−12.15, −9.94] | −7.15 [−9.65, −4.68] | −0.027 [−0.032, −0.022] |
| Q82 vs U3 (3.5 bits) | −7.05 [−8.09, −6.04] | −10.78 [−13.35, −8.23] | +0.073 [+0.065, +0.081] |
| Q82 vs R82 (selection vs random) | +8.29 [+7.38, +9.21] | +0.54 [−1.37, +2.49], p_holm 0.58 | −0.070 [−0.079, −0.061] |
| S82 vs R82 | +4.30 [+3.34, +5.26] | +4.18 [+2.01, +6.39] | −0.170 [−0.182, −0.159] |

All rows are significant after Holm (p_holm < 0.001) except Q82 vs R82 on LongBench. For PG-19 a negative difference is better.

### Findings

1. 8-bit uniform (U8) is indistinguishable from BF16 everywhere (with the float32-dequantize fix).
2. At 3.0 bits, residual 8/2 (Q82b3) beats uniform 2-bit by +13.3 RULER points and +4.9 LongBench F1, and is better on PG-19.
3. At 3.5 bits, plain uniform 3-bit (U3) beats every selective 8/2 variant on RULER and LongBench.
   Only S82 (sinks + recency) beats U3 on PG-19 perplexity (−0.027 nats).
4. Choosing which tokens keep 8 bits matters: Q82 beats random selection by +8.3 RULER points; S82 beats random on all three benchmarks.
5. Damage from low-bit methods grows with context length (U2g32 RULER: 62.8 → 52.2 from 4K to 16K; S82: 77.2 → 61.9).

### Replication of the original Apple-Silicon (Metal) study

Pooled scores from the repo's own `results/final_test` (Mac, 12,366 runs, different test cases) against this run:

| | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 |
|---|---|---|---|---|---|---|---|---|---|
| RULER, Mac | 83.82 | 83.44 | 83.36 | 80.25 | 56.50 | 74.13 | 69.98 | 64.28 | 71.61 |
| RULER, A100 | 83.51 | 83.28 | 82.74 | 80.09 | 57.26 | 73.03 | 69.04 | 64.74 | 70.52 |
| LongBench, Mac | 48.46 | 48.20 | 47.95 | 47.27 | 27.83 | 35.76 | 38.62 | 34.39 | 34.56 |
| LongBench, A100 | 46.41 | 46.28 | 46.40 | 44.86 | 27.27 | 34.08 | 37.71 | 33.53 | 32.19 |
| PG-19, Mac | 2.75 | 2.75 | 2.77 | 2.82 | 2.98 | 2.89 | 2.79 | 2.95 | 2.93 |
| PG-19, A100 | 2.77 | 2.77 | 2.78 | 2.83 | 3.00 | 2.90 | 2.80 | 2.97 | 2.94 |

Every method ranks the same on both backends, and RULER/PG-19 agree to within about 1 point / 0.02 nats.
LongBench is about 1–2 F1 lower on A100 for every method. That gap is uniform across methods, which points to
the new, larger case sample rather than the backend; this was not tested separately.

## 4. Deviations from the original protocol (state these in the paper)

1. **Backend:** MLX CUDA instead of Metal. MLX CPU/CUDA `affine_dequantize` rounds twice in BF16, so the 8-bit
   conversion failed the repo's own error bound; fixed by dequantizing in float32 and rounding once (PR #1).
   Systems/memory measurements (`systems_real`) were not run: `quantized_matmul` has no CUDA kernel for these shapes.
2. **Cases:** a new, larger test sample (RULER 300 per cell vs the bundled split; full LongBench buckets; 100 PG-19 books),
   built disjoint from the bundled dev/test splits.
3. **Dropped:** 2 musique cases at 8K (a cell too small to run as its own grid); LongBench 4K/8K cells for musique and
   narrativeqa do not exist in the source data.
4. **Splitting:** the study ran as many config files (6 shards, side configs, then per-task "rest" configs). Every config
   uses the same model, methods, protocol, prompts and code; only the case lists differ. Cases that a first-session
   run had partly covered (7) were rerun whole in session 2; the merge keeps one record per (method, case), so 45
   duplicate records were dropped (`results/study50k_merged/shard_index.json`).
5. **Two hardware sessions:** different A100 hosts (kernels 6.8.0-138 and -149). Results were not mixed within a
   case except for 7 cases partly covered in session 1.
6. **Crashes:** 9 MLX-CUDA segfaults were recovered with `kvstudy resume`; no other retries.

## 5. Files in this repo

- `results/study50k_merged/`: the merged run, holding:
  - `methods/<id>/results.jsonl`: all 50,031 records, with prediction, references, score, token counts and timings.
  - `comparisons/summary.json`, `comparisons/final_50k.json` and `comparisons/figures/*.png`.
  - `report.html`.
  - `manifest.json`: code fingerprint, dataset hashes and packages.
  - `shard_index.json`: which run directory each record came from.
- `results/study50k_pods/<pod>/`: what each pod produced, except the per-run `results.jsonl`, which are all in the merged run.
  - `pod_*` are session 1; `rest_pod_*` are session 2.
  - Contents: worker logs (`logs/worker_*.log`), GPU use every 15 s (`logs/gpu.csv`), `env.txt` (pip freeze, `nvidia-smi -q`, OS), the scripts that ran, and each run directory's `manifest.json`, `events.jsonl` and `resolved_config.yaml` (`runs/`).
- `configs/study50k_*.yaml`, `configs/rest_order_w*.txt`: every config that ran.
- `scripts/study50k/`:
  - `build_data_50k.sh`: builds the data from pinned upstream sources.
  - `make_shards_50k.py`: session-1 shards.
  - `make_rest_50k.py`: session-2 configs for unfinished cases.
  - `merge_50k.py`: merge plus the repo's own analysis.
  - `pod/*.sh`: the Runpod pod scripts and `merge_docker.sh`.
- `scripts/study50k/data_manifests.sha256`: SHA-256 of every case manifest used.
  - The manifests themselves (about 600 MB) are not committed.
  - `build_data_50k.sh` followed by `make_shards_50k.py` rebuilds them, and the hashes confirm they match.
  - The same hashes are also in each run's `manifest.json`.
- `docs/study50k_tables.txt`, `docs/study50k_run_stats.txt`: the full tables and coverage counts.

### Reproduce the analysis without rerunning

Every record is committed, so you can recompute the tables and the declared comparisons with no GPU:

```
uv sync
kvstudy compare results/study50k_merged/comparison_final_50k.yaml
```

To redo the merge from raw pod outputs, run `scripts/study50k/merge_50k.py <out> <results dirs...>`.
The raw pod outputs are the `final*.tgz` archives kept outside the repo.
