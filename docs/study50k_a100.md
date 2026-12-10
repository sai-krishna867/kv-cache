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

- Data, built locally from pinned upstream sources (`scripts/study50k/build_data_50k.sh`). Each case keeps a dev/test label; the set is NOT disjoint from the repo's bundled splits (see section 3):
  - RULER (commit db43f92): vt, niah_multivalue, niah_multiquery, qa_1, qa_2 × 4K/8K/16K × 300 = 4,500 cases, seed 42.
  - LongBench (data rev 5e628be): hotpotqa, 2wikimqa, musique, multifieldqa_en, qasper, narrativeqa, bucketed at 4K/8K/16K = 774 cases.
  - PG-19 test split, 100 books, seed 42, 512 continuation tokens = 285 cases.
- **5,559 cases × 9 methods = 50,031 runs. All 50,031 finished with status ok; every case has all 9 methods.**
  (The original Mac study: 12,366 runs on the bundled test split, all of them included here.)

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

## 3. Results (test split only)

**Correction (2026-12-10).** An earlier version of this section pooled 1,117 cases labelled `dev`
(RULER 895, LongBench 170, PG-19 52) with the test cases and called the data disjoint from the bundled splits.
It is not: the run contains every case of the Mac study's test split (see the replication section).
All numbers below use `split == "test"` only: RULER 3,605, LongBench 604, PG-19 233 cases.
They come from `scripts/study50k/test_only.py` (output: `docs/study50k_test_only.txt`).
`comparisons/summary.json` and `comparisons/final_50k.json` are unchanged and still pool dev with test.

RULER, string match 0–100, higher is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 84.60 | 84.27 | 84.12 | 80.51 | 62.44 | 76.02 | 76.96 | 67.92 | 73.79 | 1206 |
| 8K | 82.62 | 82.37 | 82.00 | 79.33 | 57.43 | 73.31 | 68.01 | 65.66 | 70.63 | 1197 |
| 16K | 81.85 | 81.73 | 80.86 | 78.66 | 51.95 | 69.74 | 61.44 | 61.81 | 67.40 | 1202 |
| all | 83.02 | 82.79 | 82.33 | 79.50 | 57.28 | 73.03 | 68.81 | 65.13 | 70.61 | 3605 |

RULER per task: vt and niah_multiquery stay high for most methods; qa_1 and qa_2 are where every
3-bit-and-below method loses most (pooled per-task tables: `docs/study50k_tables.txt`).

LongBench, F1 0–100, higher is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 48.26 | 47.61 | 47.03 | 48.74 | 29.62 | 37.08 | 38.52 | 37.52 | 34.33 | 92 |
| 8K | 48.05 | 48.18 | 47.43 | 45.49 | 25.95 | 32.17 | 38.46 | 32.62 | 31.09 | 263 |
| 16K | 44.30 | 44.14 | 44.78 | 41.98 | 27.03 | 32.77 | 35.51 | 31.96 | 30.55 | 249 |
| all | 46.54 | 46.43 | 46.28 | 44.54 | 26.96 | 33.16 | 37.25 | 33.09 | 31.36 | 604 |

PG-19, mean NLL in nats per scored token, lower is better:

| length | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| 4K | 2.76 | 2.76 | 2.77 | 2.82 | 2.93 | 2.84 | 2.78 | 2.88 | 2.86 | 80 |
| 8K | 2.72 | 2.72 | 2.74 | 2.79 | 2.93 | 2.87 | 2.74 | 3.00 | 2.95 | 78 |
| 16K | 2.78 | 2.78 | 2.80 | 2.84 | 3.09 | 2.95 | 2.84 | 2.98 | 2.98 | 75 |
| all | 2.75 | 2.75 | 2.77 | 2.82 | 2.98 | 2.89 | 2.79 | 2.95 | 2.93 | 233 |

### Declared comparisons (pairs from `configs/comparison_final.yaml`; test split; paired by case, 95% bootstrap range resampling whole source documents, Holm-corrected per benchmark)

| comparison | RULER diff [CI] | LongBench diff [CI] | PG-19 NLL diff [CI] |
|---|---|---|---|
| Q82b3 vs U2g32 (3.0 bits) | +13.33 [+12.21, +14.49] | +4.41 [+2.14, +6.67] | −0.056 [−0.067, −0.044] |
| S82 vs U3 (3.5 bits) | −10.69 [−11.93, −9.46] | −7.29 [−10.26, −4.43] | −0.028 [−0.034, −0.021] |
| Q82 vs U3 (3.5 bits) | −6.47 [−7.62, −5.35] | −11.38 [−14.27, −8.55] | +0.070 [+0.062, +0.080] |
| Q82 vs R82 (selection vs random) | +7.90 [+6.88, +8.94] | +0.07 [−2.15, +2.28], p_holm 0.95 | −0.069 [−0.080, −0.059] |
| S82 vs R82 | +3.68 [+2.64, +4.77] | +4.16 [+1.65, +6.69] | −0.167 [−0.180, −0.154] |

All rows are significant after Holm (p_holm ≤ 0.002) except Q82 vs R82 on LongBench. For PG-19 a negative difference is better.
The same bootstrap with the dev cases pooled back in reproduces the repo's `final_50k.json` to within bootstrap noise (checked 2026-12-10).

### Findings

1. 8-bit uniform (U8) is indistinguishable from BF16 everywhere (with the float32-dequantize fix).
2. At 3.0 bits, residual 8/2 (Q82b3) beats uniform 2-bit by +13.3 RULER points and +4.4 LongBench F1, and is better on PG-19.
3. At 3.5 bits, plain uniform 3-bit (U3) beats every selective 8/2 variant on RULER and LongBench.
   Only S82 (sinks + recency) beats U3 on PG-19 perplexity (−0.028 nats).
4. Choosing which tokens keep 8 bits matters on RULER (Q82 beats random by +7.9 points) and PG-19; on LongBench Q82 ties random. S82 beats random on all three benchmarks.
5. Damage from low-bit methods grows with context length (U2g32 RULER: 62.4 → 52.0 from 4K to 16K; S82: 77.0 → 61.4).

### Replication of the original Apple-Silicon (Metal) study

Every one of the Mac study's 12,366 runs (1,374 test cases) is also in this run under the same example id with the
same references, so the two backends can be compared case by case. Mean scores on exactly those cases:

| | B0 | U8 | U4 | U3 | U2g32 | Q82 | S82 | R82 | Q82b3 |
|---|---|---|---|---|---|---|---|---|---|
| RULER, Mac (601) | 83.82 | 83.44 | 83.36 | 80.25 | 56.50 | 74.13 | 69.98 | 64.28 | 71.61 |
| RULER, A100 (same 601) | 83.74 | 83.53 | 83.32 | 80.27 | 56.96 | 74.08 | 69.83 | 64.43 | 70.73 |
| LongBench, Mac (540) | 48.46 | 48.20 | 47.95 | 47.27 | 27.83 | 35.76 | 38.62 | 34.39 | 34.56 |
| LongBench, A100 (same 540) | 48.69 | 48.53 | 48.28 | 47.06 | 28.29 | 34.87 | 39.07 | 34.40 | 32.97 |
| PG-19, Mac (233) | 2.75 | 2.75 | 2.77 | 2.82 | 2.98 | 2.89 | 2.79 | 2.95 | 2.93 |
| PG-19, A100 (same 233) | 2.75 | 2.75 | 2.77 | 2.82 | 2.98 | 2.89 | 2.79 | 2.95 | 2.93 |

On the same cases the backends agree to within about 1 point (RULER), 1.6 F1 (LongBench) and are identical to two decimals on PG-19.
Identical predictions: B0 97% (RULER) / 95% (LongBench), falling to about 50–75% for the 2-bit and 8/2 methods,
so individual answers differ between backends even when the means agree.
The earlier claim that LongBench is 1–2 F1 lower on A100 was a case-mix effect: on the shared cases B0 is 48.69 on A100 vs 48.46 on Mac.
New test cases in this run beyond the Mac study: about 3,004 RULER, 64 LongBench and none for PG-19.

## 4. Deviations from the original protocol (state these in the paper)

1. **Backend:** MLX CUDA instead of Metal. MLX CPU/CUDA `affine_dequantize` rounds twice in BF16, so the 8-bit
   conversion failed the repo's own error bound; fixed by dequantizing in float32 and rounding once (PR #1).
   Systems/memory measurements (`systems_real`) were not run: `quantized_matmul` has no CUDA kernel for these shapes.
2. **Cases:** a larger sample (RULER 300 per cell; full LongBench buckets; 100 PG-19 books) that contains every
   Mac test case plus 1,117 dev-labelled cases. Results above use the test label only.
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
- `docs/study50k_tables.txt`, `docs/study50k_run_stats.txt`: the full tables (dev and test pooled) and coverage counts.
- `scripts/study50k/test_only.py` and its output `docs/study50k_test_only.txt`: the test-only tables, comparisons and Mac overlap in section 3.

### Reproduce the analysis without rerunning

Every record is committed, so you can recompute the tables and the declared comparisons with no GPU:

```
uv sync
kvstudy compare results/study50k_merged/comparison_final_50k.yaml
```

To redo the merge from raw pod outputs, run `scripts/study50k/merge_50k.py <out> <results dirs...>`.
The raw pod outputs are the `final*.tgz` archives kept outside the repo.
