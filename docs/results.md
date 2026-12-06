# Results (development and held-out test splits)

All numbers come from Qwen3-4B (revision `1cfa9a72…`, BF16 weights) on an M5 Pro with 24 GB, under protocol `post_prefill_conversion/v1`: the context is prefilled in BF16, the cache is converted, then the question is read and the answer generated through the converted cache. Every figure traces to `results/<run>/methods/<id>/results.jsonl`.

The dev-split results were used to choose methods. The held-out test evaluation, frozen in `configs/final_test.yaml` (12,366 runs) with its declared comparisons in `configs/comparison_final.yaml`, was run once on 2026-12-05; see [Final test](#final-test-held-out-split).

Intervals are 95% paired cluster-bootstrap intervals over `source_id` (10,000 resamples). "p_Holm" is Holm-adjusted over the declared family. A bootstrap p-value of 0 means below 1/10,000.

## Runs

| Run | Directory | Runs | Failures |
|---|---|---|---|
| Uniform sweep (Phase 1 table) | `results/uniform_sweep/2026-11-08T040811Z_e295940f` | 279 | 0 |
| RULER pilot (B0, U4, U3, U2) | `results/ruler_pilot/2026-11-08T065719Z_7c0c3fc8` | 588 | 0 |
| BF16 headroom, harder tasks | `results/ruler_hard_baseline/2026-11-08T072613Z_0c53411a` | 73 | 0 |
| Selective sweep, RULER | `results/selective_sweep/2026-11-08T074130Z_906a5c29` | 1,490 | 0 |
| PG-19 dev | `results/pg19_dev/2026-11-08T170737Z_efa1ed1e` | 364 | 0 |
| LongBench dev | `results/longbench_dev/2026-11-08T172848Z_497614a9` | 707 | 0 |
| systems_real | `results/systems_real/2026-11-08T174255Z_caf1d6c6` | 24 (×4 repeats) | 0 |
| Final test (held-out) | `results/final_test/2026-12-05T211917Z_9e61de81` | 12,366 | 0 |

## Headroom

BF16 scores 100 on `niah_single_1`, `vt`, `niah_multikey_1/2/3` and `niah_multiquery` at 4K–16K, so those cells can only show losses. Cells inside the design's 10–95% band: `qa_1` (50–83), `qa_2` (67–83), `niah_multivalue` (83–98) and LongBench QA (F1 ≈ 48).

## Uniform quantization

Memory per element matches the design table exactly (`b + 32/g`). Pooled over the RULER pilot (147 examples):

| vs B0 | Bits | Score change | Answers changed |
|---|---|---|---|
| U4 | 4.5 | −0.5 [−1.2, 0.0] | 14% |
| U3 | 3.5 | −2.0 [−3.7, −0.7] | 20% |
| U2 | 2.5 | −27.0 [−32.8, −21.7] | 64% |

U4 is close to lossless; U3 loses a little; U2 breaks every task.

## Selective precision at matched memory

Selective methods keep a fraction of context tokens per layer and KV head at high precision; the rest stay at 2 bits. Fractions are set so each method sits at or below its uniform comparator's bytes (3.494 vs 3.5 bits, 2.997 vs 3.0).

### RULER (149 dev examples, 109 sources)

Declared comparisons (`configs/comparison_selective.yaml`):

| Comparison | Bits | Difference | p_Holm |
|---|---|---|---|
| Q82 (residual 8/2) vs U3 | 3.494 vs 3.5 | −11.0 [−16.3, −6.0] | 0.0006 |
| S82 (sinks + recency) vs U3 | 3.494 vs 3.5 | −8.0 [−13.1, −3.2] | 0.0012 |
| R82 (random) vs U3 | 3.494 vs 3.5 | −21.5 [−28.1, −15.4] | <0.0001 |
| Q42 (residual 4/2) vs U3 | 3.498 vs 3.5 | −3.2 [−7.2, +0.5] | 0.12 |
| Q82 vs R82 | equal | +10.5 [+5.0, +16.3] | <0.0001 |
| S82 vs R82 | equal | +13.5 [+8.8, +18.5] | <0.0001 |
| **Q82b3 (residual 8/2) vs U2g32** | **2.997 vs 3.0** | **+10.9 [+5.6, +16.7]** | **<0.0001** |

By task (BF16 score, then change vs BF16):

| Task | B0 | U3 | Q42 | S82 | Q82 | R82 | U2g32 | Q82b3 |
|---|---|---|---|---|---|---|---|---|
| vt | 100 | 0.0 | 0.0 | −10.7 | −0.7 | −22.0 | −32.0 | −2.0 |
| niah_multiquery | 100 | −0.8 | −0.8 | −6.2 | −0.8 | −9.4 | −17.2 | −3.9 |
| niah_multivalue | 91.7 | −6.5 | −5.6 | −13.9 | −18.5 | −24.1 | −33.3 | −18.5 |
| qa_1 | 73.3 | −6.7 | −16.7 | −20.0 | −36.7 | −40.0 | −36.7 | −43.3 |
| qa_2 | 76.7 | −3.3 | −10.0 | −6.7 | −16.7 | −30.0 | −26.7 | −23.3 |

Figure: `results/selective_sweep/…/comparisons/figures/ruler_quality_memory.png`.

### LongBench English QA (101 dev examples, 86 documents; F1)

| vs B0 (F1 48.4) | Bits | F1 change |
|---|---|---|
| U4 | 4.5 | +2.0 [−0.5, +5.2] |
| U3 | 3.5 | −0.5 [−3.8, +2.8] |
| S82 | 3.494 | −8.1 [−14.5, −1.7] |
| Q82 | 3.494 | −9.4 [−16.8, −1.8] |
| R82 | 3.494 | −13.8 [−21.7, −5.8] |
| U2 | 2.5 | −19.1 [−27.2, −10.9] |

### PG-19 (52 dev windows from 19 books; 511 scored tokens each)

| vs B0 (perplexity 16.99) | Bits | Perplexity ratio | ΔNLL per token |
|---|---|---|---|
| U4 | 4.5 | 1.013 | +0.013 [+0.010, +0.016] |
| **S82** | 3.494 | **1.033** | +0.032 [+0.023, +0.041] |
| U3 | 3.5 | 1.058 | +0.057 [+0.051, +0.062] |
| Q82 | 3.494 | 1.151 | +0.141 [+0.121, +0.159] |
| R82 | 3.494 | 1.245 | +0.219 [+0.198, +0.240] |
| U2 | 2.5 | 1.302 | +0.264 [+0.241, +0.286] |

### What the dev data says

- **The answer depends on the budget.** At 3.5 bits, uniform 3-bit beats every 8/2 selective method on RULER and LongBench. At 3.0 bits, residual-selected 8/2 beats uniform 2-bit (group 32) by 10.9 points on RULER.
- **The answer depends on the task.** On exact-string retrieval (`vt`, multi-query), residual selection is nearly lossless even at 3.0 bits. On QA, holding most document tokens at 2 bits costs much more than 3 bits everywhere does. On language modelling (PG-19), sinks + recency at 3.494 bits beats U3.
- **Which tokens are chosen matters.** At equal bytes, residual and sinks + recency both beat random selection by 10–14 points on RULER; random selection is the worst method at every budget.
- **No selector wins everywhere.** Residual is best on retrieval, sinks + recency on PG-19, and uniform on QA at 3.5 bits.

## Final test (held-out split)

Run `results/final_test/2026-12-05T211917Z_9e61de81`: 1,374 test examples (601 RULER, 540 LongBench, 233 PG-19) × 9 methods = 12,366 runs, 0 failed, 0 out of memory, `quality_simulated` mode. That run directory is committed in full: raw per-method records (`methods/<id>/results.jsonl`), summaries, the declared-comparison output (`comparisons/final.json`), figures and an HTML report (`report.html`). Other runs' raw outputs remain local.

Before the run, and before any test result existed, `configs/final_test.yaml` gained LongBench `hotpotqa` (the design's fourth subset) and the uniform reference points `U8` and `U4`. `hotpotqa` was not run on dev. The five declared comparisons in `configs/comparison_final.yaml` were not changed; `U8` and `U4` are reported against BF16 only.

### Pooled scores (difference vs BF16 with 95% interval)

| Method | Bits | RULER | LongBench F1 | PG-19 NLL | PG-19 perplexity |
|---|---|---|---|---|---|
| B0 | 16 | 83.8 | 48.5 | 2.751 | 15.66 |
| U8 | 8.5 | 83.4, −0.4 [−1.1, +0.3] | 48.2, −0.3 [−1.1, +0.5] | 2.752, +0.001 [0.000, +0.001] | 15.67 |
| U4 | 4.5 | 83.4, −0.5 [−1.6, +0.6] | 47.9, −0.5 [−2.0, +1.0] | 2.766, +0.015 [+0.013, +0.016] | 15.89 |
| U3 | 3.5 | 80.2, −3.6 [−5.3, −1.9] | 47.3, −1.2 [−3.1, +0.8] | 2.816, +0.065 [+0.061, +0.069] | 16.70 |
| S82 | 3.494 | 70.0, −13.8 [−16.9, −10.8] | 38.6, −9.8 [−12.9, −6.8] | 2.789, +0.038 [+0.033, +0.042] | 16.26 |
| Q82 | 3.494 | 74.1, −9.7 [−12.6, −6.9] | 35.8, −12.7 [−15.9, −9.5] | 2.886, +0.135 [+0.126, +0.144] | 17.92 |
| R82 | 3.494 | 64.3, −19.5 [−23.1, −16.1] | 34.4, −14.1 [−17.4, −10.7] | 2.954, +0.203 [+0.190, +0.217] | 19.19 |
| U2g32 | 3.0 | 56.5, −27.3 [−31.1, −23.6] | 27.8, −20.6 [−24.2, −17.0] | 2.982, +0.231 [+0.220, +0.242] | 19.72 |
| Q82b3 | 2.997 | 71.6, −12.2 [−15.7, −8.8] | 34.6, −13.9 [−17.3, −10.4] | 2.927, +0.176 [+0.164, +0.189] | 18.68 |

RULER and LongBench: higher is better. PG-19: mean NLL in nats per token, lower is better.

### Declared comparisons (`configs/comparison_final.yaml`)

| Comparison | Bits | RULER | p_Holm | LongBench F1 | p_Holm | PG-19 NLL | p_Holm |
|---|---|---|---|---|---|---|---|
| Q82b3 vs U2g32 | 2.997 vs 3.0 | +15.1 [+12.3, +18.1] | <0.0001 | +6.7 [+4.4, +9.1] | <0.0001 | −0.054 [−0.065, −0.042] | <0.0001 |
| S82 vs U3 | 3.494 vs 3.5 | −10.3 [−13.1, −7.5] | <0.0001 | −8.7 [−11.8, −5.5] | <0.0001 | −0.027 [−0.033, −0.021] | <0.0001 |
| Q82 vs U3 | 3.494 vs 3.5 | −6.1 [−8.9, −3.4] | <0.0001 | −11.5 [−14.7, −8.3] | <0.0001 | +0.070 [+0.062, +0.080] | <0.0001 |
| Q82 vs R82 | 3.494 vs 3.494 | +9.9 [+7.4, +12.5] | <0.0001 | +1.4 [−0.8, +3.6] | 0.2174 | −0.068 [−0.079, −0.058] | <0.0001 |
| S82 vs R82 | 3.494 vs 3.494 | +5.7 [+3.0, +8.4] | <0.0001 | +4.2 [+1.6, +7.0] | 0.0044 | −0.166 [−0.179, −0.153] | <0.0001 |

Differences are first-named minus second-named. For PG-19 a negative difference favours the first-named method.

### RULER by task (BF16 score, then change vs BF16)

| Task | B0 | U8 | U4 | U3 | S82 | Q82 | R82 | U2g32 | Q82b3 |
|---|---|---|---|---|---|---|---|---|---|
| vt | 100.0 | 0.0 | 0.0 | −1.0 | −13.7 | −0.2 | −17.7 | −32.7 | −1.3 |
| niah_multiquery | 100.0 | 0.0 | 0.0 | −0.4 | −10.6 | −0.6 | −11.9 | −17.2 | −2.1 |
| niah_multivalue | 90.9 | −0.2 | −2.2 | −7.9 | −14.8 | −15.7 | −27.0 | −32.3 | −17.3 |
| qa_1 | 74.2 | −1.7 | −0.8 | −4.2 | −25.0 | −26.7 | −32.5 | −40.0 | −33.3 |
| qa_2 | 54.2 | 0.0 | +0.8 | −4.2 | −5.0 | −5.0 | −8.3 | −14.2 | −6.7 |

### LongBench by task (BF16 F1, then change vs BF16)

| Task | B0 | U8 | U4 | U3 | S82 | Q82 | R82 | U2g32 | Q82b3 |
|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | 57.7 | +0.2 | +0.7 | −0.9 | −12.2 | −15.0 | −19.2 | −24.3 | −16.2 |
| 2wikimqa | 43.6 | −0.4 | −2.4 | −1.5 | −6.3 | −8.2 | −11.6 | −14.5 | −6.8 |
| multifieldqa_en | 52.4 | +0.3 | +1.2 | −1.3 | −9.4 | −8.2 | −8.3 | −14.8 | −10.5 |
| qasper | 45.1 | −0.7 | −0.6 | −1.0 | −12.2 | −18.8 | −17.1 | −28.2 | −21.8 |

### What the test data says

- **The answer depends on the budget, as on dev.** At 3.0 bits, residual-selected 8/2 beats uniform 2-bit (group 32) on all three benchmarks (+15.1 RULER, +6.7 LongBench F1, −0.054 NLL). At 3.5 bits, uniform 3-bit beats both 8/2 selectors on RULER and LongBench.
- **Sinks + recency beats uniform 3-bit only on PG-19** (−0.027 NLL), and loses on RULER (−10.3) and LongBench (−8.7).
- **Selection beats random** on RULER and PG-19 for both selectors. On LongBench, S82 beats R82 (+4.2 [+1.6, +7.0]); Q82 vs R82 is not significant (+1.4 [−0.8, +3.6], p_Holm = 0.2174).
- **U8 and U4 are close to lossless.** U4 vs BF16: RULER −0.5 [−1.6, +0.6], LongBench −0.5 [−2.0, +1.0], PG-19 +0.015 [+0.013, +0.016]. U3 is the first uniform configuration with a clear RULER loss (−3.6 [−5.3, −1.9]).
- **Cache sizes are estimates.** This run is `quality_simulated`; measured memory and timing exist only for the dev `systems_real` slice below.


## Real packed storage (`systems_real`)

`vt` examples, 2 per length; medians over 3 repeats after 1 warm-up; fixed 64-token decode; no BF16 reference retained.

| Method | Length | Cache (measured) | Bits | Convert | Decode tok/s | MLX peak |
|---|---|---|---|---|---|---|
| B0 | 16K | 2,304 MiB | 16.07 | — | 25.1 | 10.32 GiB |
| U4 | 16K | 645 MiB | 4.500 | 0.48 s | 25.0 | 11.06 GiB |
| Q82 | 16K | 501 MiB | 3.494 | 1.33 s | 24.3 | 10.80 GiB |
| U2 | 16K | 359 MiB | 2.500 | 0.50 s | 25.3 | 10.78 GiB |

(4K and 8K rows are in each method's `summary.json`.)

- **Memory.** Measured packed buffers equal the analytic estimates exactly (4.500 / 3.494 / 2.500 bits). BF16 shows 16.07–16.27 bits because MLX allocates in 256-token steps.
- **Speed.** Packed caches do not decode faster at these lengths. Decode is dominated by reading the 8 GB of weights, and attention over packed segments uses unfused `quantized_matmul`. Selective conversion costs about 1.3 s at 16K (selection plus gathering).
- **Peak memory** is set by the BF16 prefill that precedes conversion, so it does not drop. Lowering it needs quantization during prefill, which is a different protocol.
- Outputs were identical across repeats.

## Limitations

- **Dev-split results.** Small cells (6–13 examples): treat per-cell numbers as indicative. The test split was scored once (see Final test).
- **One model, one machine.** Qwen3-4B on MLX only.
- **Simulation.** Quality runs hold dequantized values in BF16. Real packed storage matched the simulation on a tiny model (identical greedy tokens, bytes exact) but was not run at scale for quality.
- **Narrow task coverage.**
  - RULER `cwe` and `fwe` are missing: `cwe`'s word list is a Git LFS object that could not be fetched, and `fwe` needs scipy.
  - LongBench covers only the six English QA datasets.
  - Many RULER cells have no BF16 headroom.
- **Unpinned essay text.** RULER essay-haystack examples use live-downloaded essay text (hash recorded).
- **Window never overflows.** The protected window never overflowed on these benchmarks, so demotion is exercised only in tests.
- **Selector parameters are fixed:** `sink_tokens` = 4, random seed 0, one high/low pair (8/2) plus 4/2. No per-layer budgets or attention-based selection.
