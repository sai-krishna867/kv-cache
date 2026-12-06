# Scored packed-cache evaluation

This extension measures answers and stored cache buffers from the **same real
packed-cache execution**. It preserves `post_prefill_conversion/v1`: BF16 document
ingestion, conversion after the document and before the question, then question
and generation through the converted cache. Model weights remain BF16. It does
not introduce incremental compression during ingestion.

## Workloads and commands

`execution.mode: systems_real` now has an explicit
`execution.systems.workload: quality | timing`. Omission means `timing`, preserving
existing configurations. Quality runs execute each example/method once, stop at
EOS or the benchmark limit, and use the existing benchmark evaluator. PG-19 uses
the existing teacher-forced NLL convention (first continuation token unscored,
256-token scoring chunks), now against packed caches. The full question/answer
text, prompt boundary, tokenization, and evaluator definitions are unchanged.
Quality timing includes instrumentation overhead and is not a repeated speed
measurement. Timing runs retain warm-ups, repeats, and fixed decode length;
continuation benchmarks remain unsupported in **timing** runs.

```sh
# Validate prerequisites and print counts; does not run inference:
uv run kvstudy validate configs/systems_quality_dev.yaml
uv run kvstudy validate configs/systems_matched_dev.yaml

# Generate all three reviewable pilot plans, including layer sensitivity:
uv run python scripts/plan_real_study.py --output-dir /tmp/real-plans
```

The generator refuses to overwrite files and never launches inference. The plans
use development manifests, at most two examples per task/length, and preserve
model revision, protected window, and scoring settings. LongBench uses the existing
`longbench_dev.yaml` task list: 2wikimqa, multifieldqa_en, and qasper. The local
hotpotqa development split lacks a 4K cell; no datasets or final-test settings
are changed. They have **29**
same-fraction methods, **23** matched-budget methods, and **110** layer-sensitivity
methods. These are plans, not completed research results. Review their expanded
run counts before launching `kvstudy run <config>`; no full sweep is part of code
validation. The generated layer plan uses the 36-layer architecture recorded for
the pinned Qwen3-4B model. A different model requires matching assignments.

## Precision policies

The literal `bf16` means floating-point storage, not integer 16-bit quantization.
Uniform methods accept it independently for `key_bits` and `value_bits`, enabling
K-only and V-only quantization at 2/4/8 bits. The BF16 side remains BF16 in the
appended window and after overflow. Quantized sides use the configured 8-bit
window and demote to their own precision on overflow.

Selective methods retain their existing shared K/V mask. The development plans
add 8/4 and BF16/4 to 8/2, with sink counts 4, 20, and 30. Existing selection
fractions remain 0.164 (and the existing Q82b3 at 0.082); there is no arbitrary
fraction sweep. Sink positions start at the **model input**, including chat and
system tokens. They count within the selected quota; its remainder goes to the
most recent document-context tokens. If the context is so small that the quota
is below the sink count, same-fraction selection caps sinks at that quota.

The separate protected window still covers up to 512 **appended** question/answer
tokens at 8-bit. In selective BF16/4, BF16 applies to selected document entries;
new entries still use the 8-bit window and demote to 4-bit. This is deliberately
different from the fully unquantized side of a keys-only/values-only method.
The BF16 baseline stays BF16 throughout.

Layer-wise assignments are explicit and zero-indexed, one entry per transformer
layer, with no implicit defaults:

```yaml
# Illustration for a THREE-layer model, not the pinned 36-layer Qwen model:
- id: layer_example
  kind: layerwise
  group_size: 64
  axis: per_token
  layers:
    - {key_bits: 2, value_bits: 2}
    - {key_bits: 8, value_bits: 8}
    - {key_bits: bf16, value_bits: 4}
```

The development sensitivity plan includes the native BF16 baseline, an all-BF16
layer-wise attention-path control, and each individual layer
quantized to 4 bits on K, V, or both, leaving other layers BF16. Choose combined
assignments on development evidence and verify them together: isolated sensitivity
rankings do not prove joint quality. The all-BF16 control reveals numerical
differences introduced by segmented attention even without quantization. Compare
layer interventions to both that control and the native baseline using declared
comparisons. No combined allocation is silently selected.
Before inference, the layer count is checked against model architecture.

## Matched budgets

A selective method can specify **either** `high_fraction` **or**
`target_effective_bits`, never both. A target applies to measured context storage
at conversion, averaged over both K and V and all layers/heads. The resolver
chooses the largest integer high-token quota that fits the target, accounting for
payload, BF16 scales/biases, and position indices. It checks measured buffer bytes
against that layout, records the realized fraction and byte slack, and errors if
the low-precision storage plus required sinks cannot fit. It never substitutes a
default fraction. Matched budgets require `systems_real`.

The plan compares 8/2 to U4 at 4.5 effective bits, and 8/2, 8/4, BF16/4 to U6 at
6.5 effective bits (group size 64). This is a budget ceiling, not a promise of
byte-identical storage: integer quotas leave a small reported slack. Reports
include paired quality against the configured uniform comparator and measured
slack. The target does not apply to whole-process memory, nor guarantee identical
storage after the appended window overflows. Compare those later measurements
separately. Configurations with a 4-bit low tier cannot fit sub-4-bit budgets.

## Measurements and interpretation

Each quality record stores `metadata.memory_checkpoints` at:

1. Before ingestion (model already loaded, empty cache).
2. After BF16 document ingestion.
3. After conversion, original replaced buffers released, allocator free cache cleared.
4. After the question (generation workloads).
5. After processing 1, 16, 32, and 64 answer tokens, **if reached**.
6. After generation, or after continuation scoring (with intermediate 256-token
   continuation boundaries).

Each checkpoint records elapsed wall time, cache tokens, processed output tokens,
array-buffer bytes, MLX active bytes, and running peak bytes. The last emitted
answer token need not yet be cached; output length and processed-cache length are
recorded separately. EOS stops quality generation normally. Missing checkpoints
are absent, not fabricated by extending generation. Paired memory summaries only
compare the same example, stage, and actual cached-token count.

`memory_bytes` records before/after cache buffers, active memory after conversion,
and whole-run peak. The peak counter resets **before ingestion**, so BF16 ingestion
and conversion overlap count. Each method starts with a fresh cache but shares the
process and loaded model weights. This is not process isolation or OS RAM/RSS
measurement. Cache bytes sum exposed array buffers, including packed metadata,
indices, and buffer slack where exposed; Python metadata and allocator overhead
are not included. MLX active/peak measurements provide a separate broader view.
There is no continuous sampling and no claim of measured time-average RAM usage.

## Outputs and validation

Every run retains raw per-example records, per-task/length summaries, source-cluster
bootstrap paired quality differences, and a self-contained `report.html`.
Plots label context storage as measured or estimated. Reports distinguish quality
and timing workloads, failures, missing checkpoints, and matched context budgets.
Exploratory comparison intervals are not multiple-comparison adjusted; use explicit
`kvstudy compare` families with Holm correction for declared hypothesis tests.

Regression tests run tiny random BF16 models on Metal and cover the actual new
configuration matrix, mixed BF16/packed attention against a dequantized causal
oracle, layer assignments, window overflow, matched-budget byte accounting,
EOS-aware generation, and scored generation/continuation records. These are
implementation checks, not evidence of full-model benchmark accuracy or speed.
Published simulation-versus-real quality equivalence must be measured on the target
model. New configurations and code fingerprints distinguish new runs; old saved
results/configs are not overwritten. Resuming runs made with older inference code
remains prohibited by fingerprint checks.
