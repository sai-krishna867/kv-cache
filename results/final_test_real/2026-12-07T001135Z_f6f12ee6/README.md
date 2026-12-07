# Completed real-system evaluation

Open `report.html` for the report. `methods/*/results.jsonl` contains per-scenario measurements; `comparisons/summary.json` contains aggregate comparisons. The resolved configuration, manifest, and completion events are included unchanged.

This run completed 12,366 evaluations: 1,374 examples across nine methods (B0, U8, U4, U3, U2g32, Q82, R82, S82, Q82b3), with zero failed or out-of-memory records.

The workload uses real packed KV storage and quality scoring. Document ingestion remains BF16; compression occurs after document ingestion. Memory measurements describe MLX allocations, not total operating-system RAM. Whole-run peak includes ingestion and conversion.

This is the original nine-method suite, not the complete expanded study. Full key-only, value-only, layer-wise, additional selective precision/sink configurations, and matched-budget experiments are not included here. No CUDA or Runpod results are represented.
