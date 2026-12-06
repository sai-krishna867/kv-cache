"""Scored real-cache workload. Separate from fixed-length repeated timing runs."""
from datetime import datetime, timezone
import time
import traceback

from kvstudy.records import PROTOCOL_ID, ResultRecord, append_jsonl


def execute_quality(cfg, run_dir, run_id, loaded, todo):
    import mlx.core as mx
    from kvstudy.backends import mlx as backend
    from kvstudy.methods.packed import verify_storage
    from kvstudy.runner import classify_failure, method_results_path
    from kvstudy.analysis.compare import summarize_run

    events = run_dir / "events.jsonl"
    counts = {"ok": 0, "failed": 0, "oom": 0}
    try:
        for i, (bench, adapter, ex, pending) in enumerate(todo, 1):
            # Prompt/adapter failures become per-method failures, as inference failures do.
            for method_cfg, method, attempt in pending:
                cache = None
                checkpoints = []
                base = dict(run_id=run_id, example_id=ex.example_id, source_id=ex.source_id,
                            method_id=method_cfg.id, model_id=cfg.model.id, model_revision=loaded.revision,
                            protocol_id=PROTOCOL_ID, benchmark=ex.benchmark, task=ex.task, split=ex.split,
                            context_length=adapter.context_length(ex), references=ex.references, attempt=attempt)
                started = time.perf_counter()

                def observe(stage, processed=0):
                    if cache:
                        mx.eval([c.state for c in cache])
                    checkpoints.append(dict(stage=stage, elapsed_s=time.perf_counter() - started,
                        cache_tokens=cache[0].offset if cache else 0, processed_answer_or_continuation_tokens=processed,
                        cache_bytes=backend.cache_buffer_bytes(cache) if cache else 0,
                        mlx_active_bytes=mx.get_active_memory(), mlx_peak_bytes=mx.get_peak_memory()))

                try:
                    if adapter.kind == "continuation":
                        context, continuation = adapter.token_ids(ex)
                        ids, boundary, extra = context + continuation, len(context), {}
                    else:
                        prompt = backend.render_prompt(loaded.tokenizer, backend.SYSTEM_PROMPT,
                            adapter.user_text(ex), adapter.question_char_offset(ex), adapter.answer_prefix(ex))
                        ids, boundary = prompt.token_ids, prompt.boundary
                        extra = {"boundary_straddled": prompt.boundary_straddled}
                    base.update(n_input_tokens=len(ids), n_context_tokens=boundary,
                                n_question_tokens=0 if adapter.kind == "continuation" else len(ids) - boundary)
                    mx.clear_cache()
                    mx.reset_peak_memory()
                    observe("before_ingestion")
                    t0 = time.perf_counter()
                    cache = backend.prefill(loaded.model, ids[:boundary])
                    prefill_s = time.perf_counter() - t0
                    observe("after_ingestion")
                    bf16_bytes = checkpoints[-1]["cache_bytes"]
                    t0 = time.perf_counter()
                    cache = method.convert_real(cache, loaded.arch)
                    mx.eval([c.state for c in cache])
                    convert_s = time.perf_counter() - t0
                    mx.clear_cache()  # release allocator's free buffers, not live buffers
                    observe("after_conversion")
                    converted = checkpoints[-1]
                    layouts = verify_storage(cache)
                    timings = dict(prefill_context=prefill_s, convert=convert_s)
                    t0 = time.perf_counter()
                    if adapter.kind == "continuation":
                        nll, n = backend.score_continuation(loaded.model, cache, ids[boundary:], observe=observe)
                        outcome = dict(nll_sum=nll, n_scored_tokens=n, score=nll / n)
                        timings["continuation"] = time.perf_counter() - t0
                    else:
                        text, n, question_s, decode_s = backend.generate_scored(
                            loaded.model, loaded.tokenizer, ids[boundary:], cache,
                            adapter.max_new_tokens(ex, bench), observe, cfg.execution.systems.checkpoints)
                        outcome = dict(prediction=text, n_generated_tokens=n, score=adapter.score(ex, text))
                        timings.update(question_prefill=question_s, decode=decode_s)
                    observe("after_generation" if adapter.kind != "continuation" else "after_continuation")
                    final = checkpoints[-1]
                    record = ResultRecord(**base, **outcome, status="ok", timings_s=timings,
                        timings_label="systems_real quality: single pass; checkpoint overhead included; use timing workload for speed claims",
                        cache_bytes_estimated=converted["cache_bytes"], cache_bytes_estimated_final=final["cache_bytes"],
                        cache_bytes_label="measured_cache_buffers",
                        memory_bytes=dict(bf16_cache_before_conversion=bf16_bytes,
                            cache_after_conversion=converted["cache_bytes"], cache_after_decode=final["cache_bytes"],
                            mlx_active_after_conversion=converted["mlx_active_bytes"], mlx_peak=mx.get_peak_memory()),
                        metadata={**extra, **getattr(method, "last_metadata", {}),
                            "workload": "quality", "memory_checkpoints": checkpoints, "storage_layout": layouts,
                            "cache_saving_fraction": 1 - converted["cache_bytes"] / bf16_bytes,
                            "memory_scope": "MLX live array buffers and allocator active/peak; excludes Python objects and OS RSS",
                            "isolation": "fresh cache per method; same process and loaded weights; peak reset before ingestion"})
                except Exception as exc:
                    record = ResultRecord(**base, status=classify_failure(exc), error=traceback.format_exc(),
                                          metadata={"workload": "quality", "memory_checkpoints": checkpoints})
                finally:
                    cache = None
                    mx.clear_cache()
                append_jsonl(run_dir / method_results_path(method_cfg.id), record)
                counts[record.status] += 1
                print(f"[{i}/{len(todo)}] {ex.example_id} {method_cfg.id}: {record.status} score={record.score}")
    except KeyboardInterrupt:
        append_jsonl(events, {"event": "run_interrupted", "time_utc": datetime.now(timezone.utc).isoformat(), "counts": counts})
        raise
    append_jsonl(events, {"event": "run_finished", "time_utc": datetime.now(timezone.utc).isoformat(), "counts": counts})
    summarize_run(run_dir)
