"""Actual Metal execution of approved formats and scored runner on tiny models."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import mlx.core as mx

from test_packed_mlx import model, ARCH, STUB_TOKENIZER, _ids, _protocol  # noqa: F401
from kvstudy.backends import mlx as backend
from kvstudy.config import ExperimentConfig, load_config
from kvstudy.methods.base import build_method
from kvstudy.methods.packed import verify_storage, dequantize, segmented_attention, PackedSegments, Segment, quantize
from kvstudy.records import Example

pytestmark = pytest.mark.mlx


def test_every_active_real_configuration_storage_and_numerics(model):
    reference = backend.prefill(model, _ids(220))
    for filename in ['systems_quality_dev.yaml', 'systems_matched_dev.yaml']:
        cfg = load_config(Path('configs') / filename)
        for mc in cfg.methods:
            method = build_method(mc, cfg.protocol)
            real = method.convert_real(backend.branch_cache(reference), ARCH)
            verify_storage(real)
            if mc.kind == 'identity':
                continue
            # Resolve budget to the realized integer quota for an independent QDQ branch.
            sc = mc
            if mc.kind == 'selective' and mc.target_effective_bits is not None:
                sc = mc.model_copy(update={'target_effective_bits': None,
                    'high_fraction': method.last_metadata['high_fraction_realized']})
                assert sum(c.nbytes() for c in real) <= method.last_metadata['target_context_bytes']
            sim = backend.branch_cache(reference)
            sm = build_method(sc, cfg.protocol)
            report = sm.apply(sim, ARCH)
            assert sum(c.nbytes() for c in real) == report.cache_bytes_estimated, mc.id
            a = model(mx.array([_ids(7, 2)]), cache=sim).astype(mx.float32)
            b = model(mx.array([_ids(7, 2)]), cache=real).astype(mx.float32)
            assert float(mx.abs(a-b).max()) < .06 * float(mx.abs(a).max()), mc.id
            assert sum(c.nbytes() for c in real) == sm.estimate_bytes(sim, ARCH), mc.id


@pytest.mark.parametrize('side', ['K', 'V', 'KV'])
def test_layerwise_bf16_sides_and_window_overflow(model, side):
    from kvstudy.config import LayerwiseMethodConfig
    cfg = LayerwiseMethodConfig(id='layers', kind='layerwise', group_size=64, axis='per_token', layers=[
        dict(key_bits=2 if 'K' in side else 'bf16', value_bits=4 if 'V' in side else 'bf16'),
        dict(key_bits='bf16', value_bits='bf16')])
    method = build_method(cfg, _protocol(window_tokens=3))
    ref = backend.prefill(model, _ids(50))
    sim = backend.branch_cache(ref)
    method.apply(sim, ARCH)
    real = method.convert_real(backend.branch_cache(ref), ARCH)
    a = model(mx.array([_ids(8)]), cache=sim).astype(mx.float32)
    b = model(mx.array([_ids(8)]), cache=real).astype(mx.float32)
    assert float(mx.abs(a-b).max()) < .06 * float(mx.abs(a).max())
    assert sum(c.nbytes() for c in real) == method.estimate_bytes(sim, ARCH)
    assert real[1].window.key_bits == real[1].window.value_bits == 'bf16'
    for c in real:
        verify_storage([c])
    with pytest.raises(ValueError, match='exactly'):
        method.convert_real(ref[:1], ARCH)


@pytest.mark.parametrize('bits', [('bf16', 4), (4, 'bf16'), (8, 2)])
def test_packed_attention_matches_explicit_causal_dequantized_oracle(bits):
    # Independent attention oracle; includes current queries split across segments.
    mx.random.seed(4)
    k = mx.random.normal((1, 2, 7, 64)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 7, 64)).astype(mx.bfloat16)
    q = mx.random.normal((1, 4, 4, 64)).astype(mx.bfloat16)
    segs = PackedSegments([
        Segment(*bits, quantize(k[:, :, :5], bits[0], 64), quantize(v[:, :, :5], bits[1], 64), 3, [3, 4]),
        Segment(*bits, quantize(k[:, :, 5:], bits[0], 64), quantize(v[:, :, 5:], bits[1], 64), 0, [5, 6])])
    actual = segmented_attention(q, segs, .125, 64).astype(mx.float32)
    dk = mx.concatenate([dequantize(s.keys, s.key_bits, 64) for s in segs], axis=2)
    dv = mx.concatenate([dequantize(s.values, s.value_bits, 64) for s in segs], axis=2)
    dk, dv = mx.repeat(dk, 2, axis=1), mx.repeat(dv, 2, axis=1)
    scores = (q.astype(mx.float32) * .125) @ mx.swapaxes(dk.astype(mx.float32), -1, -2)
    mask = mx.arange(7)[None, :] <= mx.arange(3, 7)[:, None]
    scores = mx.where(mask, scores, -1e9)
    expected = mx.softmax(scores, axis=-1) @ dv.astype(mx.float32)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=.035, rtol=.06)


def test_quality_decode_matches_legacy_greedy_and_stops_eos(model):
    ref = backend.prefill(model, _ids(50))
    expected = backend.generate(model, STUB_TOKENIZER, [2, 3, 4], backend.branch_cache(ref), 8)
    seen = []
    actual = backend.generate_scored(model, STUB_TOKENIZER, [2, 3, 4], backend.branch_cache(ref), 8,
                                    lambda stage, n: seen.append((stage, n)), [1, 4])
    assert actual[:2] == expected
    assert seen == [('after_question', 0), ('answer_processed_1', 1), ('answer_processed_4', 4)]
    first = int(actual[0].split()[0])
    eos = SimpleNamespace(eos_token_ids=[first], decode=STUB_TOKENIZER.decode)
    assert backend.generate_scored(model, eos, [2, 3, 4], backend.branch_cache(ref), 8)[:2] == ('', 0)


def test_real_quality_runner_generation_and_continuation(model, tmp_path, monkeypatch):
    from kvstudy.real_quality import execute_quality
    cfg = load_config(Path('configs/systems_quality_dev.yaml'))
    methods = [cfg.methods[0], next(m for m in cfg.methods if m.id == 'K4_only'),
               next(m for m in cfg.methods if m.id == 'Q_bf16_4')]
    cfg = cfg.model_copy(update={'methods': methods})
    loaded = SimpleNamespace(model=model, tokenizer=STUB_TOKENIZER, revision=cfg.model.revision, arch=ARCH)
    manifest = dict(run_id='tiny', config_hash='test', model={'arch': vars(ARCH)},
                    methods={m.id: f'methods/{m.id}/results.jsonl' for m in methods})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    import yaml
    (tmp_path / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg.model_dump(mode='json')))
    monkeypatch.setattr(backend, 'render_prompt', lambda *a: SimpleNamespace(token_ids=_ids(220) + [2, 3, 4], boundary=220, boundary_straddled=False))
    class Adapter:
        kind = 'generation'
        def context_length(self, ex): return 220
        def user_text(self, ex): return 'text'
        def question_char_offset(self, ex): return 1
        def answer_prefix(self, ex): return ''
        def max_new_tokens(self, ex, bench): return 5
        def score(self, ex, text): return 100.0 if text else 0.0
        def token_ids(self, ex): return _ids(220), _ids(17, 8)
    a, p = Adapter(), Adapter()
    p.kind = 'continuation'
    todo = []
    for adapter, benchmark in [(a, 'ruler'), (p, 'pg19')]:
        ex = Example(benchmark, benchmark, benchmark, 'task', 'dev', 'text', 'q', None, ['answer'])
        todo.append((cfg.benchmarks[0], adapter, ex, [(mc, build_method(mc, cfg.protocol), 1) for mc in methods]))
    execute_quality(cfg, tmp_path, 'tiny', loaded, todo)
    for m in methods:
        records = [json.loads(line) for line in (tmp_path / manifest['methods'][m.id]).read_text().splitlines()]
        for r in records:
            assert r['status'] == 'ok', r.get('error')
            assert r['score'] is not None
            stages = {c['stage']: c for c in r['metadata']['memory_checkpoints']}
            assert stages['before_ingestion']['cache_tokens'] == 0
            assert stages['after_ingestion']['cache_tokens'] == stages['after_conversion']['cache_tokens'] == 220
            assert r['memory_bytes']['mlx_peak'] >= stages['after_ingestion']['mlx_active_bytes']
            assert r['metadata']['cache_saving_fraction'] >= 0
            if r['benchmark'] == 'pg19':
                assert r['n_scored_tokens'] == 16
                assert r['score'] == r['nll_sum'] / 16
            else:
                assert stages['after_question']['cache_tokens'] == 223
                assert stages['answer_processed_1']['cache_tokens'] == 224
    html = (tmp_path / 'report.html').read_text()
    assert 'measured_cache_buffers' in html and 'Paired quality' in html


def test_sinks_exhausting_quota_and_infeasible_matched_budget(model):
    from kvstudy.methods.selectors import select_sinks_recency, CacheView
    ref = backend.prefill(model, _ids(50))
    view = CacheView([c.keys[..., :c.offset, :] for c in ref], [c.values[..., :c.offset, :] for c in ref])
    mask = select_sinks_recency(view, SimpleNamespace(high_fraction=.08, sink_tokens=30))[0]
    assert mask[0].sum() == 4 and mask[0, :4].all() and not mask[0, 4:].any()
    cfg = load_config(Path('configs/systems_matched_dev.yaml'))
    mc = next(m for m in cfg.methods if m.kind == 'selective' and m.high_bits == 'bf16')
    method = build_method(mc.model_copy(update={'target_effective_bits': 3.5}), cfg.protocol)
    with pytest.raises(ValueError, match='cannot fit'):
        method.convert_real(ref, ARCH)


def test_matched_report_validates_measured_budget(model, tmp_path):
    from kvstudy.analysis.compare import summarize_run
    cfg = load_config(Path('configs/systems_matched_dev.yaml'))
    ref = backend.prefill(model, _ids(220))
    methods = [next(m for m in cfg.methods if m.id == 'U6'),
               next(m for m in cfg.methods if m.kind == 'selective' and m.high_bits == 'bf16')]
    import yaml
    (tmp_path / 'resolved_config.yaml').write_text(yaml.safe_dump({'methods': [m.model_dump() for m in methods]}))
    manifest = dict(run_id='match', config_hash='h', model={'arch': vars(ARCH)},
                    methods={m.id: f'methods/{m.id}/results.jsonl' for m in methods})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    from test_runner_io import _rec
    from kvstudy.records import append_jsonl
    for m in methods:
        cache = build_method(m, cfg.protocol).convert_real(backend.branch_cache(ref), ARCH)
        size = backend.cache_buffer_bytes(cache)
        r = _rec(m.id, 'example', 'ok', 100.)
        r.n_context_tokens = 220
        r.cache_bytes_estimated = size
        r.cache_bytes_label = 'measured_cache_buffers'
        r.memory_bytes = dict(cache_after_conversion=size, bf16_cache_before_conversion=backend.cache_buffer_bytes(ref), mlx_peak=mx.get_peak_memory())
        append_jsonl(tmp_path / manifest['methods'][m.id], r)
    result = summarize_run(tmp_path)
    pair = result['matched_budget_comparisons'][0]
    assert pair['against'] == 'U6' and pair['n_memory_pairs'] == 1
    assert pair['mean_budget_slack_bytes'] >= 0
    assert 'Matched context-storage budgets' in (tmp_path / 'report.html').read_text()


def test_layerwise_bf16_control_and_chunked_question(model, monkeypatch):
    from kvstudy.config import LayerwiseMethodConfig
    mc = LayerwiseMethodConfig(id='control', kind='layerwise', group_size=64, axis='per_token',
                              layers=[dict(key_bits='bf16', value_bits='bf16')] * ARCH.num_layers)
    ref = backend.prefill(model, _ids(50))
    cache = build_method(mc, _protocol()).convert_real(backend.branch_cache(ref), ARCH)
    assert all(c.window.key_bits == c.window.value_bits == 'bf16' for c in cache)
    # Compare computation directly to native BF16 before decoding diverging sequences.
    a = model(mx.array([_ids(5)]), cache=backend.branch_cache(ref)).astype(mx.float32)
    b = model(mx.array([_ids(5)]), cache=cache).astype(mx.float32)
    assert float(mx.abs(a-b).max()) < .06 * float(mx.abs(a).max())
    monkeypatch.setattr(backend, 'PREFILL_STEP_SIZE', 4)
    question = _ids(13, 42)
    expected = backend.generate(model, STUB_TOKENIZER, question, backend.branch_cache(ref), 5)
    actual = backend.generate_scored(model, STUB_TOKENIZER, question, backend.branch_cache(ref), 5)
    assert actual[:2] == expected
