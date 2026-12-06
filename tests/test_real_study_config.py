from pathlib import Path
import importlib.util

import pytest
from pydantic import ValidationError
from kvstudy.config import load_config, ExperimentConfig, SelectiveMethodConfig


def plans():
    spec = importlib.util.spec_from_file_location('plan', 'scripts/plan_real_study.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_plans()


def test_active_configs_preserve_protocol_and_match_generator():
    generated = plans()
    for raw in generated:
        c = ExperimentConfig.model_validate(raw)
        assert c.execution.systems.workload == 'quality'
        assert c.protocol.conversion_point == 'after_context_before_question'
        assert c.protocol.protected_window.tokens == 512 and c.protocol.protected_window.precision_bits == 8
        assert all('_dev.jsonl' in str(b.split_manifest) for b in c.benchmarks)
        path = Path('configs') / f'{c.name}.yaml'
        if path.exists():
            assert load_config(path) == c
    layers = generated[2]['methods'][2:]
    assert all(p == dict(key_bits='bf16', value_bits='bf16') for p in generated[2]['methods'][1]['layers'])
    assert len(layers) == 108
    assert all(len(m['layers']) == 36 for m in layers)
    for m in layers:
        assert sum(p != dict(key_bits='bf16', value_bits='bf16') for p in m['layers']) == 1


def test_no_arbitrary_fraction_sweep_and_requested_pairs():
    cfg = load_config(Path('configs/systems_quality_dev.yaml'))
    sel = [m for m in cfg.methods if m.kind == 'selective']
    assert {m.high_fraction for m in sel} == {.164, .082}
    assert {m.sink_tokens for m in sel if m.selector == 'sinks_recency'} == {4, 20, 30}
    assert {(m.high_bits, m.low_bits) for m in sel} == {(8, 2), (8, 4), ('bf16', 4)}
    assert load_config(Path('configs/systems_real.yaml')).execution.systems.workload == 'timing'


def test_invalid_or_missing_budget_rejected():
    cfg = load_config(Path('configs/systems_quality_dev.yaml'))
    data = next(m.model_dump() for m in cfg.methods if m.kind == 'selective')
    with pytest.raises(ValidationError, match='exactly one'):
        SelectiveMethodConfig.model_validate({**data, 'target_effective_bits': 6.5})
    with pytest.raises(ValidationError, match='exactly one'):
        SelectiveMethodConfig.model_validate({**data, 'high_fraction': None})


def test_quality_pg19_allowed_timing_pg19_rejected():
    cfg = load_config(Path('configs/systems_quality_dev.yaml'))
    data = cfg.model_dump(mode='json')
    data['execution']['systems']['workload'] = 'timing'
    with pytest.raises(ValidationError, match='pg19'):
        ExperimentConfig.model_validate(data)


def test_paired_memory_only_matches_equal_token_counts():
    from kvstudy.analysis.compare import _paired_cell
    def row(tokens, size):
        return dict(score=100, source_id='a', metadata={'memory_checkpoints': [
            dict(stage='after_generation', cache_tokens=tokens, cache_bytes=size)]})
    assert 'memory_at_matched_token_counts' not in _paired_cell([(row(20, 50), row(21, 100))], 0)
    stats = _paired_cell([(row(20, 50), row(20, 100))], 0)
    assert stats['memory_at_matched_token_counts']['after_generation']['mean_cache_saving_fraction'] == .5


def test_quality_rejects_silently_ignored_repetitions():
    cfg = load_config(Path('configs/systems_quality_dev.yaml')).model_dump(mode='json')
    cfg['execution']['systems']['repeats'] = 3
    with pytest.raises(ValidationError, match='quality workload requires'):
        ExperimentConfig.model_validate(cfg)


def test_all_legacy_configs_parse_without_precision_rerouting():
    import yaml
    for path in Path('configs').glob('*.yaml'):
        raw = yaml.safe_load(path.read_text())
        if 'model' not in raw:
            continue
        cfg = ExperimentConfig.model_validate(raw)
        for before, after in zip(raw['methods'], cfg.methods):
            for key, value in before.items():
                assert after.model_dump(mode='json')[key] == value, (path, before['id'], key)
