"""Write reviewable development configurations; never run inference.

Usage: python scripts/plan_real_study.py --output-dir /tmp/real-plans
Layer count is read from the pinned final-run architecture, not guessed.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def build_plans():
    base = yaml.safe_load((ROOT / 'configs/final_test.yaml').read_text())
    base['name'] = 'systems_quality_dev'
    base['execution']['mode'] = 'systems_real'
    base['execution']['systems'] = dict(workload='quality', warmup_runs=0, repeats=1, decode_tokens=64,
                                         checkpoints=[1, 16, 32, 64])
    longbench_dev = yaml.safe_load((ROOT / 'configs/longbench_dev.yaml').read_text())['benchmarks'][0]
    for b in base['benchmarks']:
        if b['name'] == 'longbench':
            b['tasks'] = longbench_dev['tasks']  # existing dev coverage; hotpotqa has no 4K dev cell
        b['split_manifest'] = b['split_manifest'].replace('_test.jsonl', '_dev.jsonl')
        b['max_examples_per_cell'] = 2  # pilot; review before scaling up
    methods = base['methods']
    for bits in [2, 4, 8]:
        for side in ['K', 'V']:
            methods.append(dict(id=f'{side}{bits}_only', kind='uniform',
                key_bits=bits if side == 'K' else 'bf16', value_bits=bits if side == 'V' else 'bf16',
                group_size=64, axis='per_token'))
    methods += [dict(id=f'U{b}', kind='uniform', key_bits=b, value_bits=b, group_size=64, axis='per_token') for b in [2, 6]]
    selections = [('Q', 'quantization_residual', {}), ('R', 'random', {'seed': 0})] + [
        (f'S{s}', 'sinks_recency', {'sink_tokens': s}) for s in [4, 20, 30]]
    for label, selector, fields in selections:
        for hi, low in [(8, 2), (8, 4), ('bf16', 4)]:
            method = dict(id=f'{label}_{hi}_{low}', kind='selective', selector=selector,
                          high_bits=hi, low_bits=low, high_fraction=0.164, group_size=64, axis='per_token', **fields)
            # Avoid duplicating existing equivalent configurations.
            if not any({k: v for k, v in x.items() if k != 'id'} == {k: v for k, v in method.items() if k != 'id'} for x in methods):
                methods.append(method)
    matched = deepcopy(base)
    matched['name'] = 'systems_matched_dev'
    matched['methods'] = [dict(id='B0', kind='identity')] + [
        dict(id=f'U{b}', kind='uniform', key_bits=b, value_bits=b, group_size=64, axis='per_token') for b in [4, 6]]
    for label, selector, fields in selections:
        for hi, low, target in [(8, 2, 4.5), (8, 2, 6.5), (8, 4, 6.5), ('bf16', 4, 6.5)]:
            matched['methods'].append(dict(id=f'{label}_{hi}_{low}_budget{str(target).replace(".", "p")}',
                kind='selective', selector=selector, high_bits=hi, low_bits=low,
                target_effective_bits=target, group_size=64, axis='per_token', **fields))
    arch = json.loads((ROOT / 'results/final_test/2026-12-05T211917Z_9e61de81/manifest.json').read_text())['model']['arch']
    n_layers = arch['num_layers']
    sensitivity = deepcopy(base)
    sensitivity['name'] = 'systems_layer_sensitivity_dev'
    sensitivity['methods'] = [dict(id='B0', kind='identity'), dict(
        id='L_BF16_control', kind='layerwise', group_size=64, axis='per_token',
        layers=[dict(key_bits='bf16', value_bits='bf16') for _ in range(n_layers)])]
    for side in ['K', 'V', 'KV']:
        for layer in range(n_layers):
            assignments = [dict(key_bits='bf16', value_bits='bf16') for _ in range(n_layers)]
            assignments[layer] = dict(key_bits=4 if 'K' in side else 'bf16', value_bits=4 if 'V' in side else 'bf16')
            sensitivity['methods'].append(dict(id=f'{side}4_layer{layer:02}', kind='layerwise', layers=assignments,
                                               group_size=64, axis='per_token'))
    return [base, matched, sensitivity]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for cfg in build_plans():
        path = args.output_dir / f'{cfg["name"]}.yaml'
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}')
        path.write_text('# Development pilot only. Review run counts before execution.\n' + yaml.safe_dump(cfg, sort_keys=False))
        print(f'{path}: {len(cfg["methods"])} methods (no inference launched)')


if __name__ == '__main__':
    main()
