"""Self-contained HTML from saved summaries; no model execution."""
from html import escape


def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{escape(str(x))}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'


def fmt(x, divisor=1):
    return '—' if x is None else f'{x / divisor:.4g}'


def write_report(run_dir, comparison):
    content = ['<h1>KV cache evaluation</h1>', '<p>Run: ' + escape(comparison['run_id']) + '</p>',
        '<p>Cache storage and MLX active/peak memory are different measurements. Whole-run peak includes BF16 ingestion '
        'and conversion overlap. Checkpoints are live allocations, not OS RSS or continuous sampling. '
        'Quality-workload timings include instrumentation; use the separate timing workload for speed claims. '
        'Missing values are not zero. Mixed-precision metadata and protected windows count toward storage.</p>']
    rows, stages = [], []
    for method, cells in comparison['methods'].items():
        for c in cells:
            rows.append([method, c['benchmark'], c['task'], c['context_length'], c['n_ok'], c['n_failed'], c['n_oom'],
                c.get('metric'), fmt(c['mean_score']), fmt(c.get('perplexity')),
                ', '.join(c.get('cache_bytes_labels', [])), fmt(c.get('mean_cache_bytes_estimated'), 2**20),
                fmt(c.get('mean_effective_bits')), fmt(None if c.get('mean_cache_saving_fraction') is None else 100*c['mean_cache_saving_fraction']),
                fmt(c.get('max_mlx_peak_bytes'), 2**30), fmt(c.get('median_prefill_context_s')),
                fmt(c.get('median_convert_s')), fmt(c.get('median_decode_tokens_per_s'))])
            for stage, v in c.get('memory_checkpoints', {}).items():
                stages.append([method, c['benchmark'], c['task'], c['context_length'], stage, v['n'],
                    fmt(v['mean_cache_tokens']), fmt(v['mean_cache_bytes'], 2**20), fmt(v['mean_mlx_active_bytes'], 2**30)])
    content += [table(['Method','Benchmark','Task','Length','OK','Failed','OOM','Metric','Score','PPL','Storage label',
        'Context cache MiB','Effective bits','Cache saving %','Peak GiB','Prefill s','Convert s','Timing tok/s'], rows)]
    content += ['<h2>Memory checkpoints</h2><p>Stage means may contain different token counts. Use paired matched-token statistics below for fair savings comparisons; raw records retain every checkpoint.</p>',
                table(['Method','Benchmark','Task','Length','Stage','N','Cache tokens','Cache MiB','Active GiB'], stages)]
    paired = comparison.get('paired_vs_reference', {})
    rows, memory = [], []
    for method, result in paired.get('methods', {}).items():
        for c in result['pooled']:
            rows.append([method, paired['reference'], c['benchmark'], c['n_pairs'], c['n_excluded'],
                         fmt(c['mean_diff']), c['mean_diff_ci']])
            for stage, v in c.get('memory_at_matched_token_counts', {}).items():
                memory.append([method, paired['reference'], c['benchmark'], stage, v['n_pairs'], fmt(100*v['mean_cache_saving_fraction'])])
    content += ['<h2>Paired quality differences</h2><p>Method minus BF16; 95% source-cluster bootstrap intervals. Metrics are not combined across benchmarks.</p>',
                table(['Method','Reference','Benchmark','Pairs','Excluded','Difference','95% CI'], rows),
                '<h2>Memory compared at matching token counts</h2>',
                table(['Method','Reference','Benchmark','Stage','Pairs','Mean cache saving %'], memory)]
    matched = []
    for pair in comparison.get('matched_budget_comparisons', []):
        for c in pair['pooled']:
            matched.append([pair['method'], pair['against'], pair['target_effective_bits'], c['benchmark'],
                c['n_pairs'], fmt(c['mean_diff']), c['mean_diff_ci'], fmt(pair['mean_budget_slack_bytes'])])
    content += ['<h2>Matched context-storage budgets</h2><p>Budget applies at document conversion. Integer token quotas leave reported slack; later cache growth may differ. Exploratory confidence intervals are not multiplicity-adjusted.</p>',
        table(['Method','Uniform comparator','Target bits','Benchmark','Quality pairs','Difference','95% CI','Mean slack bytes (all tasks)'], matched)]
    (run_dir / 'report.html').write_text('<!doctype html><meta charset="utf-8"><title>KV cache report</title>'
        '<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse;margin:20px 0}td,th{border:1px solid #ccc;padding:6px;text-align:left}th{background:#eee}</style>' + ''.join(content))
