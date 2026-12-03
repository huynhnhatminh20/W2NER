"""Aggregate genuine saved evaluations only. Never fill missing experiments."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def aggregate(paths, output, require_complete=False, seeds=(42,)):
    records = [json.loads(Path(path).read_text(encoding='utf-8')) for path in paths]
    if not records:
        raise ValueError('No evaluated runs found')
    protocols = {(r['run_kind'], r['split'], r['dataset_manifest_sha256']) for r in records}
    if len(protocols) != 1:
        raise ValueError('Cannot mix pilot/full, splits or dataset protocols')
    groups, seen = {}, set()
    for record in records:
        key = (record['experiment'], record['seed'])
        if key in seen:
            raise ValueError(f'Duplicate run: {key}')
        seen.add(key)
        groups.setdefault(record['experiment'], []).append(record)
    expected = {(e, s) for e in ['B0', 'E1', 'E2', 'E3', 'E4'] for s in seeds}
    if require_complete and seen != expected:
        raise ValueError(f'Missing/unexpected runs: {expected ^ seen}')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for experiment, rows in sorted(groups.items()):
        scores = [r['micro']['f1'] for r in rows]
        table.append({'experiment': experiment, 'runs': len(rows), 'seeds': ','.join(str(r['seed']) for r in rows),
                      'micro_f1_mean': statistics.mean(scores),
                      'micro_f1_sample_std': statistics.stdev(scores) if len(scores) > 1 else None,
                      'macro_f1_mean': statistics.mean(r['macro_f1'] for r in rows),
                      'latency_ms_mean': statistics.mean(r['milliseconds_per_sentence'] for r in rows)})
    with (output / 'results.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (output / 'results.json').write_text(json.dumps({'protocol': list(protocols)[0], 'complete': seen == expected, 'rows': table}, indent=2))
    if require_complete:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        errors = ([r['micro_f1_sample_std'] * 100 for r in table] if len(seeds) > 1 else None)
        ax.bar([r['experiment'] for r in table], [r['micro_f1_mean'] * 100 for r in table],
               yerr=errors, capsize=4 if errors else 0)
        ax.set(ylabel='Entity exact-match micro-F1 (%)',
               title=f'{len(seeds)} seed(s)' + ('; error bars: sample standard deviation' if errors else ''),
               ylim=(0, 100))
        fig.tight_layout()
        fig.savefig(output / 'results.png', dpi=180)
        plt.close(fig)
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='outputs/v2_full')
    p.add_argument('--split', default='test')
    p.add_argument('--output', default='outputs/v2_analysis')
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--require-complete', action='store_true')
    a = p.parse_args()
    print(aggregate(Path(a.root).glob(f'*/seed_*/{a.split}/metrics.json'), a.output,
                    a.require_complete, a.seeds))
