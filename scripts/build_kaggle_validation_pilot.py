"""Package deterministic train/dev subsets and source for a five-model T4 pilot."""
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

TYPES = ('CQ', 'VBPL', 'ĐT', 'NG', 'SL')


def text_key(row):
    return hashlib.sha256(json.dumps(row['tokens'], ensure_ascii=False).encode()).hexdigest()


def unique_rows(path):
    unique, conflicting = {}, set()
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            key = text_key(row)
            if key in unique and unique[key]['entities'] != row['entities']:
                conflicting.add(key)
            unique.setdefault(key, row)
    return [r for key, r in unique.items() if key not in conflicting], len(conflicting)


def length_bin(row):
    n = len(row['tokens'])
    return 0 if n <= 16 else 1 if n <= 32 else 2 if n <= 64 else 3


def select_subset(rows, count):
    if len(rows) < count:
        raise ValueError('Insufficient distinct unambiguous sentences')
    ordered = sorted(rows, key=lambda r: hashlib.sha256(('t4-pilot-42:' + text_key(r)).encode()).hexdigest())
    bins = [[r for r in ordered if length_bin(r) == b] for b in range(4)]
    quotas = [int(count * len(group) / len(rows)) for group in bins]
    for b in sorted(range(4), key=lambda b: count * len(bins[b]) / len(rows) - quotas[b], reverse=True)[:count - sum(quotas)]:
        quotas[b] += 1
    selected = [r for group, quota in zip(bins, quotas) for r in group[:quota]]
    # Guarantee at least one sentence for each class, with deterministic replacement.
    for kind in TYPES:
        if any(kind in {e[2] for e in r['entities']} for r in selected):
            continue
        candidate = next((r for r in ordered if kind in {e[2] for e in r['entities']}), None)
        if candidate is None:
            raise ValueError(f'Class absent in source: {kind}')
        for index in range(len(selected) - 1, -1, -1):
            remainder = selected[:index] + selected[index + 1:] + [candidate]
            old_classes = {e[2] for r in selected for e in r['entities']}
            if old_classes <= {e[2] for r in remainder for e in r['entities']}:
                selected = remainder
                break
        else:
            raise ValueError('Cannot preserve class coverage at requested subset size')
    return selected


def describe(rows):
    return {'sentences': len(rows), 'entity_counts': dict(Counter(e[2] for r in rows for e in r['entities'])),
        'word_length_bins': dict(Counter(length_bin(r) for r in rows)),
        'max_words': max(len(r['tokens']) for r in rows), 'max_pieces': max(len(r['input_ids']) for r in rows)}


def main():
    root = Path(__file__).resolve().parents[1]
    original = root / 'data/processed/official'
    source = json.loads((original / 'manifest.json').read_text(encoding='utf-8'))
    train, train_conflicts = unique_rows(original / 'train.jsonl')
    dev, dev_conflicts = unique_rows(original / 'dev.jsonl')
    chosen = {'train': select_subset(train, 1024), 'dev': select_subset(dev, 256)}
    if {text_key(r) for r in chosen['train']} & {text_key(r) for r in chosen['dev']}:
        raise ValueError('Train/dev text overlap')
    chosen['stress'] = sorted(train, key=lambda r: (len(r['input_ids']), len(r['tokens'])), reverse=True)[:8]
    contents = {split: ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows) for split, rows in chosen.items()}
    manifest = {'dataset': 'PAP_NER', 'version': source['version'], 'record': source['record'],
        'encoder_path': source['encoder_path'], 'encoder_provenance': source['encoder_provenance'],
        'pad_id': source['pad_id'], 'source_manifest': source['source_manifest'],
        'source_processed_manifest_sha256': hashlib.sha256((original / 'manifest.json').read_bytes()).hexdigest(),
        'selection': 'Unique texts; conflicting-label text groups excluded; proportional word-length bins; fixed hash order; five-type coverage.',
        'excluded_conflicting_text_groups': {'train': train_conflicts, 'dev': dev_conflicts},
        'splits': {s: {**describe(chosen[s]), 'sha256': hashlib.sha256(text.encode()).hexdigest()} for s, text in contents.items()},
        'attribution': 'PAP_NER, Tran Khanh-Van, Zenodo 18044019 v1, CC BY 4.0',
        'scope': 'Feasibility subset only; independent train/dev; no test data or previous checkpoints bundled.'}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for directory, suffix in [('src', '.py'), ('configs', '.json')]:
            for path in sorted((root / directory).rglob('*' + suffix)):
                archive.write(path, path.relative_to(root).as_posix())
        for name in ['download_encoder.py', 'run_validation_pilot.py', 'stress_pilot.py']:
            archive.write(root / 'scripts' / name, 'scripts/' + name)
        for split, text in contents.items():
            archive.writestr(f'data/processed/t4_pilot/{split}.jsonl', text)
        archive.writestr('data/processed/t4_pilot/manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    code = 'import base64,io,zipfile,os,subprocess,sys\nfrom pathlib import Path\n'
    code += "WORK=Path('/kaggle/working/w2ner-validation-pilot')\nWORK.mkdir(exist_ok=True)\n"
    code += f'PAYLOAD={base64.b64encode(buffer.getvalue()).decode()!r}\n'
    code += 'with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as z:\n    z.extractall(WORK)\nos.chdir(WORK)\n'
    code += "subprocess.run([sys.executable,'-m','pip','install','transformers==5.15.1'],check=True)\n"
    code += "subprocess.run([sys.executable,'scripts/download_encoder.py','--revision','01daacda68afe13d83023d16ec647239e344a1e6'],check=True)\n"
    code += "subprocess.run([sys.executable,'scripts/run_validation_pilot.py'],check=True)\n"
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'cells': [{'cell_type': 'markdown', 'id': 'protocol', 'metadata': {}, 'source': [
            '# PAP_NER T4 validation pilot\nB0, E1–E4; same 1024 train / 256 independent dev sentences, two epochs, seed 42. No test evaluation. Not full experiments. PAP_NER CC BY 4.0 attribution is preserved in the manifest.']},
            {'cell_type': 'code', 'id': 'run', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': code.splitlines(keepends=True)}]}
    output = root / 'outputs/kaggle_validation_pilot'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'submission.json').exists():
        raise FileExistsError('Submitted pilot exists: preserve the exact source snapshot')
    (output / 'pilot.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    account = json.loads((root / 'outputs/kaggle_single_check/kernel-metadata.json').read_text())['id'].split('/')[0]
    metadata = {'id': account + '/pap-ner-w2ner-validation-pilot-20261030', 'title': 'PAP NER W2NER Validation Pilot 20261030',
        'code_file': 'pilot.ipynb', 'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': True, 'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [], 'competition_sources': [], 'kernel_sources': []}
    (output / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (output / 'selection_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest['splits'], ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
