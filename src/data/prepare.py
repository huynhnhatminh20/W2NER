"""Shared tokenization/window helpers plus the archived official-split preparer.

The current experiment protocol uses src.data.prepare_hf. The legacy CLI is
blocked below so it cannot silently recreate the obsolete protocol.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer
from .audit import fingerprint
from .bio import read_conll, bio_to_spans
from .dataset import tokenize_words, align_pieces


def windows(pieces, max_pieces=256, max_words=128, overlap=32, special_count=2):
    """Label-independent overlapping windows, also used at inference."""
    if max_words < 1 or max_pieces <= special_count or overlap < 0:
        raise ValueError('Invalid window limits')
    start = 0
    while start < len(pieces):
        end, total = start, special_count
        while end < len(pieces) and end - start < max_words and total + len(pieces[end]) <= max_pieces:
            total += len(pieces[end])
            end += 1
        if end == start:
            raise ValueError(f'One source token exceeds piece limit at position {start}')
        yield start, end
        if end == len(pieces):
            break
        start = end - min(overlap, (end - start) // 2)


def encode_record(record, tokenizer, max_pieces=256, max_words=128, overlap=32):
    pieces = tokenize_words(record['tokens'], tokenizer)
    ranges = list(windows(pieces, max_pieces, max_words, overlap, tokenizer.num_special_tokens_to_add()))
    spans = record['entities']
    if any(not any(begin <= s < e <= end for begin, end in ranges) for s, e, kind in spans):
        raise ValueError(f"Entity in {record['id']} is not wholly covered by any window. No data written silently.")
    chunks = []
    for begin, end in ranges:
        ids, owners = align_pieces(pieces[begin:end], tokenizer)
        chunks.append({'id': record['id'], 'offset': begin, 'tokens': record['tokens'][begin:end],
                       'entities': [[s - begin, e - begin, kind] for s, e, kind in spans if begin <= s < e <= end],
                       'input_ids': ids, 'word_ids': owners})
    cutoff, used = 0, tokenizer.num_special_tokens_to_add()
    for word in pieces:
        if cutoff >= max_words or used + len(word) > max_pieces:
            break
        used += len(word)
        cutoff += 1
    impact = {'windows': len(chunks), 'original_pieces': sum(map(len, pieces)) + tokenizer.num_special_tokens_to_add(),
              'entities_affected_by_naive_truncation': sum(e > cutoff for s, e, k in spans)}
    return chunks, impact


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', default='data/raw')
    p.add_argument('--output', default='data/processed/official')
    p.add_argument('--encoder', default='data/pretrained/phobert-base')
    p.add_argument('--bio-policy', choices=['strict', 'repair'], default='strict')
    p.add_argument('--max-pieces', type=int, default=256)
    p.add_argument('--max-words', type=int, default=128)
    p.add_argument('--overlap', type=int, default=32)
    p.add_argument('--pilot-train', type=int, default=64)
    p.add_argument('--pilot-dev', type=int, default=32)
    a = p.parse_args()
    root = Path(a.output)
    if (root / 'manifest.json').exists():
        raise FileExistsError('Prepared manifest exists; use a new output directory for a different protocol')
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.encoder, local_files_only=True, use_fast=False)
    report = {'dataset': 'PAP_NER', 'record': 18044019, 'version': '1', 'ner_column': 3,
              'fifth_column': 'Preserved raw but excluded: undocumented auxiliary layer; not a nested benchmark.',
              'bio_policy': a.bio_policy, 'encoder_path': a.encoder, 'pad_id': tokenizer.pad_token_id,
              'max_pieces': a.max_pieces, 'max_words': a.max_words, 'overlap': a.overlap,
              'window_policy': 'label-independent overlapping windows; union predictions in source coordinates',
              'repairs': [], 'splits': {}, 'source_manifest': json.loads((Path(a.raw) / 'manifest.json').read_text())}
    encoder_source = Path(a.encoder) / 'provenance.json'
    report['encoder_provenance'] = json.loads(encoder_source.read_text()) if encoder_source.exists() else {'path': a.encoder}
    all_records, seen_keys = {}, {}
    for split in ['train', 'dev', 'test']:
        records = []
        for i, sentence in enumerate(read_conll(Path(a.raw) / f'{split}_data.txt')):
            spans, fixes = bio_to_spans(sentence['tags'], repair=a.bio_policy == 'repair')
            record_id = f'{split}:{i}'
            report['repairs'].extend({'id': record_id, **fix} for fix in fixes)
            records.append({'id': record_id, 'tokens': sentence['tokens'],
                            'entities': [[s.start, s.end, s.type] for s in spans], 'hash': fingerprint(sentence['tokens'])})
        all_records[split] = records
        seen_keys[split] = {r['hash'] for r in records}
    # Keep original splits; separate explicitly named test with exact dev overlap removed.
    all_records['test_clean'] = [r for r in all_records['test'] if r['hash'] not in seen_keys['dev'] | seen_keys['train']]
    # Hash ordering is independent of experiment seed. One row per text in the pilot only.
    for split, count in [('train', a.pilot_train), ('dev', a.pilot_dev)]:
        unique = {}
        for record in all_records[split]:
            unique.setdefault(record['hash'], record)
        selected = sorted(unique.values(), key=lambda r: hashlib.sha256(('pilot-42:' + r['hash']).encode()).hexdigest())[:count]
        all_records['pilot_' + split] = selected
    cache = {}
    for split, records in all_records.items():
        stats, counts, length_counts = Counter(), Counter(), Counter()
        partial = root / f'{split}.jsonl.part'
        with partial.open('w', encoding='utf-8') as handle:
            for record in records:
                cache_key = (record['hash'], tuple(tuple(e) for e in record['entities']))
                if cache_key not in cache:
                    cache[cache_key] = encode_record(record, tokenizer, a.max_pieces, a.max_words, a.overlap)
                chunks, impact = cache[cache_key]
                for chunk in chunks:
                    handle.write(json.dumps({**chunk, 'id': record['id']}, ensure_ascii=False) + '\n')
                stats.update({'sentences': 1, 'windows': impact['windows'], 'multiwindow_sentences': int(impact['windows'] > 1),
                              'entities_affected_by_naive_truncation': impact['entities_affected_by_naive_truncation']})
                stats['max_original_pieces'] = max(stats['max_original_pieces'], impact['original_pieces'])
                counts.update(e[2] for e in record['entities'])
                length_counts.update(e[1] - e[0] for e in record['entities'])
        path = root / f'{split}.jsonl'
        partial.replace(path)
        report['splits'][split] = {**dict(stats), 'entity_counts': dict(counts), 'entity_lengths': dict(length_counts),
                                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print(split, dict(stats), flush=True)
    report['removed_from_test_clean'] = len(all_records['test']) - len(all_records['test_clean'])
    write_json(root / 'manifest.json', report)


if __name__ == '__main__':
    raise SystemExit('Legacy official-split preparation is archived; use python -m src.data.prepare_hf.')
