"""Audit actual release contents without changing any source labels or split."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from .bio import read_conll, bio_to_spans


def fingerprint(tokens):
    return hashlib.sha256(json.dumps(tokens, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def audit(raw, output):
    report = {'source': 'https://zenodo.org/records/18044019', 'ner_column_zero_based': 3,
              'statistics_policy': 'Strict valid BIO entities only; proposed I-to-B repairs counted separately.',
              'splits': {}, 'cross_split_exact_text_overlap': {}, 'conflicting_text_annotations': 0}
    hashes, annotations = {}, {}
    for split, name in [('train', 'train_data.txt'), ('dev', 'dev_data.txt'), ('test', 'test_data.txt')]:
        counts, lengths, entity_lengths, tags, widths, last = Counter(), [], Counter(), Counter(), Counter(), Counter()
        seen, invalid, repairs, underscore_tokens, tokens = Counter(), [], 0, 0, 0
        for index, sentence in enumerate(read_conll(Path(raw) / name)):
            words = sentence['tokens']
            key = fingerprint(words)
            signature = tuple(sentence['tags'])
            if key in annotations and annotations[key] != signature:
                report['conflicting_text_annotations'] += 1
            annotations.setdefault(key, signature)
            seen[key] += 1
            lengths.append(len(words))
            tokens += len(words)
            underscore_tokens += sum('_' in w for w in words)
            tags.update(signature)
            widths.update(map(len, sentence['fields']))
            last.update(row[-1] for row in sentence['fields'])
            try:
                spans, _ = bio_to_spans(signature)
                counts.update(s.type for s in spans)
                entity_lengths.update(s.end - s.start for s in spans)
            except ValueError as exc:
                proposed, fixes = bio_to_spans(signature, repair=True)
                repairs += len(fixes)
                invalid.append({'sentence_index': index, 'line': sentence['line'], 'reason': str(exc), 'repairs': fixes})
        hashes[split] = seen
        report['splits'][split] = {
            'sentences': len(lengths), 'tokens': tokens, 'column_widths': dict(widths),
            'last_column_values': dict(last), 'tags': dict(tags), 'valid_entity_counts': dict(counts),
            'valid_entity_lengths': dict(sorted(entity_lengths.items())),
            'sentence_length': {'min': min(lengths), 'max': max(lengths), 'mean': statistics.mean(lengths),
                                'median': statistics.median(lengths)},
            'sentences_over_128_words': sum(n > 128 for n in lengths),
            'tokens_with_underscores': underscore_tokens,
            'duplicate_extra_sentences': sum(v - 1 for v in seen.values()),
            'unique_texts': len(seen), 'invalid_bio_sentences': len(invalid),
            'proposed_i_to_b_repairs': repairs, 'invalid_examples': invalid[:20],
        }
        print(split, {k: report['splits'][split][k] for k in ['sentences', 'tokens', 'invalid_bio_sentences', 'duplicate_extra_sentences']})
    for left, right in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
        common = hashes[left].keys() & hashes[right].keys()
        report['cross_split_exact_text_overlap'][f'{left}/{right}'] = {
            'unique_texts': len(common), 'left_rows': sum(hashes[left][h] for h in common),
            'right_rows': sum(hashes[right][h] for h in common)}
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report['cross_split_exact_text_overlap'], indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw', default='data/raw')
    p.add_argument('--output', default='outputs/dataset_audit.json')
    a = p.parse_args()
    audit(a.raw, a.output)
