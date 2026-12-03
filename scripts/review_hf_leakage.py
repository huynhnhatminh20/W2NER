"""Enumerate cross-split duplicate candidates with evidence, without edits."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import itertools
import json
from pathlib import Path
import unicodedata

from src.data.audit_hf import FILES, near_duplicate_audit, normalized_tokens, parse


def content_tokens(row):
    values = []
    for token, tag in zip(row['tokens'], row['tags']):
        normalized = unicodedata.normalize('NFC', token).casefold()
        normalized = ''.join(character for character in normalized if not unicodedata.category(character).startswith('P'))
        if normalized:
            values.append((normalized, tag))
    return values


def changes(left, right):
    a, b = normalized_tokens(left['tokens']), normalized_tokens(right['tokens'])
    result = []
    for op, i, j, k, m in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op != 'equal':
            result.append({'operation': op, 'left_tokens': left['tokens'][i:j], 'right_tokens': right['tokens'][k:m],
                           'left_tags': left['tags'][i:j], 'right_tags': right['tags'][k:m]})
    return result


def classify(left, right, kind):
    if normalized_tokens(left['tokens']) == normalized_tokens(right['tokens']):
        return ('confirmed_same_content' if left['tags'] == right['tags'] else 'conflicting_annotation',
                'Only Unicode normalization/case differs; BIO tag sequences identical' if left['tags'] == right['tags'] else 'BIO differs')
    if content_tokens(left) == content_tokens(right):
        return 'confirmed_same_content', 'Only punctuation/formatting differs; token BIO after removing punctuation is identical'
    edits = changes(left, right)
    if any(any(tag.startswith(('B-', 'I-')) for tag in edit['left_tags'] + edit['right_tags'])
           or any(any(char.isdigit() for char in token) for token in edit['left_tokens'] + edit['right_tokens'])
           for edit in edits):
        return 'template_different_content', 'Changed token overlaps an entity tag or numeric value; preserve both'
    return 'uncertain', 'Lexical content differs outside tagged spans; inspect before changing split'


def row_ref(row):
    return {'id': f"{row['split']}:{row['index']}", 'split': row['split'], 'index': row['index'],
            'text': ' '.join(row['tokens']), 'tokens': row['tokens'], 'tags': row['tags'],
            'entities': [[s.start, s.end, s.type, ' '.join(row['tokens'][s.start:s.end])]
                         for s in row['spans']]}


def main():
    root = Path('data/raw/pap_ner_dedup_70_15_15')
    splits = {split: parse(root / filename, split)[0] for split, filename in FILES.items()}
    normalized = defaultdict(list)
    for rows in splits.values():
        for row in rows:
            normalized[normalized_tokens(row['tokens'])].append(row)
    pairs = []
    for rows in normalized.values():
        for left, right in itertools.combinations(rows, 2):
            if left['split'] != right['split']:
                classification, reason = classify(left, right, 'normalized')
                pairs.append({'source': 'normalized', 'pair': '/'.join(sorted([left['split'], right['split']])),
                              'similarity': 1.0, 'left': row_ref(left), 'right': row_ref(right),
                              'classification': classification, 'reason': reason, 'changes': changes(left, right)})
    near = near_duplicate_audit(splits, sample_limit=None)
    for item in near['examples']:
        left = splits[item['left']['split']][int(item['left']['id'].split(':')[1])]
        right = splits[item['right']['split']][int(item['right']['id'].split(':')[1])]
        if left['split'] == right['split']:
            continue
        classification, reason = classify(left, right, 'near')
        pairs.append({'source': 'near', 'pair': item['pair'], 'similarity': item['similarity'],
                      'left': row_ref(left), 'right': row_ref(right),
                      'classification': classification, 'reason': reason, 'changes': changes(left, right)})
    pairs.sort(key=lambda row: (row['source'], row['pair'], row['left']['id'], row['right']['id']))
    affected = defaultdict(set)
    for row in pairs:
        affected[row['left']['split']].add(row['left']['id'])
        affected[row['right']['split']].add(row['right']['id'])
    summary = {'pair_counts': {f'{source}/{pair}': count for (source, pair), count in
                Counter((row['source'], row['pair']) for row in pairs).items()},
               'classification_counts': {f'{source}/{classification}': count for (source, classification), count in
                                         Counter((row['source'], row['classification']) for row in pairs).items()},
               'affected_unique_sentences': {split: len(ids) for split, ids in affected.items()},
               'affected_fraction': {split: len(ids) / len(splits[split]) for split, ids in affected.items()},
               'cross_pair_count': len(pairs), 'pairs': pairs,
               'source_metadata': {'available': False, 'fields': 'TOKEN POS CHUNK NER AUX; no document/procedure identifiers'}}
    output = Path('outputs/hf_leakage_review.json')
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items() if key != 'pairs'}, ensure_ascii=True, indent=2))
    for row in pairs:
        edits = [(' '.join(change['left_tokens']), ' '.join(change['right_tokens'])) for change in row['changes']]
        print(json.dumps([row['source'], row['pair'], row['left']['id'], row['right']['id'],
                          round(row['similarity'], 4), row['classification'], edits], ensure_ascii=True))


if __name__ == '__main__':
    main()
