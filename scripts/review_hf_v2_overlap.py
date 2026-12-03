"""Review all formatting-equivalent groups in v1 before any v2 writes."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import itertools
import json
from pathlib import Path
import unicodedata

from src.data.canonical import content_tokens, tagged_content


SOURCE = Path('data/processed/pap_ner_dedup_audited_v1')
OUTPUT = Path('outputs/hf_v2_overlap_review.json')
EXPECTED_SHA = 'dc81b9c27703eda635c436a4a296f9688203d91100612a125ed7f60b4a30b752'
PRIORITY = {'train': 0, 'dev': 1, 'test': 2}
MANUAL_NOTES = {
    frozenset(('train:11876', 'dev:2577')): 'nướcngoài/nước_ngoài and đặcbiệt/đặc_biệt are word-joining variants',
    frozenset(('train:18008', 'dev:5037')): 'giao_dịch/giaodịch and môi_trường/môitrường are word-joining variants',
    frozenset(('train:17364', 'dev:4465')): 'Bước/bước case and punctuation separator only',
    frozenset(('train:327', 'test:23')): '100000/100.000 is the same numeric quantity with a thousands separator',
    frozenset(('train:19224', 'test:3963')): 'Khoảng_cách/khoảng_cách and Phải/phải case plus separators',
    frozenset(('dev:606', 'test:1150')): 'slash/comma separates the same listed alternatives; entity and BIO unchanged',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def changes(left, right):
    before, after = left['tokens'], right['tokens']
    return [{'left': before[i:j], 'right': after[k:m]}
            for op, i, j, k, m in SequenceMatcher(a=before, b=after, autojunk=False).get_opcodes()
            if op != 'equal']


def review_note(left, right, edits):
    special = MANUAL_NOTES.get(frozenset((left['id'], right['id'])))
    if special:
        return special
    def without_punctuation(tokens):
        return tuple(clean for token in tokens
                     if (clean := ''.join(char for char in unicodedata.normalize('NFKC', token)
                                          if not unicodedata.category(char).startswith('P'))))
    if without_punctuation(left['tokens']) != without_punctuation(right['tokens']):
        raise ValueError(f"Unreviewed lexical change: {left['id']} / {right['id']}")
    return 'Only punctuation separators differ; content and BIO unchanged'


def review(splits):
    buckets = defaultdict(list)
    for split, rows in splits.items():
        for row in rows:
            if not row['id'].startswith(split + ':'):
                raise ValueError('Split/ID mismatch')
            buckets[content_tokens(row['tokens'])].append(row)
    groups, pair_counts, proposed = [], Counter(), []
    for canonical, members in buckets.items():
        split_names = {row['id'].split(':')[0] for row in members}
        if len(split_names) < 2:
            continue
        labels = {tagged_content(row) for row in members}
        group_id = hashlib.sha256('\u241f'.join(canonical).encode('utf-8')).hexdigest()[:16]
        conflicts = len(labels) > 1
        highest = max(PRIORITY[name] for name in split_names)
        kept = [row['id'] for row in members if PRIORITY[row['id'].split(':')[0]] == highest]
        removed = [] if conflicts else [row['id'] for row in members
                                        if PRIORITY[row['id'].split(':')[0]] < highest]
        for left, right in itertools.combinations(members, 2):
            a, b = left['id'].split(':')[0], right['id'].split(':')[0]
            if a != b:
                pair_counts['/'.join(sorted((a, b)))] += 1
        group = {'group_id': group_id, 'classification': 'annotation_conflict' if conflicts else 'confirmed_format_equivalent',
                 'canonical_tokens': list(canonical), 'kept_ids': sorted(kept), 'proposed_removed_ids': sorted(removed),
                 'members': [{'id': row['id'], 'split': row['id'].split(':')[0],
                              'text': ' '.join(row['tokens']), 'tokens': row['tokens'],
                              'entities': row['entities'], 'canonical_tagged': list(tagged_content(row))}
                             for row in sorted(members, key=lambda item: item['id'])],
                 'pair_changes': [{'left_id': left['id'], 'right_id': right['id'],
                                   'edits': changes(left, right),
                                   'manual_review_note': review_note(left, right, changes(left, right))}
                                  for left, right in itertools.combinations(
                                      sorted(members, key=lambda item: item['id']), 2)
                                  if left['id'].split(':')[0] != right['id'].split(':')[0]]}
        groups.append(group)
        proposed.extend({'id': sid, 'group_id': group_id, 'retained_ids': sorted(kept),
                         'reason': 'Same NFKC/casefold punctuation-free content and aligned BIO; retain test > dev > train'}
                        for sid in removed)
    groups.sort(key=lambda group: group['group_id'])
    proposed.sort(key=lambda row: row['id'])
    return {'source_protocol': 'pap-ner-dedup-audited-v1', 'source_manifest_sha256': EXPECTED_SHA,
            'normalization': 'NFKC, casefold, remove all Unicode category P characters within tokens, collapse whitespace, omit empty tokens; compare BIO tags after omitted tokens',
            'priority': 'retain all rows in highest available split: test > dev > train',
            'group_count': len(groups), 'pair_counts': dict(sorted(pair_counts.items())),
            'annotation_conflicts': sum(g['classification'] == 'annotation_conflict' for g in groups),
            'unique_affected': {split: len({member['id'] for group in groups for member in group['members']
                                            if member['split'] == split}) for split in PRIORITY},
            'proposed_removed': proposed, 'proposed_removed_counts': dict(Counter(row['id'].split(':')[0] for row in proposed)),
            'groups': groups}


def main():
    if sha256(SOURCE / 'manifest.json') != EXPECTED_SHA:
        raise ValueError('v1 manifest changed')
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    splits = {}
    for split in PRIORITY:
        path = SOURCE / f'{split}.jsonl'
        if sha256(path) != manifest['splits'][split]['sha256']:
            raise ValueError(f'{split} checksum changed')
        splits[split] = read_rows(path)
    result = review(splits)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key not in ('groups', 'proposed_removed')},
                     ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
