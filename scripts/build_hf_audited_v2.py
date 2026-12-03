"""Create an immutable v2 from reviewed formatting-equivalent v1 groups."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from scripts.build_hf_audited import read_jsonl, sha256, write_jsonl
from src.data.audit_hf import FILES, duplicate_audit, near_duplicate_audit, parse, split_statistics
from src.data.canonical import content_tokens, tagged_content
from src.data.prepare_hf import PAD_TOKEN, UNK_TOKEN, write_json


SOURCE = Path('data/processed/pap_ner_dedup_audited_v1')
RAW = Path('data/raw/pap_ner_dedup_70_15_15')
DESTINATION = Path('data/processed/pap_ner_dedup_audited_v2')
REVIEW = Path('outputs/hf_v2_overlap_review.json')
POST_AUDIT = Path('outputs/hf_dataset_audit_v2.json')
VERSION = 'pap-ner-dedup-audited-v2'
EXPECTED_PARENT_SHA = 'dc81b9c27703eda635c436a4a296f9688203d91100612a125ed7f60b4a30b752'
SPLITS = ('train', 'dev', 'test')


def reviewed_removals(review, source_ids):
    if review['source_manifest_sha256'] != EXPECTED_PARENT_SHA or review['annotation_conflicts']:
        raise ValueError('Unexpected parent or unresolved annotation conflict')
    removals = {}
    for group in review['groups']:
        if group['classification'] != 'confirmed_format_equivalent':
            raise ValueError('Unconfirmed group')
        if not all(pair.get('manual_review_note') for pair in group['pair_changes']):
            raise ValueError('Pair lacks review note')
        members = {member['id']: member for member in group['members']}
        if set(group['kept_ids']) & set(group['proposed_removed_ids']):
            raise ValueError('Retained row also marked removed')
        if set(group['kept_ids'] + group['proposed_removed_ids']) != set(members):
            raise ValueError('Group selection incomplete')
        if len({tuple(tuple(pair) for pair in member['canonical_tagged']) for member in members.values()}) != 1:
            raise ValueError('BIO conflict')
        for row_id in group['proposed_removed_ids']:
            if row_id in removals or row_id not in source_ids:
                raise ValueError('Duplicate or missing removal ID')
            removals[row_id] = {
                'group_id': group['group_id'], 'retained_ids': group['kept_ids'],
                'reason': 'Reviewed formatting-equivalent content and BIO; retain test > dev > train',
                'review_notes': [pair['manual_review_note'] for pair in group['pair_changes']
                                 if row_id in (pair['left_id'], pair['right_id'])],
            }
    if set(removals) != {row['id'] for row in review['proposed_removed']}:
        raise ValueError('Review removal listing mismatch')
    return removals


def remaining_cross_groups(splits):
    buckets = defaultdict(list)
    for split, rows in splits.items():
        for row in rows:
            buckets[content_tokens(row['tokens'])].append((split, row))
    remaining = []
    for members in buckets.values():
        if len({split for split, _ in members}) > 1:
            remaining.append({'ids': [row['id'] for _, row in members],
                              'same_bio': len({tagged_content(row) for _, row in members}) == 1})
    return remaining


def main():
    if (DESTINATION / 'manifest.json').exists() or DESTINATION.exists():
        raise FileExistsError('v2 destination already exists; never overwrite a dataset version')
    if sha256(SOURCE / 'manifest.json') != EXPECTED_PARENT_SHA:
        raise ValueError('v1 manifest changed')
    parent = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    source_rows = {}
    for split in SPLITS:
        path = SOURCE / f'{split}.jsonl'
        if sha256(path) != parent['splits'][split]['sha256']:
            raise ValueError(f'v1 {split} checksum changed')
        source_rows[split] = read_jsonl(path)
    source_ids = {row['id'] for rows in source_rows.values() for row in rows}
    if len(source_ids) != sum(len(rows) for rows in source_rows.values()):
        raise ValueError('Repeated ID in parent')
    review = json.loads(REVIEW.read_text(encoding='utf-8'))
    removals = reviewed_removals(review, source_ids)
    rows_out = {split: [dict(row) for row in source_rows[split] if row['id'] not in removals]
                for split in SPLITS}
    kept = {row['id'] for rows in rows_out.values() for row in rows}
    if not all(set(record['retained_ids']) & kept for record in removals.values()):
        raise ValueError('Removal has no retained counterpart')
    remaining = remaining_cross_groups(rows_out)
    if remaining:
        raise ValueError(f'Canonical cross-split content remains: {remaining[:3]}')

    # The baseline vocabulary is fitted on v2 train only; encoder IDs are retained.
    counts = Counter(token for row in rows_out['train'] for token in row['tokens'])
    vocabulary = [PAD_TOKEN, UNK_TOKEN] + sorted(counts, key=lambda token: (-counts[token], token))
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    DESTINATION.mkdir(parents=True)
    vocab_path = DESTINATION / 'vocab.json'
    write_json(vocab_path, {'tokens': vocabulary, 'pad_token': PAD_TOKEN, 'unk_token': UNK_TOKEN,
                            'construction': 'v2 audited train only; frequency descending, lexical tie-break',
                            'train_token_types': len(counts)})
    manifest = {**parent, 'protocol': VERSION, 'parent_processed_manifest_sha256': EXPECTED_PARENT_SHA,
                'format_overlap_review_sha256': sha256(REVIEW),
                'removal_rule': 'Reviewed canonical content and BIO; retain test > dev > train',
                'removed': [{'id': row_id, **record} for row_id, record in sorted(removals.items())],
                'removed_counts': dict(Counter(row_id.split(':')[0] for row_id in removals)),
                'vocabulary': {'path': 'vocab.json', 'sha256': sha256(vocab_path),
                               'size': len(vocabulary), 'pad_id': 0, 'unk_id': 1, 'train_only': True},
                'splits': {}}
    for split, rows in rows_out.items():
        for row in rows:
            row['token_ids'] = [token_to_id.get(token, 1) for token in row['tokens']]
        path = DESTINATION / f'{split}.jsonl'
        write_jsonl(path, rows)
        entity_counts = Counter(entity[2] for row in rows for entity in row['entities'])
        manifest['splits'][split] = {
            'sentences': len(rows), 'windows': len(rows),
            'tokens': sum(len(row['tokens']) for row in rows),
            'entities': sum(entity_counts.values()), 'entity_counts': dict(entity_counts),
            'max_words': max(len(row['tokens']) for row in rows),
            'max_pieces': max(len(row['input_ids']) for row in rows), 'sha256': sha256(path),
        }
    raw_kept = {}
    audit = {'source_revision': parent['revision'], 'dataset_version': VERSION,
             'parent_manifest_sha256': EXPECTED_PARENT_SHA, 'review_sha256': sha256(REVIEW),
             'splits': {}, 'removed_counts': manifest['removed_counts'],
             'canonical_cross_split_groups': remaining}
    for split, filename in FILES.items():
        raw_rows, malformed, separators = parse(RAW / filename, split)
        raw_kept[split] = [row for row in raw_rows if f'{split}:{row["index"]}' in kept]
        audit['splits'][split] = split_statistics(raw_kept[split], malformed, separators)
        if audit['splits'][split]['sentences'] != manifest['splits'][split]['sentences']:
            raise ValueError('Raw/processed count differs')
        if audit['splits'][split]['entity_counts'] != manifest['splits'][split]['entity_counts']:
            raise ValueError('Raw/processed entity distribution differs')
    audit['duplicates'] = duplicate_audit(raw_kept)
    audit['near_duplicates'] = near_duplicate_audit(raw_kept, sample_limit=20)
    if any(stats['invalid_bio_sentences'] or stats['malformed_lines'] for stats in audit['splits'].values()):
        raise ValueError('Invalid BIO or malformed source')
    if any(audit['duplicates'][kind]['cross_split_pairs'] for kind in ('exact', 'normalized')):
        raise ValueError('Exact or normalized cross-split duplicate remains')
    write_json(POST_AUDIT, audit)
    manifest['post_audit_sha256'] = sha256(POST_AUDIT)
    write_json(DESTINATION / 'manifest.json', manifest)
    print(json.dumps({'protocol': VERSION, 'manifest_sha256': sha256(DESTINATION / 'manifest.json'),
                      'removed_counts': manifest['removed_counts'],
                      'split_counts': {split: manifest['splits'][split]['sentences'] for split in SPLITS},
                      'remaining_canonical_groups': len(remaining),
                      'near_pairs': audit['near_duplicates']['pairs_by_split_combination']},
                     ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
