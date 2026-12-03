"""Create the immutable processed v1 after conservative cross-split deduplication."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from src.data.audit_hf import FILES, duplicate_audit, near_duplicate_audit, parse, split_statistics
from src.data.prepare_hf import PAD_TOKEN, UNK_TOKEN, write_json


SOURCE = Path('data/processed/pap_ner_dedup_70_15_15')
RAW = Path('data/raw/pap_ner_dedup_70_15_15')
DESTINATION = Path('data/processed/pap_ner_dedup_audited_v1')
REVIEW = Path('outputs/hf_leakage_review.json')
POST_AUDIT = Path('outputs/hf_dataset_audit_final.json')
PRIORITY = {'train': 0, 'dev': 1, 'test': 2}
VERSION = 'pap-ner-dedup-audited-v1'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def select_removals(review):
    removals = defaultdict(list)
    for pair in review['pairs']:
        if pair['classification'] != 'confirmed_same_content':
            continue
        left, right = pair['left'], pair['right']
        if left['split'] == right['split']:
            continue
        lower, higher = sorted([left, right], key=lambda item: (PRIORITY[item['split']], item['id']))
        removals[lower['id']].append({
            'retained_id': higher['id'], 'source': pair['source'], 'similarity': pair['similarity'],
            'reason': pair['reason'], 'pair': pair['pair'],
        })
    return removals


def main():
    if (DESTINATION / 'manifest.json').exists():
        raise FileExistsError('Final audited manifest exists; use a new version instead of overwriting')
    review = json.loads(REVIEW.read_text(encoding='utf-8'))
    source_manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    if source_manifest['revision'] != 'e4af303d22f878e5827c94861f50f747a6b3ed45':
        raise ValueError('Unexpected source revision')
    removals = select_removals(review)
    destination_rows = {}
    for split in FILES:
        rows = read_jsonl(SOURCE / f'{split}.jsonl')
        destination_rows[split] = [row for row in rows if row['id'] not in removals]
    seen = {row['id'] for rows in destination_rows.values() for row in rows}
    if any(removed_id in seen for removed_id in removals):
        raise AssertionError('Removal not applied')
    if not all(any(reason['retained_id'] in seen for reason in reasons) for reasons in removals.values()):
        raise ValueError('A confirmed pair no longer has a retained example')
    if len(seen) != sum(map(len, destination_rows.values())):
        raise ValueError('Repeated sentence IDs in processed dataset')

    # Rebuild the embedding vocabulary after train removals; no dev/test leakage.
    counts = Counter(token for row in destination_rows['train'] for token in row['tokens'])
    vocabulary = [PAD_TOKEN, UNK_TOKEN] + sorted(counts, key=lambda token: (-counts[token], token))
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    DESTINATION.mkdir(parents=True, exist_ok=True)
    vocab_path = DESTINATION / 'vocab.json'
    write_json(vocab_path, {'tokens': vocabulary, 'pad_token': PAD_TOKEN, 'unk_token': UNK_TOKEN,
                            'construction': 'audited train split only; frequency descending and lexical tie-break',
                            'train_token_types': len(counts)})
    final = {**source_manifest, 'protocol': VERSION,
             'parent_processed_manifest_sha256': sha256(SOURCE / 'manifest.json'),
             'leakage_review_sha256': sha256(REVIEW),
             'removal_rule': 'Only confirmed cross-split same-content and same-BIO pairs; prefer test then dev then train',
             'removed': [{'id': row_id, 'reasons': reasons} for row_id, reasons in sorted(removals.items())],
             'removed_counts': dict(Counter(row_id.split(':')[0] for row_id in removals)),
             'vocabulary': {'path': 'vocab.json', 'sha256': sha256(vocab_path),
                            'size': len(vocabulary), 'pad_id': 0, 'unk_id': 1, 'train_only': True},
             'splits': {}}
    for split, rows in destination_rows.items():
        for row in rows:
            row['token_ids'] = [token_to_id.get(token, 1) for token in row['tokens']]
        output = DESTINATION / f'{split}.jsonl'
        write_jsonl(output, rows)
        counts_per_type = Counter(entity[2] for row in rows for entity in row['entities'])
        final['splits'][split] = {
            'sentences': len(rows), 'windows': len(rows), 'tokens': sum(len(row['tokens']) for row in rows),
            'entities': sum(counts_per_type.values()), 'entity_counts': dict(counts_per_type),
            'max_words': max(len(row['tokens']) for row in rows),
            'max_pieces': max(len(row['input_ids']) for row in rows), 'sha256': sha256(output),
        }

    raw_kept = {}
    post_report = {'source_revision': final['revision'], 'dataset_version': VERSION,
                   'review_sha256': sha256(REVIEW), 'splits': {}}
    for split, filename in FILES.items():
        raw_rows, malformed, separators = parse(RAW / filename, split)
        raw_kept[split] = [row for row in raw_rows if f'{split}:{row["index"]}' not in removals]
        post_report['splits'][split] = split_statistics(raw_kept[split], malformed, separators)
        if post_report['splits'][split]['sentences'] != final['splits'][split]['sentences']:
            raise AssertionError('Raw/processed sentence counts disagree')
        if post_report['splits'][split]['entity_counts'] != final['splits'][split]['entity_counts']:
            raise AssertionError('Raw/processed entity counts disagree')
    post_report['duplicates'] = duplicate_audit(raw_kept)
    post_report['near_duplicates'] = near_duplicate_audit(raw_kept, sample_limit=20)
    if any(row['invalid_bio_sentences'] or row['malformed_lines'] for row in post_report['splits'].values()):
        raise ValueError('Post-filter BIO or parser failure')
    if post_report['duplicates']['normalized']['cross_split_pairs']:
        raise ValueError('Normalized cross-split duplicate remains')
    if post_report['duplicates']['exact']['cross_split_pairs']:
        raise ValueError('Exact cross-split duplicate remains')
    if any(row['classification'] == 'confirmed_same_content'
           and row['left']['id'] in seen and row['right']['id'] in seen for row in review['pairs']):
        raise ValueError('Confirmed same-content cross-split pair remains')
    post_report['remaining_review_classifications'] = dict(Counter(
        row['classification'] for row in review['pairs']
        if row['left']['id'] in seen and row['right']['id'] in seen))
    post_report['removed_counts'] = final['removed_counts']
    write_json(POST_AUDIT, post_report)
    final['post_audit_sha256'] = sha256(POST_AUDIT)
    write_json(DESTINATION / 'manifest.json', final)
    print(json.dumps({'version': VERSION, 'removed_counts': final['removed_counts'],
                      'split_stats': final['splits'], 'remaining': post_report['remaining_review_classifications'],
                      'near_pairs': post_report['near_duplicates']['pairs_by_split_combination']},
                     ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
