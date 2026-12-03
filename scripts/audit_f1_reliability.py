"""Read-only, independent dev F1 and data-difficulty audit for the locked pilot.

This module deliberately does not import the project's metric, decoder, model,
or training code. Gold is read from the locked processed dev file, rather than
from the prediction artifact. No test predictions or test labels are read.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata


DATA = Path('data/processed/pap_ner_dedup_audited_v1')
RAW_DEV = Path('data/raw/pap_ner_dedup_70_15_15/dev_data_dedup_70_15_15.txt')
ARTIFACTS = Path('outputs/kaggle_pilot_v3_reports/w2ner-new-protocol/outputs/audited_pilot')
OUTPUT = Path('outputs/f1_reliability_audit.json')
ERRORS = Path('outputs/f1_reliability_all_errors.json')
SAMPLES = Path('outputs/f1_reliability_samples.json')
EXAMPLES_MD = Path('docs/f1_reliability_examples.md')
EXPECTED_MANIFEST_SHA = 'dc81b9c27703eda635c436a4a296f9688203d91100612a125ed7f60b4a30b752'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalized(tokens):
    return tuple(' '.join(unicodedata.normalize('NFKC', token).casefold().split()) for token in tokens)


def punctuation_free(tokens):
    result = []
    for token in normalized(tokens):
        clean = ''.join(c for c in token if not unicodedata.category(c).startswith('P'))
        if clean:
            result.append(clean)
    return tuple(result)


def tagged_content(row):
    tags = ['O'] * len(row['tokens'])
    for start, end, kind in row['entities']:
        tags[start] = 'B-' + kind
        for index in range(start + 1, end):
            tags[index] = 'I-' + kind
    output = []
    for token, tag in zip(normalized(row['tokens']), tags):
        clean = ''.join(c for c in token if not unicodedata.category(c).startswith('P'))
        if clean:
            output.append((clean, tag))
    return tuple(output)


def spans_from_rows(source):
    result = {}
    for row in source:
        sid = row['id']
        if sid in result:
            raise ValueError(f'Duplicate sentence ID: {sid}')
        result[sid] = row
    return result


def validated_entities(entities, sentence_id, length, allowed_types):
    values = []
    for item in entities:
        if len(item) != 3:
            raise ValueError(f'Invalid entity shape for {sentence_id}: {item}')
        start, end, kind = item
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= length):
            raise ValueError(f'Invalid entity bounds for {sentence_id}: {item}')
        if kind not in allowed_types:
            raise ValueError(f'Unknown entity type for {sentence_id}: {item}')
        values.append((start, end, kind))
    if len(values) != len(set(values)):
        raise ValueError(f'Duplicate entity prediction/label for {sentence_id}')
    return set(values)


def strict_bio_spans(tags, allowed_types):
    """Independent parser for source BIO: zero-based, exclusive end."""
    result = []
    start = kind = None
    for index, tag in enumerate([*tags, 'O']):
        if tag == 'O':
            prefix, current = 'O', None
        else:
            parts = tag.split('-', 1)
            if len(parts) != 2 or parts[0] not in ('B', 'I') or parts[1] not in allowed_types:
                raise ValueError(f'Invalid raw BIO tag: {tag}')
            prefix, current = parts
        if kind is not None and (prefix != 'I' or current != kind):
            result.append((start, index, kind))
            start = kind = None
        if prefix == 'B':
            start, kind = index, current
        elif prefix == 'I' and kind != current:
            raise ValueError(f'Illegal raw BIO transition at {index}: {tag}')
    return result


def raw_dev_alignment(dev_rows, manifest):
    if digest(RAW_DEV) != manifest['source_manifest']['files']['dev']['sha256']:
        raise ValueError('Raw dev checksum mismatch')
    sentences = []
    tokens, tags = [], []
    with RAW_DEV.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if not line.strip():
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
                continue
            columns = line.split()
            if len(columns) != 5:
                raise ValueError('Raw dev row does not have five columns')
            tokens.append(columns[0])
            tags.append(columns[3])
    if tokens:
        sentences.append((tokens, tags))
    removed = {row['id'] for row in manifest['removed']}
    retained = 0
    for index, (tokens, tags) in enumerate(sentences):
        sid = f'dev:{index}'
        spans = strict_bio_spans(tags, manifest['entity_types'])
        if sid in removed:
            continue
        if sid not in dev_rows or dev_rows[sid]['tokens'] != tokens or dev_rows[sid]['entities'] != [list(e) for e in spans]:
            raise ValueError(f'Raw BIO/processed dev mismatch: {sid}')
        retained += 1
    if retained != len(dev_rows):
        raise ValueError('Raw and processed dev sentence counts differ')
    return {'raw_sentences': len(sentences), 'retained_sentences': retained,
            'removed_dev_sentences': len(sentences) - retained,
            'raw_sha256_matches': True, 'all_tokens_and_entities_match': True}


def counts(gold, predicted):
    """Independent exact tuple matching, with no call to project metrics."""
    if set(gold) != set(predicted):
        raise ValueError('Gold/predicted sentence ID sets differ')
    tp = fp = fn = 0
    for sid in gold:
        g, p = gold[sid], predicted[sid]
        tp += sum(entity in g for entity in p)
        fp += sum(entity not in g for entity in p)
        fn += sum(entity not in p for entity in g)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1}


def score(gold, predicted, types):
    result = {'micro': counts(gold, predicted), 'per_type': {}}
    for kind in types:
        result['per_type'][kind] = counts(
            {sid: {e for e in values if e[2] == kind} for sid, values in gold.items()},
            {sid: {e for e in values if e[2] == kind} for sid, values in predicted.items()})
    return result


def negative_controls():
    kinds = ('CQ', 'NG')
    gold = {'a': {(0, 1, 'CQ'), (2, 4, 'NG')}, 'b': set(), 'c': {(1, 2, 'CQ')}}
    base = {sid: set(value) for sid, value in gold.items()}
    blank = {sid: set() for sid in gold}
    wrong_type = {**base, 'a': {(0, 1, 'NG'), (2, 4, 'NG')}}
    shifted = {**base, 'a': {(0, 2, 'CQ'), (2, 4, 'NG')}}
    dropped = {**base, 'a': {(0, 1, 'CQ')}}
    added = {**base, 'b': {(0, 1, 'CQ')}}
    swapped = {**base, 'a': base['c'], 'c': base['a']}
    cases = {
        'all_o': counts(gold, blank), 'perfect': counts(gold, base),
        'wrong_type': counts(gold, wrong_type), 'shifted_boundary': counts(gold, shifted),
        'dropped_entity': counts(gold, dropped), 'added_entity': counts(gold, added),
        'swapped_sentences': counts(gold, swapped),
        'empty_sentence_true_negative': counts({'b': set()}, {'b': set()}),
    }
    assert cases['all_o']['f1'] == 0 and cases['all_o']['fn'] == 3
    assert cases['perfect']['f1'] == 1 and cases['perfect']['tp'] == 3
    assert cases['wrong_type']['tp'] == 2 and cases['wrong_type']['fp'] == cases['wrong_type']['fn'] == 1
    assert cases['shifted_boundary']['tp'] == 2 and cases['shifted_boundary']['fp'] == cases['shifted_boundary']['fn'] == 1
    assert cases['dropped_entity']['tp'] == 2 and cases['dropped_entity']['fn'] == 1
    assert cases['added_entity']['tp'] == 3 and cases['added_entity']['fp'] == 1
    assert cases['swapped_sentences']['f1'] < 1
    assert cases['empty_sentence_true_negative']['tp'] == cases['empty_sentence_true_negative']['fp'] == 0
    duplicate_rejected = False
    try:
        validated_entities([[0, 1, 'CQ'], [0, 1, 'CQ']], 'a', 4, kinds)
    except ValueError:
        duplicate_rejected = True
    assert duplicate_rejected
    cases['duplicate_prediction_rejected'] = duplicate_rejected
    return cases


def shingles(tokens):
    words = normalized(tokens)
    return {words[i:i + 3] for i in range(len(words) - 2)} if len(words) >= 3 else {words}


def maximum_train_similarity(train, dev):
    """Exact token-trigram Jaccard maximum over every train row, no LSH."""
    train_sets = [shingles(row['tokens']) for row in train]
    inverted = defaultdict(list)
    for index, values in enumerate(train_sets):
        for value in values:
            inverted[value].append(index)
    result = {}
    for row in dev:
        query = shingles(row['tokens'])
        overlap = Counter(index for term in query for index in inverted.get(term, ()))
        best = (0.0, '')
        for index, common in overlap.items():
            similarity = common / (len(query) + len(train_sets[index]) - common)
            candidate = (similarity, train[index]['id'])
            if similarity > best[0] or (similarity == best[0] and candidate[1] < best[1]):
                best = candidate
        result[row['id']] = {'jaccard': best[0], 'nearest_train_id': best[1] or None}
    return result


def similarity_bucket(value):
    if value < .5:
        return '<0.50'
    if value < .7:
        return '0.50-0.70'
    if value < .9:
        return '0.70-0.90'
    if value < .95:
        return '0.90-0.95'
    if value < 1:
        return '0.95-<1.00'
    return '1.00'


def template(row):
    entities = {start: (end, kind) for start, end, kind in row['entities']}
    parts = []
    index = 0
    words = normalized(row['tokens'])
    while index < len(words):
        if index in entities:
            end, kind = entities[index]
            parts.append('<' + kind + '>')
            index = end
        else:
            parts.append('<NUM>' if any(c.isdigit() for c in words[index]) else words[index])
            index += 1
    return tuple(parts)


def canonical_cross(train, dev, key):
    index = defaultdict(list)
    for row in train:
        index[key(row['tokens'])].append(row)
    pairs = [(left, right) for right in dev for left in index.get(key(right['tokens']), ())]
    confirmed = [(left, right) for left, right in pairs if tagged_content(left) == tagged_content(right)]
    return {'pairs': len(pairs), 'unique_right_sentences': len({right['id'] for _, right in pairs}),
            'same_content_and_bio_pairs': len(confirmed),
            'same_content_and_bio_unique_right': len({right['id'] for _, right in confirmed}),
            'same_content_and_bio_ids': [[left['id'], right['id']] for left, right in confirmed],
            'examples': [{'train_id': left['id'], 'dev_id': right['id'],
                          'train_text': ' '.join(left['tokens']), 'dev_text': ' '.join(right['tokens']),
                          'train_entities': left['entities'], 'dev_entities': right['entities'],
                          'same_content_and_bio': tagged_content(left) == tagged_content(right)}
                         for left, right in pairs]}


def group_score(gold, predicted, ids):
    ids = set(ids)
    return counts({sid: gold[sid] for sid in ids}, {sid: predicted[sid] for sid in ids})


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def example_table(dev_rows, gold, predictions, sample):
    categories = defaultdict(list)
    for name, by_category in sample.items():
        for category, items in by_category.items():
            if items:
                categories[items[0]['id']].append(category)
    def render_entities(sid, values):
        tokens = dev_rows[sid]['tokens']
        return '<br>'.join(f'{start}:{end} {kind} ({" ".join(tokens[start:end])})'
                         for start, end, kind in sorted(values)) or '∅'
    lines = ['# Ví dụ dev cho kiểm toán F1', '',
             'Chọn tái lập: câu ngắn nhất (hòa thì ID nhỏ nhất) trong mỗi nhóm; cả B0 và E1 được trình bày cho từng câu. Toàn bộ câu lỗi nằm trong `outputs/f1_reliability_all_errors.json`.',
             '', '| Sentence ID | Nhóm | Model | Text | Gold entities | Predicted entities | TP/FP/FN |',
             '|---|---|---|---|---|---|---|']
    for sid in sorted(categories):
        text = ' '.join(dev_rows[sid]['tokens']).replace('|', '\\|')
        for name in ('B0', 'E1'):
            pred = predictions[name]['spans'][sid]
            g = gold[sid]
            lines.append(f'| {sid} | {", ".join(sorted(set(categories[sid])))} | {name} | {text} | '
                         f'{render_entities(sid, g)} | {render_entities(sid, pred)} | '
                         f'{len(g & pred)}/{len(pred - g)}/{len(g - pred)} |')
    EXAMPLES_MD.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    manifest_path = DATA / 'manifest.json'
    if digest(manifest_path) != EXPECTED_MANIFEST_SHA:
        raise ValueError('Audited dataset manifest has changed')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source = {}
    for split in ('train', 'dev', 'test'):
        path = DATA / f'{split}.jsonl'
        if digest(path) != manifest['splits'][split]['sha256']:
            raise ValueError(f'{split} checksum changed')
        source[split] = rows(path)
        if len(source[split]) != manifest['splits'][split]['sentences']:
            raise ValueError(f'{split} count changed')
        if any(not row['id'].startswith(split + ':') for row in source[split]):
            raise ValueError(f'{split} ID prefix mismatch')
    if digest(DATA / 'vocab.json') != manifest['vocabulary']['sha256'] or not manifest['vocabulary']['train_only']:
        raise ValueError('B0 vocabulary provenance mismatch')
    for row in source['dev']:
        if len(row['token_ids']) != len(row['tokens']):
            raise ValueError(f"B0 token alignment mismatch: {row['id']}")
        if len(row['input_ids']) != len(row['word_ids']):
            raise ValueError(f"E1 piece alignment mismatch: {row['id']}")
        if set(owner for owner in row['word_ids'] if owner >= 0) != set(range(len(row['tokens']))):
            raise ValueError(f"E1 missing/misindexed source word: {row['id']}")
    id_sets = {split: set(spans_from_rows(source[split])) for split in source}
    if any(id_sets[a] & id_sets[b] for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]):
        raise ValueError('Cross-split sentence ID collision')

    types = tuple(manifest['entity_types'])
    dev_rows = spans_from_rows(source['dev'])
    raw_alignment = raw_dev_alignment(dev_rows, manifest)
    gold = {sid: validated_entities(row['entities'], sid, len(row['tokens']), types)
            for sid, row in dev_rows.items()}
    controls = negative_controls()
    predictions = {}
    for name in ('B0', 'E1'):
        root = ARTIFACTS / name / 'seed_42'
        config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
        summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
        artifact = json.loads((root / 'best_dev_predictions.json').read_text(encoding='utf-8'))
        if config['dataset_manifest_sha256'] != EXPECTED_MANIFEST_SHA or summary['dataset_manifest_sha256'] != EXPECTED_MANIFEST_SHA:
            raise ValueError(f'{name} trained on another manifest')
        if config['experiment'] != name or config['dev_split'] != 'dev' or config['train_split'] != 'train':
            raise ValueError(f'{name} experiment/split mismatch')
        if config['seed'] != 42 or config['run_kind'] != 'audited_t4_pilot':
            raise ValueError(f'{name} pilot identity mismatch')
        by_id = spans_from_rows(artifact)
        if set(by_id) != set(dev_rows):
            raise ValueError(f'{name} artifact does not cover whole dev')
        for sid, item in by_id.items():
            if item['tokens'] != dev_rows[sid]['tokens'] or item['gold'] != dev_rows[sid]['entities'] or item['offset'] != 0:
                raise ValueError(f'{name} artifact text/gold differs from locked dev: {sid}')
        pred = {sid: validated_entities(item['predicted'], sid, len(item['tokens']), types)
                for sid, item in by_id.items()}
        observed = score(gold, pred, types)
        if abs(observed['micro']['f1'] - summary['best_dev_f1']) > 1e-12:
            raise ValueError(f'{name} best summary F1 differs from prediction artifact')
        best_epoch = max(summary['epochs_this_invocation'], key=lambda item: item['validation']['micro']['f1'])
        expected = best_epoch['validation']
        for key in ('tp', 'fp', 'fn'):
            if observed['micro'][key] != expected['micro'][key]:
                raise ValueError(f'{name} independent {key} differs from training evaluator')
        for key in ('precision', 'recall', 'f1'):
            if abs(observed['micro'][key] - expected['micro'][key]) > 1e-12:
                raise ValueError(f'{name} independent {key} differs from training evaluator')
        for kind in types:
            for key in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1'):
                if abs(observed['per_type'][kind][key] - expected['per_type'][kind][key]) > 1e-12:
                    raise ValueError(f'{name} independent {kind}/{key} differs')
        predictions[name] = {'spans': pred, 'score': observed, 'best_epoch': best_epoch['epoch'],
                             'summary': summary, 'config': config,
                             'artifact_sha256': {filename: digest(root / filename) for filename in
                                                 ('config.json', 'summary.json', 'best_dev_predictions.json')}}

    dev_ids = sorted(gold, key=lambda sid: (len(dev_rows[sid]['tokens']), sid))
    rotated = dev_ids[len(dev_ids) // 2:] + dev_ids[:len(dev_ids) // 2]
    full_controls = {'all_o': counts(gold, {sid: set() for sid in gold}),
                     'perfect': counts(gold, {sid: set(values) for sid, values in gold.items()}),
                     'swapped': {name: counts(gold, {sid: predictions[name]['spans'][other]
                                                    for sid, other in zip(dev_ids, rotated)})
                                 for name in ('B0', 'E1')}}
    if full_controls['all_o']['f1'] != 0 or full_controls['perfect']['f1'] != 1:
        raise AssertionError('Full-dev negative control failed')
    if any(value['f1'] >= predictions[name]['score']['micro']['f1']
           for name, value in full_controls['swapped'].items()):
        raise AssertionError('Full-dev shuffled prediction control failed')

    train_entities = {(kind, normalized(row['tokens'][start:end]))
                      for row in source['train'] for start, end, kind in row['entities']}
    train_templates = {template(row) for row in source['train']}
    maximum = maximum_train_similarity(source['train'], source['dev'])
    canonical = {
        'train_dev': canonical_cross(source['train'], source['dev'], punctuation_free),
        'train_test': canonical_cross(source['train'], source['test'], punctuation_free),
        'dev_test': canonical_cross(source['dev'], source['test'], punctuation_free),
    }
    punctuation_overlap = {dev_id for _, dev_id in canonical['train_dev']['same_content_and_bio_ids']}
    high_similarity = {sid for sid, item in maximum.items() if item['jaccard'] >= .9}
    flagged = punctuation_overlap | high_similarity
    sensitivity = {}
    for label, excluded in [('punctuation_equivalent', punctuation_overlap),
                            ('jaccard_at_least_0.90', high_similarity),
                            ('union', flagged)]:
        retained = set(gold) - excluded
        sensitivity[label] = {'excluded_sentences': len(excluded),
                              'excluded_gold_entities': sum(len(gold[sid]) for sid in excluded),
                              'remaining_sentences': len(retained),
                              'B0': group_score(gold, predictions['B0']['spans'], retained),
                              'E1': group_score(gold, predictions['E1']['spans'], retained)}
    groups = defaultdict(list)
    entity_seen = Counter()
    for sid, row in dev_rows.items():
        value = maximum[sid]['jaccard']
        groups['similarity/' + similarity_bucket(value)].append(sid)
        groups['length/' + ('short_<=15' if len(row['tokens']) <= 15 else 'long_>=35' if len(row['tokens']) >= 35 else 'medium_16-34')].append(sid)
        groups['entity_presence/' + ('with_entity' if gold[sid] else 'none')].append(sid)
        groups['template/' + ('seen' if template(row) in train_templates else 'unseen')].append(sid)
        for start, end, kind in row['entities']:
            entity_seen['seen' if (kind, normalized(row['tokens'][start:end])) in train_entities else 'unseen'] += 1
    group_results = {}
    for label, ids in sorted(groups.items()):
        group_results[label] = {'sentences': len(ids), 'gold_entities': sum(len(gold[sid]) for sid in ids),
                                'sentences_with_entity': sum(bool(gold[sid]) for sid in ids),
                                'B0': group_score(gold, predictions['B0']['spans'], ids),
                                'E1': group_score(gold, predictions['E1']['spans'], ids)}
    entity_groups = {}
    for label, predicate in [
        ('seen', lambda sid, e: (e[2], normalized(dev_rows[sid]['tokens'][e[0]:e[1]])) in train_entities),
        ('unseen', lambda sid, e: (e[2], normalized(dev_rows[sid]['tokens'][e[0]:e[1]])) not in train_entities),
        ('one_token', lambda sid, e: e[1] - e[0] == 1),
        ('multi_token', lambda sid, e: e[1] - e[0] > 1),
    ]:
        entity_groups[label] = {}
        for name in ('B0', 'E1'):
            pred = predictions[name]['spans']
            entity_groups[label][name] = counts(
                {sid: {e for e in values if predicate(sid, e)} for sid, values in gold.items()},
                {sid: {e for e in values if predicate(sid, e)} for sid, values in pred.items()})

    all_errors, sample = {}, {}
    fp_error_types = {}
    for name in ('B0', 'E1'):
        pred = predictions[name]['spans']
        errors = []
        fp_reasons = Counter()
        for sid, row in dev_rows.items():
            g, p = gold[sid], pred[sid]
            if g != p:
                fp_details = []
                for entity in sorted(p - g):
                    if any(reference[:2] == entity[:2] for reference in g):
                        reason = 'wrong_type'
                    elif any(reference[2] == entity[2] and
                             max(reference[0], entity[0]) < min(reference[1], entity[1]) for reference in g):
                        reason = 'wrong_boundary'
                    else:
                        reason = 'spurious_or_unmatched'
                    fp_reasons[reason] += 1
                    fp_details.append({'entity': entity, 'reason': reason})
                errors.append({'id': sid, 'text': ' '.join(row['tokens']),
                               'gold': sorted(g), 'predicted': sorted(p),
                               'false_positive_detail': fp_details,
                               'tp': len(g & p), 'fp': len(p - g), 'fn': len(g - p),
                               'max_train_jaccard': maximum[sid]['jaccard']})
        all_errors[name] = errors
        fp_error_types[name] = dict(fp_reasons)
        categories = {
            'correct': [sid for sid in dev_rows if gold[sid] == pred[sid] and gold[sid]],
            'error': [item['id'] for item in errors],
            'multiple_entities': [sid for sid in dev_rows if len(gold[sid]) >= 3],
            'long': [sid for sid in dev_rows if len(dev_rows[sid]['tokens']) >= 40],
            'unseen_entity': [sid for sid in dev_rows if any((e[2], normalized(dev_rows[sid]['tokens'][e[0]:e[1]])) not in train_entities for e in gold[sid])],
            'near_train': [sid for sid in dev_rows if maximum[sid]['jaccard'] >= .9],
            'format_duplicate': [sid for sid in dev_rows if sid in punctuation_overlap],
            'no_entity': [sid for sid in dev_rows if not gold[sid]],
        }
        chosen = {}
        for category, ids in categories.items():
            chosen[category] = []
            for sid in sorted(ids, key=lambda value: (len(dev_rows[value]['tokens']), value))[:3]:
                row = dev_rows[sid]
                g, p = gold[sid], pred[sid]
                chosen[category].append({'id': sid, 'text': ' '.join(row['tokens']),
                                         'gold': sorted(g), 'predicted': sorted(p),
                                         'tp': len(g & p), 'fp': len(p - g), 'fn': len(g - p),
                                         'max_train_jaccard': maximum[sid]['jaccard']})
        sample[name] = chosen

    report = {'manifest_sha256': digest(manifest_path), 'split_counts': {s: len(source[s]) for s in source},
              'raw_dev_alignment': raw_alignment,
              'extra_canonical_train_dev': {
                  'nfkc_casefold': canonical_cross(source['train'], source['dev'], normalized),
                  'punctuation_free': canonical['train_dev']},
              'extra_punctuation_free_cross_split': canonical,
              'leakage_sensitivity': sensitivity,
              'negative_controls': controls,
              'full_dev_negative_controls': full_controls,
              'models': {name: {'independent': info['score'], 'best_epoch': info['best_epoch'],
                                'completed_epochs': info['summary']['completed_epochs'],
                                'total_seconds': info['summary']['total_seconds'],
                                'prediction_rows': len(info['spans']),
                                'predicted_entities': sum(map(len, info['spans'].values())),
                                'artifact_sha256': info['artifact_sha256'],
                                'reported_best_f1': info['summary']['best_dev_f1']}
                         for name, info in predictions.items()},
              'dev_difficulty': {'entity_counts': dict(Counter(e[2] for values in gold.values() for e in values)),
                                 'entity_seen': dict(entity_seen),
                                 'b0_unk_tokens': sum(token_id == manifest['vocabulary']['unk_id'] for row in source['dev'] for token_id in row['token_ids']),
                                 'b0_total_tokens': sum(len(row['token_ids']) for row in source['dev']),
                                 'sentences_without_entity': sum(not values for values in gold.values()),
                                 'mean_entities_per_sentence': sum(map(len, gold.values())) / len(gold),
                                 'sentence_length_buckets': {label: len(ids) for label, ids in groups.items() if label.startswith('length/')},
                                 'entity_length_counts': dict(sorted(Counter(e[1] - e[0] for values in gold.values() for e in values).items())),
                                 'one_token_entities': sum(e[1] - e[0] == 1 for values in gold.values() for e in values),
                                 'multi_token_entities': sum(e[1] - e[0] > 1 for values in gold.values() for e in values),
                                 'exact_masked_template_seen_sentences': len(groups['template/seen'])},
              'group_results': group_results, 'entity_group_results': entity_groups,
              'max_train_similarity': maximum,
              'error_sentence_counts': {name: len(values) for name, values in all_errors.items()},
              'false_positive_error_types': fp_error_types,
              'limitations': ['Template matching masks gold entity spans for analysis only.',
                              'Token-trigram Jaccard measures surface similarity, not semantic equivalence.',
                              'Only dev predictions are scored; test labels are never evaluated.']}
    save_json(OUTPUT, report)
    save_json(ERRORS, all_errors)
    save_json(SAMPLES, sample)
    example_table(dev_rows, gold, predictions, sample)
    print(json.dumps({key: value for key, value in report.items() if key != 'max_train_similarity'}, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
