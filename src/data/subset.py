"""Deterministic subset selection with explicit exact/normalized leakage guards."""
from collections import Counter
import hashlib
import json
from pathlib import Path

TYPES = ('CQ', 'VBPL', 'ĐT', 'NG', 'SL')


def text_key(row):
    return hashlib.sha256(json.dumps(row['tokens'], ensure_ascii=False).encode()).hexdigest()


def normalized_key(row):
    """Case-folded token sequence; catches trivial case variants, not semantics."""
    return hashlib.sha256(json.dumps([token.casefold() for token in row['tokens']],
                                    ensure_ascii=False).encode()).hexdigest()


def length_bin(row):
    n = len(row['tokens'])
    return 0 if n <= 16 else 1 if n <= 32 else 2 if n <= 64 else 3


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def unique_rows(rows):
    """Keep one row per exact token sequence; drop every group with conflicting labels."""
    unique, conflicting = {}, set()
    for row in rows:
        key = text_key(row)
        if key in unique and unique[key]['entities'] != row['entities']:
            conflicting.add(key)
        unique.setdefault(key, row)
    return [row for key, row in unique.items() if key not in conflicting], conflicting


def normalized_unique(rows):
    seen, kept = set(), []
    for row in rows:
        key = normalized_key(row)
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def select_subset(rows, count, tag):
    """Deterministic, length-stratified selection with five-type coverage."""
    if count < 1:
        raise ValueError('Subset size must be positive')
    pool = normalized_unique(rows)
    if count > len(pool):
        raise ValueError(f'Insufficient distinct unambiguous sentences: {len(pool)} < {count}')
    ordered = sorted(pool, key=lambda row: hashlib.sha256((tag + ':' + text_key(row)).encode()).hexdigest())
    bins = [[row for row in ordered if length_bin(row) == b] for b in range(4)]
    quotas = [int(count * len(group) / len(pool)) for group in bins]
    remaining = count - sum(quotas)
    priorities = sorted(range(4), key=lambda b: count * len(bins[b]) / len(pool) - quotas[b], reverse=True)
    for b in priorities[:remaining]:
        quotas[b] += 1
    selected = [row for group, quota in zip(bins, quotas) for row in group[:quota]]
    # Guarantee every declared type at least once without changing the requested size.
    for kind in TYPES:
        if any(kind in {entity[2] for entity in row['entities']} for row in selected):
            continue
        candidate = next((row for row in ordered if kind in {entity[2] for entity in row['entities']}), None)
        if candidate is None:
            raise ValueError(f'Class absent from candidate pool: {kind}')
        classes = {entity[2] for row in selected for entity in row['entities']}
        for index in range(len(selected) - 1, -1, -1):
            remainder = selected[:index] + selected[index + 1:] + [candidate]
            if classes <= {entity[2] for row in remainder for entity in row['entities']}:
                selected = remainder
                break
        else:
            raise ValueError('Cannot preserve class coverage at requested subset size')
    return selected


def describe(rows):
    ids = Counter(row['id'] for row in rows)
    return {'sentences': len(ids), 'windows': len(rows),
            'multiwindow_sentences': sum(1 for value in ids.values() if value > 1),
            'max_original_pieces': max(len(row['input_ids']) for row in rows),
            'entity_counts': dict(Counter(entity[2] for row in rows for entity in row['entities'])),
            'entity_lengths': dict(Counter(entity[1] - entity[0] for row in rows for entity in row['entities']))}


def assert_disjoint(selected, blocked):
    """Raise if selected text overlaps any blocked split by exact or case-normalized form."""
    exact = {text_key(row) for row in selected}
    normalized = {normalized_key(row) for row in selected}
    for name, rows in blocked.items():
        other_exact = {text_key(row) for row in rows}
        other_normalized = {normalized_key(row) for row in rows}
        if exact & other_exact:
            raise ValueError(f'Exact-text overlap between selected train and {name}')
        if normalized & other_normalized:
            raise ValueError(f'Normalized-text overlap between selected train and {name}')
