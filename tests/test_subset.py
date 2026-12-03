import pytest

from src.data.subset import (TYPES, assert_disjoint, length_bin, normalized_key, normalized_unique,
                             select_subset, text_key, unique_rows)


def row(tokens, entities, rid='x'):
    return {'id': rid, 'offset': 0, 'tokens': tokens, 'entities': entities,
            'input_ids': [0] + [1] * len(tokens) + [2],
            'word_ids': [-1] + list(range(len(tokens))) + [-1]}


def make_rows(n):
    rows = []
    for i in range(n):
        tokens = [f'w{i}', 'x'] * (i % 5 + 1)
        rows.append(row(tokens, [[0, 1, TYPES[i % len(TYPES)]]], f'id{i}'))
    return rows


def test_unique_rows_drops_conflicting_groups():
    rows = [row(['a'], [[0, 1, 'CQ']], 'a'), row(['a'], [[0, 1, 'NG']], 'b'), row(['b'], [], 'c')]
    kept, conflicts = unique_rows(rows)
    assert [r['id'] for r in kept] == ['c']
    assert len(conflicts) == 1


def test_normalized_unique_keeps_first_case_variant():
    rows = [row(['a'], [], 'one'), row(['A'], [], 'two')]
    kept = normalized_unique(rows)
    assert len(kept) == 1 and kept[0]['id'] == 'one'


def test_length_bin_boundaries():
    values = [length_bin(row(['x'] * n, [], str(n))) for n in [1, 16, 17, 32, 33, 64, 65]]
    assert values == [0, 0, 1, 1, 2, 2, 3]


def test_select_subset_is_deterministic_and_covers_types():
    rows = make_rows(400)
    first = select_subset(rows, 120, 'test-tag')
    second = select_subset(rows, 120, 'test-tag')
    assert [text_key(r) for r in first] == [text_key(r) for r in second]
    assert len(first) == 120
    assert {entity[2] for r in first for entity in r['entities']} == set(TYPES)
    assert len({normalized_key(r) for r in first}) == len(first)


def test_select_subset_rejects_insufficient_rows():
    with pytest.raises(ValueError, match='Insufficient'):
        select_subset(make_rows(10), 11, 'tag')


def test_assert_disjoint_raises_on_exact_and_normalized_overlap():
    train = [row(['a', 'b'], [], 'train')]
    with pytest.raises(ValueError, match='Exact-text'):
        assert_disjoint(train, {'dev': [row(['a', 'b'], [], 'dev')]})
    with pytest.raises(ValueError, match='Normalized-text'):
        assert_disjoint(train, {'dev': [row(['A', 'B'], [], 'dev')]})
