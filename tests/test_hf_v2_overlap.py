import pytest

from scripts.build_hf_audited_v2 import remaining_cross_groups, reviewed_removals
from scripts.review_hf_v2_overlap import review
from src.data.canonical import content_tokens, tagged_content


def row(row_id, tokens, entities=()):
    return {'id': row_id, 'tokens': tokens, 'entities': list(entities)}


def test_canonical_content_keeps_words_digits_and_bio():
    left = row('train:1', ['Bước', '100000', 'nước_ngoài', ',', 'Sở'], [(4, 5, 'CQ')])
    right = row('dev:1', ['bước', '100.000', 'nướcngoài', ';', 'Sở'], [(4, 5, 'CQ')])
    assert content_tokens(left['tokens']) == content_tokens(right['tokens'])
    assert tagged_content(left) == tagged_content(right)
    assert content_tokens(['100000']) != content_tokens(['100001'])
    assert tagged_content(row('x:1', ['Sở'], [(0, 1, 'CQ')])) != tagged_content(
        row('x:2', ['Sở'], [(0, 1, 'ĐT')]))


def test_group_priority_keeps_all_rows_in_highest_split():
    splits = {'train': [row('train:1', ['A', ',']), row('train:2', ['A', '.'])],
              'dev': [row('dev:1', ['A'])],
              'test': [row('test:1', ['A']), row('test:2', ['A', ';'])]}
    result = review(splits)
    assert result['group_count'] == 1
    assert result['annotation_conflicts'] == 0
    assert result['groups'][0]['kept_ids'] == ['test:1', 'test:2']
    assert {item['id'] for item in result['proposed_removed']} == {'train:1', 'train:2', 'dev:1'}
    assert not remaining_cross_groups({'train': [], 'dev': [], 'test': splits['test']})


def test_reviewed_removal_rejects_annotation_conflict():
    with pytest.raises(ValueError, match='conflict'):
        reviewed_removals({'source_manifest_sha256':
                           'dc81b9c27703eda635c436a4a296f9688203d91100612a125ed7f60b4a30b752',
                           'annotation_conflicts': 1}, {'train:1'})


def test_unreviewed_case_variant_requires_adjudication():
    with pytest.raises(ValueError, match='Unreviewed lexical change'):
        review({'train': [row('train:1', ['Sở'])], 'dev': [row('dev:1', ['sở'])], 'test': []})


def test_remaining_cross_groups_detects_same_content_even_with_different_bio():
    splits = {'train': [row('train:1', ['Sở'], [(0, 1, 'CQ')])],
              'dev': [row('dev:1', ['sở'], [(0, 1, 'ĐT')])]}
    remaining = remaining_cross_groups(splits)
    assert len(remaining) == 1 and remaining[0]['same_bio'] is False
