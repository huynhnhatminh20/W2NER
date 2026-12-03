import pytest
import torch
from src.data.bio import Span, bio_to_spans, read_conll
from src.data.grid import spans_to_grid, distance_ids, region_ids
from src.data.dataset import align_pieces, chunk_ranges, collate
from src.data.prepare import windows, encode_record
from src.decoding.decoder import decode_grid, decode_paths, decode_bio, BIO_TO_ID


@pytest.mark.parametrize('tags,expected', [
    (['O', 'O'], []), (['B-CQ'], [Span(0, 1, 'CQ')]),
    (['B-VBPL', 'I-VBPL', 'I-VBPL'], [Span(0, 3, 'VBPL')]),
    (['B-CQ', 'B-CQ'], [Span(0, 1, 'CQ'), Span(1, 2, 'CQ')]),
    (['B-NG', 'O', 'B-SL'], [Span(0, 1, 'NG'), Span(2, 3, 'SL')]),
    (['O', 'B-ĐT', 'I-ĐT'], [Span(1, 3, 'ĐT')]),
])
def test_roundtrip(tags, expected):
    spans, repairs = bio_to_spans(tags)
    assert spans == expected and not repairs
    assert decode_grid(spans_to_grid(len(tags), spans)) == expected


@pytest.mark.parametrize('tags', [['I-CQ'], ['B-NG', 'I-CQ'], ['O', 'I-SL'], ['X-CQ'], ['B-UNKNOWN']])
def test_invalid_bio_rejected(tags):
    with pytest.raises(ValueError):
        bio_to_spans(tags)


def test_explicit_repair():
    spans, fixes = bio_to_spans(['I-SL', 'I-SL'], repair=True)
    assert spans == [Span(0, 2, 'SL')]
    assert fixes == [{'index': 0, 'old': 'I-SL', 'new': 'B-SL'}]


def test_grid_hand_computed():
    grid = spans_to_grid(3, [Span(0, 2, 'CQ'), Span(2, 3, 'SL')])
    assert grid.tolist() == [[0, 1, 0], [2, 0, 0], [0, 0, 6]]
    grid[0, 1] = 0
    assert decode_grid(grid) == [Span(2, 3, 'SL')]


def test_generic_discontinuous_path():
    grid = torch.zeros(4, 4, dtype=torch.long)
    grid[0, 2] = grid[2, 3] = 1
    grid[3, 0] = 2
    assert decode_paths(grid) == {((0, 2, 3), 'CQ')}
    assert decode_grid(grid) == []


def test_baseline_decoding_padding():
    ids = [BIO_TO_ID[t] for t in ['I-CQ', 'I-CQ', 'B-NG', 'I-SL']]
    assert decode_bio(ids, 3) == [Span(0, 2, 'CQ'), Span(2, 3, 'NG')]
    assert decode_bio([0, 0]) == []


def test_distances_regions():
    d = distance_ids(5)
    assert d[0].tolist() == [19, 10, 11, 11, 12]
    assert d[:, 0].tolist() == [19, 1, 2, 2, 3]
    mask = torch.tensor([[[True, True, False], [True, True, False], [False, False, False]]])
    assert region_ids(mask).tolist() == [[[2, 1, 0], [2, 2, 0], [0, 0, 0]]]


class FakeTokenizer:
    unk_token_id = 3
    def encode(self, word, add_special_tokens=False):
        return [4] * len(word)
    def build_inputs_with_special_tokens(self, ids):
        return [0] + ids + [2]
    def get_special_tokens_mask(self, ids, already_has_special_tokens=False):
        return [1] + [0] * len(ids) + [1]
    def num_special_tokens_to_add(self):
        return 2


def test_alignment():
    assert align_pieces([[4, 5], [6]], FakeTokenizer()) == ([0, 4, 5, 6, 2], [-1, 0, 0, 1, -1])


def test_padding_masks(batch):
    assert batch['attention_mask'].sum().item() == 9
    assert batch['grid_mask'].sum().item() == 10
    assert batch['word_mask'].sum().item() == 4
    assert batch['word_ids'][1, 3:].tolist() == [-1, -1, -1]
    assert batch['bio_labels'][1, 1:].tolist() == [-100, -100]
    assert batch['token_ids'].tolist() == [[2, 3, 4], [5, 0, 0]]


def test_windows_do_not_depend_on_labels():
    pieces = [[4, 5]] * 9
    assert list(windows(pieces, max_pieces=10, overlap=2)) == [(0, 4), (2, 6), (4, 8), (6, 9)]
    with pytest.raises(ValueError):
        list(windows([[4] * 20], max_pieces=10))


def test_entity_not_silently_lost():
    record = {'id': 'synthetic:2', 'tokens': ['aa'] * 6, 'entities': [[1, 5, 'CQ']]}
    with pytest.raises(ValueError, match='not wholly covered'):
        encode_record(record, FakeTokenizer(), max_pieces=8, overlap=0)


def test_conll_ner_column_not_last(tmp_path):
    path = tmp_path / 'sample.txt'
    path.write_text('a N B-NP B-CQ B-ĐT\nb V O O O', encoding='utf-8')
    row = list(read_conll(path))[0]
    assert row['tags'] == ['B-CQ', 'O']
