"""Shared source-token alignment and dynamic padding for all five experiments."""
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from .bio import Span, TYPES
from .grid import spans_to_grid
from src.decoding.decoder import bio_tags_for


def tokenize_words(words, tokenizer):
    pieces = []
    for word in words:
        ids = tokenizer.encode(word, add_special_tokens=False)
        pieces.append(ids or [tokenizer.unk_token_id])
    return pieces


def align_pieces(pieces, tokenizer):
    flat = [p for word in pieces for p in word]
    ids = tokenizer.build_inputs_with_special_tokens(flat)
    special = tokenizer.get_special_tokens_mask(flat, already_has_special_tokens=False)
    owners = iter(i for i, word in enumerate(pieces) for _ in word)
    word_ids = [-1 if flag else next(owners) for flag in special]
    if len(ids) != len(word_ids) or sum(x >= 0 for x in word_ids) != len(flat):
        raise ValueError('Tokenizer special-token alignment mismatch')
    return ids, word_ids


def chunk_ranges(pieces, spans, max_pieces=256, max_words=128, special_count=2):
    """No dropped words/entities. Gold-safe boundaries; error if impossible."""
    budget = max_pieces - special_count
    if budget <= 0 or max_words < 1:
        raise ValueError('Invalid input limits')
    start, ranges = 0, []
    while start < len(pieces):
        end, count = start, 0
        while end < len(pieces) and end - start < max_words and count + len(pieces[end]) <= budget:
            count += len(pieces[end])
            end += 1
        for span in spans:
            if span.start < end < span.end:
                end = min(end, span.start)
        if end <= start:
            raise ValueError(f'Word/entity beginning at {start} exceeds limits; increase limits or review source')
        ranges.append((start, end))
        start = end
    return ranges


class EncodedDataset(Dataset):
    def __init__(self, path):
        self.rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]
        if not self.rows:
            raise ValueError(f'Empty dataset: {path}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(rows, pad_id=1, entity_types=TYPES):
    bio_to_id = {tag: index for index, tag in enumerate(bio_tags_for(entity_types))}
    type_to_id = {kind: index + 2 for index, kind in enumerate(entity_types)}
    b, n, s = len(rows), max(len(r['tokens']) for r in rows), max(len(r['input_ids']) for r in rows)
    ids = torch.full((b, s), pad_id, dtype=torch.long)
    owners = torch.full((b, s), -1, dtype=torch.long)
    attention = torch.zeros(b, s, dtype=torch.bool)
    word_mask = torch.zeros(b, n, dtype=torch.bool)
    grid = torch.zeros(b, n, n, dtype=torch.long)
    bio = torch.full((b, n), -100, dtype=torch.long)
    token_ids = torch.zeros(b, n, dtype=torch.long)
    for i, row in enumerate(rows):
        ni, si = len(row['tokens']), len(row['input_ids'])
        ids[i, :si] = torch.tensor(row['input_ids'])
        owners[i, :si] = torch.tensor(row['word_ids'])
        attention[i, :si] = True
        word_mask[i, :ni] = True
        if 'token_ids' in row:
            token_ids[i, :ni] = torch.tensor(row['token_ids'])
        spans = [Span(*entity) for entity in row['entities']]
        grid[i, :ni, :ni] = spans_to_grid(ni, spans, type_to_id)
        bio[i, :ni] = 0
        for span in spans:
            bio[i, span.start] = bio_to_id['B-' + span.type]
            bio[i, span.start + 1:span.end] = bio_to_id['I-' + span.type]
    return {'input_ids': ids, 'word_ids': owners, 'attention_mask': attention,
            'word_mask': word_mask, 'grid_mask': word_mask[:, :, None] & word_mask[:, None, :],
            'grid_labels': grid, 'bio_labels': bio, 'token_ids': token_ids, 'rows': rows}
