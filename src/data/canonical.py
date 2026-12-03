"""Fixed, label-aware canonicalization for confirmed formatting duplicates.

This key is used only for review and split filtering, never as model input.
It preserves letters and digits. Removing punctuation can still conflate
meaningful forms, so every cross-split group must be reviewed before removal.
"""
import unicodedata


def content_tokens(tokens):
    result = []
    for token in tokens:
        normalized = unicodedata.normalize('NFKC', token).casefold()
        normalized = ''.join(char for char in normalized
                             if not unicodedata.category(char).startswith('P'))
        normalized = ' '.join(normalized.split())
        if normalized:
            result.append(normalized)
    return tuple(result)


def tagged_content(row):
    tokens = row['tokens']
    tags = ['O'] * len(tokens)
    for start, end, kind in row['entities']:
        if not 0 <= start < end <= len(tokens):
            raise ValueError(f"Invalid entity in {row['id']}: {(start, end, kind)}")
        tags[start] = 'B-' + kind
        for index in range(start + 1, end):
            tags[index] = 'I-' + kind
    result = []
    for token, tag in zip(tokens, tags):
        normalized = content_tokens([token])
        if normalized:
            result.append((normalized[0], tag))
    return tuple(result)
