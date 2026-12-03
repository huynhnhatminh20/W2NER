"""Strict BIO parsing. Entity spans use zero-based, half-open coordinates."""
from dataclasses import dataclass
from pathlib import Path

TYPES = ('CQ', 'VBPL', 'ĐT', 'NG', 'SL')
TYPE_TO_ID = {name: i + 2 for i, name in enumerate(TYPES)}


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    type: str

    def __post_init__(self):
        if not 0 <= self.start < self.end or not isinstance(self.type, str) or not self.type:
            raise ValueError(f'Invalid span: {self}')


def bio_to_spans(tags, repair=False, types=TYPES):
    """Return (spans, repairs). Repair means explicit I→B at illegal transitions."""
    spans, repairs = [], []
    start, active = None, None
    for i, tag in enumerate([*tags, 'O']):
        if tag == 'O':
            prefix, kind = 'O', None
        else:
            try:
                prefix, kind = tag.split('-', 1)
            except ValueError as exc:
                raise ValueError(f'Invalid BIO tag at {i}: {tag}') from exc
            if prefix not in {'B', 'I'} or kind not in types:
                raise ValueError(f'Unknown BIO tag at {i}: {tag}')
        if prefix == 'I' and active != kind:
            if not repair:
                raise ValueError(f'Illegal BIO transition at {i}: {tag}, previous type={active}')
            repairs.append({'index': i, 'old': tag, 'new': 'B-' + kind})
            prefix = 'B'
        if active is not None and (prefix != 'I' or kind != active):
            spans.append(Span(start, i, active))
            start, active = None, None
        if prefix == 'B':
            start, active = i, kind
    return spans, repairs


def read_conll(path, ner_column=3):
    """Release files have FIVE fields; NER is fourth, not last. Keep all fields."""
    words, tags, fields, start_line = [], [], [], 1
    with Path(path).open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                if words:
                    yield {'tokens': words, 'tags': tags, 'fields': fields, 'line': start_line}
                    words, tags, fields = [], [], []
                start_line = line_number + 1
                continue
            columns = line.split()
            if len(columns) <= ner_column:
                raise ValueError(f'{path}:{line_number}: expected NER column {ner_column}')
            words.append(columns[0])
            tags.append(columns[ner_column])
            fields.append(columns)
    if words:
        yield {'tokens': words, 'tags': tags, 'fields': fields, 'line': start_line}
