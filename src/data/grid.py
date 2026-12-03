import torch
from .bio import TYPE_TO_ID


def spans_to_grid(length, spans, type_to_id=None):
    type_to_id = TYPE_TO_ID if type_to_id is None else type_to_id
    grid = torch.zeros(length, length, dtype=torch.long)
    for span in spans:
        if span.end > length:
            raise ValueError('Span extends beyond sentence')
        for i, j, value in [(k, k + 1, 1) for k in range(span.start, span.end - 1)] + [
                (span.end - 1, span.start, type_to_id[span.type])]:
            if grid[i, j] not in (0, value):
                raise ValueError('Incompatible relations in one grid cell')
            grid[i, j] = value
    return grid


def distance_ids(length, device=None):
    indices = torch.arange(length, device=device)
    offset = indices[:, None] - indices[None, :]
    bucket = (offset.abs().clamp_min(1).float().log2().floor().long() + 1).clamp_max(9)
    bucket = bucket + (offset < 0).long() * 9
    return torch.where(offset == 0, 19, bucket)


def region_ids(mask):
    n = mask.shape[-1]
    lower = torch.ones(n, n, dtype=torch.bool, device=mask.device).tril()
    return (1 + lower.long()) * mask.long()
