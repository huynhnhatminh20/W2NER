from src.data.bio import Span, TYPES, bio_to_spans

BIO_TAGS = ('O',) + tuple(tag + '-' + kind for kind in TYPES for tag in ('B', 'I'))
BIO_TO_ID = {tag: i for i, tag in enumerate(BIO_TAGS)}


def bio_tags_for(types):
    return ('O',) + tuple(tag + '-' + kind for kind in types for tag in ('B', 'I'))


def decode_bio(ids, length=None, types=TYPES):
    """Convert predicted BIO IDs to spans; repair invalid external sequences."""
    values = ids.tolist() if hasattr(ids, 'tolist') else list(ids)
    vocabulary = bio_tags_for(types)
    tags = [vocabulary[i] for i in values[:length]]
    return bio_to_spans(tags, repair=True, types=types)[0]


def decode_grid(grid, length=None, types=TYPES):
    """Contiguous NNW paths closed by typed THW. Retain overlapping candidates."""
    values = grid.tolist() if hasattr(grid, 'tolist') else grid
    n = len(values) if length is None else length
    spans = set()
    for head in range(n):
        for tail in range(head, n):
            if tail > head and values[tail - 1][tail] != 1:
                break
            relation = values[tail][head]
            if 2 <= relation < len(types) + 2:
                spans.add(Span(head, tail + 1, types[relation - 2]))
    return sorted(spans)


def decode_paths(grid, max_paths=10000):
    """General monotonic DAG decoder; synthetic verification only, not PAP metric.

    Fail explicitly on exponential output rather than silently drop candidates.
    """
    values = grid.tolist() if hasattr(grid, 'tolist') else grid
    n, result = len(values), set()
    for tail in range(n):
        for head in range(tail + 1):
            label = values[tail][head]
            if not 2 <= label < len(TYPES) + 2:
                continue
            stack = [(head,)]
            while stack:
                path = stack.pop()
                if path[-1] == tail:
                    result.add((path, TYPES[label - 2]))
                    if len(result) > max_paths:
                        raise RuntimeError('Decoder path budget exceeded')
                else:
                    stack.extend(path + (j,) for j in range(path[-1] + 1, tail + 1) if values[path[-1]][j] == 1)
                    if len(stack) > max_paths:
                        raise RuntimeError('Decoder frontier budget exceeded')
    return result
