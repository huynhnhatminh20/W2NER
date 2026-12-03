"""Entity-set exact-match metrics, independent of both model implementations."""
from src.data.bio import TYPES


def prf(gold, predicted):
    tp = len(gold & predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    return {'precision': precision, 'recall': recall,
            'f1': 2 * tp / (len(gold) + len(predicted)) if gold or predicted else 0.0,
            'tp': tp, 'fp': len(predicted - gold), 'fn': len(gold - predicted), 'support': len(gold)}


def metrics(gold, predicted, types=TYPES):
    """Sets of (sentence_id, start, exclusive_end, type)."""
    gold, predicted = set(gold), set(predicted)
    by_type = {kind: prf({e for e in gold if e[-1] == kind}, {e for e in predicted if e[-1] == kind}) for kind in types}
    bins = {'1': (1, 1), '2-3': (2, 3), '4-7': (4, 7), '8+': (8, float('inf'))}
    by_length = {label: prf({e for e in gold if low <= e[2] - e[1] <= high},
                            {e for e in predicted if low <= e[2] - e[1] <= high})
                 for label, (low, high) in bins.items()}
    return {'micro': prf(gold, predicted), 'macro_f1': sum(m['f1'] for m in by_type.values()) / len(types),
            'per_type': by_type, 'per_length': by_length}


def error_examples(gold, predicted):
    gold, predicted = set(gold), set(predicted)
    errors = []
    for entity in sorted(predicted - gold):
        same_sentence = [g for g in gold if g[0] == entity[0]]
        reason = 'spurious'
        if any(g[1:3] == entity[1:3] for g in same_sentence):
            reason = 'type'
        elif any(g[3] == entity[3] and max(g[1], entity[1]) < min(g[2], entity[2]) for g in same_sentence):
            reason = 'boundary'
        errors.append({'status': 'FP', 'entity': entity, 'reason': reason})
    errors.extend({'status': 'FN', 'entity': e} for e in sorted(gold - predicted))
    errors.extend({'status': 'TP', 'entity': e} for e in sorted(gold & predicted))
    return errors
