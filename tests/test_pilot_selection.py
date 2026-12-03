from scripts.build_kaggle_validation_pilot import select_subset, text_key


def test_pilot_selection_deterministic_and_covers_types():
    kinds = ['CQ', 'VBPL', 'ĐT', 'NG', 'SL']
    rows = [{'id': f'train:{i}', 'tokens': [str(i)] * (i % 70 + 1), 'entities': [[0, 1, kinds[i % 5]]]} for i in range(100)]
    picked = select_subset(rows, 20)
    assert picked == select_subset(list(reversed(rows)), 20)
    assert len(picked) == len({text_key(r) for r in picked}) == 20
    assert {e[2] for r in picked for e in r['entities']} == set(kinds)
