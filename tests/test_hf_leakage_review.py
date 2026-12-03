from scripts.build_hf_audited import select_removals
from scripts.review_hf_leakage import classify


def row(tokens, tags):
    return {'tokens': tokens, 'tags': tags}


def test_only_formatting_with_aligned_bio_is_confirmed():
    left = row(['Sở_y_tế', ',', 'Hà_Nội'], ['B-CQ', 'O', 'O'])
    formatted = row(['SỞ_Y_TẾ', 'Hà_Nội'], ['B-CQ', 'O'])
    changed_entity = row(['Bộ_y_tế', ',', 'Hà_Nội'], ['B-CQ', 'O', 'O'])
    changed_action = row(['Sở_y_tế', ',', 'Đà_Nẵng'], ['B-CQ', 'O', 'O'])
    assert classify(left, formatted, 'near')[0] == 'confirmed_same_content'
    assert classify(left, changed_entity, 'near')[0] == 'template_different_content'
    assert classify(left, changed_action, 'near')[0] == 'uncertain'


def test_removal_requires_confirmation_and_prefers_test_then_dev():
    def pair(left, right, classification):
        return {'left': {'id': left, 'split': left.split(':')[0]},
                'right': {'id': right, 'split': right.split(':')[0]},
                'classification': classification, 'source': 'near',
                'similarity': 0.95, 'reason': 'unit test', 'pair': 'unit test'}

    review = {'pairs': [
        pair('train:1', 'dev:2', 'confirmed_same_content'),
        pair('dev:3', 'test:4', 'confirmed_same_content'),
        pair('train:5', 'test:6', 'uncertain'),
        pair('train:7', 'test:8', 'template_different_content'),
    ]}
    removals = select_removals(review)
    assert set(removals) == {'train:1', 'dev:3'}
    assert removals['train:1'][0]['retained_id'] == 'dev:2'
    assert removals['dev:3'][0]['retained_id'] == 'test:4'
