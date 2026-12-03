import pytest
import torch

from src.data.dataset import collate
from src.decoding.decoder import bio_tags_for, decode_bio, decode_grid
from src.evaluation.metrics import metrics
from src.models.factory import make_model


TYPES = ('AGE', 'DATE', 'GENDER', 'JOB', 'LOCATION', 'NAME', 'ORGANIZATION',
         'PATIENT_ID', 'SYMPTOM_AND_DISEASE', 'TRANSPORTATION')
ROWS = [
    {'id': 'train:synthetic0', 'offset': 0, 'tokens': ['Bệnh_nhân', '17'],
     'entities': [[0, 2, 'PATIENT_ID']], 'input_ids': [0, 3, 4, 2],
     'word_ids': [-1, 0, 1, -1], 'token_ids': [2, 3]},
    {'id': 'train:synthetic1', 'offset': 0, 'tokens': ['30'],
     'entities': [[0, 1, 'AGE']], 'input_ids': [0, 5, 2],
     'word_ids': [-1, 0, -1], 'token_ids': [4]},
]


@pytest.mark.parametrize('experiment', ['B0', 'E1', 'E2', 'E3', 'E4'])
def test_phoner_ten_class_heads_and_masks(experiment, tiny_backbone, model_config):
    config = {**model_config, 'experiment': experiment, 'entity_types': TYPES}
    config.update({'E2': {'use_dconv': False}, 'E3': {'distance_dim': 0},
                   'E4': {'region_dim': 0}}.get(experiment, {}))
    batch = collate(ROWS, entity_types=TYPES)
    assert batch['bio_labels'][1, 1] == -100
    assert batch['grid_mask'][1, 1].sum() == 0
    assert batch['grid_labels'][0, 1, 0] == 2 + TYPES.index('PATIENT_ID')
    model = make_model(config, tiny_backbone)
    logits = model(batch)
    assert logits.shape[-1] == (21 if experiment == 'B0' else 12)
    loss = model.loss(logits, batch)
    loss.backward()
    assert torch.isfinite(loss)


def test_phoner_decoding_and_exact_metric():
    batch = collate(ROWS, entity_types=TYPES)
    tags = bio_tags_for(TYPES)
    assert decode_bio([tags.index('B-PATIENT_ID'), tags.index('I-PATIENT_ID')], 2, TYPES)[0].type == 'PATIENT_ID'
    assert decode_grid(batch['grid_labels'][0], 2, TYPES)[0].type == 'PATIENT_ID'
    gold = {('a', 0, 2, 'PATIENT_ID')}
    predicted = {('a', 0, 2, 'AGE')}
    result = metrics(gold, predicted, TYPES)
    assert result['micro']['tp'] == 0 and result['micro']['fp'] == result['micro']['fn'] == 1
    assert len(result['per_type']) == 10
