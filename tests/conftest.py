import pytest
import torch
from transformers import RobertaConfig, RobertaModel
from src.data.dataset import collate


@pytest.fixture(autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


@pytest.fixture
def tiny_backbone():
    # Random small backbone ONLY for algorithm tests, never a research checkpoint.
    return RobertaModel(RobertaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=24, max_position_embeddings=32,
        hidden_dropout_prob=0., attention_probs_dropout_prob=0., pad_token_id=1))


@pytest.fixture
def rows():
    return [
        {'id': 'synthetic:0', 'offset': 0, 'tokens': ['a', 'b', 'c'],
         'input_ids': [0, 4, 5, 6, 7, 2], 'word_ids': [-1, 0, 0, 1, 2, -1],
         'token_ids': [2, 3, 4],
         'entities': [[0, 2, 'CQ'], [2, 3, 'NG']]},
        {'id': 'synthetic:1', 'offset': 0, 'tokens': ['d'],
         'input_ids': [0, 8, 2], 'word_ids': [-1, 0, -1], 'token_ids': [5], 'entities': []},
    ]


@pytest.fixture
def batch(rows):
    return collate(rows)


@pytest.fixture
def model_config():
    return {'experiment': 'E1', 'lstm_dim': 12, 'conv_dim': 8, 'biaffine_dim': 10, 'mlp_dim': 12,
            'embedding_dropout': 0., 'conv_dropout': 0., 'head_dropout': 0.,
            'distance_dim': 3, 'region_dim': 3, 'dilations': [1, 2, 3],
            'baseline_architecture': 'bilstm_crf', 'vocab_size': 16, 'word_pad_id': 0,
            'baseline_embedding_dim': 8, 'baseline_hidden_dim': 6,
            'baseline_lstm_layers': 1, 'baseline_dropout': 0.}
