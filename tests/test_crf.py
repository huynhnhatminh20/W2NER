import itertools

import torch

from src.models.baseline import BiLSTMCRF, LinearChainCRF


def brute_force(crf, emissions, length):
    mask = torch.ones(1, length, dtype=torch.bool)
    scores = []
    paths = []
    for values in itertools.product(range(crf.num_tags), repeat=length):
        tags = torch.tensor([values])
        scores.append(crf.sequence_score(emissions[:, :length], tags, mask)[0])
        paths.append(list(values))
    stacked = torch.stack(scores)
    return torch.logsumexp(stacked, 0), paths[int(stacked.argmax())]


def test_log_partition_and_viterbi_match_brute_force():
    torch.manual_seed(3)
    crf = LinearChainCRF(3, constrain_bio=False)
    emissions = torch.randn(1, 3, 3)
    mask = torch.ones(1, 3, dtype=torch.bool)
    expected_partition, expected_path = brute_force(crf, emissions, 3)
    torch.testing.assert_close(crf.log_partition(emissions, mask)[0], expected_partition)
    assert crf.decode(emissions, mask)[0] == expected_path


def test_crf_padding_mask_excludes_padded_emissions():
    torch.manual_seed(5)
    crf = LinearChainCRF(3, constrain_bio=False)
    emissions = torch.randn(1, 3, 3)
    emissions[:, 2] = 1000
    padded = crf.log_partition(emissions, torch.tensor([[True, True, False]]))
    short = crf.log_partition(emissions[:, :2], torch.tensor([[True, True]]))
    torch.testing.assert_close(padded, short)
    assert len(crf.decode(emissions, torch.tensor([[True, True, False]]))[0]) == 2


def test_bio_constraints_disallow_initial_i_tag():
    crf = LinearChainCRF(11, constrain_bio=True)
    emissions = torch.zeros(1, 1, 11)
    emissions[0, 0, 2] = 1000  # I-CQ in the fixed BIO_TAGS order.
    assert crf.decode(emissions, torch.ones(1, 1, dtype=torch.bool))[0][0] != 2


def test_bilstm_crf_overfits_tiny_batch():
    torch.manual_seed(11)
    config = {'baseline_architecture': 'bilstm_crf', 'vocab_size': 8, 'word_pad_id': 0,
              'baseline_embedding_dim': 8, 'baseline_hidden_dim': 8,
              'baseline_lstm_layers': 1, 'baseline_dropout': 0.}
    model = BiLSTMCRF(config)
    batch = {'token_ids': torch.tensor([[2, 3, 4]]),
             'word_mask': torch.tensor([[True, True, True]]),
             'bio_labels': torch.tensor([[1, 2, 0]])}
    optimizer = torch.optim.Adam(model.parameters(), lr=.05)
    first = None
    for _ in range(80):
        optimizer.zero_grad()
        emissions = model(batch)
        loss = model.loss(emissions, batch)
        first = loss.item() if first is None else first
        loss.backward()
        optimizer.step()
    final = model.loss(model(batch), batch).item()
    assert final < first * .05
    assert model.decode(model(batch), batch['word_mask'])[0] == [1, 2, 0]
