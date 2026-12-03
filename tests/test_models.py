import copy
import pytest
import torch
from src.models.factory import make_model
from src.models.w2ner import masked_ce
from src.models.encoder import pool_words
from src.models.pair_representation import ConditionalPairs
from src.data.dataset import collate
from src.training.checkpoint import save_checkpoint, load_trained_model, seed_everything, rng_state, restore_rng


@pytest.mark.parametrize('experiment', ['B0', 'E1', 'E2', 'E3', 'E4'])
def test_forward_backward(experiment, tiny_backbone, batch, model_config):
    config = {**model_config, 'experiment': experiment}
    config.update({'E2': {'use_dconv': False}, 'E3': {'distance_dim': 0}, 'E4': {'region_dim': 0}}.get(experiment, {}))
    model = make_model(config, tiny_backbone)
    logits = model(batch)
    assert logits.shape == ((2, 3, 11) if experiment == 'B0' else (2, 3, 3, 7))
    loss = model.loss(logits, batch)
    loss.backward()
    assert torch.isfinite(loss)
    if experiment == 'B0':
        assert model.embedding.weight.grad.abs().sum() > 0
    else:
        assert model.words.backbone.embeddings.word_embeddings.weight.grad.abs().sum() > 0
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    if experiment == 'E2':
        assert not list(model.convolutions.layers)
        assert model.pairs.distance is not None and model.pairs.region is not None
    if experiment == 'E3':
        assert model.pairs.distance is None and model.pairs.region is not None
    if experiment == 'E4':
        assert model.pairs.region is None and model.pairs.distance is not None


@pytest.mark.parametrize('experiment', ['B0', 'E1'])
def test_padding_invariance(experiment, tiny_backbone, rows, model_config):
    model = make_model({**model_config, 'experiment': experiment}, tiny_backbone).eval()
    with torch.no_grad():
        alone = model(collate([rows[1]]))
        together = model(collate(rows))
    expected = together[1:2, :1] if experiment == 'B0' else together[1:2, :1, :1]
    torch.testing.assert_close(alone, expected, atol=2e-6, rtol=1e-5)


def test_pooling_excludes_special_and_padding():
    pieces = torch.tensor([[[99., 99.], [1., -2.], [3., -4.], [88., 88.]]], requires_grad=True)
    pooled = pool_words(pieces, torch.tensor([[-1, 0, 0, -1]]), torch.tensor([[True, False]]))
    assert pooled.tolist() == [[[3., -2.], [0., 0.]]]
    pooled.sum().backward()
    assert pieces.grad[0, 0].abs().sum() == 0 and pieces.grad[0, 3].abs().sum() == 0


def test_cln_orientation():
    words = torch.tensor([[[0., 2.], [2., 0.]]])
    pairs = ConditionalPairs(2)(words)
    torch.testing.assert_close(pairs[0, 0], torch.tensor([[-1., 1.], [1., -1.]]))
    torch.testing.assert_close(pairs[0, 0], pairs[0, 1])


def test_cln_condition_is_row_not_column():
    condition = ConditionalPairs(2)
    with torch.no_grad():
        condition.affine.weight[2:] = torch.eye(2)
    words = torch.tensor([[[0., 2.], [2., 0.]]])
    pairs = condition(words)
    # beta equals the ROW vector; normalized COLUMN 1 is [1,-1].
    torch.testing.assert_close(pairs[0, 0, 1], torch.tensor([1., 1.]))
    torch.testing.assert_close(pairs[0, 1, 0], torch.tensor([1., 1.]))
    torch.testing.assert_close(pairs[0, 0, 0], torch.tensor([-1., 3.]))


def test_biaffine_and_mlp_add_logits():
    from src.models.relation_classifier import RelationClassifier
    head = RelationClassifier(2, 1, classes=1, biaffine_dim=2, mlp_dim=2, dropout=0.)
    head.subject = torch.nn.Identity()
    head.object = torch.nn.Identity()
    head.grid_head = torch.nn.Linear(1, 1)
    with torch.no_grad():
        head.bilinear.copy_(torch.eye(2).unsqueeze(0))
        head.affine_subject.weight.fill_(1.)
        head.affine_object.weight.fill_(2.)
        head.affine_object.bias.fill_(3.)
        head.grid_head.weight.fill_(4.)
        head.grid_head.bias.fill_(5.)
    words = torch.tensor([[[1., 2.], [3., 4.]]])
    result = head(words, torch.ones(1, 2, 2, 1))
    # dot([1,2],[3,4]) + sum([1,2]) + 2*sum([3,4])+3 + 4*1+5
    assert result[0, 0, 1, 0] == 40


@pytest.mark.parametrize('grid', [False, True])
def test_loss_padding_and_gradient(grid):
    shape = (1, 2, 2) if grid else (1, 2)
    logits = torch.zeros(*shape, 3, requires_grad=True)
    labels = torch.full(shape, -999, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    index = (0, 0, 0) if grid else (0, 0)
    labels[index], mask[index] = 1, True
    loss = masked_ce(logits, labels, mask)
    torch.testing.assert_close(loss, torch.tensor(3.).log())
    loss.backward()
    assert logits.grad[~mask].abs().sum() == 0
    assert logits.grad[mask].abs().sum() > 0


@pytest.mark.parametrize('experiment', ['B0', 'E1'])
def test_checkpoint_inference_consistency(tmp_path, tiny_backbone, batch, model_config, experiment):
    config = {**model_config, 'experiment': experiment}
    model = make_model(config, tiny_backbone).eval()
    path = tmp_path / 'test_only.pt'
    payload = {'config': config, 'model': model.state_dict(),
               'architecture': 'bilstm_crf' if experiment == 'B0' else 'w2ner'}
    if experiment != 'B0':
        payload['backbone_config'] = tiny_backbone.config.to_dict()
    save_checkpoint(path, payload)
    restored, _ = load_trained_model(path)
    with torch.no_grad():
        torch.testing.assert_close(model(batch), restored(batch), rtol=0, atol=0)


def test_rng_restore():
    seed_everything(42)
    state = rng_state()
    expected = torch.rand(5)
    restore_rng(state)
    torch.testing.assert_close(expected, torch.rand(5), rtol=0, atol=0)
