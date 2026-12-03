from torch import nn
from torch.nn import functional as F
from .encoder import WordEncoder, WordBiLSTM
from .pair_representation import PairRepresentation
from .dilated_cnn import DilatedGrid
from .relation_classifier import RelationClassifier


def masked_ce(logits, targets, mask):
    if not mask.any():
        return logits.sum() * 0
    return F.cross_entropy(logits[mask].float(), targets[mask])


class W2NER(nn.Module):
    def __init__(self, backbone, config):
        super().__init__()
        self.words = WordEncoder(backbone, config.get('last_four', False))
        dim = config.get('lstm_dim', 512)
        self.context = WordBiLSTM(self.words.output_dim, dim, config.get('embedding_dropout', .5))
        self.pairs = PairRepresentation(dim, config.get('distance_dim', 20), config.get('region_dim', 20))
        self.convolutions = DilatedGrid(self.pairs.output_dim, config.get('conv_dim', 128),
            config.get('dilations', [1, 2, 3]), config.get('conv_dropout', .5),
            config.get('use_dconv', True), config.get('sequential_dconv', True))
        self.classifier = RelationClassifier(dim, self.convolutions.output_dim, 2 + len(config.get('entity_types', ('CQ', 'VBPL', 'ĐT', 'NG', 'SL'))),
            config.get('biaffine_dim', 512), config.get('mlp_dim', 384), config.get('head_dropout', .33))

    def forward(self, batch):
        words = self.context(self.words(batch), batch['word_mask'])
        grid = self.convolutions(self.pairs(words, batch['grid_mask']), batch['grid_mask'])
        return self.classifier(words, grid)

    def loss(self, logits, batch):
        return masked_ce(logits, batch['grid_labels'], batch['grid_mask'])
