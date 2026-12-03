"""Shared pretrained encoder and independently implemented word max pooling."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class WordEncoder(nn.Module):
    def __init__(self, backbone, last_four=False):
        super().__init__()
        self.backbone = backbone
        self.output_dim = backbone.config.hidden_size
        self.last_four = last_four

    def forward(self, batch):
        outputs = self.backbone(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'],
                                output_hidden_states=self.last_four)
        pieces = torch.stack(outputs.hidden_states[-4:]).mean(0) if self.last_four else outputs.last_hidden_state
        return pool_words(pieces, batch['word_ids'], batch['word_mask'])


def pool_words(pieces, owners, word_mask):
    """O(B*S*H) scatter max; special and pad pieces scatter into a discarded slot."""
    b, _, h = pieces.shape
    n = word_mask.shape[1]
    valid = owners >= 0
    if (owners[valid] >= n).any():
        raise ValueError('Piece owner exceeds word count')
    destination = torch.where(valid, owners, n).unsqueeze(-1).expand(-1, -1, h)
    pooled = pieces.new_full((b, n + 1, h), float('-inf'))
    pooled = pooled.scatter_reduce(1, destination, pieces, reduce='amax', include_self=True)[:, :n]
    if not torch.isfinite(pooled[word_mask]).all():
        raise ValueError('Source word has no aligned finite piece representation')
    return pooled.masked_fill(~word_mask.unsqueeze(-1), 0)


class WordBiLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        if hidden_dim % 2:
            raise ValueError('BiLSTM width must be even')
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(input_dim, hidden_dim // 2, batch_first=True, bidirectional=True)

    def forward(self, words, mask):
        packed = pack_padded_sequence(self.dropout(words), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.rnn(packed)
        return pad_packed_sequence(encoded, batch_first=True, total_length=mask.shape[1])[0]
