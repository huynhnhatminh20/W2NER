"""B0: trainable word embeddings + BiLSTM + Linear + linear-chain CRF."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.decoding.decoder import BIO_TAGS, bio_tags_for
from src.data.bio import TYPES


def bio_constraints(tags=BIO_TAGS):
    """Return legal start and previous->next transitions for BIO tags."""
    start = torch.ones(len(tags), dtype=torch.bool)
    transitions = torch.ones(len(tags), len(tags), dtype=torch.bool)
    for next_id, next_tag in enumerate(tags):
        if next_tag.startswith("I-"):
            kind = next_tag[2:]
            start[next_id] = False
            for previous_id, previous_tag in enumerate(tags):
                transitions[previous_id, next_id] = previous_tag in {"B-" + kind, "I-" + kind}
    return start, transitions


class LinearChainCRF(nn.Module):
    """First-order CRF with masked likelihood and batched Viterbi decoding.

    ``transitions[i, j]`` scores a move from tag i to tag j. Illegal BIO
    transitions receive a fixed large negative score.
    """

    def __init__(self, num_tags, constrain_bio=True, tags=None):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        if constrain_bio:
            tags = BIO_TAGS if tags is None else tags
            if num_tags != len(tags):
                raise ValueError("BIO tag count does not match CRF emissions")
            start_allowed, transition_allowed = bio_constraints(tags)
        else:
            start_allowed = torch.ones(num_tags, dtype=torch.bool)
            transition_allowed = torch.ones(num_tags, num_tags, dtype=torch.bool)
        self.register_buffer("start_allowed", start_allowed)
        self.register_buffer("transition_allowed", transition_allowed)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.start_transitions, -.1, .1)
        nn.init.uniform_(self.end_transitions, -.1, .1)
        nn.init.uniform_(self.transitions, -.1, .1)

    def _validate(self, emissions, mask, tags=None):
        if emissions.ndim != 3 or emissions.size(-1) != self.num_tags:
            raise ValueError("emissions must have shape [batch, time, num_tags]")
        if mask.shape != emissions.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean [batch, time]")
        if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Every sequence must be nonempty with contiguous padding")
        if tags is not None and tags.shape != mask.shape:
            raise ValueError("tags and mask must have the same shape")

    def constrained_scores(self):
        floor = torch.finfo(self.transitions.dtype).min / 4
        start = self.start_transitions.masked_fill(~self.start_allowed, floor)
        transitions = self.transitions.masked_fill(~self.transition_allowed, floor)
        return start, transitions

    def log_partition(self, emissions, mask):
        self._validate(emissions, mask)
        emissions = emissions.float()
        start, transitions = self.constrained_scores()
        score = start.float() + emissions[:, 0]
        for step in range(1, emissions.size(1)):
            candidates = score.unsqueeze(2) + transitions.float().unsqueeze(0) + emissions[:, step].unsqueeze(1)
            next_score = torch.logsumexp(candidates, dim=1)
            score = torch.where(mask[:, step].unsqueeze(1), next_score, score)
        return torch.logsumexp(score + self.end_transitions.float(), dim=1)

    def sequence_score(self, emissions, tags, mask):
        self._validate(emissions, mask, tags)
        emissions = emissions.float()
        tags = tags.masked_fill(~mask, 0)
        start, transitions = self.constrained_scores()
        batch = torch.arange(tags.size(0), device=tags.device)
        score = start.float()[tags[:, 0]] + emissions[batch, 0, tags[:, 0]]
        for step in range(1, emissions.size(1)):
            value = transitions.float()[tags[:, step - 1], tags[:, step]] + emissions[batch, step, tags[:, step]]
            score = score + value * mask[:, step]
        lengths = mask.long().sum(1)
        last = tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)
        return score + self.end_transitions.float()[last]

    def neg_log_likelihood(self, emissions, tags, mask, reduction="token_mean"):
        losses = self.log_partition(emissions, mask) - self.sequence_score(emissions, tags, mask)
        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.mean()
        if reduction == "token_mean":
            return losses.sum() / mask.sum().clamp_min(1)
        raise ValueError(f"Unknown reduction: {reduction}")

    def decode(self, emissions, mask):
        self._validate(emissions, mask)
        emissions = emissions.float()
        start, transitions = self.constrained_scores()
        score = start.float() + emissions[:, 0]
        history = []
        for step in range(1, emissions.size(1)):
            candidates = score.unsqueeze(2) + transitions.float().unsqueeze(0)
            next_score, backpointers = candidates.max(dim=1)
            next_score = next_score + emissions[:, step]
            score = torch.where(mask[:, step].unsqueeze(1), next_score, score)
            history.append(backpointers)
        score = score + self.end_transitions.float()
        best_last = score.argmax(1)
        lengths = mask.long().sum(1)
        paths = []
        for row in range(emissions.size(0)):
            tag = int(best_last[row])
            path = [tag]
            for step in range(int(lengths[row]) - 1, 0, -1):
                tag = int(history[step - 1][row, tag])
                path.append(tag)
            paths.append(list(reversed(path)))
        return paths


class BiLSTMCRF(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("baseline_architecture") != "bilstm_crf":
            raise ValueError("B0 requires baseline_architecture='bilstm_crf'; legacy PhoBERT+Linear checkpoints are unsupported")
        self.embedding = nn.Embedding(config["vocab_size"], config["baseline_embedding_dim"],
                                      padding_idx=config.get("word_pad_id", 0))
        hidden = config["baseline_hidden_dim"]
        layers = config.get("baseline_lstm_layers", 1)
        self.lstm = nn.LSTM(config["baseline_embedding_dim"], hidden, num_layers=layers,
                            batch_first=True, bidirectional=True,
                            dropout=config.get("baseline_lstm_dropout", 0.) if layers > 1 else 0.)
        self.dropout = nn.Dropout(config.get("baseline_dropout", .5))
        tags = bio_tags_for(config.get('entity_types', TYPES))
        self.projection = nn.Linear(hidden * 2, len(tags))
        self.crf = LinearChainCRF(len(tags), constrain_bio=True, tags=tags)

    def forward(self, batch):
        lengths = batch["word_mask"].sum(1).cpu()
        embedded = self.dropout(self.embedding(batch["token_ids"]))
        packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.lstm(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=batch["token_ids"].size(1))
        return self.projection(self.dropout(encoded))

    def loss(self, emissions, batch):
        return self.crf.neg_log_likelihood(emissions, batch["bio_labels"], batch["word_mask"], "token_mean")

    def decode(self, emissions, mask):
        return self.crf.decode(emissions, mask)
