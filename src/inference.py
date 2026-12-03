"""Checkpoint-backed inference with explicit source-token boundaries."""
import json
import os
from pathlib import Path
import re
import torch
from transformers import AutoTokenizer
from src.data.dataset import collate
from src.data.prepare import encode_record
from src.data.prepare import windows
from src.decoding.decoder import decode_bio, decode_grid
from src.training.checkpoint import load_trained_model
from src.training.engine import to_device


class Predictor:
    def __init__(self, checkpoint, device='cpu'):
        self.device = torch.device(device)
        self.model, self.saved = load_trained_model(checkpoint, self.device)
        if not self.saved.get('trained_on_real_data'):
            raise ValueError('Demo requires a checkpoint trained on real PAP_NER data')
        self.config = self.saved['config']
        if self.config['experiment'] == 'B0':
            vocabulary = json.loads((Path(self.config['dataset_path']) / 'vocab.json').read_text(encoding='utf-8'))
            self.token_to_id = {token: index for index, token in enumerate(vocabulary)}
            self.unk_id = self.token_to_id['<UNK>']
            self.tokenizer = None
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config['encoder_path'], local_files_only=True, use_fast=False)

    @torch.no_grad()
    def predict_tokens(self, tokens):
        if not tokens:
            raise ValueError('Input is empty')
        if self.config['experiment'] == 'B0':
            ranges = windows([[0] for _ in tokens], self.config['max_pieces'], self.config['max_words'],
                             self.config['overlap'], special_count=0)
            rows = [{'id': 'input', 'offset': begin, 'tokens': tokens[begin:end], 'entities': [],
                     'input_ids': [0], 'word_ids': [-1],
                     'token_ids': [self.token_to_id.get(token, self.unk_id) for token in tokens[begin:end]]}
                    for begin, end in ranges]
        else:
            rows, _ = encode_record({'id': 'input', 'tokens': tokens, 'entities': []}, self.tokenizer)
        spans, grids = set(), []
        for row in rows:
            batch = to_device(collate([row], self.tokenizer.pad_token_id), self.device)
            logits = self.model(batch)
            if self.config['experiment'] == 'B0':
                labels = self.model.decode(logits, batch['word_mask'])[0]
                decoded = decode_bio(labels, len(row['tokens']))
            else:
                labels = logits.argmax(-1)[0].cpu()
                decoded = decode_grid(labels, len(row['tokens']))
            spans.update((s.start + row['offset'], s.end + row['offset'], s.type) for s in decoded)
            grids.append({'offset': row['offset'], 'tokens': row['tokens'],
                          'labels': labels.tolist() if hasattr(labels, 'tolist') else list(labels)})
        return {'entities': [{'start': s, 'end': e, 'type': t, 'text': ' '.join(tokens[s:e]).replace('_', ' ')}
                             for s, e, t in sorted(spans)], 'tokens': tokens, 'windows': grids,
                'experiment': self.config['experiment'], 'run_kind': self.config['run_kind'],
                'epoch': self.saved['epoch'] + 1,
                'encoder': 'trainable word embeddings' if self.config['experiment'] == 'B0' else self.config['encoder_name']}


def segment_text(text, presegmented=False):
    if presegmented:
        return text.split()
    model_dir = os.environ.get('VNCORENLP_DIR')
    if not model_dir or not Path(model_dir).is_dir():
        raise ValueError('Raw Vietnamese requires VnCoreNLP RDRSegmenter. Set VNCORENLP_DIR, or select presegmented input with underscores.')
    try:
        import py_vncorenlp
    except ImportError as exc:
        raise ValueError('Install optional py_vncorenlp and Java to segment raw Vietnamese') from exc
    segmenter = py_vncorenlp.VnCoreNLP(annotators=['wseg'], save_dir=str(Path(model_dir).resolve()))
    return ' '.join(segmenter.word_segment(text)).split()
