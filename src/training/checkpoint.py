import os
import random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    # Only locally produced/trusted checkpoints: optimizer/RNG states require pickle.
    return torch.load(path, map_location='cpu', weights_only=False)


def load_trained_model(path, device='cpu'):
    from src.models.factory import make_model
    checkpoint = load_checkpoint(path)
    if checkpoint['config']['experiment'] == 'B0':
        if checkpoint.get('architecture') != 'bilstm_crf':
            raise ValueError('Legacy PhoBERT+Linear B0 checkpoints are not supported by the current protocol')
        model = make_model(checkpoint['config'])
    else:
        from transformers import AutoConfig, AutoModel
        backbone_config = dict(checkpoint['backbone_config'])
        model_type = backbone_config.pop('model_type')
        backbone = AutoModel.from_config(AutoConfig.for_model(model_type, **backbone_config))
        model = make_model(checkpoint['config'], backbone)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint
