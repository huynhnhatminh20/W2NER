import argparse
import hashlib
import json
from pathlib import Path
import torch
from src.training.checkpoint import load_trained_model
from src.training.engine import evaluate, loader_for, write_json
from src.data.dataset import EncodedDataset

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--split', choices=['dev', 'test'], default='test')
    p.add_argument('--output')
    a = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, saved = load_trained_model(a.checkpoint, device)
    config = saved['config']
    root = Path(config['dataset_path'])
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest() != config['dataset_manifest_sha256']:
        raise ValueError('Dataset manifest differs from training')
    path = root / f'{a.split}.jsonl'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['splits'][a.split]['sha256']:
        raise ValueError('Evaluation dataset checksum mismatch')
    results, predictions, errors = evaluate(model, loader_for(EncodedDataset(path), config), config, device)
    results.update({'experiment': config['experiment'], 'seed': config['seed'], 'split': a.split,
        'run_kind': config['run_kind'], 'checkpoint_epoch': saved['epoch'] + 1,
        'dataset_manifest_sha256': config['dataset_manifest_sha256']})
    target = Path(a.output) if a.output else Path(a.checkpoint).parent / a.split
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / 'metrics.json', results)
    write_json(target / 'predictions.json', predictions)
    write_json(target / 'errors.json', errors)
    print(json.dumps(results['micro'], indent=2))
