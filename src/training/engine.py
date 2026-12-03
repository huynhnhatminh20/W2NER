"""Shared independent optimization/evaluation loop for B0 and W2NER variants."""
from functools import partial
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import time
import torch
from torch.utils.data import DataLoader
from src.data.dataset import EncodedDataset, collate
from src.decoding.decoder import decode_bio, decode_grid
from src.evaluation.metrics import metrics, error_examples
from src.models.factory import make_model
from .checkpoint import seed_everything, rng_state, restore_rng, save_checkpoint, load_checkpoint


def to_device(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def loader_for(dataset, config, shuffle=False, epoch=0):
    generator = torch.Generator().manual_seed(config['seed'] + epoch)
    return DataLoader(dataset, batch_size=config['batch_size'], shuffle=shuffle,
        collate_fn=partial(collate, pad_id=config['pad_id'], entity_types=config.get('entity_types', ('CQ', 'VBPL', 'ĐT', 'NG', 'SL'))), num_workers=config.get('num_workers', 0),
        generator=generator, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def evaluate(model, loader, config, device):
    model.eval()
    gold, predictions, rows = set(), set(), []
    total_loss, total_count = 0., 0
    synchronize(device)
    started = time.perf_counter()
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device.type, enabled=config['amp'] and device.type == 'cuda'):
            logits = model(batch)
            loss = model.loss(logits, batch)
        count = int(batch['word_mask' if config['experiment'] == 'B0' else 'grid_mask'].sum())
        total_loss += loss.item() * count
        total_count += count
        if config['experiment'] == 'B0':
            decoded_labels = model.decode(logits, batch['word_mask'])
            labels = None
        else:
            labels = logits.argmax(-1).cpu()
            decoded_labels = None
        for i, row in enumerate(batch['rows']):
            sid, offset, n = row['id'], row['offset'], len(row['tokens'])
            types = config.get('entity_types', ('CQ', 'VBPL', 'ĐT', 'NG', 'SL'))
            spans = decode_bio(decoded_labels[i], n, types) if config['experiment'] == 'B0' else decode_grid(labels[i], n, types)
            gold.update((sid, s + offset, e + offset, t) for s, e, t in row['entities'])
            predictions.update((sid, s.start + offset, s.end + offset, s.type) for s in spans)
            rows.append({'id': sid, 'offset': offset, 'tokens': row['tokens'], 'gold': row['entities'],
                         'predicted': [[s.start, s.end, s.type] for s in spans]})
    synchronize(device)
    elapsed = time.perf_counter() - started
    result = metrics(gold, predictions, config.get('entity_types', ('CQ', 'VBPL', 'ĐT', 'NG', 'SL')))
    sentences = len({r['id'] for r in rows})
    result.update({'loss': total_loss / max(total_count, 1), 'duration_seconds': elapsed,
                   'milliseconds_per_sentence': elapsed * 1000 / max(sentences, 1),
                   'sentences': sentences, 'windows': len(rows)})
    return result, rows, error_examples(gold, predictions)


class Tracker:
    def __init__(self, output, config):
        self.path = output / 'history.jsonl'
        self.run = None
        if config.get('wandb_mode') != 'disabled':
            try:
                for variable, folder in [('WANDB_CACHE_DIR', 'wandb_cache'), ('WANDB_CONFIG_DIR', 'wandb_config'), ('WANDB_DATA_DIR', 'wandb_data')]:
                    location = output.resolve() / folder
                    location.mkdir(exist_ok=True)
                    os.environ.setdefault(variable, str(location))
                import wandb
                self.run = wandb.init(project=config['wandb_project'], config=config,
                    name=f"{config['run_kind']}-{config['experiment']}-{config['seed']}",
                    mode=config.get('wandb_mode', 'offline'), dir=str(output), reinit=True)
            except Exception as exc:
                print(f'W&B unavailable; JSONL logging continues: {type(exc).__name__}: {exc}', flush=True)

    def log(self, values):
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(values, ensure_ascii=False) + '\n')
        if self.run:
            self.run.log(values)

    def finish(self, output):
        if self.run:
            import wandb
            artifact = wandb.Artifact(self.run.name + '-evaluation', type='evaluation')
            for name in ['config.json', 'summary.json', 'best_dev_predictions.json', 'best_dev_errors.json']:
                path = output / name
                if path.exists():
                    artifact.add_file(str(path))
            self.run.log_artifact(artifact)
            self.run.finish()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def train(config, output, resume=False, checkpoint_hook=None):
    if config.get('legacy_protocol'):
        raise ValueError('This profile is archived as legacy and cannot be continued in the main experiment pipeline')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'last.pt').exists() and not resume:
        raise FileExistsError('Existing run: use --resume or another --output; checkpoints are never overwritten accidentally')
    seed_everything(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest_path = Path(config['dataset_path']) / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if config['experiment'] != 'B0' and Path(config['encoder_path']).resolve() != Path(manifest['encoder_path']).resolve():
        raise ValueError('Encoder/tokenizer path must match prepared data')
    config = {**config, 'pad_id': manifest['pad_id'], 'dataset_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'dataset_version': manifest.get('revision', manifest.get('version')), 'label_mapping': manifest['label_mapping'],
              'entity_types': manifest['entity_types']}
    if config['experiment'] == 'B0':
        vocabulary = manifest['vocabulary']
        config.update({'vocab_size': vocabulary['size'], 'word_pad_id': vocabulary['pad_id'],
                       'vocab_sha256': vocabulary['sha256']})
    else:
        config['encoder_provenance'] = manifest['encoder_provenance']
    datasets = {}
    for role in ['train', 'dev']:
        split = config[role + '_split']
        path = Path(config['dataset_path']) / f'{split}.jsonl'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['splits'][split]['sha256']:
            raise ValueError(f'Prepared {split} checksum mismatch')
        datasets[role] = EncodedDataset(path)
    model = make_model(config).to(device)
    if config['experiment'] == 'B0':
        parameter_groups = [{'params': model.parameters(), 'lr': config['baseline_lr'], 'name': 'baseline'}]
    else:
        parameter_groups = [
            {'params': [p for name, p in model.named_parameters() if name.startswith('words.backbone.')],
             'lr': config['encoder_lr'], 'name': 'encoder'},
            {'params': [p for name, p in model.named_parameters() if not name.startswith('words.backbone.')],
             'lr': config['head_lr'], 'name': 'head'},
        ]
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=config['weight_decay'], foreach=False)
    batches = math.ceil(len(datasets['train']) / config['batch_size'])
    updates_per_epoch = math.ceil(batches / config['accumulation_steps'])
    updates = updates_per_epoch * config['epochs']
    warmup = int(updates * config['warmup_fraction'])
    def lr_factor(step):
        return (step / max(1, warmup)) if step < warmup else max(0., (updates - step) / max(1, updates - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'] and device.type == 'cuda')
    start_epoch, best, early_best, stale_epochs, global_step, elapsed_before = 0, -1., -1., 0, 0, 0.
    if resume:
        state = load_checkpoint(output / 'last.pt')
        if state['config'] != config:
            raise ValueError('Resume config/data differs from saved run; schedule cannot be silently changed')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        restore_rng(state['rng'])
        start_epoch, best, global_step = state['epoch'] + 1, state['best_f1'], state['step']
        early_best, stale_epochs = state.get('early_best_f1', best), state.get('stale_epochs', 0)
        elapsed_before = state.get('elapsed_seconds', 0.)
        if (start_epoch >= config['epochs'] or state.get('early_stopped')) and (output / 'summary.json').exists():
            print('Run already completed; preserving checkpoint, logs and summary.', flush=True)
            return json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    write_json(output / 'config.json', config)
    write_json(output / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
        'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
        'parameters': sum(p.numel() for p in model.parameters())})
    tracker = Tracker(output, config)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    run_start = time.perf_counter()
    timings, epoch_summaries = [], []
    for epoch in range(start_epoch, config['epochs']):
        model.train()
        train_loader = loader_for(datasets['train'], config, shuffle=True, epoch=epoch)
        iterator = iter(train_loader)
        epoch_start, train_loss, valid_count = time.perf_counter(), 0., 0
        while group := list(itertools.islice(iterator, config['accumulation_steps'])):
            mask_name = 'word_mask' if config['experiment'] == 'B0' else 'grid_mask'
            denominator = sum(int(batch[mask_name].sum()) for batch in group)
            optimizer.zero_grad(set_to_none=True)
            synchronize(device)
            step_start = time.perf_counter()
            for batch in group:
                batch = to_device(batch, device)
                count = int(batch[mask_name].sum())
                with torch.autocast(device.type, enabled=config['amp'] and device.type == 'cuda'):
                    logits = model(batch)
                    loss = model.loss(logits, batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss; refusing to write successful experiment')
                scaler.scale(loss * count / denominator).backward()
                train_loss += loss.item() * count
                valid_count += count
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip_grad_norm'])
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            synchronize(device)
            timings.append(time.perf_counter() - step_start)
            global_step += 1
            tracker.log({'step': global_step, 'epoch': epoch + 1, 'train_loss_running': train_loss / valid_count,
                         'learning_rates': {group.get('name', str(index)): group['lr'] for index, group in enumerate(optimizer.param_groups)},
                         'gradient_norm': float(grad_norm), 'update_seconds': timings[-1]})
        training_seconds = time.perf_counter() - epoch_start
        result, predictions, errors = evaluate(model, loader_for(datasets['dev'], config), config, device)
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else None
        record = {'epoch': epoch + 1, 'train_loss': train_loss / valid_count, 'validation': result,
                  'training_seconds': training_seconds, 'peak_allocated_gib': peak}
        epoch_summaries.append(record)
        tracker.log(record)
        payload = {'model': model.state_dict(), 'config': config,
                   'epoch': epoch, 'step': global_step, 'validation': result, 'trained_on_real_data': True,
                   'architecture': 'bilstm_crf' if config['experiment'] == 'B0' else 'w2ner',
                   'dataset_revision': config['dataset_version'], 'dataset_manifest_sha256': config['dataset_manifest_sha256'],
                   'label_mapping': config['label_mapping']}
        if config['experiment'] != 'B0':
            payload['backbone_config'] = model.words.backbone.config.to_dict()
        if result['micro']['f1'] > best:
            best = result['micro']['f1']
            save_checkpoint(output / 'best.pt', payload)
            write_json(output / 'best_dev_predictions.json', predictions)
            write_json(output / 'best_dev_errors.json', errors)
        if result['micro']['f1'] > early_best + config.get('early_stopping_min_delta', 0.):
            early_best, stale_epochs = result['micro']['f1'], 0
        else:
            stale_epochs += 1
        should_stop = (epoch + 1 >= config.get('early_stopping_min_epochs', 1)
                       and stale_epochs >= config.get('early_stopping_patience', config['epochs']))
        save_checkpoint(output / 'last.pt', {**payload, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'rng': rng_state(), 'best_f1': best,
            'early_best_f1': early_best, 'stale_epochs': stale_epochs, 'early_stopped': should_stop,
            'elapsed_seconds': elapsed_before + time.perf_counter() - run_start})
        if checkpoint_hook is not None:
            checkpoint_hook()
        print(json.dumps({'experiment': config['experiment'], 'epoch': epoch + 1,
              'dev_f1': result['micro']['f1'], 'train_seconds': training_seconds, 'peak_gib': peak}), flush=True)
        if should_stop:
            print(f'Early stopping after epoch {epoch + 1}; best dev F1={best:.6f}.', flush=True)
            break
    summary = {'experiment': config['experiment'], 'seed': config['seed'], 'run_kind': config['run_kind'],
               'best_dev_f1': best, 'completed_epochs': start_epoch + len(epoch_summaries),
               'max_epochs': config['epochs'], 'stopped_early': start_epoch + len(epoch_summaries) < config['epochs'],
               'epochs_this_invocation': epoch_summaries,
               'total_seconds': elapsed_before + time.perf_counter() - run_start,
               'mean_optimizer_update_seconds': sum(timings[1:] or timings) / max(1, len(timings[1:] or timings)),
               'updates_per_epoch': updates_per_epoch, 'device': str(device), 'dataset_manifest_sha256': config['dataset_manifest_sha256']}
    write_json(output / 'summary.json', summary)
    tracker.finish(output)
    if checkpoint_hook is not None:
        checkpoint_hook()
    return summary
