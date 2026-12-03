import json
from pathlib import Path


def load_config(experiment='E1', pilot=False, seed=42, profile=None):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / 'configs/common.json').read_text())
    config.update(json.loads((root / f'configs/{experiment}.json').read_text()))
    config.update({'train_split': 'train', 'dev_split': 'dev', 'run_kind': 'full'})
    if pilot and profile:
        raise ValueError('Use either --pilot or --profile, not both')
    if pilot:
        config.update(json.loads((root / 'configs/pilot.json').read_text()))
    if profile:
        path = Path(profile)
        if not path.is_file():
            path = root / 'configs' / f'{profile}.json'
        if not path.is_file():
            raise FileNotFoundError(f'Unknown config profile: {profile}')
        config.update(json.loads(path.read_text(encoding='utf-8')))
    config.update({'experiment': experiment, 'seed': seed})
    return config
