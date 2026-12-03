import argparse
from src.utils.config import load_config
from .engine import train

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', choices=['B0', 'E1', 'E2', 'E3', 'E4'], default='E1')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--profile', help='Optional config profile name or JSON path, e.g. E1_10k')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--output')
    p.add_argument('--wandb-mode', choices=['offline', 'online', 'disabled'])
    a = p.parse_args()
    c = load_config(a.experiment, a.pilot, a.seed, profile=a.profile)
    if a.wandb_mode:
        c['wandb_mode'] = a.wandb_mode
    output_kind = 'v2_full' if c['run_kind'] == 'full' else c['run_kind']
    destination = a.output or f"outputs/{output_kind}/{a.experiment}/seed_{a.seed}"
    train(c, destination, a.resume)
