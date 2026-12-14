"""Export an inference checkpoint without optimizer or scheduler state."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import CATALOG, SUFFIX, sha256, spec
from ckpts import load_model
from utils import get_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/export'))
    args = parser.parse_args()
    cfg = get_config(args.config)
    method = {'uniform': 'U', 'gilbert': 'GE'}[cfg['packet_method']]
    q = (0.0018, 0.0035, 0.0067).index(cfg['lmbda']) + 1
    name = f"{cfg['model']}_{method}_q{q}"
    if name not in CATALOG:
        parser.error('Unsupported model configuration')
    net = load_model(name, checkpoint=args.input or cfg['best_save_path'])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (name + SUFFIX)
    with target.open('xb') as out:
        torch.save(dict(epoch=net.checkpoint_epoch, model=spec(name)[0], quality=q,
                        lmbda=cfg['lmbda'], packet_method=cfg['packet_method'],
                        state_dict=net.state_dict()), out)
    print(sha256(target), target)


if __name__ == '__main__':
    main()
