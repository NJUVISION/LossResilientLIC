"""Export an inference checkpoint without optimizer or scheduler state."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import CATALOG, PAIRED, SUFFIX, U20_RATES, sha256, spec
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
    extra = {}
    if cfg.get('loss_rates'):
        kinds = {arch: kind for kind, arch in PAIRED.items()}
        if (cfg['model'] not in kinds or method != 'U' or not cfg['loss_packet'] or cfg['progressiveness']
                or tuple(cfg['loss_rates']) != U20_RATES or cfg.get('skip_probability', 0.5) != 0.5):
            parser.error('Expected the non-progressive U20 or Random20 training recipe')
        name = f"{kinds[cfg['model']]}_q{q}"
        extra = dict(name=name, loss_rates=list(U20_RATES), skip_probability=0.5)
    if name not in CATALOG:
        parser.error('Unsupported model configuration')
    net = load_model(name, checkpoint=args.input or cfg['best_save_path'])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (name + SUFFIX)
    with target.open('xb') as out:
        torch.save(dict(epoch=net.checkpoint_epoch, model=spec(name)[0], quality=q,
                        lmbda=cfg['lmbda'], packet_method=cfg['packet_method'],
                        state_dict=net.state_dict(), **extra), out)
    print(sha256(target), target)


if __name__ == '__main__':
    main()
