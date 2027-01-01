"""Load pretrained LRLIC models by name or legacy quality ID."""
from pathlib import Path

import torch

from checkpoints import DEFAULT, PAIRED, ROOT, SUFFIX, U20_RATES, spec, verify
from models.mbt_mean import MeanScaleHyperprior
from models.LRLIC_w_Prog import LRLICWProg as Progressive
from models.LRLIC_wo_Prog import LRLICWoProg as NonProgressive


def load_model(name=DEFAULT, device='cpu', checkpoint=None):
    model, method, quality = spec(name)
    path = Path(checkpoint) if checkpoint else ROOT / (name + SUFFIX)
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Run python scripts/download_models.py --model {name}')
    if not checkpoint:
        verify(name, path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    progressive = model == 'LRLICWProg'
    config = dict(N=128, M=192, progressiveness=progressive, progressiveness_range=[0, 1.0],
                  loss_packet=True, packet_method='gilbert' if method == 'GE' else 'uniform')
    metadata = dict(model=model, packet_method=config['packet_method'],
                    lmbda=(0.0018, 0.0035, 0.0067)[quality - 1])
    if method in PAIRED:
        config.update(loss_rates=list(U20_RATES), skip_probability=0.5)
        metadata.update(name=name, quality=quality, loss_rates=list(U20_RATES), skip_probability=0.5)
    elif 'loss_rates' in state:
        raise ValueError('Use the matching U20 or Random20 model name for this checkpoint')
    for key, expected in metadata.items():
        if key in state and state[key] != expected:
            raise ValueError(f'{key} in {path} is inconsistent with {name}')
    cls = {'LRLICWProg': Progressive, 'LRLICWoProg': NonProgressive,
           'MeanScaleHyperprior': MeanScaleHyperprior}[model]
    net = cls(config)
    net.load_state_dict(state['state_dict'], strict=True)
    net.eval()
    net.update(force=True)
    net.set_progressive_level(progressive, 1.0, 1.0)
    net.checkpoint_epoch = state.get('epoch')
    return net.to(device)


def _legacy(model, quality, config, metric, pretrained):
    if metric != 'mse' or quality not in range(1, 7):
        raise ValueError('Expected mse and a quality ID in 1..6')
    if not pretrained:
        return (Progressive if model == 'LRLICWProg' else NonProgressive)(config)
    method = 'U' if quality <= 3 else 'GE'
    return load_model(f'{model}_{method}_q{(quality - 1) % 3 + 1}')


def LRLICWProg(quality, config, metric='mse', pretrained=False):
    return _legacy('LRLICWProg', quality, config, metric, pretrained)


def LRLICWoProg(quality, config, metric='mse', pretrained=False):
    return _legacy('LRLICWoProg', quality, config, metric, pretrained)
