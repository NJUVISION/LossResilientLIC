"""Packetized single-image example. Only decode trusted local bitstreams."""
import argparse
from io import BytesIO
from pathlib import Path
import struct

import compressai
from PIL import Image
import torch
from torchvision.transforms import ToPILImage, ToTensor

from checkpoints import CATALOG, DEFAULT, spec
from ckpts import load_model
from eval_paper import (compute_psnr_pil, crop, module_for, pad,
                        safe_compress_packets, serialized_bitstream_bytes)

# Existing v1.0.0 streams use architecture IDs 2 and 4, with GE codes 3..5.
FAMILIES = {2: 'LRLICWoProg', 4: 'LRLICWProg', 5: 'U20', 6: 'Random20'}


def pack(name, size, shape, packets):
    model, method, level = spec(name)
    family = method if method in ('U20', 'Random20') else model
    arch = next(k for k, value in FAMILIES.items() if value == family)
    header = (arch, level - 1 + 3 * (method == 'GE'))
    data = bytearray(struct.pack('>2B5I', *header, *size, *shape, len(packets)))
    for payload, in packets:
        data.extend(struct.pack('>I', len(payload)))
        data.extend(payload)
    return bytes(data)


def unpack(data):
    stream = BytesIO(data)
    arch, code, h, w, zh, zw, count = struct.unpack('>2B5I', stream.read(22))
    if arch not in FAMILIES or code >= (6 if arch in (2, 4) else 3) or not 2 <= count <= 193:
        raise ValueError('Invalid LRLIC header')
    if not h or not w or (zh, zw) != (4*((h+255)//256), 4*((w+255)//256)):
        raise ValueError('Invalid image shape')
    prefix = FAMILIES[arch]
    if arch in (2, 4):
        prefix += '_GE' if code >= 3 else '_U'
    packets = []
    for _ in range(count):
        length, = struct.unpack('>I', stream.read(4))
        payload = stream.read(length)
        if not length or len(payload) != length:
            raise ValueError('Truncated packet')
        packets.append([payload])
    if stream.read(1):
        raise ValueError('Trailing bytes')
    return f'{prefix}_q{code%3+1}', (h, w), (zh, zw), packets


@torch.no_grad()
def encode(net, name, image, budget=900):
    x = ToTensor()(image).unsqueeze(0).to(next(net.parameters()).device)
    out = safe_compress_packets(net, pad(x), budget, spec(name)[2], module_for(name))
    return pack(name, x.shape[-2:], out['shape'], out['packets'])


@torch.no_grad()
def decode(net, name, size, shape, packets, drops=()):
    mod = module_for(name)
    mod.packet_offset = 0
    mod.gilbert_channel = [int(i in drops) for i in range(1, len(packets))]
    net.loss_packet = bool(drops)
    out = net.decompress_packets(list(packets), shape)
    rec = crop(out['x_hat'], size).clamp(0, 1)
    if not torch.isfinite(rec).all():
        raise ValueError('Non-finite reconstruction')
    return ToPILImage()(rec.squeeze(0).cpu())


def main(progressive=False):
    from checkpoints import PROGRESSIVE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='RGB image or .bin produced by this example')
    parser.add_argument('--model', choices=CATALOG, default=PROGRESSIVE if progressive else DEFAULT)
    parser.add_argument('--drop', type=int, nargs='+', default=[], help='One-based latent packet indices')
    parser.add_argument('--output', type=Path, default=Path('outputs/progressive' if progressive else 'outputs/demo'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max_packet_length', type=int, default=900)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compressai.set_entropy_coder('ans')
    args.output.mkdir(exist_ok=True, parents=True)
    original = None
    if args.input.suffix.lower() == '.bin':
        name, size, shape, packets = unpack(args.input.read_bytes())
        net = load_model(name, args.device)
    else:
        original = Image.open(args.input).convert('RGB')
        net = load_model(args.model, args.device)
        bitstream = args.output / 'stream.bin'
        bitstream.write_bytes(encode(net, args.model, original, args.max_packet_length))
        name, size, shape, packets = unpack(bitstream.read_bytes())
    total = len(packets) - 1
    if progressive and spec(name)[0] != 'LRLICWProg':
        parser.error('Use an LRLICWProg checkpoint for progressive decoding')
    if any(i < 1 or i > total for i in args.drop):
        parser.error(f'Valid packet numbers: 1..{total}; the hyperprior is always protected')
    print(f'{name}: {total} latent packets, dropped: {args.drop}')
    steps = sorted({max(1, round(total*f)) for f in (0.1, 0.25, 0.5, 0.75, 1)}) if progressive else [total]
    for k in steps:
        prefix = packets[:k] + packets[-1:]
        rec = decode(net, name, size, shape, prefix, args.drop)
        target = args.output / (f'prefix_{k:03}.png' if progressive else 'reconstruction.png')
        rec.save(target)
        bpp = serialized_bitstream_bytes(size, shape, prefix) * 8 / (size[0]*size[1])
        metric = f' | {compute_psnr_pil(original, rec):.3f} dB' if original else ''
        print(f'{target} | {k}/{total} | {bpp:.4f} bpp{metric}')


if __name__ == '__main__':
    main()
