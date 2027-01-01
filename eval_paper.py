import argparse
import hashlib
import copy
import json
import math
import os
import random
import struct
import time
from io import BytesIO
from pathlib import Path

import compressai
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import ToPILImage, ToTensor

import models.LRLIC_w_Prog as lrlic_w_mod
import models.LRLIC_wo_Prog as lrlic_wo_mod
import models.mbt_mean as mbt_mod
from checkpoints import CATALOG, DEFAULT, ROOT, SUFFIX, sha256, spec
from ckpts import load_model
from models.LRLIC_w_Prog import LRLICWProg
from sim2net.packet_loss.gilbert_elliott import GilbertElliott
from sim2net.utility.randomness import get_random_generator


def pad(x, p=256):
    h, w = x.size(2), x.size(3)
    H = (h + p - 1) // p * p
    W = (w + p - 1) // p * p
    pad_left = (W - w) // 2
    pad_right = W - w - pad_left
    pad_top = (H - h) // 2
    pad_bottom = H - h - pad_top
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)


def crop(x, size):
    H, W = x.size(2), x.size(3)
    h, w = size
    pad_left = (W - w) // 2
    pad_right = W - w - pad_left
    pad_top = (H - h) // 2
    pad_bottom = H - h - pad_top
    return F.pad(x, (-pad_left, -pad_right, -pad_top, -pad_bottom), mode="constant", value=0)


def serialized_bitstream_bytes(orig_size, shape, packets):
    """Exact byte count matching eval_channel_packet.py binary format."""
    buf = BytesIO()
    buf.write(struct.pack(">2B", 0, 0))
    buf.write(struct.pack(">2I", orig_size[0], orig_size[1]))
    buf.write(struct.pack(">3I", shape[0], shape[1], len(packets)))
    for s in packets:
        payload = s[0]
        buf.write(struct.pack(">1I", len(payload)))
        buf.write(payload)
    return buf.tell()


def compute_psnr_pil(img1: Image.Image, img2: Image.Image) -> float:
    a = np.asarray(img1, dtype=np.float64) / 255.0
    b = np.asarray(img2, dtype=np.float64) / 255.0
    mse = np.mean((a - b) ** 2)
    if mse < 1e-12:
        return 100.0
    return float(20.0 * math.log10(1.0 / math.sqrt(mse)))


def generate_uniform_channels(pe, num_trials=10, length=20000, base_seed=1000):
    channels = []
    for t in range(num_trials):
        rng = random.Random(base_seed + int(pe * 10000) + t * 97)
        channels.append([1 if rng.random() < pe else 0 for _ in range(length)])
    return channels


def generate_ge_channels(prhk, num_trials=10, length=20000, base_seed=5000):
    sim_rng = get_random_generator()
    channels = []
    for t in range(num_trials):
        sim_rng._Randomness__random.seed(base_seed + t * 131)
        ge = GilbertElliott(prhk)
        channels.append([int(ge.packet_loss()) for _ in range(length)])
    return channels


def module_for(name):
    return {'LRLICWProg': lrlic_w_mod, 'LRLICWoProg': lrlic_wo_mod,
            'MeanScaleHyperprior': mbt_mod}[spec(name)[0]]


def safe_compress_packets(net, x, max_packet_length, quality, lrlic_mod):
    """Calls compress_packets; for LRLICWProg falls back to exact per-channel sizing if curve_fit fails."""
    if not isinstance(net, LRLICWProg):
        return net.compress_packets(x, max_packet_length, quality)
    try:
        return net.compress_packets(x, max_packet_length, quality)
    except (RuntimeError, AssertionError, ValueError) as exc:
        print(f'Using exact channel sizes instead of fitted sizes: {exc}')
        # Exact fallback (Algorithm 1 without exponential curve approximation)
        y = net.g_a(x)
        y_copy = y.clone()
        y_chunk = y_copy.chunk(net.M // 4, dim=1)
        ch_p = 0
        for t_y in y_chunk:
            y[:, ch_p:ch_p + 4, :, :] = lrlic_mod.swap_element(t_y)
            ch_p += 4
        y_copy = y.clone()
        z = net.h_a(y)
        if net.progressiveness:
            _, y = net.rate_less_latent(y)
        z_strings = net.entropy_bottleneck.compress(z)
        z_hat = net.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        scales_hat, means_hat = net.h_s(z_hat).chunk(2, 1)
        indexes = net.gaussian_conditional.build_indexes(scales_hat)
        channel_lengths = np.array(
            [
                len(net.gaussian_conditional.compress(y_copy[:, i, :, :], indexes[:, i, :, :], means=means_hat[:, i, :, :])[0])
                for i in range(net.M)
            ],
            dtype=np.int32,
        )
        if net.p_latent != 1:
            channel_lengths = channel_lengths[: int(net.p_latent * y.shape[1]) + 1]
        if max(channel_lengths) > max_packet_length - 4:
            raise ValueError('Single channel exceeds the packet budget; increase max_packet_length')
        comb = net.get_packet_channel(channel_lengths, max_packet_length)
        packets = net.final_packets(comb, y, indexes, means_hat, max_packet_length)
        packets.append(z_strings)
        return {"packets": packets, "shape": z.size()[-2:]}


def main():
    parser = argparse.ArgumentParser(description="Paper-aligned real packetized evaluation on Kodak.")
    parser.add_argument('--model', choices=CATALOG, default=DEFAULT)
    parser.add_argument('--ckpt', type=Path, help='Custom checkpoint instead of the verified release file')
    parser.add_argument('--kodak_dir', default='data/Kodak')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--subset', action='store_true', help='Allow a non-standard image set for quick tests')
    parser.add_argument("--max_packet_length", type=int, default=900)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument('--out_json')
    parser.add_argument('--vis_dir', help='Optional reconstruction directory')
    args = parser.parse_args()

    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    compressai.set_entropy_coder('ans')
    if args.trials < 1 or args.max_packet_length < 8:
        parser.error('Expected positive trials and a packet budget of at least 8 bytes')
    device = torch.device(args.device)
    architecture, _, args.quality = spec(args.model)
    is_prog = architecture == 'LRLICWProg'
    lrlic_mod = module_for(args.model)
    args.out_json = args.out_json or f'outputs/{args.model}.json'
    path = args.ckpt or ROOT / (args.model + SUFFIX)
    net = load_model(args.model, device, args.ckpt)

    image_files = sorted(
        f for f in os.listdir(args.kodak_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not image_files or (not args.subset and image_files != [f'kodim{i:02}.png' for i in range(1, 25)]):
        parser.error('Expected kodim01.png through kodim24.png. Use --subset for other images.')
    print(f'Loaded {path.name} (epoch={net.checkpoint_epoch})', flush=True)
    print(f"Evaluating on {len(image_files)} Kodak images | B_max={args.max_packet_length}B | trials={args.trials}", flush=True)

    # 1. Encode all Kodak images once with real arithmetic coding & packetization
    encoded_cache = []
    enc_times_ms = []
    bpps = []
    packet_counts = []
    hyper_ratios = []

    to_tensor = ToTensor()
    to_pil = ToPILImage()

    # Silence verbose print inside compress_packets during batch eval
    import contextlib
    from io import StringIO

    with torch.no_grad():
        for fname in image_files:
            fpath = os.path.join(args.kodak_dir, fname)
            img = Image.open(fpath).convert("RGB")
            x = to_tensor(img).unsqueeze(0)
            orig_size = (x.size(2), x.size(3))
            x_pad = pad(x, p=256).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            with contextlib.redirect_stdout(StringIO()):
                out = safe_compress_packets(net, x_pad, args.max_packet_length, args.quality, lrlic_mod)
            if device.type == "cuda":
                torch.cuda.synchronize()
            enc_ms = (time.time() - t0) * 1000.0

            total_bytes = serialized_bitstream_bytes(orig_size, out["shape"], out["packets"])
            bpp = total_bytes * 8.0 / (orig_size[0] * orig_size[1])
            z_bytes = len(out["packets"][-1][0])
            hyper_ratio = z_bytes / total_bytes

            enc_times_ms.append(enc_ms)
            bpps.append(bpp)
            packet_counts.append(len(out["packets"]) - 1)  # latent packets excluding hyperprior
            hyper_ratios.append(hyper_ratio)
            encoded_cache.append({
                "fname": fname,
                "img": img,
                "orig_size": orig_size,
                "shape": out["shape"],
                "packets": out["packets"],
                "bpp": bpp,
            })

    mean_bpp = float(np.mean(bpps))
    mean_enc_ms = float(np.mean(enc_times_ms))
    mean_pkts = float(np.mean(packet_counts))
    mean_hyper_pct = float(np.mean(hyper_ratios) * 100.0)
    print(
        f"Encoded {len(image_files)} images | Mean real bpp: {mean_bpp:.4f} | "
        f"Mean latent packets/img: {mean_pkts:.1f} | Hyperprior share: {mean_hyper_pct:.1f}% | "
        f"Mean EncT: {mean_enc_ms:.2f} ms",
        flush=True,
    )

    def eval_channel_trials(channel_list, loss_packet_flag=True, save_vis_tag=None):
        net.loss_packet = loss_packet_flag
        trial_psnrs = []
        dec_times_ms = []
        vis_targets = {"kodim03.png", "kodim09.png", "kodim20.png"}

        with torch.no_grad():
            for t_idx, ch in enumerate(channel_list):
                lrlic_mod.gilbert_channel = ch
                lrlic_mod.packet_offset = 0
                img_psnrs = []
                for item in encoded_cache:
                    pkts = copy.deepcopy(item["packets"])
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    out_dec = net.decompress_packets(pkts, item["shape"])
                    x_hat = crop(out_dec["x_hat"], item["orig_size"])
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dec_times_ms.append((time.time() - t0) * 1000.0)

                    rec_img = to_pil(x_hat.clamp_(0, 1).squeeze(0).cpu())
                    psnr = compute_psnr_pil(item["img"], rec_img)
                    img_psnrs.append(psnr)

                    if args.vis_dir and save_vis_tag and t_idx == 0 and item["fname"] in vis_targets:
                        os.makedirs(args.vis_dir, exist_ok=True)
                        stem = os.path.splitext(item["fname"])[0]
                        rec_img.save(os.path.join(args.vis_dir, f"{stem}_{save_vis_tag}.png"))

                trial_psnrs.append(float(np.mean(img_psnrs)))

        return {
            "bpp": mean_bpp,
            "psnr_mean": float(np.mean(trial_psnrs)),
            "psnr_var": float(np.var(trial_psnrs)),
            "psnr_min": float(np.min(trial_psnrs)),
            "psnr_max": float(np.max(trial_psnrs)),
            "dec_time_ms": float(np.mean(dec_times_ms)),
            "trial_psnrs": trial_psnrs,
            "trace_sha256": [hashlib.sha256(bytes(trace)).hexdigest() for trace in channel_list],
            "loss_fraction": sum(sum(trace[:sum(packet_counts)]) for trace in channel_list)
                             / (sum(packet_counts) * len(channel_list)),
        }

    results = {
        'ckpt': path.name, 'sha256': sha256(path), 'model': architecture,
        'epoch': net.checkpoint_epoch, 'images': len(image_files), 'trials': args.trials,
        'dataset': 'custom' if args.subset else 'Kodak', 'device': device.type,
        "quality": args.quality,
        "max_packet_length": args.max_packet_length,
        "mean_bpp": mean_bpp,
        "mean_latent_packets": mean_pkts,
        "hyperprior_share_pct": mean_hyper_pct,
        "enc_time_ms": mean_enc_ms,
        "scenarios": {},
    }

    # Scenario 0: 0% packet loss (clean)
    zero_ch = [[0] * 20000]
    results["scenarios"]["clean_0pct"] = eval_channel_trials(zero_ch, loss_packet_flag=False, save_vis_tag="clean")
    print(
        f"[Clean  0%] bpp={mean_bpp:.3f} | PSNR={results['scenarios']['clean_0pct']['psnr_mean']:.3f} dB | "
        f"DecT={results['scenarios']['clean_0pct']['dec_time_ms']:.2f} ms",
        flush=True,
    )

    # Scenarios 1-3: Uniform packet loss 5%, 10%, 20% (Table 1)
    for pe_pct in [5, 10, 20]:
        chs = generate_uniform_channels(pe_pct / 100.0, num_trials=args.trials)
        res = eval_channel_trials(chs, loss_packet_flag=True, save_vis_tag=f"uniform_{pe_pct}pct")
        results["scenarios"][f"uniform_{pe_pct}pct"] = res
        print(
            f"[Uniform {pe_pct:2d}%] bpp={res['bpp']:.3f} | PSNR mean={res['psnr_mean']:.3f} dB | "
            f"var={res['psnr_var']:.4f} | range=[{res['psnr_min']:.2f}, {res['psnr_max']:.2f}]",
            flush=True,
        )

    # Scenario 4: GE 10% (in-distribution) & GE 15% (paper Fig. 6a generalization test)
    ge_configs = {
        "ge_10pct": [0.378563411896744, 0.883314627759071, 0.810000000000000, 0.938571428571429],
        "ge_15pct": [0.417288193847740, 0.973672452311393, 0.620000000000000, 0.948571428571429],
    }
    for name, prhk in ge_configs.items():
        chs = generate_ge_channels(prhk, num_trials=args.trials)
        res = eval_channel_trials(chs, loss_packet_flag=True, save_vis_tag=name)
        results["scenarios"][name] = res
        print(
            f"[{name:10s}] bpp={res['bpp']:.3f} | PSNR mean={res['psnr_mean']:.3f} dB | "
            f"var={res['psnr_var']:.4f} | range=[{res['psnr_min']:.2f}, {res['psnr_max']:.2f}]",
            flush=True,
        )

    # Scenario 5: Progressive decoding curve on Kodak (only for progressive models)
    prog_curve = []
    if is_prog:
        net.loss_packet = False
        with torch.no_grad():
            for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
                f_bpps, f_psnrs = [], []
                for item in encoded_cache:
                    n_lat = len(item["packets"]) - 1
                    keep_k = max(1, int(round(n_lat * frac)))
                    sub_pkts = copy.deepcopy(item["packets"][:keep_k] + [item["packets"][-1]])
                    sub_bytes = serialized_bitstream_bytes(item["orig_size"], item["shape"], sub_pkts)
                    f_bpps.append(sub_bytes * 8.0 / (item["orig_size"][0] * item["orig_size"][1]))
                    lrlic_mod.gilbert_channel = zero_ch[0]
                    lrlic_mod.packet_offset = 0
                    out_dec = net.decompress_packets(sub_pkts, item["shape"])
                    x_hat = crop(out_dec["x_hat"], item["orig_size"])
                    rec_img = to_pil(x_hat.clamp_(0, 1).squeeze(0).cpu())
                    f_psnrs.append(compute_psnr_pil(item["img"], rec_img))
                entry = {
                    "packet_frac": frac,
                    "bpp": float(np.mean(f_bpps)),
                    "psnr": float(np.mean(f_psnrs)),
                }
                prog_curve.append(entry)
                print(f"[Prog clean frac={frac:.2f}] bpp={entry['bpp']:.3f} | PSNR={entry['psnr']:.3f} dB", flush=True)
    results["progressive_clean_curve"] = prog_curve

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full evaluation report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
