import os
import zlib
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid
from compressai.optimizers import net_aux_optimizer
from compressai.zoo import image_models
from losses.losses import Metrics, RateDistortionLoss
from utils import *
from dataset import get_dataloader
from models.mbt_mean import MeanScaleHyperprior
from models.utils import setup_seed
from models.ProgDTD import ProgDTD
from models.LRLIC_wo_Prog import LRLICWoProg
from models.LRLIC_ConvNext_wo_Prog import LRLICConvNextWoProg
from models.LRLIC_w_Prog import LRLICWProg
from models.LRLIC_ConvNext_w_Prog import LRLICConvNextWProg
from sim2net.utility.randomness import get_random_generator

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter

import logging
logging.getLogger('PIL').setLevel(logging.WARNING)


class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def configure_optimizers(net, config):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""
    conf = {
        "net": {"type": "Adam", "lr": config['learning_rate']},
        "aux": {"type": "Adam", "lr": config['aux_learning_rate']},
    }
    optimizer = net_aux_optimizer(net, conf)
    return optimizer["net"], optimizer["aux"]


def pad_to_multiple(x, p=64):
    h, w = x.size(2), x.size(3)
    H = (h + p - 1) // p * p
    W = (w + p - 1) // p * p
    pad_left = (W - w) // 2
    pad_right = W - w - pad_left
    pad_top = (H - h) // 2
    pad_bottom = H - h - pad_top
    if pad_left == 0 and pad_right == 0 and pad_top == 0 and pad_bottom == 0:
        return x, (h, w)
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0), (h, w)


def crop_to_size(x, size):
    H, W = x.size(2), x.size(3)
    h, w = size
    if H == h and W == w:
        return x
    pad_left = (W - w) // 2
    pad_right = W - w - pad_left
    pad_top = (H - h) // 2
    pad_bottom = H - h - pad_top
    return F.pad(x, (-pad_left, -pad_right, -pad_top, -pad_bottom), mode="constant", value=0)


def train_one_epoch(
    model_name, model, criterion, train_dataloader, optimizer, aux_optimizer, epoch, clip_max_norm,
    writer=None, global_step=0
):
    model.train()
    device = next(model.parameters()).device

    loss_meter = AverageMeter()
    mse_meter = AverageMeter()
    bpp_meter = AverageMeter()
    aux_meter = AverageMeter()
    t0 = time.time()

    for i, d in enumerate(train_dataloader):
        d = d.to(device, non_blocking=True)

        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        out_net = model(d)

        out_criterion = criterion(out_net, d)
        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        loss_val = out_criterion["loss"].item()
        mse_val = out_criterion["mse_loss"].item() if out_criterion["mse_loss"] is not None else 0.0
        bpp_val = out_criterion["bpp_loss"].item()
        aux_val = aux_loss.item()

        loss_meter.update(loss_val)
        mse_meter.update(mse_val)
        bpp_meter.update(bpp_val)
        aux_meter.update(aux_val)

        if writer is not None and i % 20 == 0:
            writer.add_scalar("train_step/loss", loss_val, global_step)
            writer.add_scalar("train_step/mse_loss", mse_val, global_step)
            writer.add_scalar("train_step/bpp_loss", bpp_val, global_step)
            writer.add_scalar("train_step/aux_loss", aux_val, global_step)

        if i % 50 == 0:
            print(
                f"Train epoch {epoch}: ["
                f"{i*len(d)}/{len(train_dataloader.dataset)}"
                f" ({100. * i / len(train_dataloader):.0f}%)]"
                f'\tLoss: {loss_val:.4f} |'
                f'\tMSE loss: {mse_val:.5f} |'
                f'\tBpp loss: {bpp_val:.3f} |'
                f"\tAux loss: {aux_val:.2f}",
                flush=True,
            )

        global_step += 1

    elapsed = time.time() - t0
    print(
        f"Train epoch {epoch} finished in {elapsed:.1f}s | "
        f"Avg Loss: {loss_meter.avg:.4f} | MSE: {mse_meter.avg:.5f} | "
        f"Bpp: {bpp_meter.avg:.3f} | Aux: {aux_meter.avg:.2f}",
        flush=True,
    )
    if writer is not None:
        writer.add_scalar("train_epoch/loss", loss_meter.avg, epoch)
        writer.add_scalar("train_epoch/mse_loss", mse_meter.avg, epoch)
        writer.add_scalar("train_epoch/bpp_loss", bpp_meter.avg, epoch)
        writer.add_scalar("train_epoch/aux_loss", aux_meter.avg, epoch)
        writer.add_scalar("train_epoch/lr", optimizer.param_groups[0]['lr'], epoch)

    return global_step


def test_epoch(epoch, test_dataloader, model, criterion, writer=None, val_seed=42):
    metric = Metrics()
    model.eval()
    device = next(model.parameters()).device

    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    aux_loss = AverageMeter()
    bpp_meter = AverageMeter()
    psnr_meter = AverageMeter()
    msssim_meter = AverageMeter()

    # Use a fixed seed for validation so random progressive/GE masks do not add noise
    # to val_loss, preventing premature ReduceLROnPlateau decays and noisy best-ckpt selection.
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    sim_rng_obj = get_random_generator()
    sim_rng = sim_rng_obj.get_state()

    try:
        random.seed(val_seed)
        np.random.seed(val_seed)
        sim_rng_obj._Randomness__random.seed(val_seed)

        with torch.no_grad():
            for d in test_dataloader:
                d = d.to(device, non_blocking=True)
                out_net = model(d)
                out_criterion = criterion(out_net, d)
                clamped_out = {
                    "x_hat": out_net["x_hat"].clamp(0, 1),
                    "likelihoods": out_net["likelihoods"],
                }
                bpp, psnr, ms_ssim = metric(clamped_out, d)
                aux_loss.update(model.aux_loss().item())
                bpp_loss.update(out_criterion["bpp_loss"].item())
                loss.update(out_criterion["loss"].item())
                mse_loss.update(out_criterion["mse_loss"].item())
                bpp_meter.update(bpp.item())
                psnr_meter.update(psnr.item())
                msssim_meter.update(ms_ssim.item())
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        sim_rng_obj.set_state(sim_rng)

    print(
        f"Test epoch {epoch}: Average losses:"
        f"\tLoss: {loss.avg:.4f} |"
        f"\tMSE loss: {mse_loss.avg:.5f} |"
        f"\tBpp loss: {bpp_loss.avg:.3f} |"
        f"\tAux loss: {aux_loss.avg:.2f}",
        flush=True,
    )
    print(
        f"Test epoch {epoch}: Avg bpp: {bpp_meter.avg:.3f} | "
        f"PSNR: {psnr_meter.avg:.3f} dB | MS-SSIM: {msssim_meter.avg:.4f}",
        flush=True,
    )

    if writer is not None:
        writer.add_scalar("val/loss", loss.avg, epoch)
        writer.add_scalar("val/mse_loss", mse_loss.avg, epoch)
        writer.add_scalar("val/bpp_loss", bpp_loss.avg, epoch)
        writer.add_scalar("val/aux_loss", aux_loss.avg, epoch)
        writer.add_scalar("val/bpp", bpp_meter.avg, epoch)
        writer.add_scalar("val/psnr", psnr_meter.avg, epoch)
        writer.add_scalar("val/ms_ssim", msssim_meter.avg, epoch)

    return loss.avg


def eval_kodak_and_log(epoch, kodak_dir, model, writer, vis_names=("kodim03.png", "kodim09.png", "kodim20.png")):
    if not kodak_dir or not os.path.isdir(kodak_dir):
        return

    image_files = sorted(
        f for f in os.listdir(kodak_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    if not image_files:
        return

    model.eval()
    device = next(model.parameters()).device
    metric = Metrics()
    to_tensor = transforms.ToTensor()

    # Preserve progressive settings and RNG states so Kodak eval never perturbs training
    has_prog_setter = hasattr(model, "set_progressive_level")
    orig_prog = getattr(model, "progressiveness", False)
    orig_p_hyper = getattr(model, "p_hyper_latent", None)
    orig_p_latent = getattr(model, "p_latent", None)
    supports_force_no_loss = isinstance(model, (LRLICWProg, LRLICWoProg))

    py_rng = random.getstate()
    np_rng = np.random.get_state()
    sim_rng_obj = get_random_generator()
    sim_rng = sim_rng_obj.get_state()

    modes = [
        ("kodak_clean", 1.0, True),
        ("kodak_ge10", 1.0, False),
        ("kodak_prog25_ge10", 0.25, False),
    ]
    meters = {
        name: {"bpp": AverageMeter(), "psnr": AverageMeter(), "ms_ssim": AverageMeter()}
        for name, _, _ in modes
    }
    vis_store = {name: {} for name in vis_names}

    try:
        with torch.no_grad():
            for fname in image_files:
                img = Image.open(os.path.join(kodak_dir, fname)).convert("RGB")
                x_orig = to_tensor(img).unsqueeze(0).to(device)
                x_pad, orig_size = pad_to_multiple(x_orig, p=64)

                if fname in vis_store:
                    vis_store[fname]["gt"] = x_orig.squeeze(0).cpu()

                for mode_name, p_level, no_loss in modes:
                    if no_loss and not supports_force_no_loss:
                        continue
                    if p_level < 1.0 and not orig_prog:
                        continue

                    # Deterministic seed per (image, mode) for reproducible curves across epochs
                    seed_val = zlib.crc32(f"{fname}:{mode_name}".encode())
                    random.seed(seed_val)
                    np.random.seed(seed_val)
                    sim_rng_obj._Randomness__random.seed(seed_val)

                    if has_prog_setter and orig_prog:
                        model.set_progressive_level(True, p_level, p_level)

                    if supports_force_no_loss:
                        out_net = model(x_pad, force_no_loss=no_loss)
                    else:
                        out_net = model(x_pad)

                    x_hat = crop_to_size(out_net["x_hat"].clamp(0, 1), orig_size)
                    eval_out = {"x_hat": x_hat, "likelihoods": out_net["likelihoods"]}
                    bpp, psnr, ms_ssim = metric(eval_out, x_orig)

                    meters[mode_name]["bpp"].update(bpp.item())
                    meters[mode_name]["psnr"].update(psnr.item())
                    meters[mode_name]["ms_ssim"].update(ms_ssim.item())

                    if fname in vis_store:
                        vis_store[fname][mode_name] = x_hat.squeeze(0).cpu()
    finally:
        if has_prog_setter:
            model.set_progressive_level(orig_prog, orig_p_hyper, orig_p_latent)
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        sim_rng_obj.set_state(sim_rng)

    for mode_name, _, _ in modes:
        m = meters[mode_name]
        if m["bpp"].count == 0:
            continue
        print(
            f"Kodak [{mode_name}] epoch {epoch}: "
            f"bpp: {m['bpp'].avg:.3f} | PSNR: {m['psnr'].avg:.3f} dB | MS-SSIM: {m['ms_ssim'].avg:.4f}",
            flush=True,
        )
        if writer is not None:
            writer.add_scalar(f"{mode_name}/bpp", m["bpp"].avg, epoch)
            writer.add_scalar(f"{mode_name}/psnr", m["psnr"].avg, epoch)
            writer.add_scalar(f"{mode_name}/ms_ssim", m["ms_ssim"].avg, epoch)

    if writer is not None:
        for fname in vis_names:
            panels = []
            for key in ("gt", "kodak_clean", "kodak_ge10", "kodak_prog25_ge10"):
                if key in vis_store[fname]:
                    panels.append(vis_store[fname][key])
            if len(panels) >= 2:
                grid = make_grid(panels, nrow=len(panels), padding=4)
                tag = f"kodak_vis/{os.path.splitext(fname)[0]}"
                writer.add_image(tag, grid, epoch)
        writer.flush()


def main(argv):
    config = get_config(argv[0])
    print(config['model'], flush=True)
    print(config['best_save_path'], flush=True)

    if config['seed'] != 'None':
        setup_seed(config['seed'])
        get_random_generator().set_state(random.Random(config['seed']).getstate())

    device = "cuda" if config['cuda'] and torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)

    tb_log_dir = config.get('tb_log_dir', f"./runs/{config['model']}")
    os.makedirs(tb_log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_log_dir)
    writer.add_text("info/config", "```yaml\n" + "\n".join(f"{k}: {v}" for k, v in config.items()) + "\n```", 0)
    writer.add_text(
        "info/vis_layout",
        "Kodak visualization grids (left to right): Ground Truth | Clean (p=1.0, 0% loss) | GE 10% Loss (p=1.0) | Progressive 25% + GE 10% Loss",
        0,
    )
    print(f"TensorBoard log dir: {tb_log_dir}", flush=True)

    train_dataloader, test_dataloader = get_dataloader(config)

    if config['model'] == "MeanScaleHyperprior":
        net = MeanScaleHyperprior(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    elif config['model'] == "ProgDTD":
        net = ProgDTD(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    elif config['model'] == "LRLICWoProg":
        net = LRLICWoProg(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    elif config['model'] == "LRLICConvNextWoProg":
        net = LRLICConvNextWoProg(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    elif config['model'] == "LRLICWProg":
        net = LRLICWProg(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    elif config['model'] == "LRLICNextWProg":
        net = LRLICConvNextWProg(config)
        criterion = RateDistortionLoss(lmbda=config['lmbda'])
    else:
        raise ValueError(f"Model {config['model']} not defined.")

    net = net.to(device)
    if config.get('loss_rates') and config['seed'] != 'None':
        # Match the data and mask streams after initializing different architectures.
        setup_seed(config['seed'])

    optimizer, aux_optimizer = configure_optimizers(net, config)
    lr_factor = config.get('lr_factor', 0.5)
    lr_patience = config.get('lr_patience', 15)
    min_lr = config.get('min_lr', 1e-5)
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr
    )
    print(
        f"LR Scheduler: ReduceLROnPlateau(factor={lr_factor}, patience={lr_patience}, min_lr={min_lr})",
        flush=True,
    )

    last_epoch = 0
    best_loss = float("inf")
    if config['checkpoint']:  # load from previous checkpoint
        print("Loading", config['checkpoint'], flush=True)
        checkpoint = torch.load(config['checkpoint'], map_location=device, weights_only=True)
        last_epoch = checkpoint["epoch"] + 1
        net.load_state_dict(checkpoint["state_dict"])
        if config.get('reset_lr_scheduler', False):
            # Keep Adam momentum/variance moments but reset learning rate & scheduler cleanly
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
                for pg in optimizer.param_groups:
                    pg["lr"] = config['learning_rate']
            if "aux_optimizer" in checkpoint:
                aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
                for pg in aux_optimizer.param_groups:
                    pg["lr"] = config['aux_learning_rate']
            best_loss = float("inf")
            print(
                f"Resumed from epoch {checkpoint['epoch']} with reset LR={config['learning_rate']} "
                f"(aux_lr={config['aux_learning_rate']}) and fresh LR scheduler.",
                flush=True,
            )
        else:
            best_loss = checkpoint.get('best_loss', checkpoint.get('loss', float('inf')))
            if 'best_loss' not in checkpoint and config.get('loss_rates') and os.path.isfile(config['best_save_path']):
                winner = torch.load(config['best_save_path'], map_location='cpu', weights_only=True)
                if winner['epoch'] < last_epoch:
                    best_loss = min(best_loss, winner['loss'])
            optimizer.load_state_dict(checkpoint["optimizer"])
            aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    global_step = last_epoch * len(train_dataloader)
    kodak_dir = config.get('kodak_dir', None)

    for epoch in range(last_epoch, config['epochs']):
        if epoch == config.get('reseed_epoch'):
            setup_seed(config['resume_seed'])
        print(f"=== Epoch {epoch}/{config['epochs']-1} | Learning rate: {optimizer.param_groups[0]['lr']} ===", flush=True)
        global_step = train_one_epoch(
            config['model'],
            net,
            criterion,
            train_dataloader,
            optimizer,
            aux_optimizer,
            epoch,
            config['clip_max_norm'],
            writer=writer,
            global_step=global_step,
        )
        loss = test_epoch(epoch, test_dataloader, net, criterion, writer=writer)
        if not np.isfinite(loss):
            raise RuntimeError('Non-finite validation loss')
        if not config.get('loss_rates'):
            eval_kodak_and_log(epoch, kodak_dir, net, writer)
        lr_scheduler.step(loss)

        is_best = loss < best_loss
        best_loss = min(loss, best_loss)

        if config['save']:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": loss,
                    "best_loss": best_loss,
                    "optimizer": optimizer.state_dict(),
                    "aux_optimizer": aux_optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                filename=os.path.join(config['save_path']),
                bestname=os.path.join(config['best_save_path']),
            )
            if is_best:
                print(f"Saved new best checkpoint at epoch {epoch} (val loss: {loss:.4f})", flush=True)

    writer.close()


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] in ('--help', '-h'):
        sys.exit('Usage: python train.py configs/LRLICWoProg_GE_q3.yaml')
    main(sys.argv[1:])
