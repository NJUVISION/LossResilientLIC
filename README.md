# LossResilientLIC

**[Towards Loss-Resilient Image Coding for Unstable Satellite Networks](https://arxiv.org/abs/2501.11263) · AAAI 2025 Oral**

We provide the official implementation and pretrained models for LossResilientLIC. Our encoder distributes image information across channels using Spatial-Channel Rearrangement (SCR). At the decoder, Mask Conditional Aggregation (MCA) helps reconstruct the image when packets are lost.

## Pretrained models

**We recommend [LRLICWoProg_GE_q3.pth.tar](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q3.pth.tar) for packet loss experiments.** It is the default model for single-image inference and Kodak evaluation.

For progressive decoding, use [LRLICWProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q3.pth.tar). For lower bitrates, start with [LRLICWoProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q1.pth.tar).

[Model zoo](docs/models.md) · [Download all 12 models](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LossResilientLIC-All.tar.gz) · [Training and evaluation](docs/reproduction.md)

## Kodak results

To check how closely our retrained model reproduces the results in our paper, we evaluated `LRLICWoProg_GE_q3` using the reorganized codebase. The table compares this run on 24 Kodak images with the averages reported for **Ours** at the highest bitrate in [Table 1](https://arxiv.org/pdf/2501.11263v1#page=5). Both evaluations use uniform packet loss and a 900-byte packet budget.

| Packet loss | Paper | `LRLICWoProg_GE_q3` |
|---:|---:|---:|
| 5%  | 29.561 dB at 0.338 bpp | 29.594 dB at 0.342 bpp |
| 10% | 28.801 dB at 0.342 bpp | 29.264 dB at 0.342 bpp |
| 20% | 27.966 dB at 0.346 bpp | 28.046 dB at 0.342 bpp |

## Quick start

We use Python 3.11, PyTorch 2.6.0 and CompressAI 1.2.8. Inference runs on CPU or CUDA.

```bash
git clone https://github.com/NJUVISION/LossResilientLIC.git
cd LossResilientLIC
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_models.py
```

The download script verifies the recommended model and places it in `ckpts/`. For manual downloads, place the `.pth.tar` file in the same directory.

### Simulate packet loss

Replace `input.png` with a PNG or JPEG image. Encode it once, then decode the same bitstream with the first latent packet missing.

```bash
python codec.py input.png
python codec.py outputs/demo/stream.bin --drop 1 --output outputs/loss
```

Compare `outputs/demo/reconstruction.png` with `outputs/loss/reconstruction.png`. Packet numbers start at 1. The hyperprior is transmitted separately and remains intact.

### Progressive decoding

Decode an image as more packets arrive. This example drops packets 3 and 6 of Kodak image 20.

```bash
python scripts/download_models.py --model LRLICWProg_GE_q3
python progressive_test.py data/Kodak/kodim20.png --drop 3 6
```

The script saves successive reconstructions in `outputs/progressive/`. Omit `--drop 3 6` to receive every packet.

## Training and evaluation

To evaluate the default model, place `kodim01.png` through `kodim24.png` in `data/Kodak/` and run:

```bash
python eval_paper.py --kodak_dir data/Kodak
```

Results are saved to `outputs/LRLICWoProg_GE_q3.json`. To train and export a model, prepare Flicker2W as described in our [training guide](docs/reproduction.md) and select a [configuration](configs):

```bash
python train.py configs/LRLICWoProg_GE_q3.yaml
python scripts/export_checkpoint.py configs/LRLICWoProg_GE_q3.yaml
```

## Citation

```bibtex
@inproceedings{sha2025towards,
  title={Towards Loss-Resilient Image Coding for Unstable Satellite Networks},
  author={Sha, Hongwei and Dong, Muchen and Luo, Quanyou and Lu, Ming and Chen, Hao and Ma, Zhan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={39},
  number={12},
  pages={12506--12514},
  year={2025}
}
```

## License and acknowledgements

We release the code and pretrained models under the [BSD 3-Clause License](LICENSE).

This work builds on [CompressAI](https://github.com/InterDigitalInc/CompressAI), [sim2net](https://github.com/mkalewski/sim2net) and [ProgDTD](https://github.com/ds-kiel/ProgDTD). Third-party components retain their original notices.
