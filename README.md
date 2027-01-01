# LossResilientLIC

**[Towards Loss-Resilient Image Coding for Unstable Satellite Networks](https://arxiv.org/abs/2501.11263) · AAAI 2025 Oral**

We provide the official implementation and pretrained models for LossResilientLIC. Our encoder distributes image information across channels using Spatial-Channel Rearrangement (SCR). At the decoder, Mask Conditional Aggregation (MCA) helps reconstruct the image when packets are lost.

## Pretrained models

**[v1.1.0: U20 and the Random baseline](https://github.com/NJUVISION/LossResilientLIC/releases/tag/v1.1.0)** adds six non-progressive checkpoints for the 20% setting in Section 4.1. Compare `U20_q1` with `Random20_q1` at the lowest rate, or use the matching Q2 and Q3 pairs. [Download all six](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/LossResilientLIC-U20-Random20.tar.gz) and extract in the repository root.

**We recommend [LRLICWoProg_GE_q3.pth.tar](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q3.pth.tar) for packet loss experiments.** It is the default model for single-image inference and Kodak evaluation.

For progressive decoding, use [LRLICWProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q3.pth.tar). For lower bitrates, start with [LRLICWoProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q1.pth.tar).

[All 18 models](docs/models.md) · [12 models from v1.0.0](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LossResilientLIC-All.tar.gz) · [Training and evaluation](docs/reproduction.md)

## Kodak results

### U20 and Random20 at 20% uniform packet loss

We retrained both methods to compare them under the same masking policy. `Random20` applies random channel masking to **mbt-mean** without SCR or MCA. `U20` uses both modules. The earlier `LRLICWoProg_U` checkpoints use the 10% training set of loss probabilities, not the 20% set. See the [training recipes](docs/reproduction.md#uniform-loss-and-the-random-baseline).

Each entry is **PSNR (dB) at bitrate (bpp)** on 24 Kodak images with a 900-byte latent packet budget. The paper columns reproduce the values reported in [Table 1](https://arxiv.org/pdf/2501.11263v1#page=5). The other columns are new measurements, not the original paper checkpoints or equal-rate interpolations.

| Quality | Paper: Random | Random20 | Paper: Ours | U20 |
|:---|---:|---:|---:|---:|
| Q1 | 25.217 at 0.133 | [25.571 at 0.13367](results/kodak/Random20_q1.json) | 25.578 at 0.131 | [25.893 at 0.13365](results/kodak/U20_q1.json) |
| Q2 | 25.886 at 0.228 | [26.595 at 0.22127](results/kodak/Random20_q2.json) | 26.617 at 0.217 | [27.012 at 0.21701](results/kodak/U20_q2.json) |
| Q3 | 27.620 at 0.358 | [27.779 at 0.35540](results/kodak/Random20_q3.json) | 27.966 at 0.346 | [28.047 at 0.33947](results/kodak/U20_q3.json) |

### Gilbert-Elliott training at Q3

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

To reproduce the Q1 comparison, use the same Kodak folder for both checkpoints. Read `scenarios.uniform_20pct.psnr_mean` and `mean_bpp` in the two output files.

```bash
python scripts/download_models.py --model Random20_q1
python scripts/download_models.py --model U20_q1
python eval_paper.py --model Random20_q1 --kodak_dir data/Kodak
python eval_paper.py --model U20_q1 --kodak_dir data/Kodak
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
