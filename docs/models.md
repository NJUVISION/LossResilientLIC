# Model zoo

We recommend **LRLICWoProg_GE_q3** for packet loss experiments and **LRLICWProg_GE_q3** for progressive decoding.

Choose a model by coding mode, training channel and rate. Q1 targets the lowest bitrate and Q3 the highest quality.

| Coding mode | Training channel | Q1 | Q2 | Q3 |
|:---|:---|:---|:---|:---|
| Non-progressive (SCR + MCA) | Uniform, 20% setting | [U20_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/U20_q1.pth.tar) | [U20_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/U20_q2.pth.tar) | [U20_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/U20_q3.pth.tar) |
| Random baseline (mbt-mean) | Uniform, 20% setting | [Random20_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/Random20_q1.pth.tar) | [Random20_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/Random20_q2.pth.tar) | [Random20_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/Random20_q3.pth.tar) |
| Non-progressive | Gilbert-Elliott | [LRLICWoProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q1.pth.tar) | [LRLICWoProg_GE_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q2.pth.tar) | [LRLICWoProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q3.pth.tar) |
| Non-progressive | Uniform, 10% setting | [LRLICWoProg_U_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q1.pth.tar) | [LRLICWoProg_U_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q2.pth.tar) | [LRLICWoProg_U_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q3.pth.tar) |
| Progressive | Gilbert-Elliott | [LRLICWProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q1.pth.tar) | [LRLICWProg_GE_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q2.pth.tar) | [LRLICWProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q3.pth.tar) |
| Progressive | Uniform, 10% setting | [LRLICWProg_U_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q1.pth.tar) | [LRLICWProg_U_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q2.pth.tar) | [LRLICWProg_U_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q3.pth.tar) |

## Download

Click a model name and place the file in `ckpts/`, or download it from the repository root:

```bash
python scripts/download_models.py --model LRLICWoProg_GE_q3
```

To install all 18 models, run `python scripts/download_models.py --all` or extract both archives in the repository root:

- [U20 and Random20, 6 models](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.1.0/LossResilientLIC-U20-Random20.tar.gz)
- [U and GE, 12 models](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LossResilientLIC-All.tar.gz)

We release the pretrained models under the [BSD 3-Clause License](../LICENSE).

[Quick start](../README.md) · [Training and evaluation](reproduction.md) · [Kodak results](../results/kodak) · [Checksums](../ckpts/SHA256SUMS.txt)
