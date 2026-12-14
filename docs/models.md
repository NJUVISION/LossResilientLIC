# Model zoo

We recommend **LRLICWoProg_GE_q3** for packet loss experiments and **LRLICWProg_GE_q3** for progressive decoding.

Choose a model by coding mode, training channel and rate. Q1 targets the lowest bitrate and Q3 the highest quality.

| Coding mode | Training channel | Q1 | Q2 | Q3 |
|:---|:---|:---|:---|:---|
| Non-progressive | Gilbert-Elliott | [LRLICWoProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q1.pth.tar) | [LRLICWoProg_GE_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q2.pth.tar) | [LRLICWoProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_GE_q3.pth.tar) |
| Non-progressive | Uniform | [LRLICWoProg_U_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q1.pth.tar) | [LRLICWoProg_U_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q2.pth.tar) | [LRLICWoProg_U_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWoProg_U_q3.pth.tar) |
| Progressive | Gilbert-Elliott | [LRLICWProg_GE_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q1.pth.tar) | [LRLICWProg_GE_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q2.pth.tar) | [LRLICWProg_GE_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_GE_q3.pth.tar) |
| Progressive | Uniform | [LRLICWProg_U_q1](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q1.pth.tar) | [LRLICWProg_U_q2](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q2.pth.tar) | [LRLICWProg_U_q3](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LRLICWProg_U_q3.pth.tar) |

## Download

Click a model name and place the file in `ckpts/`, or download it from the repository root:

```bash
python scripts/download_models.py --model LRLICWoProg_GE_q3
```

To install all 12 models, run `python scripts/download_models.py --all` or extract the [model archive](https://github.com/NJUVISION/LossResilientLIC/releases/download/v1.0.0/LossResilientLIC-All.tar.gz) in the repository root.

We release the pretrained models under the [BSD 3-Clause License](../LICENSE).

[Quick start](../README.md) · [Training and evaluation](reproduction.md) · [Kodak results](../results/kodak) · [Checksums](../ckpts/SHA256SUMS.txt)
