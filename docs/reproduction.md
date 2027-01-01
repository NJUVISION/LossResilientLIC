# Training and evaluation

Run commands from the repository root with the environment in the [README](../README.md).
The [18 configurations](../configs) use the same names as their inference checkpoints.

## Data and training

```text
data/
  Flicker2W/train/   training images, one directory, no nested classes
  Flicker2W/test/    validation images for checkpoint selection
  Kodak/             kodim01.png ... kodim24.png
```

Set `trainset` and `kodak_dir` to your dataset paths. We train for 200 epochs with
256 × 256 random crops and a batch size of 16. We use center crops for validation
and select the checkpoint with the lowest validation rate-distortion loss.
To resume training, set `checkpoint` to the training file containing optimizer state.

```bash
python train.py configs/LRLICWoProg_GE_q3.yaml
python scripts/export_checkpoint.py configs/LRLICWoProg_GE_q3.yaml
python eval_paper.py --model LRLICWoProg_GE_q3 --ckpt outputs/export/LRLICWoProg_GE_q3.pth.tar --out_json outputs/exported.json
```

`train_config.yaml` is a copy of the recommended recipe. To train another model,
replace the config and model names together. `scripts/export_checkpoint.py` reads
`best_save_path` unless given `--input PATH`, updates entropy tables on CPU and
removes optimizer and scheduler state. It refuses to overwrite existing exports.
Only pass trusted local checkpoints to `--ckpt` or the export command.

## Uniform loss and the Random baseline

The weights in both releases are **retrained**. We could not recover the exact checkpoint or code revision for each column of Table 1. The recipes below describe the released runs. In particular, the original Random masking details could not be independently verified.

| Training setting in Section 4.1 | Channel loss probabilities | Non-progressive checkpoints |
|:---|:---|:---|
| 5% | 0.5%, 1.5%, 2.5%, 3.5%, 5% | No separate release |
| 10% | 1%, 3%, 5%, 7%, 10% | `LRLICWoProg_U_q1` to `q3` (v1.0.0) |
| 20% | 2%, 6%, 10%, 14%, 20% | `U20_q1` to `q3` and `Random20_q1` to `q3` (v1.1.0) |

For the new models, [masking](../models/channel_loss.py) is independent **per image**, not per batch. With probability 0.5 the image skips loss simulation. Otherwise we sample one probability uniformly from the 20% row and independently zero each entire channel of `y_hat` at that probability. Thus 20% is the largest probability in the set; the expected fraction of channels erased during training is 5.2%. We compute the rate term before masking and keep the hyperprior intact.

- [Random20](../models/mbt_mean.py) feeds the masked latent directly to the mbt-mean synthesis transform. It uses no SCR, MCA or explicit mask input to the decoder.
- [U20](../models/LRLIC_wo_Prog.py) uses spatial-channel rearrangement and mask conditioning. Neither model uses progressive tail dropping.

Both use the training setup above, Adam with an initial learning rate of `1e-4` (auxiliary `1e-3`) and MSE lambdas `0.0018`, `0.0035`, `0.0067` for Q1, Q2, Q3. Validation uses a fixed masking seed of 42. Training starts with seed 1. Q1 ran on an RTX 3090. Q2 and Q3 started on RTX 2080 Ti GPUs and resumed on RTX 3090 GPUs with the optimizer, scheduler and validation winner retained. The training checkpoints did not include RNG state. The YAML files record the seed change at the zero-based `reseed_epoch` for each resumed run. Hardware differences can affect exact results.

```bash
python train.py configs/Random20_q1.yaml
python scripts/export_checkpoint.py configs/Random20_q1.yaml
python eval_paper.py --model Random20_q1 --ckpt outputs/export/Random20_q1.pth.tar --out_json outputs/random-retrained.json
```

Replace `Random20_q1` with `U20_q1` for the corresponding model with SCR and MCA. For the other rate points use the `q2` and `q3` configurations. `codec.py` accepts the same names. The new streams use distinct model IDs and need v1.1.0 or later for decoding. The v1.0.0 stream IDs and defaults are unchanged.

## Evaluation protocol

- `WoProg` uses a full latent representation. `WProg` also trains with tail dropping
  in [0, 1]. Both use spatial-channel rearrangement and mask conditioning.
- `GE` uses a Gilbert-Elliott training channel near 10% loss without a 50% skip step. The original `U` skips masking
  half the time; otherwise it samples one probability from 1%, 3%, 5%, 7%, 10%.
  We test each model across all loss rates.
- The model name sets the rate level (1, 2 or 3). Legacy loader IDs 1-3 refer to U
  and 4-6 to GE. Both groups use the same three packetization levels.
- `eval_paper.py` sorts the 24 Kodak filenames, converts images to RGB and uses real
  rANS payloads. Rate includes a 22-byte header, a 4-byte length per payload, and all
  payloads, divided by the original pixel count and converted to bits. The 900-byte
  budget applies to latent packets, not the separate protected hyperprior or file framing.
- `eval_paper.py` generates seeded traces internally, not from `exp/uniform_channel`.
  Within each trial, the channel trace runs continuously across images and resets
  at the next trial. Uniform seeds are `1000 + int(pe * 10000) + 97*t` and GE seeds
  are `5000 + 131*t` for zero-based trial `t`. GE parameters are in `eval_paper.py`.
  `trace_sha256` hashes the 20,000 individual bytes (0 or 1) of each trace. Different
  packet counts may produce different realized loss fractions on the same traces.
- Each trial averages the 24 RGB PSNRs after 8-bit conversion. Report the mean and
  population variance of those trial means. The clean pass runs once. Progressive
  curves use clean prefixes of 10%, 25%, 50%, 75% and 100% of latent packets,
  rounded to whole packets. `progressive_test.py` can additionally remove specified packets.

## Evaluate all models

```bash
python scripts/download_models.py --all
python -m unittest discover -s tests -v
python scripts/eval_all.py --kodak_dir data/Kodak --trials 10
```

The evaluator writes one JSON file per model to `outputs/kodak/`. The [reference results](../results/kodak)
for v1.0.0 were measured before inference export. For v1.1.0 we reloaded the exported
weights and measured clean and uniform loss (5%, 10%, 20%) with one fixed checkpoint per model.
Each lossy condition uses ten trials. The evaluator also runs two GE tests, which are
not included in the v1.1.0 reference files. Each report's `release_sha256` identifies
the corresponding [pretrained model](models.md).

For a small custom folder use `python eval_paper.py --kodak_dir PATH --subset --trials 1`.
For large images, increase `--max_packet_length` if a single channel exceeds the packet
budget. Use the same device and library versions for encoding and decoding. Only decode
trusted bitstreams.
