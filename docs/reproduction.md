# Training and evaluation

Run commands from the repository root with the environment in the [README](../README.md).
The [12 configurations](../configs) use the same names as their inference checkpoints.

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

## Evaluation protocol

- `WoProg` uses a full latent representation. `WProg` also trains with tail dropping
  in [0, 1]. Both use spatial-channel rearrangement and mask conditioning.
- `GE` uses a Gilbert-Elliott training channel near 10% loss. `U` skips masking
  half the time; otherwise it samples one probability from 1%, 3%, 5%, 7%, 10%.
  We test each model across all loss rates.
- The model name sets the rate level (1, 2 or 3). Legacy loader IDs 1-3 refer to U
  and 4-6 to GE. Both groups use the same three packetization levels.
- `eval_paper.py` sorts the 24 Kodak filenames, converts images to RGB and uses real
  rANS payloads. Rate includes a 22-byte header, a 4-byte length per payload, and all
  payloads, divided by the original pixel count and converted to bits. The 900-byte
  budget applies to latent packets, not the separate protected hyperprior or file framing.
- Within each trial, the channel trace runs continuously across images and resets
  at the next trial. Uniform seeds are `1000 + int(pe * 10000) + 97*t` and GE seeds
  are `5000 + 131*t` for zero-based trial `t`. GE parameters are in `eval_paper.py`.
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

The evaluator writes one JSON file per model to `outputs/kodak/`. Our [Kodak results](../results/kodak)
were measured on the training checkpoints before inference export. Each report's
`release_sha256` identifies the corresponding [pretrained model](models.md).

For a small custom folder use `python eval_paper.py --kodak_dir PATH --subset --trials 1`.
For large images, increase `--max_packet_length` if a single channel exceeds the packet
budget. Use the same device and library versions for encoding and decoding. Only decode
trusted bitstreams.
