# mazgu_tts

A lightweight, modular PyTorch text-to-speech framework for Bantu languages,
starting with Tumbuka. It uses standard PyTorch primitives, MAS-based duration
alignment, and a HiFi-GAN vocoder wrapper without Coqui TTS, ESPnet, Fairseq,
NeMo, or espeak-ng.

## Features

- Greedy Bantu grapheme/cluster tokenizer with `ŵ` support
- Manifest-based audio/text dataset
- FastSpeech2-style encoder, variance adaptor, and decoder
- Monotonic Alignment Search (MAS) with learned durations
- Optional language and speaker embeddings
- CPU and CUDA training
- Automatic mixed precision and gradient accumulation
- Feature caching
- Step-level checkpointing and resume
- HiFi-GAN or Griffin-Lim waveform synthesis

## Requirements

- Python 3.10+
- PyTorch 2.1+
- torchaudio
- NumPy
- SoundFile
- tqdm
- TensorBoard

## Local installation

```bash
git clone https://github.com/Mwanzau/bantu_tts_architecture.git
cd bantu_tts_architecture
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

For a CPU-only PyTorch installation:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
pip install -e . --no-deps
```

## Prepare a manifest

The manifest CLI accepts:

- A metadata `.csv` or `.tsv`
- A text file containing `text /audio/path.flac`
- A directory containing paired `.wav`, `.mp3`, or `.flac` and `.txt` files

For the included Tumbuka metadata:

```bash
python mazgu_tts/data/manifest.py \
  --input datasets/mazgu_tts.txt \
  --audio-root . \
  --out-dir data \
  --min-duration 0.5 \
  --max-duration 15.0
```

This creates:

- `data/train_manifest.csv`
- `data/val_manifest.csv`

Manifest rows use:

```text
audio_path|text|lang_id|speaker_id|duration
```

## Run the smoke test

```bash
python -m tests.smoke_test
```

The smoke test performs a synthetic forward/backward pass and a 10-step
single-batch overfit check.

## Train on CPU

```bash
python train.py \
  --manifest data/train_manifest.csv \
  --val_manifest data/val_manifest.csv \
  --epochs 100 \
  --batch_size 8 \
  --lr 1e-3 \
  --device cpu \
  --save_dir checkpoints/tumbuka
```

CPU training is functional but slow. Use a small test manifest first:

```bash
head -n 2 data/train_manifest.csv > data/test_train_manifest.csv
head -n 2 data/val_manifest.csv > data/test_val_manifest.csv

python train.py \
  --manifest data/test_train_manifest.csv \
  --val_manifest data/test_val_manifest.csv \
  --epochs 1 \
  --batch_size 1 \
  --grad_accum_steps 2 \
  --device cpu \
  --save_dir checkpoints/test \
  --validation_every 1
```

## Train with CUDA AMP

```bash
python train.py \
  --manifest data/train_manifest.csv \
  --val_manifest data/val_manifest.csv \
  --epochs 100 \
  --batch_size 4 \
  --grad_accum_steps 4 \
  --save_every_steps 100 \
  --amp \
  --feature_cache_dir data/features \
  --device cuda \
  --save_dir checkpoints/tumbuka
```

`--grad_accum_steps 4` gives an effective batch size of 16 while keeping four
samples in GPU memory.

Useful options:

- `--feature_cache_dir`: cache mel/pitch features between epochs
- `--save_every_steps`: save `latest.pt` during a long epoch
- `--seed`: reproducible Python, NumPy, Torch, and CUDA seeds
- `--skip_vocoder_validation`: avoid loading the vocoder during training
- `--resume checkpoints/tumbuka/latest.pt`: resume from a checkpoint
- `--validation_every`: synthesize a sample every N epochs
- `--num_workers`: parallel feature loading when cache misses occur

The dataset automatically skips rows whose trimmed mel length is shorter than
their token count. A warning reports these rows because MAS requires at least
one mel frame for every text token.

## Troubleshooting slow or unstable training

- Use `--feature_cache_dir` after the first epoch to avoid repeatedly decoding
  FLAC/audio and extracting mel/pitch features.
- Keep `--batch_size` small enough for GPU memory and use
  `--grad_accum_steps` to reach a larger effective batch size.
- Use `--amp` on CUDA and `--save_every_steps` for interrupted Colab sessions.
- If a row is skipped with a text/mel-length warning, it is not suitable for
  the current MAS implementation. The row is excluded instead of producing
  NaN alignment loss.
- If a loss is non-finite, training now stops with the epoch and batch number
  instead of continuing with NaN parameters.

## Colab or Kaggle

Clone the repository and use the cloud setup helper:

```bash
!git clone https://github.com/Mwanzau/bantu_tts_architecture.git
%cd bantu_tts_architecture
!python cloud_setup.py
```

`cloud_setup.py` installs only the non-PyTorch dependencies and installs the
project with `--no-deps`, preserving Colab/Kaggle's CUDA-compatible PyTorch.

For an environment check without installation:

```bash
!python cloud_setup.py --check-only
```

The generated feature cache and checkpoints should be stored in a persistent
location such as Google Drive or Kaggle output.

## Inference

```bash
python infer.py \
  --checkpoint checkpoints/tumbuka/latest.pt \
  --text "Muli bwanji, iyi ni nyengo ya Tumbuka." \
  --lang tum \
  --output out.wav \
  --device cuda
```

Use `--device cpu` for CPU synthesis.

If no local vocoder checkpoint is supplied, the wrapper attempts NVIDIA's
pretrained HiFi-GAN through `torch.hub` and falls back to Griffin-Lim when the
model cannot be loaded.

To use a local vocoder checkpoint:

```bash
python infer.py \
  --checkpoint checkpoints/tumbuka/latest.pt \
  --text "Muli bwanji." \
  --output out.wav \
  --vocoder_checkpoint /path/to/hifigan.pt
```

## Project layout

```text
mazgu_tts/
  config.py
  data/
    audio.py
    dataset.py
    manifest.py
    tokenizer.py
  models/
    acoustic.py
    vocoder.py
train.py
infer.py
cloud_setup.py
tests/smoke_test.py
```

## Dataset and generated files

The repository ignores:

- `datasets/`
- `data/`
- `checkpoints/`
- Feature caches
- Generated `.wav`, `.flac`, `.mp3`, `.pt`, and `.pth` files
- Python virtual environments and caches

Keep dataset files in external storage or download them separately on Colab and
Kaggle.
