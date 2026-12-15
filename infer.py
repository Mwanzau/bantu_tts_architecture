"""Synthesize Tumbuka speech from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mazgu_tts.config import ModelConfig
from mazgu_tts.data.tokenizer import BantuTokenizer
from mazgu_tts.models.acoustic import FastSpeech2AcousticModel
from mazgu_tts.models.vocoder import HiFiGANVocoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--lang", default="tum")
    parser.add_argument("--speaker", default="tumbuka")
    parser.add_argument("--output", type=Path, default=Path("out.wav"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--vocoder_checkpoint", type=Path)
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )
    model_config = ModelConfig(**checkpoint["model_config"])
    tokenizer_data = checkpoint["tokenizer"]
    tokenizer = BantuTokenizer(
        clusters=tuple(tokenizer_data["clusters"]),
        vocabulary=list(tokenizer_data["vocabulary"]),
    )
    model = FastSpeech2AcousticModel(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokens = torch.tensor(
        [tokenizer.encode(args.text)],
        dtype=torch.long,
        device=device,
    )
    text_mask = torch.ones_like(tokens, dtype=torch.bool)
    lang_id = None
    speaker_id = None
    if model_config.use_language_embedding:
        lang_to_id = checkpoint.get("lang_to_id", {"tum": 0})
        lang_id = torch.tensor(
            [lang_to_id.get(args.lang, 0)],
            dtype=torch.long,
            device=device,
        )
    if model_config.use_speaker_embedding:
        speaker_to_id = checkpoint.get("speaker_to_id", {"tumbuka": 0})
        speaker_id = torch.tensor(
            [speaker_to_id.get(args.speaker, 0)],
            dtype=torch.long,
            device=device,
        )

    with torch.no_grad():
        output = model(
            tokens,
            text_mask,
            lang_id=lang_id,
            speaker_id=speaker_id,
        )
    vocoder = HiFiGANVocoder(
        device=device,
        checkpoint_path=args.vocoder_checkpoint,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    vocoder.save_wav(args.output, output["mel"].transpose(1, 2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
