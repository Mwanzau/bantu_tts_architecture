"""CPU smoke test for tokenizer, dataset, and acoustic model."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from mazgu_tts.config import AudioConfig, ModelConfig
from mazgu_tts.data.dataset import BantuTTSDataset, collate_fn
from mazgu_tts.data.tokenizer import BantuTokenizer
from mazgu_tts.models.acoustic import FastSpeech2AcousticModel, FastSpeech2Loss


def print_shape(name: str, tensor: torch.Tensor) -> None:
    print(f"{name:24s} shape={tuple(tensor.shape)}")


def main() -> None:
    torch.manual_seed(7)
    tokenizer = BantuTokenizer()
    text = "Nthowa ng'oma nda!"

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        audio_path = root / "tumbuka.wav"
        manifest_path = root / "manifest.csv"
        sample_rate = 22050
        time = torch.linspace(0.0, 1.0, sample_rate)
        waveform = (0.2 * torch.sin(2 * np.pi * 180 * time)).numpy()
        sf.write(audio_path, waveform, sample_rate)
        manifest_path.write_text(
            "audio_path|text|lang_id|speaker_id|duration\n"
            f"{audio_path}|{text}|tumbuka|speaker_01|1.0\n",
            encoding="utf-8",
        )

        audio_config = AudioConfig()
        dataset = BantuTTSDataset(
            manifest_path,
            tokenizer,
            audio_config,
            max_duration=15.0,
            feature_cache_dir=root / "features",
        )
        first_item = dataset[0]
        second_item = dataset[0]
        assert torch.equal(first_item["mel"], second_item["mel"])
        assert len(list((root / "features").glob("*.pt"))) == 1
        batch = collate_fn([first_item], pad_id=tokenizer.token_to_id["<pad>"])

        model_config = ModelConfig(
            vocab_size=len(tokenizer.vocabulary),
            hidden_dim=32,
            encoder_layers=1,
            decoder_layers=1,
            attention_heads=2,
            conv_filter_dim=64,
            dropout=0.0,
            max_text_length=128,
            max_mel_length=256,
        )
        model = FastSpeech2AcousticModel(model_config)
        criterion = FastSpeech2Loss()

        print_shape("tokens", batch["tokens"])
        print_shape("text_mask", batch["text_mask"])
        print_shape("mel", batch["mel"])
        print_shape("mel_mask", batch["mel_mask"])
        print_shape("pitch", batch["pitch"])

        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        losses: list[float] = []
        for step in range(10):
            optimizer.zero_grad()
            output = model(
                batch["tokens"],
                batch["text_mask"],
                mel_target=batch["mel"],
                mel_mask=batch["mel_mask"],
                pitch_target=batch["pitch"],
            )
            loss, parts = criterion(
                output,
                batch["mel"],
                batch["mel_mask"],
                duration_target=output["durations"],
                text_mask=batch["text_mask"],
                pitch_target=batch["pitch"],
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if step == 0:
                hard_alignment = output["hard_alignment"]
                hard_durations = output["hard_durations"]
                path = hard_alignment.argmax(dim=1)[0]
                assert torch.all(path[1:] >= path[:-1])
                assert torch.all(hard_durations >= 1)
                assert torch.allclose(
                    hard_durations.sum(dim=1),
                    batch["mel_lengths"].float(),
                )
                for name, tensor in output.items():
                    print_shape(f"output.{name}", tensor)
                for name, tensor in parts.items():
                    print_shape(f"loss.{name}", tensor)
            print(f"step={step + 1:02d} loss={losses[-1]:.6f}")

        assert losses[-1] < losses[0], "Loss did not decrease over 10 steps"
        print("Smoke test passed: loss decreased.")


if __name__ == "__main__":
    main()
