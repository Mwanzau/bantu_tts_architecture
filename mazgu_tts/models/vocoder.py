"""HiFi-GAN vocoder wrapper with a local checkpoint and Griffin-Lim fallback."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch import nn
from torchaudio.transforms import GriffinLim, InverseMelScale, MelSpectrogram

from mazgu_tts.config import AudioConfig


class HiFiGANVocoder(nn.Module):
    def __init__(
        self,
        config: AudioConfig | None = None,
        *,
        device: str | torch.device = "cpu",
        checkpoint_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.config = config or AudioConfig()
        self.device = torch.device(device)
        self.generator = self._load_generator(checkpoint_path)
        self.generator.to(self.device).eval()

        self.mel_transform = MelSpectrogram(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            n_mels=self.config.n_mels,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
            power=2.0,
            normalized=False,
        ).to(self.device)
        self.inverse_mel = InverseMelScale(
            n_stft=self.config.n_fft // 2 + 1,
            n_mels=self.config.n_mels,
            sample_rate=self.config.sample_rate,
            f_min=self.config.f_min,
            f_max=self.config.f_max,
        ).to(self.device)
        self.griffin_lim = GriffinLim(
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            power=1.0,
            n_iter=60,
        ).to(self.device)

    def _load_generator(self, checkpoint_path: str | Path | None) -> nn.Module:
        if checkpoint_path is not None:
            try:
                return self._load_local_checkpoint(Path(checkpoint_path))
            except Exception as error:
                print(f"Local vocoder checkpoint failed: {error}")
        try:
            generator = torch.hub.load(
                "NVIDIA/DeepLearningExamples:torchhub",
                "nvidia_hifigan",
                pretrained=True,
                trust_repo=True,
            )
            if not isinstance(generator, nn.Module):
                raise TypeError("torch.hub did not return an nn.Module")
            return generator
        except Exception as error:
            print(f"HiFi-GAN hub load failed; using Griffin-Lim: {error}")
            return nn.Identity()

    def _load_local_checkpoint(self, path: Path) -> nn.Module:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(checkpoint, nn.Module):
            return checkpoint
        if isinstance(checkpoint, dict):
            for key in ("generator", "model", "vocoder"):
                if isinstance(checkpoint.get(key), nn.Module):
                    return checkpoint[key]
            state_dict = checkpoint.get(
                "state_dict",
                checkpoint.get("generator_state_dict", checkpoint),
            )
            generator = torch.hub.load(
                "NVIDIA/DeepLearningExamples:torchhub",
                "nvidia_hifigan",
                pretrained=False,
                trust_repo=True,
            )
            state_dict = {
                key.removeprefix("module.").removeprefix("generator."): value
                for key, value in state_dict.items()
            }
            generator.load_state_dict(state_dict, strict=True)
            return generator
        raise TypeError("checkpoint does not contain a model or state dict")

    @torch.no_grad()
    def wav_to_mel(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if sample_rate != self.config.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                self.config.sample_rate,
            )
        waveform = waveform.to(self.device)
        mel = self.mel_transform(waveform)
        return torch.log(torch.clamp(mel, min=1e-5))

    @staticmethod
    def normalize(waveform: torch.Tensor, peak: float = 0.95) -> torch.Tensor:
        maximum = waveform.abs().amax()
        if maximum > 0:
            waveform = waveform * (peak / maximum)
        return waveform.clamp(-peak, peak)

    @torch.no_grad()
    def mel_to_wav(self, log_mel: torch.Tensor) -> torch.Tensor:
        if log_mel.dim() == 2:
            log_mel = log_mel.unsqueeze(0)
        log_mel = log_mel.to(self.device)
        mel = torch.exp(log_mel)
        if not isinstance(self.generator, nn.Identity):
            waveform = self.generator(mel)
            if waveform.dim() == 3 and waveform.shape[1] == 1:
                waveform = waveform.squeeze(1)
            elif waveform.dim() == 3 and waveform.shape[-1] == 1:
                waveform = waveform.squeeze(-1)
        else:
            spectrum = self.inverse_mel(mel)
            waveform = self.griffin_lim(spectrum)
        return self.normalize(waveform)

    def save_wav(
        self,
        path: str | Path,
        log_mel: torch.Tensor,
    ) -> None:
        waveform = self.mel_to_wav(log_mel)
        if waveform.dim() == 2:
            waveform = waveform[0]
        sf.write(
            str(path),
            waveform.detach().cpu().numpy(),
            self.config.sample_rate,
        )
