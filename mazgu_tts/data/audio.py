"""Audio loading, filtering, mel-spectrogram, and pitch extraction."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from mazgu_tts.config import AudioConfig


def load_audio(
    path: str | Path,
    config: AudioConfig | None = None,
    *,
    trim_silence: bool = True,
    max_duration: float | None = 15.0,
) -> torch.Tensor:
    """Load mono audio, resample, optionally trim silence, and enforce duration."""
    audio_config = config or AudioConfig()
    samples, source_rate = sf.read(Path(path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.T)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if source_rate != audio_config.sample_rate:
        waveform = torchaudio.functional.resample(
            waveform,
            source_rate,
            audio_config.sample_rate,
        )
    if trim_silence:
        waveform = trim_silence_threshold(waveform)
    duration = waveform.shape[-1] / audio_config.sample_rate
    if max_duration is not None and duration > max_duration:
        raise ValueError(
            f"{path} is {duration:.2f}s; max_duration={max_duration:.2f}s"
        )
    return waveform


def trim_silence_threshold(
    waveform: torch.Tensor,
    threshold: float = 0.01,
) -> torch.Tensor:
    """Remove leading and trailing samples below a relative amplitude threshold."""
    if waveform.numel() == 0:
        return waveform
    mono = waveform.abs().amax(dim=0)
    active = mono > threshold * mono.max()
    indices = torch.where(active)[0]
    if indices.numel() == 0:
        return waveform[..., :0]
    return waveform[..., indices[0] : indices[-1] + 1]


def extract_log_mel(
    waveform: torch.Tensor,
    config: AudioConfig | None = None,
) -> torch.Tensor:
    """Extract a log-mel spectrogram with shape [n_mels, time]."""
    audio_config = config or AudioConfig()
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=audio_config.sample_rate,
        n_fft=audio_config.n_fft,
        hop_length=audio_config.hop_length,
        win_length=audio_config.win_length,
        n_mels=audio_config.n_mels,
        f_min=audio_config.f_min,
        f_max=audio_config.f_max,
        power=2.0,
        normalized=False,
        pad=0,
    )
    mel = mel_transform(waveform).squeeze(0)
    return torch.log(torch.clamp(mel, min=1e-5))


def extract_pitch(
    waveform: torch.Tensor,
    config: AudioConfig | None = None,
) -> torch.Tensor:
    """Extract fundamental frequency with shape [time]."""
    audio_config = config or AudioConfig()
    pitch = torchaudio.functional.detect_pitch_frequency(
        waveform,
        sample_rate=audio_config.sample_rate,
        frame_time=audio_config.hop_length / audio_config.sample_rate,
        win_length=31,
        freq_low=50.0,
        freq_high=500.0,
    )
    return pitch.squeeze(0)


def extract_features(
    waveform: torch.Tensor,
    config: AudioConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract aligned log-mel and pitch tensors."""
    audio_config = config or AudioConfig()
    mel = extract_log_mel(waveform, audio_config)
    pitch = extract_pitch(waveform, audio_config)
    target_length = mel.shape[-1]
    pitch = torch.nn.functional.interpolate(
        pitch.unsqueeze(0).unsqueeze(0),
        size=target_length,
        mode="linear",
        align_corners=False,
    ).squeeze()
    return mel, pitch
