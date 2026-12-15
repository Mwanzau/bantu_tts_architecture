"""Small, typed configuration dataclasses for mazgu_tts."""

from dataclasses import dataclass


@dataclass
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 8000.0


@dataclass
class ModelConfig:
    vocab_size: int = 512
    n_mels: int = 80
    hidden_dim: int = 256
    encoder_layers: int = 4
    decoder_layers: int = 4
    attention_heads: int = 4
    conv_filter_dim: int = 1024
    dropout: float = 0.1
    max_text_length: int = 512
    max_mel_length: int = 3000
    num_languages: int = 1
    num_speakers: int = 1
    use_language_embedding: bool = False
    use_speaker_embedding: bool = False


@dataclass
class TrainConfig:
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    epochs: int = 100
    max_duration: float = 15.0
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    amp: bool = False
    grad_accum_steps: int = 1
    feature_cache_dir: str | None = None
