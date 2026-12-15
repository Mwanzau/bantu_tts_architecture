"""Compact FastSpeech2-style non-autoregressive acoustic model."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mazgu_tts.config import ModelConfig


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_length: int) -> None:
        super().__init__()
        position = torch.arange(max_length).unsqueeze(1)
        angle = torch.exp(
            torch.arange(0, dim, 2) * (-math.log(10000.0) / dim)
        )
        table = torch.zeros(max_length, dim)
        table[:, 0::2] = torch.sin(position * angle)
        table[:, 1::2] = torch.cos(position * angle)
        self.register_buffer("table", table)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[: x.shape[1]].unsqueeze(0)


class FeedForwardBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            config.hidden_dim,
            config.attention_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.conv = nn.Sequential(
            nn.Conv1d(config.hidden_dim, config.conv_filter_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Conv1d(config.conv_filter_dim, config.hidden_dim, kernel_size=3, padding=1),
        )
        self.norm1 = nn.LayerNorm(config.hidden_dim)
        self.norm2 = nn.LayerNorm(config.hidden_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        key_padding_mask = ~mask
        attended, _ = self.attention(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attended))
        conv = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm2(x + self.dropout(conv))


class TransformerStack(nn.Module):
    def __init__(self, config: ModelConfig, layers: int, max_length: int) -> None:
        super().__init__()
        self.position = PositionalEncoding(config.hidden_dim, max_length)
        self.layers = nn.ModuleList(
            [FeedForwardBlock(config) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.position(x)
        for layer in self.layers:
            x = layer(x, mask)
        return x


class VariancePredictor(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(config.hidden_dim, config.conv_filter_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.GroupNorm(1, config.conv_filter_dim),
            nn.Dropout(config.dropout),
            nn.Conv1d(config.conv_filter_dim, config.conv_filter_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.GroupNorm(1, config.conv_filter_dim),
            nn.Dropout(config.dropout),
        )
        self.output = nn.Linear(config.conv_filter_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.output(x).squeeze(-1)


class AlignmentLearner(nn.Module):
    """Learn soft attention and extract monotonic hard durations with MAS."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.mel_projection = nn.Linear(config.n_mels, config.hidden_dim)
        self.hidden_dim = config.hidden_dim

    def forward(
        self,
        encoded: torch.Tensor,
        text_mask: torch.Tensor,
        mel_target: torch.Tensor,
        mel_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mel_hidden = self.mel_projection(mel_target.transpose(1, 2))
        scores = torch.einsum("bth,bmh->btm", encoded, mel_hidden)
        scores = scores / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(~text_mask.unsqueeze(-1), -torch.inf)
        soft_alignment = F.softmax(scores, dim=1)
        log_soft = F.log_softmax(scores, dim=1)

        hard_alignment, hard_durations = self._mas(
            log_soft.float().detach().cpu().numpy(),
            text_mask.cpu().numpy(),
            mel_mask.cpu().numpy(),
        )
        hard_alignment = torch.from_numpy(hard_alignment).to(
            device=encoded.device,
            dtype=encoded.dtype,
        )
        hard_durations = torch.from_numpy(hard_durations).to(
            device=encoded.device,
            dtype=encoded.dtype,
        )
        masked_log_soft = log_soft.masked_fill(
            ~text_mask.unsqueeze(-1),
            0.0,
        )
        kl = -(hard_alignment * masked_log_soft).sum() / mel_mask.sum()
        forward_sum = self._forward_sum(log_soft, text_mask, mel_mask)
        return {
            "soft_alignment": soft_alignment,
            "hard_alignment": hard_alignment,
            "hard_durations": hard_durations,
            "alignment_loss": kl + forward_sum,
            "alignment_kl": kl,
            "forward_sum_loss": forward_sum,
        }

    @staticmethod
    def _mas(
        log_probs: np.ndarray,
        text_mask: np.ndarray,
        mel_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        batch, max_text, max_mel = log_probs.shape
        hard = np.zeros_like(log_probs, dtype=np.float32)
        durations = np.zeros((batch, max_text), dtype=np.float32)

        for batch_index in range(batch):
            text_length = int(text_mask[batch_index].sum())
            mel_length = int(mel_mask[batch_index].sum())
            if mel_length < text_length:
                raise ValueError(
                    "MAS requires at least one mel frame per text token"
                )
            scores = np.full((text_length, mel_length), -np.inf)
            back = np.full((text_length, mel_length), -1, dtype=np.int64)
            scores[0, 0] = log_probs[batch_index, 0, 0]

            for mel_index in range(mel_length):
                for text_index in range(text_length):
                    if mel_index == 0 and text_index == 0:
                        continue
                    if text_index > mel_index:
                        continue
                    if mel_index - text_index > mel_length - text_length:
                        continue
                    candidates = []
                    if mel_index > 0:
                        candidates.append((scores[text_index, mel_index - 1], text_index))
                    if text_index > 0 and mel_index > 0:
                        candidates.append(
                            (scores[text_index - 1, mel_index - 1], text_index - 1)
                        )
                    if candidates:
                        value, previous = max(candidates)
                        scores[text_index, mel_index] = (
                            value + log_probs[batch_index, text_index, mel_index]
                        )
                        back[text_index, mel_index] = previous

            text_index = text_length - 1
            mel_index = mel_length - 1
            path = []
            while True:
                path.append((text_index, mel_index))
                if text_index == 0 and mel_index == 0:
                    break
                previous = back[text_index, mel_index]
                if previous == text_index:
                    mel_index -= 1
                else:
                    text_index -= 1
                    mel_index -= 1
            for text_index, mel_index in path:
                hard[batch_index, text_index, mel_index] = 1.0
            durations[batch_index, :text_length] = hard[
                batch_index, :text_length, :mel_length
            ].sum(axis=-1)
        return hard, durations

    @staticmethod
    def _forward_sum(
        log_probs: torch.Tensor,
        text_mask: torch.Tensor,
        mel_mask: torch.Tensor,
    ) -> torch.Tensor:
        log_probs = log_probs.float()
        batch, max_text, max_mel = log_probs.shape
        text_lengths = text_mask.sum(dim=1)
        mel_lengths = mel_mask.sum(dim=1)
        text_positions = torch.arange(max_text, device=log_probs.device)
        alpha = log_probs.new_full(
            (batch, max_text, max_mel),
            -torch.inf,
        )

        for mel_index in range(max_mel):
            if mel_index == 0:
                candidate = log_probs[:, :, 0]
            else:
                stay = alpha[:, :, mel_index - 1]
                advance = torch.cat(
                    [
                        log_probs.new_full((batch, 1), -torch.inf),
                        alpha[:, :-1, mel_index - 1],
                    ],
                    dim=1,
                )
                candidate = log_probs[:, :, mel_index] + torch.logsumexp(
                    torch.stack((stay, advance), dim=0),
                    dim=0,
                )

            valid = (
                (text_positions.unsqueeze(0) <= mel_index)
                & (text_positions.unsqueeze(0) < text_lengths.unsqueeze(1))
                & (
                    mel_index - text_positions.unsqueeze(0)
                    <= (mel_lengths - text_lengths).unsqueeze(1)
                )
            )
            alpha[:, :, mel_index] = torch.where(
                valid,
                candidate,
                alpha.new_full((), -torch.inf),
            )

        batch_indices = torch.arange(batch, device=log_probs.device)
        final = alpha[
            batch_indices,
            text_lengths - 1,
            mel_lengths - 1,
        ]
        return -final.mean()


def expand_tokens(
    hidden: torch.Tensor,
    durations: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """Repeat encoder states by integer durations and crop/pad to target length."""
    batch, _, dim = hidden.shape
    expanded = hidden.new_zeros((batch, target_length, dim))
    for index in range(batch):
        sequence = torch.repeat_interleave(
            hidden[index],
            durations[index].long(),
            dim=0,
        )
        length = min(sequence.shape[0], target_length)
        expanded[index, :length] = sequence[:length]
    return expanded


class FastSpeech2AcousticModel(nn.Module):
    """FastSpeech2-style encoder, variance adaptor, and mel decoder."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.encoder = TransformerStack(
            config,
            config.encoder_layers,
            config.max_text_length,
        )
        self.decoder = TransformerStack(
            config,
            config.decoder_layers,
            config.max_mel_length,
        )
        self.duration_predictor = VariancePredictor(config)
        self.pitch_predictor = VariancePredictor(config)
        self.pitch_embedding = nn.Linear(1, config.hidden_dim)
        self.mel_projection = nn.Linear(config.hidden_dim, config.n_mels)
        self.alignment_learner = AlignmentLearner(config)
        self.language_embedding = (
            nn.Embedding(config.num_languages, config.hidden_dim)
            if config.use_language_embedding
            else None
        )
        self.speaker_embedding = (
            nn.Embedding(config.num_speakers, config.hidden_dim)
            if config.use_speaker_embedding
            else None
        )

    def forward(
        self,
        tokens: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        mel_target: torch.Tensor | None = None,
        mel_mask: torch.Tensor | None = None,
        pitch_target: torch.Tensor | None = None,
        duration_target: torch.Tensor | None = None,
        lang_id: torch.Tensor | None = None,
        speaker_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.token_embedding(tokens)
        if self.language_embedding is not None and lang_id is not None:
            hidden = hidden + self.language_embedding(lang_id).unsqueeze(1)
        if self.speaker_embedding is not None and speaker_id is not None:
            hidden = hidden + self.speaker_embedding(speaker_id).unsqueeze(1)
        hidden = self.encoder(hidden, text_mask)

        duration_prediction = self.duration_predictor(hidden)
        alignment: dict[str, torch.Tensor] | None = None
        if mel_target is not None:
            if mel_mask is None:
                mel_mask = torch.ones(
                    (tokens.shape[0], mel_target.shape[-1]),
                    dtype=torch.bool,
                    device=tokens.device,
                )
            alignment = self.alignment_learner(
                hidden,
                text_mask,
                mel_target,
                mel_mask,
            )
        duration_for_expansion = (
            duration_target
            if duration_target is not None
            else (
                alignment["hard_durations"]
                if alignment is not None
                else duration_prediction.exp().round().clamp_min(1)
            )
        )
        if mel_target is not None:
            target_length = mel_target.shape[-1]
        else:
            target_length = int(duration_for_expansion.sum(dim=1).max().item())
        expanded = expand_tokens(hidden, duration_for_expansion, target_length)

        pitch_prediction = self.pitch_predictor(expanded)
        if pitch_target is not None:
            pitch_for_embedding = torch.log1p(pitch_target)
        else:
            pitch_for_embedding = pitch_prediction
        expanded = expanded + self.pitch_embedding(
            pitch_for_embedding.unsqueeze(-1)
        )

        if mel_mask is None:
            mel_mask = torch.ones(
                (tokens.shape[0], target_length),
                dtype=torch.bool,
                device=tokens.device,
            )
        decoded = self.decoder(expanded, mel_mask)
        mel_prediction = self.mel_projection(decoded)
        output = {
            "mel": mel_prediction,
            "duration_prediction": duration_prediction,
            "pitch_prediction": pitch_prediction,
            "durations": duration_for_expansion,
        }
        if alignment is not None:
            output.update(alignment)
        return output


class FastSpeech2Loss(nn.Module):
    """Masked mel, duration, and pitch losses."""

    def forward(
        self,
        output: dict[str, torch.Tensor],
        mel_target: torch.Tensor,
        mel_mask: torch.Tensor,
        *,
        duration_target: torch.Tensor | None = None,
        text_mask: torch.Tensor,
        pitch_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mel_prediction = output["mel"].transpose(1, 2)
        mask = mel_mask.unsqueeze(1)
        mel_loss = ((mel_prediction - mel_target) ** 2 * mask).sum() / mask.sum()

        duration_prediction = output["duration_prediction"]
        if duration_target is None:
            duration_target = output["durations"]
        duration_target_log = torch.log(duration_target.clamp_min(1))
        duration_mask = text_mask
        duration_loss = (
            (duration_prediction - duration_target_log).square() * duration_mask
        ).sum() / duration_mask.sum()

        pitch_prediction = output["pitch_prediction"]
        pitch_target_log = torch.log1p(pitch_target)
        pitch_loss = (
            (pitch_prediction - pitch_target_log).square() * mel_mask
        ).sum() / mel_mask.sum()
        total = mel_loss + duration_loss + pitch_loss
        if "alignment_loss" in output:
            total = total + output["alignment_loss"]
        return total, {
            "loss": total,
            "mel_loss": mel_loss,
            "duration_loss": duration_loss,
            "pitch_loss": pitch_loss,
            "alignment_loss": output.get("alignment_loss", torch.zeros_like(total)),
        }
