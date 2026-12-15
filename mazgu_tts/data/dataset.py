"""Manifest-backed dataset and padded batching for Bantu TTS."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from mazgu_tts.config import AudioConfig
from mazgu_tts.data.audio import extract_features, load_audio
from mazgu_tts.data.tokenizer import BantuTokenizer


class BantuTTSDataset(Dataset[dict[str, Any]]):
    """Read standardized ``audio_path|text|lang_id|speaker_id|duration`` rows."""

    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: BantuTokenizer,
        audio_config: AudioConfig | None = None,
        *,
        max_duration: float = 15.0,
        lang_to_id: dict[str, int] | None = None,
        speaker_to_id: dict[str, int] | None = None,
        feature_cache_dir: str | Path | None = None,
        filter_invalid_alignment: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.audio_config = audio_config or AudioConfig()
        self.max_duration = max_duration
        self.feature_cache_dir = (
            Path(feature_cache_dir) if feature_cache_dir is not None else None
        )
        if self.feature_cache_dir is not None:
            self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        self.rows = self._read_manifest(Path(manifest_path))
        self.lang_to_id = lang_to_id or self._build_id_map("lang_id")
        self.speaker_to_id = speaker_to_id or self._build_id_map("speaker_id")
        self._precomputed_items: list[dict[str, Any]] | None = None
        if filter_invalid_alignment:
            self._filter_invalid_alignment()

    def _read_manifest(self, path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file, delimiter="|"))
        required = {"audio_path", "text", "lang_id", "speaker_id", "duration"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"Manifest {path} must contain columns {sorted(required)}")
        filtered: list[dict[str, str]] = []
        for row in rows:
            if float(row["duration"]) <= self.max_duration:
                filtered.append(row)
        return filtered

    def _build_id_map(self, key: str) -> dict[str, int]:
        values = sorted({row[key] for row in self.rows})
        return {value: index for index, value in enumerate(values)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._precomputed_items is not None:
            return self._precomputed_items[index]
        return self._load_item(self.rows[index])

    def _load_item(self, row: dict[str, str]) -> dict[str, Any]:
        cache_path = self._cache_path(row)
        if cache_path is not None and cache_path.exists():
            try:
                cached = torch.load(cache_path, weights_only=True)
                if (
                    isinstance(cached, dict)
                    and cached.get("cache_version") == 1
                    and isinstance(cached.get("item"), dict)
                ):
                    return cached["item"]
                print(
                    f"WARNING: rebuilding incompatible feature cache {cache_path}",
                    file=sys.stderr,
                )
            except (
                OSError,
                EOFError,
                RuntimeError,
                pickle.UnpicklingError,
            ) as error:
                print(
                    f"WARNING: rebuilding unreadable feature cache "
                    f"{cache_path}: {error}",
                    file=sys.stderr,
                )

        waveform = load_audio(
            row["audio_path"],
            self.audio_config,
            max_duration=self.max_duration,
        )
        mel, pitch = extract_features(waveform, self.audio_config)
        item = {
            "tokens": torch.tensor(
                self.tokenizer.encode(row["text"]),
                dtype=torch.long,
            ),
            "mel": mel,
            "pitch": pitch,
            "lang_id": torch.tensor(self.lang_to_id[row["lang_id"]]),
            "speaker_id": torch.tensor(self.speaker_to_id[row["speaker_id"]]),
            "duration": float(row["duration"]),
            "text": row["text"],
        }
        if cache_path is not None:
            temporary_path = cache_path.with_name(
                f".{cache_path.name}.{os.getpid()}.tmp"
            )
            torch.save(
                {"cache_version": 1, "item": item},
                temporary_path,
            )
            temporary_path.replace(cache_path)
        return item

    def _filter_invalid_alignment(self) -> None:
        valid_rows: list[dict[str, str]] = []
        valid_items: list[dict[str, Any]] = []
        skipped: list[tuple[str, int, int]] = []
        for row in self.rows:
            item = self._load_item(row)
            text_length = item["tokens"].numel()
            mel_length = item["mel"].shape[-1]
            if text_length <= mel_length:
                valid_rows.append(row)
                if self.feature_cache_dir is None:
                    valid_items.append(item)
            else:
                skipped.append((row["audio_path"], text_length, mel_length))

        if skipped:
            details = ", ".join(
                f"{path} ({text_length}>{mel_length})"
                for path, text_length, mel_length in skipped
            )
            print(
                f"WARNING: skipped {len(skipped)} alignment-invalid rows: {details}",
                file=sys.stderr,
            )
        if not valid_rows:
            raise ValueError("No rows have enough mel frames for text tokens")
        self.rows = valid_rows
        if self.feature_cache_dir is None:
            self._precomputed_items = valid_items

    def _cache_path(self, row: dict[str, str]) -> Path | None:
        if self.feature_cache_dir is None:
            return None
        audio_path = Path(row["audio_path"]).resolve()
        try:
            mtime_ns = audio_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        config = {
            "sample_rate": self.audio_config.sample_rate,
            "n_fft": self.audio_config.n_fft,
            "hop_length": self.audio_config.hop_length,
            "win_length": self.audio_config.win_length,
            "n_mels": self.audio_config.n_mels,
            "f_min": self.audio_config.f_min,
            "f_max": self.audio_config.f_max,
        }
        key = json.dumps(
            {
                "audio_path": str(audio_path),
                "mtime_ns": mtime_ns,
                "text": row["text"],
                "config": config,
                "tokenizer": {
                    "vocabulary": self.tokenizer.vocabulary,
                    "clusters": list(self.tokenizer.clusters),
                },
                "lang_to_id": self.lang_to_id,
                "speaker_to_id": self.speaker_to_id,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.feature_cache_dir / f"{digest}.pt"


def collate_fn(
    batch: list[dict[str, Any]],
    *,
    pad_id: int = 0,
) -> dict[str, torch.Tensor | list[str]]:
    """Pad token, mel, and pitch tensors and produce boolean masks."""
    text_lengths = torch.tensor([item["tokens"].numel() for item in batch])
    mel_lengths = torch.tensor([item["mel"].shape[-1] for item in batch])
    max_text = int(text_lengths.max())
    max_mel = int(mel_lengths.max())
    n_mels = batch[0]["mel"].shape[0]

    tokens = torch.full((len(batch), max_text), pad_id, dtype=torch.long)
    mel = torch.zeros((len(batch), n_mels, max_mel), dtype=torch.float32)
    pitch = torch.zeros((len(batch), max_mel), dtype=torch.float32)
    text_mask = torch.arange(max_text)[None, :] < text_lengths[:, None]
    mel_mask = torch.arange(max_mel)[None, :] < mel_lengths[:, None]

    for index, item in enumerate(batch):
        text_length = item["tokens"].numel()
        mel_length = item["mel"].shape[-1]
        tokens[index, :text_length] = item["tokens"]
        mel[index, :, :mel_length] = item["mel"]
        pitch[index, :mel_length] = item["pitch"]

    return {
        "tokens": tokens,
        "text_mask": text_mask,
        "text_lengths": text_lengths,
        "mel": mel,
        "mel_mask": mel_mask,
        "mel_lengths": mel_lengths,
        "pitch": pitch,
        "lang_id": torch.stack([item["lang_id"] for item in batch]),
        "speaker_id": torch.stack([item["speaker_id"] for item in batch]),
        "text": [item["text"] for item in batch],
    }
