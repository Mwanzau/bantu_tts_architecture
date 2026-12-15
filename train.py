"""Train the MAS-based Tumbuka acoustic model."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mazgu_tts.config import AudioConfig, ModelConfig
from mazgu_tts.data.dataset import BantuTTSDataset, collate_fn
from mazgu_tts.data.tokenizer import BantuTokenizer
from mazgu_tts.models.acoustic import FastSpeech2AcousticModel, FastSpeech2Loss
from mazgu_tts.models.vocoder import HiFiGANVocoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--val_manifest", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--save_every_steps", type=int, default=100)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--feature_cache_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_vocoder_validation", action="store_true")
    parser.add_argument("--validation_every", type=int, default=5)
    parser.add_argument(
        "--validation_text",
        default="Muli bwanji, iyi ni nyengo ya Tumbuka.",
    )
    parser.add_argument("--vocoder_checkpoint", type=Path)
    parser.add_argument("--use_language_embedding", action="store_true")
    parser.add_argument("--use_speaker_embedding", action="store_true")
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def build_tokenizer(checkpoint: dict[str, Any] | None) -> BantuTokenizer:
    if checkpoint is None:
        return BantuTokenizer()
    data = checkpoint["tokenizer"]
    return BantuTokenizer(
        clusters=tuple(data["clusters"]),
        vocabulary=list(data["vocabulary"]),
    )


def build_model_config(
    tokenizer: BantuTokenizer,
    train_dataset: BantuTTSDataset,
    args: argparse.Namespace,
    checkpoint: dict[str, Any] | None,
) -> ModelConfig:
    if checkpoint is not None:
        return ModelConfig(**checkpoint["model_config"])
    return ModelConfig(
        vocab_size=len(tokenizer.vocabulary),
        n_mels=AudioConfig().n_mels,
        num_languages=max(len(train_dataset.lang_to_id), 1),
        num_speakers=max(len(train_dataset.speaker_to_id), 1),
        use_language_embedding=args.use_language_embedding,
        use_speaker_embedding=args.use_speaker_embedding,
    )


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    result = dict(batch)
    for key in (
        "tokens",
        "text_mask",
        "mel",
        "mel_mask",
        "pitch",
        "lang_id",
        "speaker_id",
    ):
        result[key] = result[key].to(device)
    return result


def validate(
    model: FastSpeech2AcousticModel,
    loader: DataLoader,
    criterion: FastSpeech2Loss,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            with torch.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                output = model(
                    batch["tokens"],
                    batch["text_mask"],
                    mel_target=batch["mel"],
                    mel_mask=batch["mel_mask"],
                    pitch_target=batch["pitch"],
                    lang_id=batch["lang_id"],
                    speaker_id=batch["speaker_id"],
                )
                loss, _ = criterion(
                    output,
                    batch["mel"],
                    batch["mel_mask"],
                    text_mask=batch["text_mask"],
                    pitch_target=batch["pitch"],
                )
            total += float(loss)
            count += 1
    model.train()
    return total / max(count, 1)


def save_checkpoint(
    path: Path,
    model: FastSpeech2AcousticModel,
    optimizer: torch.optim.Optimizer,
    tokenizer: BantuTokenizer,
    model_config: ModelConfig,
    train_dataset: BantuTTSDataset,
    epoch: int,
    step: int,
    best_val_loss: float,
    scaler: Any,
    epoch_rng_state: torch.Tensor,
    next_epoch_rng_state: torch.Tensor,
    batch_index: int,
    epoch_complete: bool,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_val_loss": best_val_loss,
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": get_rng_state(),
            "epoch_rng_state": epoch_rng_state,
            "next_epoch_rng_state": next_epoch_rng_state,
            "batch_index": batch_index,
            "epoch_complete": epoch_complete,
            "model_config": asdict(model_config),
            "tokenizer": {
                "vocabulary": tokenizer.vocabulary,
                "clusters": list(tokenizer.clusters),
            },
            "lang_to_id": train_dataset.lang_to_id,
            "speaker_to_id": train_dataset.speaker_to_id,
        },
        path,
    )


def synthesize_validation(
    model: FastSpeech2AcousticModel,
    tokenizer: BantuTokenizer,
    text: str,
    lang_id: int,
    speaker_id: int,
    output_path: Path,
    device: torch.device,
    vocoder_checkpoint: Path | None,
) -> None:
    model.eval()
    tokens = torch.tensor([tokenizer.encode(text)], dtype=torch.long, device=device)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    lang = torch.tensor([lang_id], dtype=torch.long, device=device)
    speaker = torch.tensor([speaker_id], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model(
            tokens,
            mask,
            lang_id=lang,
            speaker_id=speaker,
        )
    vocoder = HiFiGANVocoder(
        device=device,
        checkpoint_path=vocoder_checkpoint,
    )
    vocoder.save_wav(output_path, output["mel"].transpose(1, 2))
    model.train()


def main() -> None:
    args = parse_args()
    if args.grad_accum_steps < 1:
        raise ValueError("--grad_accum_steps must be at least 1")
    if args.save_every_steps < 0:
        raise ValueError("--save_every_steps cannot be negative")
    set_seed(args.seed)
    device = select_device(args.device)
    amp_enabled = args.amp and device.type == "cuda"
    if args.amp and not amp_enabled:
        print("WARNING: AMP is only enabled for CUDA; using CPU precision.")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = load_checkpoint(args.resume, device) if args.resume else None
    tokenizer = build_tokenizer(checkpoint)

    train_dataset = BantuTTSDataset(
        args.manifest,
        tokenizer,
        lang_to_id=checkpoint.get("lang_to_id") if checkpoint else None,
        speaker_to_id=checkpoint.get("speaker_to_id") if checkpoint else None,
        feature_cache_dir=args.feature_cache_dir,
    )
    val_dataset = BantuTTSDataset(
        args.val_manifest,
        tokenizer,
        lang_to_id=train_dataset.lang_to_id,
        speaker_to_id=train_dataset.speaker_to_id,
        feature_cache_dir=args.feature_cache_dir,
    )
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    model_config = build_model_config(tokenizer, train_dataset, args, checkpoint)
    model = FastSpeech2AcousticModel(model_config).to(device)
    criterion = FastSpeech2Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 0
    step = 0
    best_val_loss = float("inf")
    start_batch = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        step = checkpoint["step"]
        best_val_loss = checkpoint["best_val_loss"]
        scaler_state = checkpoint.get("scaler_state_dict")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)
        rng_state = checkpoint.get("rng_state")
        if rng_state is not None:
            restore_rng_state(rng_state)
        if checkpoint.get("epoch_complete", True):
            start_epoch = checkpoint["epoch"] + 1
            next_epoch_state = checkpoint.get("next_epoch_rng_state")
            if next_epoch_state is not None:
                train_generator.set_state(next_epoch_state.cpu())
        else:
            start_epoch = checkpoint["epoch"]
            start_batch = checkpoint.get("batch_index", -1) + 1
            epoch_state = checkpoint.get("epoch_rng_state")
            if epoch_state is not None:
                train_generator.set_state(epoch_state.cpu())

    for epoch in range(start_epoch, args.epochs):
        epoch_rng_state = train_generator.get_state()
        model.train()
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}")
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(train_loader)
        for batch_index, batch in enumerate(progress):
            if epoch == start_epoch and batch_index < start_batch:
                continue
            batch = to_device(batch, device)
            with torch.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                output = model(
                    batch["tokens"],
                    batch["text_mask"],
                    mel_target=batch["mel"],
                    mel_mask=batch["mel_mask"],
                    pitch_target=batch["pitch"],
                    lang_id=batch["lang_id"],
                    speaker_id=batch["speaker_id"],
                )
                loss, _ = criterion(
                    output,
                    batch["mel"],
                    batch["mel_mask"],
                    text_mask=batch["text_mask"],
                    pitch_target=batch["pitch"],
                )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch + 1}, "
                    f"batch {batch_index + 1}"
                )
            group_start = (
                batch_index // args.grad_accum_steps
            ) * args.grad_accum_steps
            accumulation_group_size = min(
                args.grad_accum_steps,
                num_batches - group_start,
            )
            scaler.scale(loss / accumulation_group_size).backward()
            should_step = (
                (batch_index + 1) % args.grad_accum_steps == 0
                or batch_index + 1 == num_batches
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if (
                    args.save_every_steps > 0
                    and step % args.save_every_steps == 0
                ):
                    save_checkpoint(
                        args.save_dir / "latest.pt",
                        model,
                        optimizer,
                        tokenizer,
                        model_config,
                        train_dataset,
                        epoch,
                        step,
                        best_val_loss,
                        scaler,
                        epoch_rng_state,
                        train_generator.get_state(),
                        batch_index,
                        False,
                    )
            progress.set_postfix(loss=float(loss.detach()))

        next_epoch_rng_state = train_generator.get_state()
        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
            amp_enabled,
        )
        print(f"epoch={epoch + 1} validation_loss={val_loss:.6f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                args.save_dir / "best.pt",
                model,
                optimizer,
                tokenizer,
                model_config,
                train_dataset,
                epoch,
                step,
                best_val_loss,
                scaler,
                epoch_rng_state,
                next_epoch_rng_state,
                num_batches - 1,
                True,
            )
        save_checkpoint(
            args.save_dir / "latest.pt",
            model,
            optimizer,
            tokenizer,
            model_config,
            train_dataset,
            epoch,
            step,
            best_val_loss,
            scaler,
            epoch_rng_state,
            next_epoch_rng_state,
            num_batches - 1,
            True,
        )
        if (
            not args.skip_vocoder_validation
            and (epoch + 1) % args.validation_every == 0
        ):
            synthesize_validation(
                model,
                tokenizer,
                args.validation_text,
                train_dataset.lang_to_id.get("tum", 0),
                train_dataset.speaker_to_id.get("tumbuka", 0),
                args.save_dir / f"sample_epoch_{epoch + 1}.wav",
                device,
                args.vocoder_checkpoint,
            )


if __name__ == "__main__":
    main()
