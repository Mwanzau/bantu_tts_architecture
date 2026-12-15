"""Build train/validation manifests from Tumbuka dataset metadata."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import soundfile as sf

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mazgu_tts.data.tokenizer import BantuTokenizer


AUDIO_SUFFIXES = {".wav", ".mp3", ".flac"}
MANIFEST_COLUMNS = ("audio_path", "text", "lang_id", "speaker_id", "duration")


def resolve_audio_path(raw_path: str, audio_root: Path) -> Path:
    raw = Path(raw_path.strip())
    if raw.is_absolute():
        if raw.exists():
            return raw
        candidate = audio_root / raw.relative_to("/")
        if candidate.exists():
            return candidate
        return candidate
    return audio_root / raw


def parse_text_path_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line:
        return None
    if "\t" in line:
        left, right = line.split("\t", 1)
        if Path(left).suffix.lower() in AUDIO_SUFFIXES:
            return right.strip(), left.strip()
        return left.strip(), right.strip()
    if "|" in line:
        left, right = line.split("|", 1)
        if Path(left).suffix.lower() in AUDIO_SUFFIXES:
            return right.strip(), left.strip()
        return left.strip(), right.strip()
    if " /" in line:
        text, raw_path = line.rsplit(" /", 1)
        return text.strip(), f"/{raw_path.strip()}"
    return None


def parse_metadata_file(path: Path) -> list[dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file, delimiter=delimiter))
        return [
            {
                "audio_path": row.get("audio_path", row.get("path", "")),
                "text": row.get("text", row.get("transcript", "")),
                "lang_id": row.get("lang_id", "tum"),
                "speaker_id": row.get("speaker_id", "tumbuka"),
                "duration": row.get("duration", ""),
            }
            for row in rows
        ]

    records: list[dict[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parsed = parse_text_path_line(line)
        if parsed is None:
            continue
        text, audio_path = parsed
        records.append(
            {
                "audio_path": audio_path,
                "text": text,
                "lang_id": "tum",
                "speaker_id": "tumbuka",
                "duration": "",
            }
        )
    return records


def scan_paired_files(dataset_dir: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for audio_path in sorted(dataset_dir.rglob("*")):
        if audio_path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        text_path = audio_path.with_suffix(".txt")
        if text_path.exists():
            records.append(
                {
                    "audio_path": str(audio_path),
                    "text": text_path.read_text(encoding="utf-8").strip(),
                    "lang_id": "tum",
                    "speaker_id": "tumbuka",
                    "duration": "",
                }
            )
    return records


def portable_path(path: Path, audio_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(audio_root.resolve()))
    except ValueError:
        return str(path.resolve())


def build_manifests(
    input_path: Path | None,
    dataset_dir: Path | None,
    audio_root: Path,
    out_dir: Path,
    *,
    val_ratio: float,
    seed: int,
    min_duration: float,
    max_duration: float,
) -> tuple[int, int]:
    if input_path is not None:
        if input_path.is_dir():
            records = scan_paired_files(input_path)
        else:
            records = parse_metadata_file(input_path)
    elif dataset_dir is not None:
        records = scan_paired_files(dataset_dir)
    else:
        raise ValueError("Provide --input metadata/file or --dataset-dir")

    tokenizer = BantuTokenizer()
    accepted: list[dict[str, str]] = []
    unknown_characters: set[str] = set()
    for record in records:
        text = record["text"].strip()
        audio_path = resolve_audio_path(record["audio_path"], audio_root)
        if not text or not audio_path.exists():
            continue
        try:
            info = sf.info(str(audio_path))
        except Exception as error:
            print(f"WARNING: cannot read {audio_path}: {error}", file=sys.stderr)
            continue
        duration = info.frames / info.samplerate
        if duration < min_duration or duration > max_duration:
            continue
        unknown_characters.update(tokenizer.check_coverage([text]))
        accepted.append(
            {
                "audio_path": portable_path(audio_path, audio_root),
                "text": text,
                "lang_id": record.get("lang_id") or "tum",
                "speaker_id": record.get("speaker_id") or "tumbuka",
                "duration": f"{duration:.4f}",
            }
        )

    if unknown_characters:
        print(
            "WARNING: unsupported characters would map to <unk>: "
            + " ".join(sorted(unknown_characters)),
            file=sys.stderr,
        )

    random.Random(seed).shuffle(accepted)
    val_count = max(1, int(len(accepted) * val_ratio)) if len(accepted) > 1 else 0
    val_records = accepted[:val_count]
    train_records = accepted[val_count:]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir / "train_manifest.csv", train_records)
    write_manifest(out_dir / "val_manifest.csv", val_records)
    print(
        f"Wrote {len(train_records)} train and {len(val_records)} validation records "
        f"to {out_dir}"
    )
    return len(train_records), len(val_records)


def write_manifest(path: Path, records: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS, delimiter="|")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--audio-root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-duration", type=float, default=0.5)
    parser.add_argument("--max-duration", type=float, default=15.0)
    args = parser.parse_args()
    if args.input is None and args.dataset_dir is None:
        parser.error("provide --input or --dataset-dir")
    build_manifests(
        args.input,
        args.dataset_dir,
        args.audio_root,
        args.out_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )


if __name__ == "__main__":
    main()
