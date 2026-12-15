"""Greedy grapheme tokenizer for transparent Bantu orthographies."""

from __future__ import annotations

import json
import string
from pathlib import Path


SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
BANTU_CLUSTERS = (
    "ng'",
    "nth",
    "mb",
    "nd",
    "ng",
    "ny",
    "kh",
    "ph",
    "th",
    "ch",
    "sh",
    "ts",
    "dz",
    "kw",
    "gw",
    "mw",
    "bw",
    "fw",
    "vw",
    "zw",
)
PUNCTUATION = string.punctuation.replace("_", "")


class BantuTokenizer:
    """Tokenize text by matching known multi-character clusters first."""

    def __init__(
        self,
        clusters: tuple[str, ...] = BANTU_CLUSTERS,
        vocabulary: list[str] | None = None,
    ) -> None:
        self.clusters = tuple(sorted(set(clusters), key=lambda item: (-len(item), item)))
        default_tokens = [
            *SPECIAL_TOKENS,
            *self.clusters,
            *string.ascii_lowercase,
            "ŵ",
            *PUNCTUATION,
            " ",
        ]
        self.vocabulary = list(
            dict.fromkeys(default_tokens if vocabulary is None else vocabulary)
        )
        for token in SPECIAL_TOKENS:
            if token not in self.vocabulary:
                raise ValueError(f"Vocabulary is missing required token {token!r}")
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError("Vocabulary tokens must be unique")
        self.token_to_id = {token: index for index, token in enumerate(self.vocabulary)}
        self.id_to_token = dict(enumerate(self.vocabulary))
        self._matchable = set(self.vocabulary) - set(SPECIAL_TOKENS)
        self._clusters = tuple(
            cluster for cluster in self.clusters if cluster in self._matchable
        )

    @staticmethod
    def normalize(text: str) -> str:
        """Lowercase and clean whitespace; unsupported characters become spaces."""
        text = (
            text.lower()
            .replace("’", "'")
            .replace("‘", "'")
            .replace("“", '"')
            .replace("”", '"')
        )
        cleaned: list[str] = []
        for character in text:
            if character.isspace():
                cleaned.append(" ")
            elif (
                character in string.ascii_lowercase
                or character == "ŵ"
                or character in PUNCTUATION
            ):
                cleaned.append(character)
            else:
                cleaned.append(" ")
        return " ".join("".join(cleaned).split())

    def check_coverage(self, texts: list[str]) -> set[str]:
        """Return unsupported characters that would map to ``<unk>``."""
        unknown: set[str] = set()
        for text in texts:
            normalized = (
                text.lower()
                .replace("Ŵ", "ŵ")
                .replace("’", "'")
                .replace("‘", "'")
                .replace("“", '"')
                .replace("”", '"')
            )
            for character in normalized:
                if character.isspace():
                    continue
                if character not in self._matchable:
                    unknown.add(character)
        return unknown

    def tokenize(self, text: str) -> list[str]:
        """Return grapheme tokens using greedy longest-cluster matching."""
        normalized = self.normalize(text)
        tokens: list[str] = []
        index = 0
        while index < len(normalized):
            character = normalized[index]
            if character == " ":
                tokens.append(" ")
                index += 1
                continue

            match = next(
                (
                    cluster
                    for cluster in self._clusters
                    if normalized.startswith(cluster, index)
                ),
                None,
            )
            if match is not None:
                tokens.append(match)
                index += len(match)
            else:
                tokens.append(
                    character if character in self._matchable else "<unk>"
                )
                index += 1
        return tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Convert text to token IDs, optionally adding beginning/end markers."""
        tokens = self.tokenize(text)
        token_ids = [
            self.token_to_id.get(token, self.token_to_id["<unk>"])
            for token in tokens
        ]
        if add_special_tokens:
            token_ids = [
                self.token_to_id["<bos>"],
                *token_ids,
                self.token_to_id["<eos>"],
            ]
        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Join token IDs into normalized text."""
        special = set(SPECIAL_TOKENS)
        tokens = [self.id_to_token.get(index, "<unk>") for index in token_ids]
        if skip_special_tokens:
            tokens = [token for token in tokens if token not in special]
        text = ""
        for token in tokens:
            if token in PUNCTUATION and token != "'":
                text = text.rstrip() + token + " "
            else:
                text += token
        return " ".join(text.split())

    def save(self, path: str | Path) -> None:
        """Save tokenizer vocabulary and cluster inventory as JSON."""
        data = {"vocabulary": self.vocabulary, "clusters": list(self.clusters)}
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> BantuTokenizer:
        """Load a tokenizer previously written by :meth:`save`."""
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        return cls(
            clusters=tuple(data["clusters"]),
            vocabulary=list(data["vocabulary"]),
        )
