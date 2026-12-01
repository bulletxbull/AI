"""AETHER's own byte-level BPE tokenizer. The algorithm lives in Rust (native/src/bpe.rs, pretok.rs);
this module adds special tokens and the file format.

Byte-level: any string (any language, emoji, code) round-trips losslessly, there is no "unknown token".

Special tokens (<|eos|>, <|user|>, …) are only produced when the caller passes `allow_special=True`.
Text from users or the internet is always encoded with specials disabled, so a web page containing the
literal string "<|system|>" cannot inject a control token into the model's input.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import aether_native

# Order is part of the file format: ids are assigned in this order after the merges.
# <|think|>…<|/think|> wraps visible reasoning, <|tool|>/<|result|> wrap tool calls and their outputs
# (used by fine-tuning stages); the reserved slots allow new control tokens without retraining from scratch.
SPECIAL_TOKENS = ("<|bos|>", "<|eos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
                  "<|think|>", "<|/think|>", "<|tool|>", "<|result|>",
                  *(f"<|reserved_{i}|>" for i in range(5)))


def train_bpe(corpus_files: list[str | Path], vocab_size: int, max_bytes: int | None = None,
              min_word_freq: int = 2, progress: bool = False) -> list[tuple[int, int]]:
    n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
    if n_merges <= 0:
        raise ValueError("vocab_size too small")
    return aether_native.train_bpe([str(p) for p in corpus_files], n_merges, max_bytes, min_word_freq, progress)


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [tuple(m) for m in merges]
        self._bpe = aether_native.NativeBpe(self.merges)
        base = self._bpe.base_vocab_size()
        self.special = {tok: base + i for i, tok in enumerate(SPECIAL_TOKENS)}
        self.special_by_id = {i: t for t, i in self.special.items()}
        self._special_re = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")

    @property
    def vocab_size(self) -> int:
        return self._bpe.base_vocab_size() + len(self.special)

    @property
    def eos_id(self) -> int:
        return self.special["<|eos|>"]

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        if not allow_special:
            return self._bpe.encode(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if part in self.special:
                out.append(self.special[part])
            elif part:
                out.extend(self._bpe.encode(part))
        return out

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._bpe.encode_batch(texts)

    def decode(self, ids, include_special: bool = False) -> str:
        ids = list(ids)
        if not include_special:
            return self._bpe.decode_bytes(ids).decode("utf-8", errors="replace")
        parts, run = [], []
        for i in ids:
            if i in self.special_by_id:
                parts.append(self._bpe.decode_bytes(run))
                parts.append(self.special_by_id[i].encode())
                run = []
            else:
                run.append(i)
        parts.append(self._bpe.decode_bytes(run))
        return b"".join(parts).decode("utf-8", errors="replace")

    def encode_corpus_to_bin(self, corpus_files: list[str | Path], out_dir: str | Path,
                             val_fraction: float = 0.005) -> dict:
        docs, train, val = self._bpe.encode_jsonl_to_bin([str(p) for p in corpus_files], Path(out_dir),
                                                         val_fraction, self.eos_id)
        return {"documents": docs, "train_tokens": train, "val_tokens": val}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"type": "aether-bpe", "version": 1, "merges": self.merges,
                                 "special_tokens": list(SPECIAL_TOKENS)}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if tuple(data["special_tokens"]) != SPECIAL_TOKENS:
            raise ValueError("tokenizer special tokens do not match this version of AETHER")
        return cls([tuple(m) for m in data["merges"]])
