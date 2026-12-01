"""Fast inference through AETHER's Rust engine. Does not import torch, so it starts almost instantly."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

# Decoding one token is many small parallel matrix-vector products; hyper-threads only add overhead.
# Measured on the i7-8750H: 6 threads 568 tok/s, 12 threads 410 tok/s. Must be set before rayon starts.
os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))

import aether_native  # noqa: E402

from .tokenizer import Tokenizer


def read_aew_meta(path: Path) -> dict:
    with path.open("rb") as f:
        if f.read(4) != b"AEW1":
            raise ValueError(f"{path} is not an AETHER weights file")
        (n,) = struct.unpack("<I", f.read(4))
        header = json.loads(f.read(n))
    return {"config": header["config"], **header.get("meta", {})}


def needs_export(run: Path) -> bool:
    aew = run / "model.aew"
    ckpts = [p for p in (run / "best.pt", run / "latest.pt") if p.exists()]
    newest = max((p.stat().st_mtime for p in ckpts if p.name == "best.pt"), default=None) \
        or max((p.stat().st_mtime for p in ckpts), default=0)
    return not aew.exists() or aew.stat().st_mtime < newest


class FastLM:
    def __init__(self, run_dir: str | Path, quantize: bool = True, seed: int | None = None):
        run = Path(run_dir)
        self.tokenizer = Tokenizer.load(run / "tokenizer.json")
        meta = read_aew_meta(run / "model.aew")
        self.config = meta["config"]
        self.step, self.val_loss = meta.get("step"), meta.get("val_loss")
        self.n_params = meta.get("n_params", 0)
        self.is_chat_model = meta.get("stage") == "sft"
        self.checkpoint = meta.get("source", "?")
        self.device = "CPU, silnik Rust" + (" int8" if quantize else " f32")
        self.engine = aether_native.Engine(str(run / "model.aew"), quantize, seed)

    @property
    def max_seq_len(self) -> int:
        return self.engine.max_seq_len

    def prime(self, prompt_ids: list[int]) -> list[int]:
        """Process a prompt and snapshot the state, so several continuations can branch from it."""
        ctx = prompt_ids[-(self.max_seq_len - 1):] or [self.tokenizer.eos_id]
        self.engine.reset()
        self.engine.feed(ctx)
        self.engine.snapshot()
        return ctx

    def continue_from_prime(self, ctx: list[int], max_new_tokens: int, temperature: float, top_k: int, top_p: float,
                            stop_ids: set[int], repeat_penalty: float = 1.0):
        """Restore the primed state and yield (token, log-probability) pairs."""
        self.engine.restore()
        ctx = list(ctx)
        max_len = self.max_seq_len
        for _ in range(max_new_tokens):
            if self.engine.pos >= max_len:
                # context full: keep the most recent half and rebuild
                ctx = ctx[-(max_len // 2):]
                self.engine.reset()
                self.engine.feed(ctx)
            t, lp = self.engine.next(temperature, top_k, top_p, repeat_penalty)
            if t in stop_ids:
                return
            ctx.append(t)
            yield t, lp

    def _tokens(self, prompt_ids: list[int], max_new_tokens: int, temperature: float, top_k: int, top_p: float,
                stop_ids: set[int]):
        ctx = self.prime(prompt_ids)
        for t, _ in self.continue_from_prime(ctx, max_new_tokens, temperature, top_k, top_p, stop_ids):
            yield t

    def text_stream(self, token_ids):
        return self._text(token_ids)

    def _text(self, token_ids):
        ids: list[int] = []
        shown = 0
        for t in token_ids:
            ids.append(t)
            text = self.tokenizer.decode(ids)
            if text.endswith("�"):
                continue
            yield text[shown:]
            shown = len(text)
        text = self.tokenizer.decode(ids)
        if len(text) > shown:
            yield text[shown:]

    def stream_complete(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8,
                        top_k: int = 50, top_p: float = 0.95):
        return self._text(self._tokens(self.tokenizer.encode(prompt), max_new_tokens, temperature, top_k, top_p,
                                       {self.tokenizer.eos_id}))

    def stream_chat(self, messages: list[dict[str, str]], max_new_tokens: int = 300, temperature: float = 0.7,
                    top_k: int = 50, top_p: float = 0.95):
        sp = self.tokenizer.special
        ids: list[int] = []
        for m in messages:
            ids += [sp[f"<|{m['role']}|>"], *self.tokenizer.encode(m["content"]), sp["<|end|>"]]
        ids.append(sp["<|assistant|>"])
        return self._text(self._tokens(ids, max_new_tokens, temperature, top_k, top_p,
                                       {sp["<|end|>"], self.tokenizer.eos_id}))

    def complete(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8) -> str:
        return "".join(self.stream_complete(prompt, max_new_tokens, temperature))
