"""Running a trained AETHER model: text completion, chat formatting, embeddings."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .model import AetherLM, ModelConfig
from .tokenizer import Tokenizer


class LocalLM:
    def __init__(self, run_dir: str | Path, checkpoint: str | None = "best.pt", device: str | None = None):
        run = Path(run_dir)
        if checkpoint is None:  # best available: best.pt, else the latest training state
            checkpoint = "best.pt" if (run / "best.pt").exists() else "latest.pt"
        self.checkpoint = checkpoint
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = Tokenizer.load(run / "tokenizer.json")
        # weights_only=True: never unpickle arbitrary objects from a checkpoint file
        ckpt = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
        self.config = ModelConfig(**ckpt["model_config"])
        self.model = AetherLM(self.config)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        self.step = ckpt.get("step")
        self.val_loss = ckpt.get("val_loss", ckpt.get("best_val"))
        # Set by supervised fine-tuning on dialogues (phase 4). Before that the model only continues text.
        self.is_chat_model = ckpt.get("stage") == "sft"

    def _text_stream(self, token_ids):
        """Turn a stream of token ids into text pieces without splitting multi-byte UTF-8 characters."""
        ids: list[int] = []
        shown = 0
        for t in token_ids:
            ids.append(t)
            text = self.tokenizer.decode(ids)
            if text.endswith("\ufffd"):
                continue  # incomplete character, wait for the next token
            yield text[shown:]
            shown = len(text)
        text = self.tokenizer.decode(ids)
        if len(text) > shown:
            yield text[shown:]

    def stream_complete(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8,
                        top_k: int | None = 50, top_p: float | None = 0.95):
        return self._text_stream(self.model.generate_stream(
            self.tokenizer.encode(prompt), max_new_tokens, temperature, top_k, top_p,
            stop_ids={self.tokenizer.eos_id}))

    def stream_chat(self, messages: list[dict[str, str]], max_new_tokens: int = 300, temperature: float = 0.7):
        sp = self.tokenizer.special
        return self._text_stream(self.model.generate_stream(
            self.format_chat(messages), max_new_tokens, temperature,
            stop_ids={sp["<|end|>"], self.tokenizer.eos_id}))

    def complete(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.8, top_k: int | None = 50,
                 top_p: float | None = 0.95, seed: int | None = None) -> str:
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        ids = self.model.generate(self.tokenizer.encode(prompt), max_new_tokens, temperature, top_k, top_p,
                                  stop_ids={self.tokenizer.eos_id}, generator=gen)
        return self.tokenizer.decode(ids)

    def format_chat(self, messages: list[dict[str, str]]) -> list[int]:
        """Message text is encoded with special tokens disabled; only the frame uses control tokens."""
        sp = self.tokenizer.special
        ids: list[int] = []
        for m in messages:
            ids.append(sp[f"<|{m['role']}|>"])
            ids.extend(self.tokenizer.encode(m["content"]))
            ids.append(sp["<|end|>"])
        ids.append(sp["<|assistant|>"])
        return ids

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 300, temperature: float = 0.7,
             **kw: Any) -> str:
        sp = self.tokenizer.special
        ids = self.model.generate(self.format_chat(messages), max_new_tokens, temperature,
                                  stop_ids={sp["<|end|>"], self.tokenizer.eos_id})
        return self.tokenizer.decode(ids)

    @torch.no_grad()
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Mean-pooled final hidden states. Quality depends entirely on how well the model is trained."""
        out = []
        for t in texts:
            ids = self.tokenizer.encode(t)[: self.config.max_seq_len] or [self.tokenizer.eos_id]
            h = self.model.hidden(torch.tensor([ids], device=self.device))[0].mean(0)
            out.append(torch.nn.functional.normalize(h, dim=0).tolist())
        return out
