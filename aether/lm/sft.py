"""Supervised fine-tuning: teaches the pre-trained model to hold a conversation.

Conversations are rendered with the control tokens <|system|> <|user|> <|assistant|> … <|end|>. The loss is
computed only on the assistant's tokens (and its closing <|end|>), so the model learns to *answer*, not to
imitate the user. Resumable, honours the kill switch, and saves checkpoints marked stage="sft", which AIM
recognises as a conversational model.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .model import AetherLM, ModelConfig
from .tokenizer import Tokenizer
from .train import autocast, make_optimizer


@dataclass
class SFTConfig:
    base_run: str                    # pre-training run directory (its best.pt is the starting point)
    out_dir: str
    data: str                        # conversations.jsonl
    epochs: float = 2.0
    batch_size: int = 16
    lr: float = 2e-4
    min_lr: float = 2e-5
    warmup_steps: int = 100
    weight_decay: float = 0.05
    grad_clip: float = 1.0
    val_fraction: float = 0.02
    eval_every: int = 200
    seed: int = 1234
    killswitch_file: str | None = None


def encode_conversation(tok: Tokenizer, messages: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """Token ids and labels (−100 = not trained on). Returns None if it does not fit in the context."""
    sp = tok.special
    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        head = [sp[f"<|{m['role']}|>"]]
        body = tok.encode(m["content"])  # text never produces control tokens
        seg = head + body + [sp["<|end|>"]]
        ids += seg
        labels += ([-100] + body + [sp["<|end|>"]]) if m["role"] == "assistant" else [-100] * len(seg)
    if len(ids) > max_len + 1 or all(l == -100 for l in labels):
        return None
    return ids, labels


def load_examples(tok: Tokenizer, path: Path, max_len: int) -> list[tuple[list[int], list[int]]]:
    out, skipped = [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            enc = encode_conversation(tok, json.loads(line)["messages"], max_len)
            if enc is None:
                skipped += 1
            else:
                out.append(enc)
    return out


def make_batch(examples, pad_id: int, device: str):
    T = max(len(ids) for ids, _ in examples) - 1
    x = torch.full((len(examples), T), pad_id, dtype=torch.long)
    y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(examples):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(labels[1:])
    return x.to(device), y.to(device)


def batches(examples, batch_size: int, rng: random.Random):
    """Group examples of similar length (less padding = faster), in random order."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + rng.random() * 8)
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(groups)
    for g in groups:
        yield [examples[i] for i in g]


@torch.no_grad()
def evaluate(model, val, batch_size, pad_id, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(val), batch_size):
        x, y = make_batch(val[i:i + batch_size], pad_id, device)
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        total += loss.item()
        count += int((y != -100).sum())
    model.train()
    return total / max(1, count)


def train_sft(c: SFTConfig, log=print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base, out = Path(c.base_run), Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "tokenizer.json").exists():
        shutil.copy(base / "tokenizer.json", out / "tokenizer.json")
    tok = Tokenizer.load(out / "tokenizer.json")

    resume = out / "latest.pt"
    src = resume if resume.exists() else base / "best.pt"
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = AetherLM(mcfg).to(device)
    model.load_state_dict(ckpt["model"])

    rng = random.Random(c.seed)
    examples = load_examples(tok, Path(c.data), mcfg.max_seq_len)
    rng.shuffle(examples)
    n_val = max(50, int(len(examples) * c.val_fraction))
    val, train = examples[:n_val], examples[n_val:]
    steps_per_epoch = math.ceil(len(train) / c.batch_size)
    max_steps = int(steps_per_epoch * c.epochs)

    opt = make_optimizer(model, type("C", (), {"lr": c.lr, "weight_decay": c.weight_decay, "beta2": 0.95})())
    step, best_val = 0, float("inf")
    if src == resume:
        opt.load_state_dict(ckpt["optim"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        log(f"wznowiono SFT od kroku {step}")
    pad = tok.special["<|pad|>"]
    log(f"SFT: {len(train)} rozmów treningowych, {len(val)} walidacyjnych, {max_steps} kroków "
        f"({c.epochs} epoki), start z {src}")

    def lr_at(s):
        if s < c.warmup_steps:
            return c.lr * (s + 1) / c.warmup_steps
        p = min(1.0, (s - c.warmup_steps) / max(1, max_steps - c.warmup_steps))
        return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * p))

    def save(path, full=True):
        obj = {"model": model.state_dict(), "model_config": mcfg.to_dict(), "step": step, "stage": "sft",
               "val_loss": best_val, "best_val": best_val, "sft_config": asdict(c)}
        if full:
            obj["optim"] = opt.state_dict()
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    metrics = (out / "metrics.jsonl").open("a", encoding="utf-8")
    stop_reason, t0 = None, time.time()
    model.train()
    try:
        while step < max_steps and not stop_reason:
            for batch in batches(train, c.batch_size, rng):
                if step >= max_steps:
                    break
                if c.killswitch_file and Path(c.killswitch_file).exists():
                    stop_reason = "kill switch"
                    break
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                x, y = make_batch(batch, pad, device)
                with autocast(device):
                    _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip)
                opt.step()
                step += 1
                if step % 20 == 0:
                    metrics.write(json.dumps({"step": step, "loss": loss.item(), "lr": lr_at(step),
                                              "tokens_seen": 0, "time": time.time()}) + "\n")
                    metrics.flush()
                if step % 100 == 0:
                    log(f"SFT krok {step}/{max_steps}  loss {loss.item():.3f}  {time.time() - t0:.0f}s")
                if step % c.eval_every == 0 or step == max_steps:
                    v = evaluate(model, val, c.batch_size, pad, device)
                    metrics.write(json.dumps({"step": step, "val_loss": v, "time": time.time()}) + "\n")
                    metrics.flush()
                    if v < best_val:
                        best_val = v
                        save(out / "best.pt", full=False)
                    save(resume)
                    log(f"  walidacja SFT: loss {v:.3f}{'  ← najlepszy' if v <= best_val else ''}")
    finally:
        save(resume)
        metrics.close()
    result = {"steps": step, "best_val_loss": best_val, "stopped": stop_reason or "completed"}
    from .export import export_aew  # weights for the Rust engine, so the Rust AIM never needs Python
    export_aew(out)
    log(f"koniec SFT: {result}")
    return result
