"""Pre-training loop for AETHER's own language model.

fp32 throughout: the GPU in this machine (Pascal, sm_61) has no bf16 and very slow fp16.
Resumable, honours the AETHER kill switch (saves and stops), logs metrics to metrics.jsonl,
keeps latest.pt (full state) and best.pt (best validation loss).
"""
from __future__ import annotations

import json
import contextlib
import math
import shutil
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .model import PRESETS, AetherLM, ModelConfig
from .tokenizer import Tokenizer


@dataclass
class TrainConfig:
    dataset: str
    out_dir: str
    tokenizer: str
    preset: str = "s"
    batch_size: int = 16
    grad_accum: int = 4
    seq_len: int | None = None          # default: model max_seq_len
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 300
    max_steps: int = 10_000
    weight_decay: float = 0.1
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 40
    sample_every: int = 1000
    max_hours: float | None = None
    seed: int = 1337
    killswitch_file: str | None = None
    sample_prompt: str = "Polska jest"
    compile: bool = False               # torch.compile the model (faster on a long run, ~1 min warm-up)


class TokenData:
    def __init__(self, path: Path):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def batch(self, B: int, T: int, rng: np.random.Generator, device: str):
        ix = rng.integers(0, len(self.data) - T - 1, B)
        x = torch.from_numpy(np.stack([self.data[i:i + T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([self.data[i + 1:i + T + 1] for i in ix]).astype(np.int64))
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def lr_at(step: int, c: TrainConfig) -> float:
    if step < c.warmup_steps:
        return c.lr * (step + 1) / c.warmup_steps
    progress = min(1.0, (step - c.warmup_steps) / max(1, c.max_steps - c.warmup_steps))
    return c.min_lr + 0.5 * (c.lr - c.min_lr) * (1 + math.cos(math.pi * progress))


def autocast(device: str):
    """bf16 mixed precision where the GPU supports it (Ampere and newer); fp32 otherwise (e.g. Pascal)."""
    use = device == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use) if device == "cuda" else contextlib.nullcontext()


def make_optimizer(model: AetherLM, c: TrainConfig) -> torch.optim.Optimizer:
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": c.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=c.lr, betas=(0.9, c.beta2), eps=1e-8,
                             fused=next(model.parameters()).is_cuda)


@torch.no_grad()
def evaluate(model: AetherLM, data: TokenData, c: TrainConfig, T: int, device: str) -> float:
    model.eval()
    rng = np.random.default_rng(0)  # same batches every time, so values are comparable
    with autocast(device):
        losses = [model(*data.batch(c.batch_size, T, rng, device))[1].item() for _ in range(c.eval_batches)]
    model.train()
    return float(np.mean(losses))


def _save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(c: TrainConfig, log=print) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(c.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_copy = out / "tokenizer.json"
    if not tok_copy.exists():
        shutil.copy(c.tokenizer, tok_copy)   # the run owns the tokenizer it was trained with
    tok = Tokenizer.load(tok_copy)

    ds = Path(c.dataset)
    train_data, val_data = TokenData(ds / "train.bin"), TokenData(ds / "val.bin")
    resume = out / "latest.pt"
    if resume.exists():
        ckpt = torch.load(resume, map_location="cpu", weights_only=True)
        mcfg = ModelConfig(**ckpt["model_config"])
    else:
        ckpt = None
        mcfg = ModelConfig(vocab_size=tok.vocab_size, **PRESETS[c.preset])
    T = c.seq_len or mcfg.max_seq_len

    torch.manual_seed(c.seed)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = AetherLM(mcfg).to(device)
    opt = make_optimizer(model, c)
    step, tokens_seen, best_val, elapsed_before = 0, 0, float("inf"), 0.0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optim"])
        step, tokens_seen, best_val = ckpt["step"], ckpt["tokens_seen"], ckpt["best_val"]
        elapsed_before = ckpt.get("elapsed", 0.0)
        log(f"wznowiono od kroku {step}")
    fwd = torch.compile(model) if c.compile and device == "cuda" else model
    rng = np.random.default_rng(c.seed + step)

    n_params = model.num_params()
    tokens_per_step = c.batch_size * c.grad_accum * T
    log(f"model: {n_params / 1e6:.1f}M parametrów ({model.num_params(False) / 1e6:.1f}M bez embeddingów), "
        f"urządzenie: {device}, dane: {len(train_data) / 1e6:.0f}M tokenów treningowych, "
        f"{len(val_data) / 1e6:.1f}M walidacyjnych, {tokens_per_step} tokenów/krok")

    stop_reason = None

    def on_signal(signum, _frame):
        nonlocal stop_reason
        stop_reason = f"signal {signum}"
    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}

    def checkpoint(path: Path):
        _save(path, {"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                     "tokens_seen": tokens_seen, "best_val": best_val, "model_config": mcfg.to_dict(),
                     "train_config": asdict(c), "elapsed": elapsed_before + time.time() - t_start})

    metrics = (out / "metrics.jsonl").open("a", encoding="utf-8")
    t_start = t_last = time.time()
    tokens_last = tokens_seen
    model.train()
    try:
        while step < c.max_steps:
            if c.killswitch_file and Path(c.killswitch_file).exists():
                stop_reason = "kill switch"
            if c.max_hours and (elapsed_before + time.time() - t_start) / 3600 >= c.max_hours:
                stop_reason = "time budget"
            if stop_reason:
                break

            lr = lr_at(step, c)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(c.grad_accum):
                x, y = train_data.batch(c.batch_size, T, rng, device)
                with autocast(device):
                    _, loss = fwd(x, y)
                (loss / c.grad_accum).backward()
                loss_sum += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c.grad_clip).item()
            opt.step()
            step += 1
            tokens_seen += tokens_per_step

            if step % 10 == 0 or step == 1:
                now = time.time()
                tps = (tokens_seen - tokens_last) / (now - t_last)
                t_last, tokens_last = now, tokens_seen
                rec = {"step": step, "loss": loss_sum / c.grad_accum, "lr": lr, "grad_norm": grad_norm,
                       "tokens_seen": tokens_seen, "tokens_per_s": round(tps), "time": now}
                metrics.write(json.dumps(rec) + "\n")
                metrics.flush()
                if step % 50 == 0 or step == 1:
                    eta = (c.max_steps - step) * tokens_per_step / max(tps, 1) / 3600
                    log(f"krok {step}/{c.max_steps}  loss {rec['loss']:.3f}  lr {lr:.2e}  "
                        f"{tps:,.0f} tok/s  pozostało ~{eta:.1f} h")

            if step % c.eval_every == 0 or step == c.max_steps:
                val = evaluate(model, val_data, c, T, device)
                metrics.write(json.dumps({"step": step, "val_loss": val, "val_ppl": math.exp(val),
                                          "time": time.time()}) + "\n")
                metrics.flush()
                improved = val < best_val
                if improved:
                    best_val = val
                    _save(out / "best.pt", {"model": model.state_dict(), "model_config": mcfg.to_dict(),
                                            "step": step, "val_loss": val})
                checkpoint(resume)
                log(f"  walidacja: loss {val:.3f} (perplexity {math.exp(val):.1f}){'  ← najlepszy' if improved else ''}")

            if c.sample_every and step % c.sample_every == 0:
                ids = model.generate(tok.encode(c.sample_prompt), 60, temperature=0.8)
                log(f"  próbka: {c.sample_prompt}{tok.decode(ids)!r}")
    finally:
        checkpoint(resume)
        metrics.close()
        for s, h in old_handlers.items():
            signal.signal(s, h)

    result = {"steps": step, "tokens_seen": tokens_seen, "best_val_loss": best_val,
              "stopped": stop_reason or "completed", "params": n_params}
    log(f"koniec: {result}")
    return result
