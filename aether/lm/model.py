"""AETHER's own decoder-only transformer language model.

Architecture (written here from scratch, trained from random initialization):
  token embedding → N × [RMSNorm → causal self-attention with RoPE (optionally
  grouped-query) → residual → RMSNorm → SwiGLU MLP → residual] → RMSNorm →
  output projection tied to the embedding.

PyTorch is used only as the tensor/autograd library.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int | None = None     # None = same as n_heads (no grouped-query attention)
    ffn_hidden: int | None = None     # None = ~8/3 · d_model rounded to 64
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.ffn_hidden is None:
            self.ffn_hidden = 64 * math.ceil(8 * self.d_model / 3 / 64)
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("d_model must divide by n_heads, and n_heads by n_kv_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even for RoPE")

    def to_dict(self) -> dict:
        return asdict(self)


# Sizes chosen for a 6 GB GPU in fp32. Parameter counts are for a 16k vocabulary.
PRESETS: dict[str, dict] = {
    "tiny": dict(d_model=128, n_layers=2, n_heads=4, max_seq_len=256),     # ~2.5M, for tests / smoke runs
    "s": dict(d_model=384, n_layers=8, n_heads=6, max_seq_len=512),        # ~21M
    "m": dict(d_model=512, n_layers=10, n_heads=8, max_seq_len=512),       # ~40M
    "l": dict(d_model=640, n_layers=12, n_heads=10, n_kv_heads=5, max_seq_len=1024),  # ~62M
    # ~100.7M (88M without embeddings), 1024-token context; needs bf16 (Ampere+) to train in reasonable time
    "xl": dict(d_model=768, n_layers=14, n_heads=12, n_kv_heads=4, max_seq_len=1024),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)   # [T, head_dim/2]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [T, D/2]. Rotates each (even, odd) pair by a position-dependent angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class KVCache:
    def __init__(self, n_layers: int):
        self.k: list[torch.Tensor | None] = [None] * n_layers
        self.v: list[torch.Tensor | None] = [None] * n_layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else self.k[0].shape[2]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.n_kv = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.n_kv * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.n_kv * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache: KVCache | None, layer: int):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache.k[layer] is not None:
                if T != 1:
                    raise ValueError("with a non-empty KV cache, feed one token at a time")
                k = torch.cat([cache.k[layer], k], dim=2)
                v = torch.cat([cache.v[layer], v], dim=2)
            cache.k[layer], cache.v[layer] = k, v
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w_down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache, layer):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin, cache, layer))
        return x + self.drop(self.mlp(self.mlp_norm(x)))


class AetherLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # scale residual projections (GPT-2 style)
            if name.endswith(("wo.weight", "w_down.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self, include_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n if include_embedding else n - self.tok_emb.weight.numel()

    def hidden(self, idx: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, T = idx.shape
        start = cache.length if cache is not None else 0
        if start + T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {start + T} exceeds max_seq_len {self.cfg.max_seq_len}")
        cos, sin = self.rope_cos[start:start + T], self.rope_sin[start:start + T]
        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache, i)
        return self.norm(x)

    def forward(self, idx, targets=None, cache: KVCache | None = None):
        logits = self.lm_head(self.hidden(idx, cache))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def generate(self, idx: list[int], max_new_tokens: int, temperature: float = 0.8, top_k: int | None = 50,
                 top_p: float | None = 0.95, stop_ids: set[int] | None = None,
                 generator: torch.Generator | None = None) -> list[int]:
        """Autoregressive sampling with a KV cache. temperature=0 means greedy."""
        return list(self.generate_stream(idx, max_new_tokens, temperature, top_k, top_p, stop_ids, generator))

    def generate_stream(self, idx: list[int], max_new_tokens: int, temperature: float = 0.8,
                        top_k: int | None = 50, top_p: float | None = 0.95, stop_ids: set[int] | None = None,
                        generator: torch.Generator | None = None):
        """Like generate(), but yields each token id as soon as it is sampled."""
        was_training = self.training
        self.eval()
        device = self.tok_emb.weight.device
        stop_ids = stop_ids or set()
        ctx = list(idx)[-(self.cfg.max_seq_len - 1):] or [0]
        try:
            with torch.inference_mode():
                cache = KVCache(self.cfg.n_layers)
                logits, _ = self(torch.tensor([ctx], device=device), cache=cache)
                for _ in range(max_new_tokens):
                    nxt = _sample(logits[0, -1], temperature, top_k, top_p, generator)
                    if nxt in stop_ids:
                        break
                    yield nxt
                    ctx.append(nxt)
                    if cache.length >= self.cfg.max_seq_len:
                        # context full: keep the most recent half and rebuild the cache
                        ctx = ctx[-(self.cfg.max_seq_len // 2):]
                        cache = KVCache(self.cfg.n_layers)
                        logits, _ = self(torch.tensor([ctx], device=device), cache=cache)
                    else:
                        logits, _ = self(torch.tensor([[nxt]], device=device), cache=cache)
        finally:
            self.train(was_training)


def _sample(logits: torch.Tensor, temperature: float, top_k: int | None, top_p: float | None,
            generator: torch.Generator | None) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits.float() / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_p, order = probs.sort(descending=True)
        drop = sorted_p.cumsum(0) - sorted_p > top_p
        sorted_p[drop] = 0.0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_p)
        probs /= probs.sum()
    return int(torch.multinomial(probs.cpu(), 1, generator=generator))
