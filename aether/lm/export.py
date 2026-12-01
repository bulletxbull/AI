"""Export a trained checkpoint to the .aew format read by the Rust inference engine (native/src/infer.rs)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import torch


def export_aew(run_dir: str | Path, checkpoint: str | None = None, out: str | Path | None = None) -> Path:
    run = Path(run_dir)
    if checkpoint is None:
        checkpoint = "best.pt" if (run / "best.pt").exists() else "latest.pt"
    ckpt = torch.load(run / checkpoint, map_location="cpu", weights_only=True)
    state = {k: v.float().contiguous() for k, v in ckpt["model"].items() if k != "lm_head.weight"}  # tied
    tensors, blobs, offset = {}, [], 0
    for name, t in state.items():
        data = t.numpy().astype("<f4").tobytes()
        tensors[name] = {"shape": list(t.shape), "offset": offset}
        blobs.append(data)
        offset += len(data)
    n_params = sum(t.numel() for t in state.values())
    header = json.dumps({
        "config": ckpt["model_config"], "tensors": tensors,
        "meta": {"step": ckpt.get("step"), "val_loss": ckpt.get("val_loss", ckpt.get("best_val")),
                 "stage": ckpt.get("stage", "pretrain"), "n_params": n_params, "source": checkpoint},
    }).encode()
    out = Path(out) if out else run / "model.aew"
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(b"AEW1" + struct.pack("<I", len(header)) + header)
        f.write(b"\0" * (-(8 + len(header)) % 64))
        for b in blobs:
            f.write(b)
    tmp.replace(out)
    return out
