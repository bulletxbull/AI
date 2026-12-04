"""AETHER language model pipeline:  python -m aether.lm <command>

  fetch-wikipedia --mb 600        download & clean Polish Wikipedia (prefix of the dump; --mb 0 = whole dump,
                                  --project wikisource|wikibooks|wikiquote|wikinews|wikivoyage)
  fetch-lektury                   download Polish public-domain literature (Wolne Lektury)
  fetch-code                      source code of permissively licensed open-source projects
  knowledge                       build the knowledge index used by reasoning levels
  info                            corpus / dataset / run statistics
  tokenizer --vocab 16384         train the BPE tokenizer (Rust) on the corpus
  dataset                         tokenize the corpus into train.bin / val.bin (Rust, parallel)
  bench                           measure training throughput of each model size on this GPU
  train --preset s --steps 20000  pre-train (resumable; `python -m aether stop` saves and stops)
  sample "Prompt"                 generate text with the trained model
  sft-data                        build the dialogue dataset (oasst2, Aya, Wikipedia Q&A, own dialogues)
  sft                             fine-tune the pre-trained model to converse (→ runs/chat)
  after-pretrain                  wait for pre-training to finish, then build SFT data and run SFT
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from ..config import Config
from ..core.audit import AuditLog


def corpus_files(cfg: Config) -> list[Path]:
    return sorted(cfg.corpus_dir.glob("*.jsonl"))


def cmd_fetch_wikipedia(cfg, a):
    from ..corpus.sources import fetch_wikipedia
    name = f"wikipedia-{a.lang}" if a.project == "wiki" else f"{a.project}-{a.lang}"
    print(fetch_wikipedia(cfg.corpus_dir / f"{name}.jsonl", a.mb, a.lang, project=a.project,
                          min_chars=a.min_chars))


def cmd_fetch_lektury(cfg, a):
    from ..corpus.sources import fetch_wolnelektury
    print(fetch_wolnelektury(cfg.corpus_dir / "wolnelektury.jsonl", a.max_books))


def cmd_fetch_code(cfg, a):
    from ..corpus.code import fetch_code, fetch_python_stdlib
    print("stdlib:", fetch_python_stdlib(cfg.corpus_dir / "code-python-stdlib.jsonl"))
    print(fetch_code(cfg.corpus_dir / "code-github.jsonl", a.repos or None))


def cmd_knowledge(cfg, a):
    from ..memory.knowledge import KnowledgeIndex
    files = sorted(cfg.corpus_dir.glob("wikipedia-*.jsonl"))
    idx = KnowledgeIndex(cfg.knowledge_db)
    print(idx.build(files))


def cmd_info(cfg, a):
    for f in corpus_files(cfg):
        n = sum(1 for _ in f.open(encoding="utf-8"))
        print(f"korpus  {f.name:28} {n:8} dokumentów  {f.stat().st_size / 1e6:8.0f} MB")
    print(f"tokenizer: {'jest' if cfg.tokenizer_path.exists() else 'brak'} ({cfg.tokenizer_path})")
    for meta in sorted(cfg.datasets_dir.glob("*/meta.json")):
        print(f"zbiór   {meta.parent.name}: {meta.read_text()}")
    for run in sorted(cfg.runs_dir.glob("*/")):
        m = run / "metrics.jsonl"
        vals = [json.loads(l) for l in m.open()] if m.exists() else []
        val = [v for v in vals if "val_loss" in v]
        last = vals[-1] if vals else {}
        print(f"trening {run.name}: krok {last.get('step', 0)}, "
              f"najlepszy val loss {min((v['val_loss'] for v in val), default=float('nan')):.3f}")


def cmd_tokenizer(cfg, a):
    from .tokenizer import Tokenizer, train_bpe
    files = corpus_files(cfg)
    if not files:
        sys.exit("brak korpusu — najpierw fetch-wikipedia / fetch-lektury")
    if cfg.tokenizer_path.exists() and not a.force:
        current = cfg.tokenizer_path.read_bytes()
        users = [r.name for r in cfg.runs_dir.glob("*/") if (r / "tokenizer.json").exists()
                 and (r / "tokenizer.json").read_bytes() == current]
        if users:
            sys.exit(f"obecny tokenizer jest używany przez trening: {', '.join(users)}. Nowy tokenizer "
                     f"unieważniłby zbiory danych tych treningów. Użyj --force, jeśli to zamierzone.")
    t = time.time()
    merges = train_bpe(files, a.vocab, max_bytes=a.sample_mb * 10**6, progress=True)
    tok = Tokenizer(merges)
    tok.save(cfg.tokenizer_path)
    sample = "Sztuczna inteligencja uczy się na podstawie danych. Zażółć gęślą jaźń!"
    ids = tok.encode(sample)
    print(f"tokenizer: {tok.vocab_size} tokenów, {time.time() - t:.0f}s → {cfg.tokenizer_path}")
    print(f"przykład: {len(sample)} znaków → {len(ids)} tokenów: {[tok.decode([i]) for i in ids]}")


def cmd_dataset(cfg, a):
    from .tokenizer import Tokenizer
    tok = Tokenizer.load(cfg.tokenizer_path)
    out = cfg.datasets_dir / a.name
    files = sorted(Path(a.corpus).expanduser().glob("*.jsonl")) if a.corpus else corpus_files(cfg)
    t = time.time()
    stats = tok.encode_corpus_to_bin(files, out, a.val_fraction)
    stats.update(seconds=round(time.time() - t, 1), sources=[str(f) for f in files],
                 tokenizer=str(cfg.tokenizer_path), vocab_size=tok.vocab_size)
    (out / "meta.json").write_text(json.dumps(stats, ensure_ascii=False))
    print(stats)


def cmd_bench(cfg, a):
    import torch
    from .model import PRESETS, AetherLM, ModelConfig
    from .train import TrainConfig, make_optimizer
    vocab = 16384
    for name in a.presets:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mcfg = ModelConfig(vocab_size=vocab, **PRESETS[name])
        model = AetherLM(mcfg).cuda()
        opt = make_optimizer(model, TrainConfig("", "", ""))
        from .train import autocast
        torch.backends.cuda.matmul.allow_tf32 = True
        fwd = torch.compile(model) if a.compile else model
        B, T = a.batch, mcfg.max_seq_len
        x = torch.randint(0, vocab, (B, T), device="cuda")
        try:
            for i in range(a.iters + 2):
                if i == 2:
                    torch.cuda.synchronize()
                    t = time.time()
                with autocast("cuda"):
                    _, loss = fwd(x, x)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tps = a.iters * B * T / (time.time() - t)
            mem = torch.cuda.max_memory_allocated() / 2**30
            hours_per_100m = 1e8 / tps / 3600
            print(f"{name:5} {model.num_params() / 1e6:6.1f}M  batch {B}×{T}  {tps:8,.0f} tok/s  "
                  f"VRAM {mem:.2f} GB  → {hours_per_100m:.1f} h / 100M tokenów")
        except torch.OutOfMemoryError:
            print(f"{name:5} {model.num_params() / 1e6:6.1f}M  batch {B}×{T}  brak pamięci GPU")
        del model, opt


def cmd_train(cfg, a):
    from .train import TrainConfig, train
    c = TrainConfig(dataset=str(cfg.datasets_dir / a.dataset), out_dir=str(cfg.runs_dir / a.run),
                    tokenizer=str(cfg.tokenizer_path), preset=a.preset, batch_size=a.batch,
                    grad_accum=a.accum, max_steps=a.steps, lr=a.lr, max_hours=a.hours,
                    killswitch_file=str(cfg.killswitch_file), compile=a.compile)
    audit = AuditLog(cfg.audit_log)
    audit.record("aether", "training_started", config=asdict(c))
    result = train(c)
    audit.record("aether", "training_finished", **result)


def cmd_sft_data(cfg, a):
    from .sft_data import build
    build(cfg, n_wiki=a.wiki)


def cmd_sft(cfg, a):
    from .sft import SFTConfig, train_sft
    c = SFTConfig(base_run=str(cfg.runs_dir / a.base), out_dir=str(cfg.runs_dir / a.run),
                  data=a.data or str(cfg.home / "sft" / "conversations.jsonl"), epochs=a.epochs,
                  killswitch_file=str(cfg.killswitch_file))
    audit = AuditLog(cfg.audit_log)
    audit.record("aether", "sft_started", config=asdict(c))
    audit.record("aether", "sft_finished", **train_sft(c))


def cmd_after_pretrain(cfg, a):
    """Block until the pre-training run has completed all its steps, then run the SFT pipeline."""
    run = cfg.runs_dir / a.base
    log = run.parent.parent / "logs" / "train-main.log"
    print(f"czekam na koniec pretreningu ({run})…", flush=True)
    warned = False
    while True:
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines() if log.exists() else []
        last = lines[-1] if lines else ""
        if last.startswith("koniec:"):
            if "'completed'" in last:
                break
            if not warned:  # stopped by STOP / Ctrl-C: wait for it to be resumed and finish
                print(f"pretrening zatrzymany przed końcem ({last}); czekam na wznowienie…", flush=True)
                warned = True
        time.sleep(60)
    print("pretrening ukończony — buduję dane SFT i uruchamiam SFT", flush=True)
    chat = cfg.runs_dir / a.run
    if chat.exists():  # an earlier (interim) chat model: keep it, but fine-tune the final one from scratch
        archived = chat.with_name(f"{a.run}-wstepny-{time.strftime('%Y%m%d-%H%M')}")
        chat.rename(archived)
        print(f"poprzedni model rozmowy przeniesiony do {archived}", flush=True)
    cmd_sft_data(cfg, a)
    cmd_sft(cfg, a)


def cmd_sample(cfg, a):
    from .inference import LocalLM
    lm = LocalLM(cfg.runs_dir / a.run, a.checkpoint)
    for i in range(a.n):
        print(f"--- [{i + 1}] (krok {lm.step}) ---")
        print(a.prompt + lm.complete(a.prompt, a.tokens, a.temperature, seed=a.seed + i if a.seed is not None else None))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aether.lm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch-wikipedia"); s.add_argument("--mb", type=int, default=600); s.add_argument("--lang", default="pl")
    s.add_argument("--project", default="wiki", help="wiki · wikisource · wikibooks · wikiquote · wikinews · wikivoyage")
    s.add_argument("--min-chars", type=int, default=400)
    s = sub.add_parser("fetch-lektury"); s.add_argument("--max-books", type=int)
    s = sub.add_parser("fetch-code"); s.add_argument("repos", nargs="*", help="owner/name; domyślnie lista wbudowana")
    sub.add_parser("knowledge", help="indeks wiedzy (Wikipedia) dla poziomów rozumowania")
    sub.add_parser("info")
    s = sub.add_parser("tokenizer"); s.add_argument("--vocab", type=int, default=16384); s.add_argument("--sample-mb", type=int, default=300)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("dataset"); s.add_argument("--name", default="main"); s.add_argument("--val-fraction", type=float, default=0.005)
    s.add_argument("--corpus", help="katalog z plikami .jsonl (domyślnie ~/.aether/corpus), np. ~/.aether/corpus-clean")
    s = sub.add_parser("bench"); s.add_argument("--presets", nargs="+", default=["s", "m", "l"])
    s.add_argument("--batch", type=int, default=8); s.add_argument("--iters", type=int, default=10)
    s.add_argument("--compile", action="store_true")
    s = sub.add_parser("train")
    s.add_argument("--preset", default="s"); s.add_argument("--run", default="main"); s.add_argument("--dataset", default="main")
    s.add_argument("--steps", type=int, default=20000); s.add_argument("--batch", type=int, default=16)
    s.add_argument("--accum", type=int, default=4); s.add_argument("--lr", type=float, default=6e-4)
    s.add_argument("--hours", type=float); s.add_argument("--compile", action="store_true")
    for name in ("sft-data", "sft", "after-pretrain"):
        s = sub.add_parser(name)
        s.add_argument("--base", default="main"); s.add_argument("--run", default="chat")
        s.add_argument("--epochs", type=float, default=2.0); s.add_argument("--wiki", type=int, default=40000)
        s.add_argument("--data", default=None, help="plik rozmów JSONL (domyślnie ~/.aether/sft/conversations.jsonl)")
    s = sub.add_parser("sample"); s.add_argument("prompt"); s.add_argument("--run", default="main")
    s.add_argument("--checkpoint", default="best.pt"); s.add_argument("--tokens", type=int, default=150)
    s.add_argument("--temperature", type=float, default=0.8); s.add_argument("-n", type=int, default=1)
    s.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    cfg = Config.load()
    {"fetch-wikipedia": cmd_fetch_wikipedia, "fetch-lektury": cmd_fetch_lektury, "fetch-code": cmd_fetch_code, "knowledge": cmd_knowledge, "info": cmd_info,
     "tokenizer": cmd_tokenizer, "dataset": cmd_dataset, "bench": cmd_bench, "train": cmd_train,
     "sample": cmd_sample, "sft-data": cmd_sft_data, "sft": cmd_sft, "after-pretrain": cmd_after_pretrain}[a.cmd](cfg, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
