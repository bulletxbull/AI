#!/bin/sh
# AETHER 100M: full pipeline, resumable (finished stages are skipped when the script is started again).
#
#   1. wait for the downloads (pobierz-wikimedia.sh, pobierz-kod.sh, pobierz-kod-systemowy.sh), then a second
#      pass over the code download for projects that GitHub refused the first time (HTTP 429)
#   2. clean the corpus: junk filters, exact / near duplicates, repeated paragraphs → ~/.aether/corpus-clean
#   3. tokenize → ~/.aether/datasets/main100
#   4. pre-train preset xl (100.7M, context 1024, bf16 + torch.compile) → ~/.aether/runs/main100
#   5. SFT on all conversations + "description → function" pairs in Python, Rust, C, C++, JS, TS, Go, Java
#      → ~/.aether/runs/chat100
#   6. AIM switches to the new model: runs/chat → runs/chat-20m, runs/chat100 → runs/chat
#
# Log: ~/.aether/logs/trening-100m.log · stop with save: .venv/bin/python -m aether stop
# Resume after a stop: .venv/bin/python -m aether resume, then start this script again.
set -e
cd "$(dirname "$0")/.."
A="$HOME/.aether"
PY=.venv/bin/python
TARGET_TOKENS=${TARGET_TOKENS:-2200000000}   # ~22 tokens per parameter
BATCH=8; ACCUM=16; SEQ=1024                  # 131 072 tokens per step
say() { echo "[$(date '+%F %T')] $*"; }

# 1. downloads
for log in pobierz-wikimedia pobierz-kod pobierz-kod-systemowy; do
  until grep -q ALL-DONE "$A/logs/$log.log" 2>/dev/null; do say "czekam na $log…"; sleep 120; done
done
if [ ! -f "$A/corpus-clean/clean-report.json" ]; then
  say "druga runda pobierania kodu (projekty pominięte za pierwszym razem)"
  scripts/pobierz-kod-systemowy.sh >> "$A/logs/pobierz-kod-systemowy.log" 2>&1 || true
fi

# 2. cleaning (order = priority: of two duplicates the earlier source is kept)
if [ ! -f "$A/corpus-clean/clean-report.json" ]; then
  say "czyszczenie korpusu"
  R="$A/corpus-raw"; C="$A/corpus"
  ./target/release/aether_data clean --out "$A/corpus-clean" \
    "$R/wikipedia-pl.jsonl" "$R/wikisource-pl.jsonl" "$C/wolnelektury.jsonl" "$R/wikibooks-pl.jsonl" \
    "$R/wikinews-pl.jsonl" "$R/wikivoyage-pl.jsonl" "$R/wikiquote-pl.jsonl" \
    "$C/code-python-stdlib.jsonl" "$C/code-github.jsonl" "$R/code-github-extra.jsonl" "$R/code-systems.jsonl"
fi

# 3. tokens
if [ ! -f "$A/datasets/main100/meta.json" ]; then
  say "tokenizacja"
  $PY -m aether.lm dataset --name main100 --corpus "$A/corpus-clean"
fi

# 4. pre-training
STEPS=$($PY -c "
import json; m = json.load(open('$A/datasets/main100/meta.json'))
tokens = min($TARGET_TOKENS, 2 * m['train_tokens'])   # at most 2 passes over the data
print(int(tokens // ($BATCH * $ACCUM * $SEQ)))")
say "pretrening: $STEPS kroków × $((BATCH * ACCUM * SEQ)) tokenów"
if ! tail -n 1 "$A/logs/train-main100.log" 2>/dev/null | grep -q "'completed'"; then
  $PY -u -m aether.lm train --preset xl --run main100 --dataset main100 --steps "$STEPS" \
      --batch $BATCH --accum $ACCUM --lr 4e-4 --compile 2>&1 | tee -a "$A/logs/train-main100.log"
  tail -n 1 "$A/logs/train-main100.log" | grep -q "'completed'" || { say "pretrening przerwany — wznów i uruchom skrypt ponownie"; exit 1; }
fi

# 5. conversation fine-tuning
if [ ! -f "$A/runs/chat100/model.aew" ] && [ ! -f "$A/runs/chat/MODEL-100M" ]; then
  say "dane SFT: pary opis → kod (8 języków) + wszystkie rozmowy"
  ./target/release/aether_data code-sft --max 40000 --max-per-language 7000
  ./target/release/aether_data mix --chat-n 100000
  say "SFT (rozmowa + pisanie kodu)"
  $PY -u -m aether.lm sft --base main100 --run chat100 --epochs 2 --data "$A/sft/conversations_code.jsonl"
fi

# 6. switch AIM to the new model (the 20M model is kept)
if [ -d "$A/runs/chat100" ]; then
  touch "$A/runs/chat100/MODEL-100M"
  [ -d "$A/runs/chat" ] && [ ! -d "$A/runs/chat-20m" ] && mv "$A/runs/chat" "$A/runs/chat-20m"
  mv "$A/runs/chat100" "$A/runs/chat"
  say "AIM używa teraz modelu 100M (~/.aether/runs/chat); poprzedni: ~/.aether/runs/chat-20m"
fi
say ALL-DONE
