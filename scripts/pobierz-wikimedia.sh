#!/bin/sh
# full Polish Wikimedia dumps → ~/.aether/corpus-raw (later cleaned/deduplicated into ~/.aether/corpus)
cd /home/ignacy/AI-main

for p in wikisource wikibooks wikiquote wikinews wikivoyage wiki; do
  mc=400; [ "$p" = wikiquote ] && mc=200
  .venv/bin/python - "$p" "$mc" <<'PY'
import sys
from pathlib import Path
from aether.corpus.sources import fetch_wikipedia
p, mc = sys.argv[1], int(sys.argv[2])
name = "wikipedia-pl" if p == "wiki" else f"{p}-pl"
print(p, fetch_wikipedia(Path.home() / ".aether/corpus-raw" / f"{name}.jsonl", 0, "pl", min_chars=mc, project=p), flush=True)
PY
done
echo ALL-DONE
