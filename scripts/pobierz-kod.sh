#!/bin/sh
# More permissively licensed source code for the 100M model → ~/.aether/corpus-raw/code-github-extra.jsonl
# Resumable: repositories already in the file are skipped. Max 3000 files per repo, so no project dominates.
cd "$(dirname "$0")/.."
.venv/bin/python - <<'PY'
from pathlib import Path
from aether.corpus.code import EXTRA_REPOS, fetch_code
print(fetch_code(Path.home() / ".aether/corpus-raw/code-github-extra.jsonl", EXTRA_REPOS, max_files=3000), flush=True)
PY
echo ALL-DONE
