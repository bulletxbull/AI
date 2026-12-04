#!/bin/sh
# Big systems projects (Linux, FreeBSD, LLVM, CPython, glibc, Git, …) and more languages, including copyleft
# (GPL/LGPL/MPL) → ~/.aether/corpus-raw/code-systems.jsonl. Large projects are sampled (same files every run).
# Resumable: repositories already in the file are skipped.
cd "$(dirname "$0")/.."
.venv/bin/python -u - <<'PY'
from pathlib import Path
from aether.corpus.code import SYSTEMS_REPOS, fetch_code
print(fetch_code(Path.home() / ".aether/corpus-raw/code-systems.jsonl", SYSTEMS_REPOS, allow_copyleft=True), flush=True)
PY
echo ALL-DONE
