#!/usr/bin/env bash
# Pobiera wytrenowany model i dane treningowe AETHER z GitHub Release i rozpakowuje do ~/.aether.
#
#   scripts/pobierz-dane.sh            # model do rozmowy + stan treningu + dane (wszystko)
#   scripts/pobierz-dane.sh model      # tylko to, czego potrzebuje AIM (model chat + tokenizer + wiedza)
#
# Repozytorium jest prywatne, więc potrzebny jest zalogowany `gh` (gh auth login).
set -euo pipefail

REPO="bulletxbull/AI"
TAG="${AETHER_DANE_TAG:-dane-v1}"
HOME_AETHER="${AETHER_HOME:-$HOME/.aether}"
TRYB="${1:-wszystko}"

command -v gh >/dev/null   || { echo "Brak gh (GitHub CLI). Arch: sudo pacman -S github-cli, potem gh auth login"; exit 1; }
command -v zstd >/dev/null || { echo "Brak zstd. Arch: sudo pacman -S zstd"; exit 1; }

case "$TRYB" in
  model)     PLIKI=(model-chat wiedza) ;;
  wszystko)  PLIKI=(model-chat wiedza model-main dataset-main sft korpus) ;;
  *) echo "Użycie: $0 [model|wszystko]"; exit 2 ;;
esac

TMP="$(mktemp -d "${TMPDIR:-$HOME}/aether-pobieranie.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$HOME_AETHER"

gh release download "$TAG" -R "$REPO" -D "$TMP" -p SHA256SUMS
for p in "${PLIKI[@]}"; do
  echo "== $p"
  gh release download "$TAG" -R "$REPO" -D "$TMP" -p "$p.tar.zst*"
  # duże archiwa są pocięte na części .part-aa, .part-ab, ...
  if ls "$TMP/$p.tar.zst.part-"* >/dev/null 2>&1; then
    cat "$TMP/$p.tar.zst.part-"* > "$TMP/$p.tar.zst" && rm "$TMP/$p.tar.zst.part-"*
  fi
  (cd "$TMP" && grep " $p.tar.zst\$" SHA256SUMS | sha256sum -c -)
  tar -I zstd -xf "$TMP/$p.tar.zst" -C "$HOME_AETHER"
  rm "$TMP/$p.tar.zst"
done

# meta.json datasetu zawiera ścieżkę tokenizera z komputera źródłowego
META="$HOME_AETHER/datasets/main/meta.json"
[ -f "$META" ] && sed -i "s#\"tokenizer\": \"[^\"]*\"#\"tokenizer\": \"$HOME_AETHER/tokenizer/aether-bpe.json\"#" "$META"

echo "Gotowe: $HOME_AETHER"
ls "$HOME_AETHER/runs"
