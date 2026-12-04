# Trening AETHER na Arch Linux

Instrukcja od zera: system, sterownik, kompilacja, dane, pretrening, nauka rozmowy i kodu, uruchomienie `AIM`.
Komendy uruchamiaj z katalogu repozytorium (`~/aether`), chyba że napisano inaczej.

> Stan na grudzień 2026: trening (pretrening i SFT) działa jeszcze w Pythonie z PyTorchem. Terminal `AIM`
> i narzędzia danych są w Ruście. Przeniesienie treningu do Rusta (libtorch) to zaplanowany kolejny etap.

## 1. Pakiety systemowe

```bash
sudo pacman -Syu
sudo pacman -S --needed base-devel git python rustup tmux
rustup default stable
```

## 2. Sterownik NVIDIA

Trening potrzebuje karty NVIDIA ze sterownikiem. **Biblioteki CUDA nie trzeba instalować osobno**, bo pakiet PyTorcha z pip ma własną.

- **Nowsze karty (Turing / RTX 20xx i nowsze):** `sudo pacman -S nvidia-open nvidia-utils` (albo `nvidia-open-dkms` dla jąder innych niż domyślne).
- **Karty Pascal (np. Quadro P3200, GTX 10xx) i starsze:** nowe sterowniki NVIDIA (seria 590) przestały je wspierać, a pakiet `nvidia` w Archu przeszedł na moduły open, które Pascala nigdy nie obsługiwały. Potrzebna jest starsza gałąź 580 z AUR, np. `nvidia-580xx-dkms` i `nvidia-580xx-utils` (przez `yay`/`paru`). Nazwy pakietów sprawdź na Arch Wiki (strona *NVIDIA*), bo w AUR mogą się zmieniać.

Po restarcie sprawdź, czy karta jest widoczna:

```bash
nvidia-smi
```

## 3. Kod i środowisko

```bash
git clone https://github.com/bulletxbull/AI.git ~/aether
cd ~/aether

# Środowisko Pythona tylko dla treningu (Arch nie pozwala instalować pakietów pip globalnie).
python -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu126 torch
.venv/bin/pip install numpy maturin pyarrow
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Ostatnia komenda musi wypisać `True` i nazwę karty. Jeśli wypisze `False`, problem jest ze sterownikiem (punkt 2).

Kompilacja części w Ruście: silnik, tokenizer, terminal i narzędzia danych.

```bash
(cd native && VIRTUAL_ENV=../.venv PATH=../.venv/bin:$PATH ../.venv/bin/maturin develop --release)
cargo build --release -p aether-app
cargo test --release -p aether-app        # testy w Ruście
```

`.cargo/config.toml` kompiluje pod procesor tego komputera (`target-cpu=native`), więc buduj na maszynie, na której będziesz uruchamiać.

## 4. Dane

Wszystko, co AETHER pobiera i trenuje, trafia do `~/.aether`, a nie do repozytorium.

**0) Pobranie wytrenowanego modelu i danych z GitHuba** (najprościej). Model, punkty kontrolne treningu, dataset, dane rozmów, korpus i indeks wiedzy są w wydaniu `dane-v1` repozytorium (git nie przyjmuje plików powyżej 100 MB, więc nie ma ich w samym kodzie):

```bash
sudo pacman -S --needed github-cli zstd
gh auth login                      # repozytorium jest prywatne
scripts/pobierz-dane.sh model      # tylko do rozmowy w AIM (~1,5 GB)
scripts/pobierz-dane.sh            # wszystko, także do dalszego treningu (~2,8 GB)
```

Pobrany `runs/main/latest.pt` ma pełny stan treningu (wagi, optymalizator, krok), więc `train` i `sft` ruszają od miejsca, w którym skończyły na pierwszym komputerze.

**A) Przeniesienie gotowych danych i modelu z poprzedniego komputera** (zachowuje też dane osobiste, np. historię rozmów):

```bash
rsync -a --info=progress2 STARY_KOMPUTER:~/.aether/ ~/.aether/
```

**B) Pobranie wszystkiego od nowa** (~2 GB pobierania, ~1 h):

```bash
.venv/bin/python -m aether.lm fetch-wikipedia --mb 600   # polska Wikipedia (CC BY-SA)
.venv/bin/python -m aether.lm fetch-lektury              # Wolne Lektury (domena publiczna / wolne licencje)
.venv/bin/python -m aether.lm fetch-code                 # kod z GitHuba, tylko licencje permisywne
.venv/bin/python -m aether.lm tokenizer --vocab 16384    # tokenizer (rdzeń w Ruście)
.venv/bin/python -m aether.lm dataset                    # tokenizacja korpusu
.venv/bin/python -m aether.lm knowledge                  # indeks wiedzy dla AIM
```

`fetch-code` korzysta z API GitHuba, które bez logowania pozwala na 60 zapytań na godzinę. Jeśli część projektów pominie, uruchom je ponownie po godzinie; pobieranie jest wznawialne.

## 5. Pretrening

Trwa wiele godzin (na Quadro P3200 około 7 h dla presetu `s`), więc uruchom go w `tmux`, żeby przetrwał zamknięcie terminala:

```bash
tmux new -s trening
.venv/bin/python -m aether.lm bench                      # ile tokenów/s robi Twoja karta (opcjonalnie)
.venv/bin/python -m aether.lm train --preset s --steps 11000
# odłączenie od tmux: Ctrl-B, potem D · powrót: tmux attach -t trening
```

- **Presety:** `s` (20 mln parametrów, szybki) oraz `m` (40 mln, lepszy, ~2× wolniejszy). `l` wymaga więcej pamięci GPU niż 6 GB przy domyślnym batchu.
- **Zatrzymanie z zapisem:** `.venv/bin/python -m aether stop` (z innego terminala) albo Ctrl-C w okienku treningu.
- **Wznowienie:** `.venv/bin/python -m aether resume`, potem ta sama komenda `train`. Trening rusza od ostatniego punktu kontrolnego.
- **Postęp:** `.venv/bin/python -m aether.lm info` albo podgląd `~/.aether/runs/main/metrics.jsonl`.
- **Brak pamięci GPU (OOM):** zmniejsz `--batch` (np. 8) i zwiększ `--accum` (np. 8). Liczba tokenów na krok zostaje taka sama.

## 6. Nauka rozmowy i kodu (SFT)

Po pretreningu:

```bash
# pary "opis → funkcja" z kodu open source (Rust, tree-sitter)
./target/release/aether_data code-sft --max 30000
# dane rozmów (OpenAssistant, Aya, pytania z Wikipedii, dialogi własne) + kod
.venv/bin/python -m aether.lm sft-data
# trening rozmowy; wynik w ~/.aether/runs/chat, wagi dla AIM (.aew) zapisują się same
.venv/bin/python -m aether.lm sft --epochs 2
```

Wszystko naraz, automatycznie po pretreningu (może działać w tle od początku):

```bash
.venv/bin/python -m aether.lm after-pretrain
```

Sam trening kodu, bez pełnego SFT:

```bash
./target/release/aether_data code-sft --max 30000
./target/release/aether_data mix --chat-n 12000
.venv/bin/python -m aether.lm sft --epochs 2 --data ~/.aether/sft/conversations_code.jsonl
```

## 7. AIM

```bash
mkdir -p ~/.local/bin
printf '#!/bin/sh\nexec %s/target/release/aim "$@"\n' "$HOME/aether" > ~/.local/bin/AIM
chmod +x ~/.local/bin/AIM
# jeśli ~/.local/bin nie jest w PATH (bash):
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
AIM
```

`AIM` używa modelu z `~/.aether/runs/chat` (a jeśli go nie ma, z `runs/main`), indeksu wiedzy z `~/.aether/data/knowledge.sqlite3` i pamięci z `~/.aether/data/memory.sqlite3`. Do działania nie potrzebuje GPU ani Pythona.

## 8. Testy

```bash
cargo test --release -p aether-app                         # moduły + testy regresji
cargo test --release -p aether-native --no-default-features
.venv/bin/python -m unittest discover -s tests -t .       # stara część (trening)
cargo run --release -p aether-app --example code_eval -- "mój pomiar"   # jakość kodu
cargo run --release -p aether-app --example live_eval                   # rozmowa, fakty, logika
```
