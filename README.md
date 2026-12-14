# AETHER

Autonomiczna, samoucząca się, lokalna AI z **własnym modelem językowym trenowanym od zera** (bez cudzych wag). Architektura, sprzęt, dane i plan: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Trening na Arch Linux krok po kroku:** [docs/TRENING-ARCH.md](docs/TRENING-ARCH.md)

## AIM: AETHER w terminalu

**AETHER 2.0:** `AIM` to terminal w Ruście (`app/`, `target/release/aim`). Kolejne kroki: intencja, kontekst rozmowy, bramka wyszukiwania, narzędzia (kalkulator, solver logiczny, fakty z rozmowy, cytaty ze źródeł), warianty modelu oceniane według 7 kryteriów i pewność HIGH/MEDIUM/LOW/UNKNOWN. `/diag` pokazuje pełny przebieg. Opis i wyniki: `docs/raport-naprawa-rozumowania.md`. Budowa: `cargo build --release -p aether-app`, testy: `cargo test --release -p aether-app`.

## Interfejs WWW i API

```bash
target/release/aether_server --allow-register   # http://127.0.0.1:8787/ (tylko lokalnie)
```

- **Strona:** czat w przeglądarce z historią rozmów, strumieniowaniem odpowiedzi token po tokenie, przyciskiem Stop, poziomami rozumowania, Fastmode, Markdown, wzorami, komponentami i rozpoznawaniem mowy (gdy jest whisper.cpp). Opis: [docs/raport-interfejs-web.md](docs/raport-interfejs-web.md).
- **API:** wspólne dla CLI i WWW. Opis: [docs/API.md](docs/API.md).

## Środowisko wykonawcze i osobista baza

- **Kod:** AETHER pisze kod, kompiluje go i testuje w piaskownicy (bubblewrap + cgroup), a przy błędzie poprawia.
- **Konta:** każdy użytkownik ma własny workspace, projekty, zadania do wznowienia i pamięć w osobistej bazie.
- **AIM:** polecenia `/terminal`, `/projekt`, `/zadania`, `/eksport`, `/kopia`.
- **Raport:** [docs/raport-srodowisko-wykonawcze.md](docs/raport-srodowisko-wykonawcze.md).

Poniżej opis poprzedniej wersji (Python), zachowany do czasu migracji treningu.

```bash
AIM                    # tryb interaktywny (/pomoc pokazuje polecenia)
AIM Kim był Kopernik?  # jednorazowe pytanie
AIM -e ultra ...       # effort: low · medium · high (domyślnie) · very-high · max · ultra
AIM --ukryj ...        # bez wyświetlania przebiegu rozumowania
```

`AIM` sam wybiera model rozmowy (`runs/chat`), gdy już istnieje; inaczej model po pretreningu (`runs/main`).

### Effort (`/effort` lub `/e` w AIM, przebieg widoczny: `/pokaz on|off`)

| effort | co robi |
|---|---|
| low | odpowiedź od razu |
| medium | 3 fakty z indeksu Wikipedii i pamięci w kontekście, dokładne obliczenia |
| high | + 4 warianty, wybór najlepszego (pewność modelu, zgodność ze źródłami, jakość tekstu) |
| very-high | 4 fakty, 8 wariantów |
| max | 5 faktów, 12 wariantów; każde zdanie sprawdzane w źródłach, wynik wpływa na wybór |
| ultra | + drugie wyszukiwanie (gdy nie ma artykułu o dokładnie pytanym haśle), 16 wariantów w dwóch temperaturach |

Pogawędka nie korzysta z encyklopedii. Gdy model jest bardzo niepewny, AETHER mówi to wprost (odpowiedź oznaczona jako systemowa), zamiast pokazywać bełkot. „Oparte na źródle” znaczy: słowa i nazwy zdania występują w jednym ze znalezionych fragmentów — to sprawdzenie leksykalne, nie dowód prawdziwości.

Czy to pomaga, mierzy `python -m aether.eval.reasoning_gain` (prawdopodobieństwo poprawnej odpowiedzi z faktami i bez nich). Indeks wiedzy buduje `python -m aether.lm knowledge`.

`AIM` używa własnego silnika inferencji w Ruście (`native/src/infer.rs`), bez PyTorcha: start ~0,5 s, ~560 tokenów/s na CPU. Po nowym checkpoincie wagi są automatycznie eksportowane do formatu `.aew`. Komenda leży w `~/.local/bin/AIM`.

## Model i dane na nowym komputerze

Wytrenowany model i dane treningowe nie są w kodzie (są za duże dla gita), tylko w wydaniu `dane-v1` na GitHubie:

```bash
scripts/pobierz-dane.sh model   # model do rozmowy + indeks wiedzy → ~/.aether
scripts/pobierz-dane.sh         # wszystko: także punkty kontrolne, dataset, SFT i korpus do dalszego treningu
```

Wymaga `gh` (zalogowanego) i `zstd`. Szczegóły: [docs/TRENING-ARCH.md](docs/TRENING-ARCH.md), punkt 4.

## Instalacja

```bash
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu126 torch
.venv/bin/pip install numpy maturin
(cd native && VIRTUAL_ENV=../.venv PATH=../.venv/bin:$PATH maturin develop --release)   # rdzeń w Ruście
```

## Trening własnego modelu

```bash
.venv/bin/python -m aether.lm fetch-wikipedia --mb 600   # korpus: polska Wikipedia
.venv/bin/python -m aether.lm fetch-lektury              # korpus: Wolne Lektury
.venv/bin/python -m aether.lm fetch-code                 # korpus: kod open source (licencje permisywne)
.venv/bin/python -m aether.lm tokenizer --vocab 16384    # tokenizer BPE (Rust)
.venv/bin/python -m aether.lm dataset                    # tokenizacja korpusu (Rust)
.venv/bin/python -m aether.lm bench                      # szybkość na tym GPU
.venv/bin/python -m aether.lm train --preset s --steps 11000   # trening (wznawialny)
.venv/bin/python -m aether.lm sample "Kraków to"         # generowanie
.venv/bin/python -m aether.lm sft-data                   # dane do nauki rozmowy (oasst2, Aya, pytania z Wikipedii)
.venv/bin/python -m aether.lm sft                        # nauka rozmowy → runs/chat (AIM wybierze go sam)
.venv/bin/python -m aether.lm after-pretrain             # czeka na koniec pretreningu, potem sft-data + sft
.venv/bin/python -m aether.lm info                       # statystyki
```

Zatrzymanie treningu z zapisem: `python -m aether stop` (potem `python -m aether resume`) albo Ctrl-C. Ponowne `train` wznawia od ostatniego punktu.

## Pozostałe

```bash
.venv/bin/python -m unittest discover -s tests -t .      # testy Pythona
(cd native && cargo test --release --no-default-features) # testy Rusta
python3 -m aether status                                 # profil możliwości
python3 -m aether tool python_exec '{"code":"print(2**100)"}'
python3 -m aether audit --tail 20
```

Dane: `~/.aether` (zmienna `AETHER_HOME`). Model główny to domyślnie `~/.aether/runs/main`; inne role (specjaliści, opcjonalny nauczyciel) definiuje `~/.aether/models.toml`.

## Struktura

```
native/src/          Rust: pretok.rs, bpe.rs (tokenizer), corpus.rs (budowa zbioru), infer.rs (silnik inferencji)
aether/aim.py        terminal AIM
aether/lm/           model.py (transformer), train.py, export.py, fast.py (silnik Rust), inference.py, tokenizer.py
aether/corpus/       źródła: Wikipedia, Wolne Lektury, kod (code.py); czyszczenie wikitekstu
aether/core/         dziennik, uprawnienia, STOP, profil możliwości
aether/tools/        sandbox (bubblewrap), rejestr narzędzi, narzędzia wbudowane
aether/memory/       pamięć robocza / semantyczna / epizodyczna / proceduralna
aether/reasoning/    ocena twierdzeń na podstawie dowodów
aether/models/       rejestr modeli (własne + opcjonalne zewnętrzne)
```
