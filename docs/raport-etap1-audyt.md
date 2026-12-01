# AETHER 2.0 — Etap 1: audyt i pomiary bazowe

Data: 2026-12-01. Wszystkie liczby zmierzone na tym komputerze: i7-8750H (6 rdzeni), 14 GB RAM, Quadro P3200 6 GB. W trakcie pomiarów GPU i jeden rdzeń CPU zajmował trwający pretrening.

Surowe wyniki: `benchmarks/etap1-silnik.md`, `benchmarks/etap1-jakosc.json`, `benchmarks/results.jsonl`.

## 1. Obecna architektura

| Komponent | Gdzie | Język | Linie | Stan |
|---|---|---|---:|---|
| Tokenizer BPE (pretokenizacja, trening, kodowanie) | `native/src/pretok.rs`, `bpe.rs`, `tokenizer.rs` | Rust | 350 | działa, bezstratny |
| Silnik inferencji (forward, KV-cache, prefill blokowy, int8, próbkowanie) | `native/src/infer.rs` | Rust | 670 | działa, zgodny z PyTorchem co do bitu (f32) |
| Budowa zbioru treningowego | `native/src/corpus.rs` | Rust | 145 | działa |
| Model (definicja), pretrening, SFT | `aether/lm/model.py`, `train.py`, `sft.py`, `sft_data.py` | Python + PyTorch | 935 | działa; trwa pretrening |
| Terminal AIM | `aether/aim.py`, `aether/ui.py` | Python | 635 | działa (readline) |
| Rozumowanie (effort, warianty, ocena, weryfikacja) | `aether/reasoning/engine.py` | Python | 512 | działa, ograniczone (niżej) |
| Kalkulator | `aether/reasoning/calc.py` | Python | 102 | działa, brak `×` i `÷` |
| Ocena twierdzeń (dowody, wiarygodność źródeł) | `aether/reasoning/claims.py` | Python | 189 | działa, niepodłączona do AIM |
| Pamięć (semantyczna, epizodyczna, proceduralna) | `aether/memory/store.py` | Python + SQLite | 286 | działa |
| Pamięć rozmowy | `aether/memory/conversation.py` | Python | 109 | nowa, działa |
| Indeks wiedzy (Wikipedia, 1,32 mln fragmentów) | `aether/memory/knowledge.py` | Python + SQLite FTS5 | 236 | działa, wyszukiwanie leksykalne |
| Korpus (Wikipedia, Wolne Lektury, kod) | `aether/corpus/*` | Python | 434 | działa |
| Bezpieczeństwo (uprawnienia, dziennik, STOP, sandbox) | `aether/core/*`, `aether/tools/*` | Python | 680 | działa, niepodłączone do AIM |
| Testy | `tests/*.py`, `cargo test` | Python, Rust | 931 + testy Rusta | 73 Python + 12 Rust, wszystkie przechodzą |

Kodu w Pythonie jest 5246 linii, w Ruście 1340 linii plus program do pomiarów. **Specyfikacja zakazuje Pythona,** więc oprócz nowych funkcji całą tę część trzeba przenieść do Rusta. Plan jest w rozdziale 5.

## 2. Możliwości modelu: co jest jego zasługą, a co innych modułów

| Umiejętność | Kto ją realizuje | Uwagi |
|---|---|---|
| Płynna polszczyzna | model (20,5 mln parametrów, pretrening na 365 mln tokenów, w toku) | dobra |
| Przepisanie faktu z kontekstu | model po SFT + indeks wiedzy | działa, gdy fakt jest trafny (np. Kopernik) |
| Arytmetyka | kalkulator (AST) | model sam nie liczy (0/4 w teście) |
| Łańcuch relacji (Adam > Bartek > …) | **nikt** | model nie składa łańcucha; brak solvera |
| Pamiętanie faktów podanych przez użytkownika | **nikt** | rozmowa jest pamiętana jako tekst, ale nikt nie wydobywa z niej faktów |
| Weryfikacja zdań | leksykalne porównanie ze źródłem | nie wykrywa przekręconych relacji (opisane w `/pomoc`) |
| Aktualne informacje z internetu | **nikt** | Research Engine nie istnieje |

Wniosek: 20-milionowy model nie będzie rozumował. Rozumowanie musi realizować kod: solver relacji, kalkulator, pamięć faktów i bramka wyszukiwania. Model ma się zajmować językiem. Dokładnie to oddziela specyfikacja (§3 „Ochrona modelu”).

## 3. Znalezione problemy

1. **Brak klasyfikatora intencji.** Są tylko dwie heurystyki (`is_smalltalk`, `addressed_to_me`). Wszystko, czego nie uznały za pogawędkę, trafia do encyklopedii. Skutki w testach:
   - zagadka o wieku → artykuł o imieniu Adam;
   - „Mój projekt nazywa się AETHER” → wyszukiwanie;
   - „5323 × 3242” → artykuł o bitwie pod Adrianopolem.
2. **Brak bramki wyszukiwania.** Wyszukiwanie uruchamia się zawsze, gdy w wiadomości jest choć jedno „słowo treści”: 4 z 6 testów bez potrzeby wyszukiwania.
3. **Kalkulator nie zna `×` ani `÷`.** Testy B i T4 nie przeszły.
4. **Brak solvera logicznego.** Test A: odpowiedź o etymologii imienia Adam.
5. **Brak pamięci faktów z rozmowy.** Test T3: odpowiedź „Nie mam uczuć…” zamiast „Rust”.
6. **„Dlaczego?” bez odniesienia.** Pamięć rozmowy rozpoznaje dopytania tylko po temacie z Wikipedii, a nie do wyniku rozumowania. Testy C i F nie przeszły.
7. **Pewność bywa fałszywa.** Pewność z prawdopodobieństwa tokenów była „wysoka” przy zmyślonej dacie urodzenia Kopernika. Specyfikacja (§9) ma tu rację: to nie jest pewność poprawności.
8. **Ocena wariantów jest leksykalna.** Wariant złożony ze słów źródła wygrywa niezależnie od sensu. Wcześniej tak wygrało „klub z siedzibą w Warszawie” w odpowiedzi o Krakowie, co jest już częściowo naprawione.
9. **Effort steruje tylko liczbą faktów i wariantów,** a nie planowaniem, weryfikacją ani budżetem czasu. Niezgodne z §1–2 specyfikacji.
10. **Brak FASTMODE, menedżera zasobów i harmonogramu zadań.**
11. **Terminal:** pole wpisywania nie jest przypięte do dołu, podpowiedzi to tylko Tab z readline (bez listy ze strzałkami), brak paska statusu i zapisu ustawień.
12. **SFT:** odpowiedzi „nie wiem” pochodziły z 3 stałych zdań, więc model je wykuł i nadużywa. Poprawione w danych, zadziała po wieczornym SFT.
13. Rzeczy, które już działają i muszą zostać:
    - KV-cache w silniku Rust, z prefillem blokowym oraz zapisywaniem i przywracaniem stanu;
    - tokenizer bezstratny i odporny na wstrzyknięcie tokenów sterujących;
    - effort LOW…ULTRA (alias „maximum” usunięty w tym etapie);
    - pamięć rozmowy;
    - dziennik działań, STOP, sandbox.

## 4. Pomiary bazowe („przed”)

### Silnik (Rust, 6 wątków)

| wariant | TTFT (32 tok.) | TTFT (256 tok.) | tok/s | opóźnienie p50 / p95 | RSS |
|---|---:|---:|---:|---:|---:|
| f32 | 27 ms | 165 ms | 277 | 3,58 / 3,87 ms | 215 MB |
| int8 | 30 ms | 180 ms | 461 | 2,12 / 2,47 ms | 169 MB |

Tokenizer: kodowanie 14,1 mln znaków/s (z pamięcią podręczną słów 25,1 mln), dekodowanie 214 mln znaków/s, bezstratny. **Nie jest wąskim gardłem.**

Wąskie gardła wskazane przez pomiary:
- **Generowanie tokenu** jest ograniczone przepustowością pamięci (int8 1,7× szybsze od f32, mniej bajtów wag).
- **Prefill w int8 jest wolniejszy niż w f32,** bo w obliczeniach blokowych dominuje rozpakowywanie int8. Okazja dla FASTMODE: prefill w f32, generowanie w int8.
- **Alokacje przy każdym tokenie:**
  - kopia 16 tys. logitów w karze za powtórzenia;
  - wektor 16 tys. par w próbkowaniu;
  - wektor wyników uwagi na każdą głowę.

  Do zmierzenia w etapie FASTMODE.

### Jakość (obecny system, effort HIGH, model rozmowy po wstępnym SFT)

| test | oczekiwane | wynik | wyszukiwanie |
|---|---|---|---|
| A logika | Daniel | ✘ etymologia imienia Adam | zbędne |
| B 5323 × 3242 | 17257166 | ✘ tekst o bitwie | zbędne |
| C „A dlaczego?” | odniesienie do A | ✘ „W porządku — jestem tu…” | – |
| D „Jak się masz?” | rozmowa | odpowiedź nie na temat | brak (dobrze) |
| E najnowszy Rust | wyszukiwanie w internecie | ✘ Research Engine nie istnieje | – |
| F „Wyjaśnij…” | analiza 15 × 12 | ✘ | zbędne |
| T3 kontekst | Rust | ✘ | zbędne |
| T4 15 × 12 | 180 | ✘ | – |
| fakt (Kopernik) | astronom | ✔, ale ze zmyśloną datą | potrzebne |

**Wynik: 1/7 poprawnych odpowiedzi; zbędne wyszukiwanie w 4 z 6 przypadków.**

## 5. Decyzje i plan

**Zakaz Pythona:** migracja do Rusta etapami, bez przerywania działania systemu.
1. Nowa aplikacja `app/` (Rust): klasyfikator intencji, kontekst, rozumowanie, effort, FASTMODE, pamięć i wiedza (SQLite przez `rusqlite`, ten sam plik bazy), terminal. Korzysta z obecnego silnika i tokenizera w Ruście. Gdy osiągnie pełną funkcjonalność `aim.py`, komenda `AIM` przełączy się na nią, a moduły Pythona zostaną usunięte.
2. Trening (pretrening, SFT) w Ruście przez `tch` (wiązania do libtorch, biblioteki C++ bez Pythona, te same kernele cuBLAS co dziś). To osobny etap, z porównaniem strat przed i po.
3. Trwający pretrening (proces Pythona, krok ~4700/11 000) dokończy się, bo zasada nr 1 to nie tracić modelu. Jego wagi przechodzą do Rusta przez format `.aew`.

**Kolejność** (zgodna z „Dodatkowymi zasadami”):
1. ✔ audyt;
2. klasyfikator intencji, kontekst, solver logiczny, kalkulator (Rust);
3. bramka wyszukiwania i wiedza;
4. silnik rozumowania;
5. effort (profile budżetów);
6. FASTMODE;
7. KV-cache (już istnieje, do optymalizacji);
8. optymalizacja inferencji i tokenizera;
9. terminal;
10. testy integracyjne i pomiar końcowy.

**Niespójność w specyfikacji:** §12.3 wymienia `/effort maximum`, a „Dodatkowe zasady” zakazują poziomu MAXIMUM. Stosuję zakaz.
