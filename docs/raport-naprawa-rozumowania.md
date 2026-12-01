# AETHER — naprawa rozumienia, kontekstu i wyszukiwania (raport)

Data: 2026-12-01. Wszystkie wyniki pochodzą z uruchomień na tym komputerze. Surowa tabela: `benchmarks/etap-naprawa-live.md`.

## 1. Znalezione błędy i przyczyny

Diagnoza na podstawie Twojej sesji i kodu ówczesnego `AIM` w Pythonie:

| Objaw | Przyczyna |
|---|---|
| „ooo widzę że rozumiesz dużo już” → Krytyczny racjonalizm, Sakrament | wszystko, co nie było krótką pogawędką z listy, szło do wyszukiwania; zapytanie powstawało z listy słów („ooo, widzę, rozumiesz”) |
| „pomocy” → kluby piłkarskie | jak wyżej; brak bramki wyszukiwania |
| „ale i tak spróbuj” → wątek „ooo widzę…” i Krytyczny racjonalizm | pamięć rozmowy znała tylko tematy z Wikipedii; nie istniało pojęcie bieżącego zadania (kod w Pythonie) |
| „napisz krótki kod w python” → odmowa | zdanie odmowy było w ręcznych danych SFT; model je wykuł |
| ULTRA: 13 z 16 wariantów identycznych | brak wykrywania (prawie) identycznych wariantów |
| „W porządku. Daj znać…” wygrywa z poleceniem napisania kodu | ranking: pewność modelu + leksykalna zgodność ze źródłami; brak kryterium „czy wykonano polecenie” |
| pewność „wysoka” przy odpowiedziach nie na temat | pewność była prawdopodobieństwem tokenów |
| moduły w Ruście z etapu 2 nie działały w `AIM` | nie były podłączone do terminala w Pythonie |

## 2. Co zostało zrobione

Całe środowisko uruchomieniowe jest teraz w Ruście, a komenda `AIM` uruchamia `target/release/aim`.

| Moduł (`app/src/`) | Odpowiedzialność | Wejście → wyjście |
|---|---|---|
| `intent.rs` | 18 intencji (13 z tej specyfikacji + RESEARCH, COMMAND, STATEMENT, OPINION, COMPARISON); kontekst zadania; kontynuacje, modyfikacje, zmiana tematu | wiadomość + ContextHint → Classification |
| `context.rs` | stan rozmowy: active_topic, current_task (polecenie, język, ograniczenia, ostatni kod), last_user_instruction, last_assistant_response, unresolved_request, relevant_entities, summary; odtwarzanie pełnego polecenia; fakty użytkownika | wiadomość + Classification → Resolved |
| `gate.rs` | bramka wyszukiwania z uzasadnieniem; temat pytania zamiast listy słów | Classification + Resolved → GateDecision |
| `knowledge.rs` | indeks Wikipedii (SQLite FTS5, ten sam plik); cytat ze źródła najlepiej odpowiadający na pytanie | terminy → fragmenty; pytanie + fragmenty → cytat |
| `generate.rs` | warianty z modelu (silnik int8 w Ruście); wykrywanie duplikatów (identyczne, Jaccard ≥ 0,85); ponowne próby; limit czasu | GenRequest → GenReport |
| `codecheck.rs` | składnia kodu parserem tree-sitter (Python, Rust); kod nigdy nie jest uruchamiany | tekst → CodeReport |
| `rank.rs` | 7 kryteriów z wagami zależnymi od zadania; odrzucanie wariantów niewykonujących polecenia; kontrola liczb (daty spoza źródeł) | warianty + kontekst → ranking |
| `confidence.rs` | HIGH / MEDIUM / LOW / UNKNOWN z dowodów, osobno od rankingu | Evidence → Confidence |
| `effort.rs` | 6 poziomów (bez MAXIMUM); budżety: warianty, ponowne próby, fakty, weryfikacja, tokeny, limit czasu; ocena trudności decyduje, ile budżetu użyć | Classification → liczba wariantów |
| `assistant.rs` | orkiestracja i Tool Router (kalkulator, solver, wyjaśnienie, fakty z rozmowy, Knowledge Engine, model); ślad diagnostyczny z czasami | wiadomość → Response |
| `memory.rs`, `config.rs` | pamięć w dotychczasowej bazie SQLite (wymiany, fakty z historią zmian); ustawienia w `~/.aether/aim.json` (walidacja, bezpieczne wartości domyślne) | — |
| `bin/aim.rs` | terminal: Tab dla poleceń i argumentów `/effort`, historia, `/diag` (pełny przebieg), `/ostatnie`, `/zrodlo`, `/historia`, `/pamiec`, `/status` | — |
| `bin/aether_data.rs` | dane SFT „opis → kod” z korpusu (tree-sitter), z licencją projektu | korpus → `~/.aether/sft/code_sft.jsonl` |

**Przepływ jednej wiadomości:**
1. intencja (z kontekstem);
2. odtworzenie polecenia;
3. zapis faktów;
4. Tool Router: kalkulator / solver / wyjaśnienie / fakty z rozmowy / Research;
5. bramka i wyszukiwanie;
6. generowanie wariantów (bez duplikatów);
7. cytat ze źródła jako dodatkowy wariant;
8. ranking według kryteriów;
9. dodatkowa runda, gdy wszystko jest słabe;
10. pewność;
11. aktualizacja stanu i pamięci.

## 3. Testy

- `cargo test -p aether-app`: **44/44** testów modułów;
- **13/13** testów regresji (`app/tests/regression.rs`): testy 1–10 ze specyfikacji oraz test kontekstu, test „wypowiedź zapamiętana” i test „zmyślona data przegrywa z cytatem”. Testy sprawdzają decyzje wewnętrzne, a model jest w nich zastąpiony atrapą widzącą prawdziwy prompt;
- `cargo test -p aether-native`: **12/12**;
- testy starego kodu Pythona: **73/73** (kod zostaje do migracji treningu).

## 4. Przed i po (prawdziwy model, wstępny model rozmowy)

| Sytuacja z Twojej sesji / testu | Przed | Po |
|---|---|---|
| „ooo widzę że rozumiesz…” | wyszukiwanie: 3 przypadkowe artykuły | SMALL_TALK, wyszukiwanie OFF, odpowiedź z rozmowy |
| „pomocy” | kluby piłkarskie | wyszukiwanie OFF |
| „ale i tak spróbuj” po prośbie o kod | wątek „Krytyczny racjonalizm”, „Cześć! Zadaj pytanie…”, pewność „wysoka” | Continuation → „napisz krótki kod w python”; model nie napisał kodu → uczciwa porażka, pewność LOW |
| ULTRA „okej” | 16 wariantów, 13 identycznych pokazanych jako różne | 1 wariant (trudność 0); duplikaty liczone i zgłaszane |
| filler zamiast kodu | wygrywa | odrzucony (kryterium „wykonanie polecenia” = 0) |
| „Kim był Mikołaj Kopernik?” | zmyślona data „ur. 21 lipca 1933” z pewnością MEDIUM | cytat ze źródła: „ur. 19 lutego 1473 w Toruniu, zm. w maju 1543…”, MEDIUM |
| „a kiedy umarł?” | „Zacząłem się uczyć 1 grudnia 2026” | dopytanie o temat → cytat z „zm. w maju 1543” |
| test 5 (logika), test 6 (5323 × 3242) | ✘ / ✘ (pomiar bazowy, etap 1) | ✔ HIGH / ✔ HIGH (narzędzia, bez modelu) |
| zbędne wyszukiwanie w Twojej sesji | 4 z 4 przypadków | 0 z 4 |

Czasy (prawdziwy model, effort HIGH):
- narzędzia: < 1 ms;
- pogawędka: 20–100 ms;
- pytania o fakty: 0,4–1,4 s;
- zadania z kodem: 0,9–1,5 s (do 9 prób).

## 5. Znane ograniczenia

1. **Model nie potrafi pisać kodu.** Obecny model rozmowy (20,5 mln parametrów, wstępne SFT) w żadnej próbie nie napisał poprawnego kodu, a model bazowy pisze kodopodobny tekst niezwiązany z zadaniem. System mówi to wprost i nie udaje sukcesu. Wieczorne SFT dostaje 10 000 przykładów „opis → kod”, bez zdania z odmową; efekt zmierzę po treningu. Nie spodziewam się wiele po modelu tej wielkości.
2. **Weryfikacja jest leksykalna:** słowa, nazwy i liczby z jednego źródła. Nie wykrywa przekręconej relacji między poprawnymi słowami. Kontrola liczb wyłapuje zmyślone daty.
3. **Klasyfikator intencji jest regułowy:** przetestowany, ale nie zna sformułowań spoza wzorców. Niejasne wiadomości trafiają do rozmowy, bez wyszukiwania.
4. **Cytat ze źródła** to wybór zdania według słów pytania („umarł” → „zm.”). Działa dla typowych pytań kto/co/gdzie/kiedy, a przy innych może podać zdanie ogólne.
5. **Research Engine (internet) nie istnieje.** Pytania o aktualne dane dostają odpowiedź, że potrzebny jest internet, z pewnością UNKNOWN.
6. **Terminal:** `rustyline` zapewnia Tab dla poleceń i argumentów oraz historię, ale nie ma jeszcze pola wpisywania przypiętego do dołu ekranu ani listy podpowiedzi wybieranej strzałkami (etap terminala z poprzedniej specyfikacji). Testy przez pseudoterminal nie przechodzą dalej niż pierwsza wiadomość, bo `rustyline` pyta terminal o pozycję kursora, a nagrywarka nie odpowiada. Przez potok działa cała sesja. W zwykłym terminalu problem nie powinien występować, ale nie mogłem tego sprawdzić bezpośrednio.
7. **Trening wciąż działa w Pythonie:** pretrening na kroku 6100/11 000 i wieczorne SFT. Wagi `.aew` dla terminala w Ruście zapisują się automatycznie po SFT. Migracja treningu na libtorch to osobny etap.
8. Stary terminal w Pythonie zostaje w kopii `~/.aether/AIM-python.bak` do czasu potwierdzenia, że nowy w pełni go zastępuje.
