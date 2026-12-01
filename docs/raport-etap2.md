# AETHER 2.0 — Etap 2: klasyfikator intencji, kontekst, solver logiczny, kalkulator (Rust)

## Zmiany

| Plik | Co robi |
|---|---|
| `Cargo.toml`, `.cargo/config.toml` | workspace `native` + `app`, wspólny profil release, `target-cpu=native` |
| `app/src/intent.rs` | klasyfikator 14 intencji: 13 ze specyfikacji + STATEMENT dla wypowiedzi z informacją do zapamiętania. Zwraca wszystkie intencje z oceną i uzasadnieniem, uwzględnia kontekst (dopytania tylko, gdy jest do czego się odnieść) |
| `app/src/context.rs` | stan rozmowy: fakty (podmiot, atrybut, wartość, kwalifikator), temat, aliasy („AETHER” → „mój projekt”), zdania bez podmiotu odnoszone do tematu, odmiana („w Ruście” → Rust), wykrywanie sprzeczności, ostatnia odpowiedź do wyjaśnienia, wybór kontekstu dla modelu |
| `app/src/logic.rs` | solver relacji: 8 atrybutów (wiek, wzrost, rozmiar, szybkość, waga, długość, bogactwo, siła), odmiana imion, graf, pytania o skrajność, „czy”, „który” i kolejność. Wynik sprawdzany drugą, niezależną metodą (domknięcie relacji). Sprzeczności i niedobór danych są zgłaszane, nie zgadywane |
| `app/src/calc.rs` | dokładna arytmetyka na liczbach wymiernych: `×`, `÷`, `:`, potęgi, polskie słowa, kontrola przepełnienia. Wyjaśnienie krok po kroku ze sprawdzeniem odwrotnym działaniem |
| `app/src/pipeline.rs` | deterministyczna część odpowiadania; każda odpowiedź podaje komponent, który ją wytworzył |
| `app/examples/stage_quality.rs` | pomiar jakości na zestawie testów ze specyfikacji |
| `native/src/tokenizer.rs`, `native/src/bin/aether_bench.rs` | tokenizer z tokenami specjalnymi w Ruście, program do pomiarów (etap 1) |

## Testy

- `cargo test -p aether-app`: **25/25**;
- `cargo test -p aether-native`: **12/12**;
- testy Pythona (okres przejściowy): **73/73**.

## Jakość: przed (etap 1) i po (etap 2)

| test | przed | po | komponent |
|---|---|---|---|
| A logika (Daniel) | ✘ | ✔ | solver logiczny, zweryfikowany |
| B 5323 × 3242 | ✘ | ✔ | kalkulator |
| C „A dlaczego?” | ✘ | ✔ | wyjaśnienie z kroków solvera |
| F „Wyjaśnij…” | ✘ | ✔ | wyjaśnienie obliczenia + sprawdzenie |
| T3 kontekst (Rust) | ✘ | ✔ | fakty z rozmowy |
| T4 15 × 12 | ✘ | ✔ | kalkulator |
| **razem (rozstrzygane przez kod)** | **0/6** | **6/6** | |
| decyzja o wyszukiwaniu | 3/7 trafnych | 8/9 trafnych | E wymaga Research Engine (etap 3) |

Testy D (rozmowa) i „Kopernik” trafiają do modelu, tak jak powinny. Ich jakość zależy od modelu i zostanie zmierzona po wieczornym SFT.

## Ograniczenia

- Klasyfikator jest regułowy: jawny i przetestowany, ale nie zna sformułowań spoza swoich wzorców. Klasyfikator uczony z danych to temat dla etapu Learning Engine.
- Fakty z rozmowy obejmują na razie: nazwę, język, imię, miejsce, upodobania i „mój X to Y”. Nie są jeszcze zapisywane na dysk; trwała pamięć to etap 5.
- Solver obsługuje relacje porównawcze. Inne zagadki (np. z etykietami na pudełkach) są rozpoznawane jako REASONING, ale nie mają jeszcze własnej strategii.
- Rustowe moduły nie są jeszcze podłączone do terminala. Obecny `AIM` (Python) działa bez zmian do czasu etapu 9, kiedy zastąpi go terminal w Ruście.

## Następny etap

Etap 3: bramka wyszukiwania i Knowledge Engine w Ruście. Dostęp do istniejącej bazy SQLite FTS5 przez `rusqlite`, ocena trafności wyników i odrzucanie niepowiązanych. Przygotowanie interfejsu Research Engine (internet za zgodą użytkownika).
