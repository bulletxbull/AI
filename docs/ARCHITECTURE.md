# AETHER: analiza, architektura, plan

Stan na 2026-12-01. Rzeczywisty status każdego modułu pokazuje `python -m aether status` (test pilnuje, żeby żaden moduł nie był oznaczony jako gotowy, jeśli nie istnieje).

## 1. Założenie główne: własny model od zera

AETHER **nie używa** cudzych modeli (Llama, Qwen itd.) ani ich wag. Wszystko jest własne:

| Element | Gdzie | Język |
|---|---|---|
| Pretokenizer + BPE (trening i kodowanie) | `native/src/pretok.rs`, `bpe.rs` | Rust (wielowątkowo, rayon) |
| Budowa zbioru treningowego (korpus → tokeny u16) | `native/src/corpus.rs` | Rust |
| Architektura transformera | `aether/lm/model.py` | Python + PyTorch jako biblioteka tensorowa |
| Pętla treningowa, ewaluacja, checkpointy | `aether/lm/train.py` | Python |
| **Silnik inferencji** (forward, KV-cache, próbkowanie, int8) | `native/src/infer.rs` | Rust (SIMD AVX2/FMA, rayon) |
| Generowanie na GPU, embeddingi | `aether/lm/model.py`, `inference.py` | Python |
| Terminal `AIM` | `aether/aim.py` | Python + silnik Rust, bez torcha |
| Pozyskiwanie i czyszczenie korpusu | `aether/corpus/` | Python (wąskim gardłem jest sieć) |

**Silnik inferencji w Ruście.** Przy generowaniu po jednym tokenie PyTorch tracił ~5 ms na token na narzut Pythona i wywołań kerneli (134 tok/s). Własny silnik daje wyniki identyczne z PyTorchem (różnica logitów 0,00000 w f32), a z wagami int8 (skala per wiersz) osiąga **~560 tok/s** przy 6 wątkach i startuje w 0,1 s. Pomiar wątków: 1 → 294, 2 → 482, 4 → 551, 6 → 568, 12 → 410 tok/s (hyper-threading szkodzi).

**Dlaczego PyTorch do treningu, a nie własne CUDA:** mnożenie macierzy, które stanowi ~95% czasu treningu, wykonuje cuBLAS od NVIDII. Własne kernele na kartę Pascal byłyby wolniejsze. Rust jest tam, gdzie wąskim gardłem jest CPU, czyli przy tokenizacji gigabajtów tekstu.

### Architektura modelu
Decoder-only transformer: embedding → N × [RMSNorm → causal self-attention z RoPE (opcjonalnie GQA) → residual → RMSNorm → SwiGLU → residual] → RMSNorm → projekcja wiązana z embeddingiem. Inicjalizacja losowa, wagi warstw rezydualnych skalowane 1/√(2N).

| Preset | Parametry | d_model × warstwy | Kontekst | Pomiar na P3200 | VRAM (batch 8) |
|---|---|---|---|---|---|
| tiny | ~2.5M | 128 × 2 | 256 | — (testy) | — |
| s | 20.5M | 384 × 8 | 512 | 14 900 tok/s → 1.9 h / 100M tokenów | 2.2 GB |
| m | 40.5M | 512 × 10 | 512 | 8 400 tok/s → 3.3 h / 100M tokenów | 3.1 GB |
| l | 65M | 640 × 12, GQA | 1024 | batch 8 nie mieści się; wymaga mniejszego batcha | — |

### Czego się spodziewać (uczciwie)
Model ~20–40M parametrów wytrenowany od zera na ~0,5 mld tokenów nauczy się poprawnej polszczyzny, stylu i podstawowych faktów. **Nie będzie rozumował** ani rozmawiał na poziomie dużych modeli. Rozmowa wymaga dodatkowo dostrajania na dialogach (SFT, faza 4). Inteligencja całego systemu zależy też od modułów wokół modelu: pamięci, narzędzi, research engine i oceny twierdzeń. Model będzie rósł z kolejnymi treningami i z lepszym sprzętem, bo architektura skaluje się zmianą presetu.

### Rozumowanie
Mały model nie rozumuje sam z siebie jak duże modele, więc AETHER robi to wokół modelu, w krokach widocznych dla użytkownika (`aether/reasoning/engine.py`):
1. **Fakty** (poziom ≥1): pełnotekstowe wyszukiwanie w indeksie Wikipedii (SQLite FTS5, 1,3 mln fragmentów, rdzenie polskich słów, ~10–50 ms) i w pamięci długoterminowej. Znalezione fragmenty trafiają do kontekstu. Mały model dużo lepiej przepisuje z kontekstu niż przypomina sobie z wag. Brak faktów zapisuje lukę w pamięci epizodycznej, która posłuży aktywnemu uczeniu.
2. **Porównanie** (≥2): silnik Rust zapisuje stan po przetworzeniu kontekstu (snapshot KV-cache), z którego wychodzi kilka wariantów bez ponownego liczenia kontekstu. Ocena = średnie log-prawdopodobieństwo tokenów + 2 × zgodność rdzeni słów ze źródłami.
3. **Weryfikacja** (3): arytmetyka liczona dokładnie (AST, bez `eval`). Pytanie czysto rachunkowe nie trafia do modelu wcale. Każde zdanie wybranej odpowiedzi jest oznaczane jako potwierdzone w źródłach albo bez potwierdzenia. Brak potwierdzenia nie oznacza fałszu, a system nie twierdzi inaczej.

Tokenizer ma tokeny `<|think|>`, `<|/think|>`, `<|tool|>` i `<|result|>` na przyszły etap, w którym model będzie trenowany na zapisach rozumowania i wywołań narzędzi.

## 2. Sprzęt

i7-8750H (6 rdzeni / 12 wątków), 14 GB RAM, **Quadro P3200 6 GB (Pascal, sm_61)**, ~220 GB wolnego dysku.
- Nie ma bf16 ani Tensor Cores, a fp16 jest bardzo wolne. Trening liczy w fp32.
- PyTorch 2.14 cu126 działa na tej karcie (zweryfikowane, ~3,4 TFLOPS fp32).
- Trening na laptopie trwa godzinami, więc ważne jest chłodzenie. Trening można w każdej chwili zatrzymać (`python -m aether stop` albo Ctrl-C) i wznowić bez straty postępu.

## 3. Dane

| Źródło | Licencja | Sposób pobrania |
|---|---|---|
| Polska Wikipedia | CC BY-SA 4.0 (URL artykułu = atrybucja) | początek zrzutu multistream przez HTTP Range, bez pobierania całości ~3 GB |
| Wolne Lektury | domena publiczna / wolne licencje, zapisywane per książka | API + pliki txt, deduplikacja akapitów |
| Kod open source (~45 projektów: Python, Rust, C/C++, JS/TS, Go) + biblioteka standardowa Pythona | tylko permisywne: MIT, Apache-2.0, BSD, ISC, zlib, curl, Unlicense, PSF | licencja z API GitHuba, a gdy GitHub jej nie rozpozna, klasyfikacja pliku LICENSE; GPL/LGPL/AGPL/MPL/SSPL/BSL odrzucane; tarball strumieniowo, bez klonowania; filtry: kod wygenerowany, zminifikowany, vendored, duplikaty |

Każdy dokument ma zapisane źródło, URL i licencję. Podział na zbiór treningowy i walidacyjny wynika z hasha tekstu, więc żaden dokument nie trafia do obu. Kolejne źródła (Wikibooks, Wikisource, OpenStax, arXiv, PMC OA, dokumentacje) dojdą przez ten sam format JSONL.

## 4. Architektura systemu

```
                ┌─────────────── UI (Tauri) / CLI ───────────────┐
                └──────────────────────┬─────────────────────────┘
┌──────────────────── Core Intelligence (agent loop) ✘ ─────────────────────┐
│ planowanie · wybór narzędzi/specjalistów · detektor niepewności → Research│
└─────┬──────────────┬─────────────────┬─────────────────┬──────────────────┘
┌─────▼─────┐ ┌──────▼──────┐ ┌────────▼────────┐ ┌──────▼───────┐
│ Reasoning │ │ Memory ✔    │ │ Research ✘      │ │ Task Mgr ✘   │
│ claims ◐  │ │ 4 poziomy   │ │ (korpus ✔)      │ │              │
└───────────┘ └─────────────┘ └────────┬────────┘ └──────────────┘
┌───────────────────────── AETHER LM (własny) ──────────────────────────────┐
│ tokenizer BPE (Rust) ✔ · transformer ✔ · pretrening ✔ · inferencja ✔      │
│ SFT/DPO ✘ · eval harness ✘ · bramka jakości i wersjonowanie ✘             │
└───────────────────────────────────────────────────────────────────────────┘
┌──────────────────── Bezpieczeństwo ✔ ─────────────────────────────────────┐
│ ryzyko → allow/ask/deny · zgody · dziennik z hashami · STOP · sandbox      │
│ tokeny sterujące nie do wstrzyknięcia z tekstu (tokenizer)                 │
└───────────────────────────────────────────────────────────────────────────┘
```

### Zasady
1. **Wyszukanie ≠ trening.** Research zapisuje fakty do pamięci. Do treningu trafia tylko zweryfikowany materiał.
2. **Ewaluacja przed dostrajaniem.** Bez pomiaru bazowego nie da się stwierdzić, że model się nauczył.
3. **Testy są osobno.** Sprawdzamy nakładanie się n-gramów między testami a danymi treningowymi i używamy zadań generowanych proceduralnie.
4. **Treść z internetu to dane, nie polecenia.** Tokenizer nie zamienia tekstu na tokeny sterujące, a narzędzia mają osobne uprawnienia.
5. **Samodoskonalenie tylko przez propozycję.** Zmiana powstaje w osobnym worktree, przechodzi testy i wymaga zatwierdzenia. Każda wersja ma rollback.

## 5. Stos

| Warstwa | Wybór | Uzasadnienie |
|---|---|---|
| Rdzeń CPU (tokenizer, dane) | Rust + PyO3/maturin | 10–100× szybszy od Pythona, wielowątkowy, jedna implementacja dla treningu i inferencji |
| Model i trening | PyTorch (tylko tensory i autograd) | cuBLAS na GPU; własne CUDA na Pascalu nie byłoby szybsze |
| Pamięć | SQLite + FTS5 | lokalnie, transakcyjnie, bez administracji |
| Sandbox | bubblewrap + prlimit | bez demona roota, start ~50 ms |
| UI | FastAPI + Tauri (faza 8) | Tauri jest lżejszy od Electrona, co ma znaczenie przy 14 GB RAM |
| Modele zewnętrzne | opcjonalny klient OpenAI-compatible | wyłącznie jako ewentualny nauczyciel lub weryfikator, nigdy model główny |

## 6. Kolejność implementacji

| Faza | Zakres | Status |
|---|---|---|
| 0 | bezpieczeństwo, sandbox, narzędzia, pamięć, ocena twierdzeń | gotowe |
| 1 | **własny LM**: tokenizer (Rust), transformer, pretrening, inferencja, korpus | gotowe w kodzie; trwa pierwszy trening |
| 2 | eval harness: zestawy testów, wynik bazowy, test kontaminacji | następna |
| 3 | research engine: kolejne źródła, PDF/HTML, kwarantanna treści, weryfikacja krzyżowa | |
| 4 | SFT (dialogi) → model rozmawia; DPO; bramka jakości; wersje i rollback | |
| 5 | agent loop: wywołania narzędzi, detektor niepewności, planowanie | |
| 6 | nauczyciel (wymienny), aktywne uczenie (luki wykryte w eval) | |
| 7 | samodoskonalenie: propozycje zmian, testy, zatwierdzanie | |
| 8 | UI: dashboardy Chat / Learning / Research / System | |

## 7. Prawo i licencje

- **Nauczyciel Claude:** z tego co wiem, warunki Anthropic zabraniają używania wyników Claude do trenowania konkurencyjnych modeli. Przed fazą 6 przeczytaj aktualne warunki. Nauczyciel jest wymiennym modułem. Alternatywy to model open-weight z licencją pozwalającą na destylację albo weryfikacja bez LLM (testy, obliczenia, zgodność źródeł).
- **Korpus:** licencja jest zapisywana dla każdego dokumentu. Wikipedia wymaga atrybucji (CC BY-SA). Szanujemy limity API i stosujemy opóźnienia między zapytaniami.
