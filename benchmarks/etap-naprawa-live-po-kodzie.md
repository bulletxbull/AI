| test | oczekiwane | intencja | kontekst | wyszukiwanie | warianty (wyg./unik.) | komponent | pewność | czas | odpowiedź |
|---|---|---|---|---|---|---|---|---:|---|
| 1 powitanie | GREETING, wyszukiwanie OFF | GREETING | Standalone | OFF | 1/1 | model | MEDIUM | 0.05 s | Cześć! Zadaj pytanie albo napisz, czego potrzebujesz. |
| 2 rozmowa | SMALL_TALK, OFF | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.04 s | U mnie w porządku — wciąż się uczę. Jak mogę pomóc? |
| 3 kontynuacja | kontynuacja kodu, OFF | FOLLOW_UP | Continuation | OFF | 3/3 | model | MEDIUM | 0.58 s | def format_format(value, arg): ⏎     if not isinstance(arg, str): ⏎         return arg ⏎     else: ⏎         r |
| 4 zmiana tematu | nowy temat | FACTUAL_QUERY | NewTopic | ON (3) | 3/3 | model + indeks wiedzy | LOW | 0.87 s | GPU może być wykorzystywany do zadań równoległych, w tymczemia promieni. Zasadniczo są one dostosowane do wyso |
| 5 logika | Daniel | LOGICAL_REASONING | Standalone | – | 0/0 | solver logiczny | HIGH | 0.00 s | Najmłodszy jest Daniel. Daniel jest młodszy niż Cezary, a w łańcuchu Adam > Bartek > Cezary > Daniel stoi na s |
| 6 matematyka | 17257166 | MATHEMATICAL_REASONING | Standalone | – | 0/0 | kalkulator | HIGH | 0.00 s | 5323 × 3242 = 17257166 |
| 7 zbędny retrieval | SMALL_TALK, OFF | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.06 s | Przepraszam. Wciąż się uczę i swobodna rozmowa wychodzi mi słabo. Spróbuj zapytać o konkretny fakt. |
| 8 modyfikacja | modyfikacja kodu | CODE_GENERATION | Modification | OFF | 3/3 | model | MEDIUM | 1.29 s | def unconditional_args(expr, **kwargs) -> int / None: ⏎     result = _unconditional_args_from_expr(expr, **kwa |
| sesja: ooo | bez Krytycznego racjonalizmu | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.08 s | Przepraszam. Wciąż się uczę i swobodna rozmowa wychodzi mi słabo, bo robi to kalkulator, nie model. Zatem jest |
| sesja: pomocy | bez klubów piłkarskich | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.06 s | Powidne, Pongi nie ma nic o „Polish” — jest tylko hasło „Town”. |
| sesja: spróbuj | kontynuacja kodu | FOLLOW_UP | Continuation | OFF | 3/3 | model | MEDIUM | 0.53 s | def pytest_configured( ⏎     request: PreparedRequest, ⏎     *, ⏎ ) -> None: |
| fakt | astronom, 1473 | FACTUAL_QUERY | Standalone | ON (3) | 4/3 | cytat [1] | MEDIUM | 0.92 s | Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom, prawnik, urzę |
| dopytanie | 1543 | FOLLOW_UP | TopicFollowUp | ON (3) | 2/2 | cytat [1] | MEDIUM | 1.60 s | Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom, prawnik, urzę |
| II wojna | 1939 | FACTUAL_QUERY | Standalone | ON (3) | 5/2 | model + indeks wiedzy | MEDIUM | 1.32 s | II wojna światowa – największa i najkrwawsza wojna w dziejach, zaliczana do wojen totalnych, światowych i hege |
