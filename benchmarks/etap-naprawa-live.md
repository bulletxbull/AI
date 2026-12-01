| test | oczekiwane | intencja | kontekst | wyszukiwanie | warianty (wyg./unik.) | komponent | pewność | czas | odpowiedź |
|---|---|---|---|---|---|---|---|---:|---|
| 1 powitanie | GREETING, wyszukiwanie OFF | GREETING | Standalone | OFF | 1/1 | model | MEDIUM | 0.05 s | Cześć! Zadaj pytanie albo napisz, czego potrzebujesz. |
| 2 rozmowa | SMALL_TALK, OFF | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.06 s | Mogę opowiedzieć coś z Wikipedii — podaj temat, na przykład „Kim był Mikołaj Kopernik?”. |
| 3 kontynuacja | kontynuacja kodu, OFF | FOLLOW_UP | Continuation | OFF | 5/3 | model | LOW | 0.89 s | Nie udało mi się napisać poprawnego kodu — 5 prób, żadna nie przeszła kontroli. Najlepsza próba: ⏎ W Pythonie  |
| 4 zmiana tematu | nowy temat | FACTUAL_QUERY | NewTopic | ON (3) | 3/3 | model + indeks wiedzy | LOW | 1.21 s | GPGPU może być wykorzystywany do zadań równoległych, w tym śledzenia promieni. Zasadniczo są one dostosowane d |
| 5 logika | Daniel | LOGICAL_REASONING | Standalone | – | 0/0 | solver logiczny | HIGH | 0.00 s | Najmłodszy jest Daniel. Daniel jest młodszy niż Cezary, a w łańcuchu Adam > Bartek > Cezary > Daniel stoi na s |
| 6 matematyka | 17257166 | MATHEMATICAL_REASONING | Standalone | – | 0/0 | kalkulator | HIGH | 0.00 s | 5323 × 3242 = 17257166 |
| 7 zbędny retrieval | SMALL_TALK, OFF | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.10 s | Masz rację — jestem małym modelem w trakcie nauki i często odpowiadam bez sensu. Najlepiej radzę sobie z pytan |
| 8 modyfikacja | modyfikacja kodu | CODE_GENERATION | Modification | OFF | 5/3 | model | LOW | 0.94 s | Nie udało mi się napisać poprawnego kodu — 5 prób, żadna nie przeszła kontroli. Najlepsza próba: ⏎ Oto kilka N |
| sesja: ooo | bez Krytycznego racjonalizmu | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.06 s | Przepraszam. Wciąż się uczę i swobodna rozmowa wychodzi mi słabo. Spróbuj zapytać o konkretny fakt. |
| sesja: pomocy | bez klubów piłkarskich | SMALL_TALK | Standalone | OFF | 1/1 | model | MEDIUM | 0.02 s | Dzięki! Zadaj kolejne pytanie. |
| sesja: spróbuj | kontynuacja kodu | FOLLOW_UP | Continuation | OFF | 9/1 | model | LOW | 1.53 s | Nie udało mi się napisać poprawnego kodu — 9 prób, żadna nie przeszła kontroli. Najlepsza próba: ⏎ Właśnie trw |
| fakt | astronom, 1473 | FACTUAL_QUERY | Standalone | ON (3) | 3/3 | cytat [1] | MEDIUM | 0.89 s | Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom, prawnik, urzę |
| dopytanie | 1543 | FOLLOW_UP | TopicFollowUp | ON (3) | 2/2 | cytat [1] | MEDIUM | 1.40 s | Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom, prawnik, urzę |
| II wojna | 1939 | FACTUAL_QUERY | Standalone | ON (3) | 3/3 | cytat [1] | MEDIUM | 0.56 s | II wojna światowa – największa i najkrwawsza wojna w dziejach, zaliczana do wojen totalnych, światowych i hege |
