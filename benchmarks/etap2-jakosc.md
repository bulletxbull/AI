| test | wynik | komponent | wyszukiwanie | czas | odpowiedź |
|---|---|---|---|---:|---|
| A logika | ✔ | LogicSolver | nie | 11301 µs | Najmłodszy jest Daniel. Daniel jest młodszy niż Cezary, a w łańcuchu Adam > Bartek > Cezar |
| B mnożenie | ✔ | Calculator | nie | 975 µs | 5323 × 3242 = 17257166 |
| C dopytanie | ✔ | Explanation | nie | 382 µs | Bo tak wynika z podanych relacji: • łączę relacje w łańcuch: Adam > Bartek > Cezary > Dani |
| D rozmowa | → model | model | nie | 58 µs |  |
| E aktualność | → model | model | nie | 59 µs |  |
| F wyjaśnienie | ✔ | Explanation | nie | 679 µs | Liczyłem tak: • rozkładam drugi czynnik według rzędów: 15 × 12 = 15 × 10 + 15 × 2 • = 150  |
| T3 kontekst | ✔ | ContextFacts | nie | 3576 µs | Twój projekt (AETHER) jest napisany głównie w Rust. |
| T4 15×12 | ✔ | Calculator | nie | 45 µs | 15 × 12 = 180 |
| fakt Kopernik | → model | model | tak | 46 µs |  |

poprawne odpowiedzi deterministyczne: 6/6 · decyzja o wyszukiwaniu trafna: 8/9
