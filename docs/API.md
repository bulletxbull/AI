# AETHER API (`aether_server`)

`aether_server [--port 8787] [--allow-register] [--no-model]` słucha tylko na `127.0.0.1`. Pod `/` jest interfejs WWW, a pod `/api/…` API. Dostęp z sieci wymaga reverse proxy z TLS; serwer celowo tego nie konfiguruje.

- **Tożsamość:** wyłącznie nagłówek `Authorization: Bearer <token>`. Token to sesja `aes_…` z `/api/auth/login` albo klucz API `aek_…`. Identyfikatory w żądaniu nigdy nie wyznaczają użytkownika. Cudze zasoby zwracają `404`, dokładnie tak jak nieistniejące.
- **Format:** JSON w obie strony. Błąd ma postać `{"error": "…"}`. Statusy: `400` złe dane · `401` brak sesji · `403` brak uprawnienia · `404` · `409` · `413` za duże żądanie (JSON do 1 MiB) · `429` limit · `501` brak silnika STT · `503` brak modelu.
- **Parametry GET:** można je podać w query stringu, np. `?limit=50&q=kot`.

## Publiczne

| metoda | ścieżka | opis |
|---|---|---|
| GET | `/api/health` | `{"status":"ok"}` |
| GET | `/api/info` | wersja, dostępność i opis modelu, poziomy rozumowania z opisami, opis Fastmode, `allow_register`, stan STT. Bez danych użytkowników. |
| POST | `/api/auth/register` | `{username, password, email?}`. Działa tylko z `--allow-register`. |
| POST | `/api/auth/login` | `{username, password}` → `{token, user, expires_in}`. Token jest pokazywany tylko raz, a w bazie zapisuje się wyłącznie jego SHA-256. |

## Konto
`POST /api/auth/logout` · `GET /api/user` · `GET|PUT /api/user/preferences` · `GET|POST /api/user/memory` · `DELETE /api/user/memory/{id}` · `GET /api/user/export` · `DELETE /api/user` `{confirm: "<login>"}` · `POST /api/api-keys` · `DELETE /api/api-keys/{id}` · `GET /api/audit`

## Rozmowy

| metoda | ścieżka | opis |
|---|---|---|
| GET | `/api/conversations?limit&offset` | lista: przypięte najpierw, potem według ostatniej aktywności |
| GET | `/api/conversations?q=tekst` | wyszukiwanie w tytułach i treści wiadomości (`%` i `_` są dosłowne) |
| POST | `/api/conversations` | `{title?, project_id?}` → `{id}`. Pusty tytuł nada się sam z pierwszej wiadomości. |
| GET | `/api/conversations/{id}?limit&before_id` | rozmowa + strona wiadomości (chronologicznie; `before_id` = starsze) |
| PATCH | `/api/conversations/{id}` | `{title?, pinned?}` |
| DELETE | `/api/conversations/{id}` | usuwa rozmowę razem z wiadomościami |
| POST | `/api/conversations/{id}/stream` | **SSE**, `{content, effort?, fast?}` (patrz niżej) |
| POST | `/api/conversations/{id}/messages` | to samo bez strumienia: zwraca zapisaną odpowiedź |
| POST | `/api/messages/{id}/continue` | **SSE**, `{effort?}`: model pisze dalej przerwaną odpowiedź (tylko swobodny tekst modelu) |
| POST | `/api/messages/{id}/feedback` | `{value: "good" \| "bad" \| null}` (tylko odpowiedzi AETHER) |
| POST | `/api/messages/{id}/truncate` | usuwa wiadomość i wszystko po niej. Służy do edycji pytania i ponownego generowania. |
| POST | `/api/generations/{id}/stop` | zatrzymuje generowanie (tylko własne). Model kończy na następnym tokenie, a częściowa odpowiedź jest zapisana ze stanem `stopped`. |

`effort`: `low · medium · high · very-high · max · ultra` (domyślnie `high`). `fast: true` oznacza jeden wariant, bez ponownych prób i bez rund weryfikacji, a panel „Myślenie” zaznacza, że rozumowanie było ograniczone.

### Strumień (Server-Sent Events)
Odpowiedź ma `Content-Type: text/event-stream` (chunked). Każde zdarzenie wysyłane jest od razu, z flush po każdym. Zdarzenia:

| zdarzenie | dane |
|---|---|
| `start` | `{generation_id}`: identyfikator dla przycisku Stop |
| `thinking` | `{text}`: krok potoku w chwili, gdy się dzieje |
| `draft_start` / `draft_done` | `{index}`: wariant odpowiedzi |
| `draft` | `{index, text}`: kolejny fragment wariantu (token po tokenie) |
| `final` | zapisana wiadomość `{id, content, metadata}` |
| `error` | `{error}` |

`metadata` zawiera:
- `protocol: "aether-msg/1"`, `blocks` (komponenty, patrz `app/src/protocol.rs`), `thinking`;
- `stats`: `time_ms`, a `tokens`, `generated_tokens` i `tokens_per_s` tylko wtedy, gdy zostały zmierzone;
- `effort`, `fast`, `state` (`complete` / `stopped`), `route`, `confidence`, `feedback?`, `continued?`.

Po 15 s ciszy serwer wysyła komentarz `: ping`. Zamknięcie połączenia przez klienta przerywa generowanie. Jeden użytkownik może mieć naraz najwyżej 2 generowania (`429`).

## Rozpoznawanie mowy
`POST /api/stt?lang=pl|en|de|fr|es|auto` z ciałem WAV (PCM 16-bit, do 10 MiB) → `{text, language, time_ms, engine}`.

Silnik to lokalny whisper.cpp:
- program: `whisper-cli` w `PATH` albo `AETHER_STT_CMD`;
- model: pierwszy `*.bin` w `~/.aether/stt/` albo `AETHER_STT_MODEL`.

Bez silnika odpowiedź to `501` z instrukcją. Nagranie nie opuszcza komputera.

## Projekty, terminal, zadania
`GET|POST /api/projects` · `GET|DELETE /api/projects/{id}` · `GET|POST /api/projects/{id}/files` · `POST /api/terminal/sessions` · `POST /api/terminal/execute` `{session_id, command}` · `POST /api/terminal/stop` · `GET /api/terminal/processes` · `GET|DELETE /api/terminal/sessions/{id}` · `GET /api/terminal/results/{id}` · `GET|POST /api/tasks` · `GET /api/tasks/{id}` · `POST /api/tasks/{id}/resume` `{confirm}`

Polecenia terminala opisuje `help` (`run`, `compile`, `exec`, `test`, operacje na plikach). Wszystko, co uruchamia program, przechodzi przez piaskownicę (`docs/raport-srodowisko-wykonawcze.md`).
