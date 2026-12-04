# AETHER: środowisko wykonawcze i osobista baza danych (raport końcowy, 2026-12-04)

Cel: AETHER ma kod nie tylko pisać, ale też go uruchamiać, testować, poprawiać i zachowywać stan pracy, osobno dla każdego użytkownika. Całość jest w Ruście (`app/`), bez Pythona w backendzie.

## Architektura

```
AIM (terminal) ─┐                       ┌─ Workspace Manager   (~/.aether/users/u<id>/workspace)
                ├─ Assistant ─ ExecEnv ─┼─ Sandbox Manager     (systemd-run → bwrap → aether_runner)
Web / HTTP API ─┘     │                 ├─ Compiler Manager    (wykrywa kompilatory, nic nie instaluje)
 (aether_server)      │                 ├─ Test Runner + Output Analyzer + Task Planner
                      │                 └─ Code Testing Loop   (pisz → kompiluj → testuj → popraw)
                      └─ MemoryDb ─ Personal Database (SQLite, ~/.aether/data/aether.sqlite3)
                                      └─ UserData: dostęp tylko przez uwierzytelnioną Session
```

Jedno API (`app/src/api.rs`) obsługuje CLI i WWW. Model ma jeden wątek (`worker.rs`), a stan każdego użytkownika (pamięć, workspace, rozmowa) jest podstawiany na czas jego zadania i potem wyjmowany.

## Moduły

| plik | rola |
|---|---|
| `exec/workspace.rs` | prywatne drzewo plików użytkownika. Odmawia ścieżek absolutnych, wyjścia przez `..` i dowiązań na zewnątrz. Pilnuje limitu miejsca. Masowe usuwanie wymaga potwierdzenia. |
| `exec/sandbox.rs` | uruchamianie programów: przestrzenie nazw, cgroup, rlimity, timeout dla całego drzewa procesów, przycinanie wyjścia, lista procesów i Stop |
| `bin/aether_runner.rs` | działa wewnątrz piaskownicy: rlimity i pomiar zużycia (RSS, CPU) programu |
| `exec/toolchain.rs` | Compiler Manager: wykrywa kompilator i jego wersję, buduje polecenia compile/run/test dla każdego języka |
| `exec/terminal.rs` | prawdziwy terminal w workspace (`help`, `run`, `compile`, `exec`, `test`, pliki, procesy, historia) |
| `exec/testrun.rs` | testy niezależne od testowanego kodu: przykłady z polecenia + biblioteka przypadków (brzegowe, ujemne, duże) |
| `exec/analyze.rs` | rozpoznaje błędy gcc/clang/rustc/javac/go/python/node/java/SQL: kompilacja, wykonanie, timeout, pamięć, testy, brak środowiska |
| `exec/planner.rs` | plan zadania, którego kroki śledzą prawdziwe wyniki. Po porażce dochodzą kroki diagnozy i poprawki. |
| `exec/coder.rs` | pętla: generowanie → pliki → kompilacja → testy → diagnoza → poprawka (ograniczona liczbą prób i czasem) |
| `bin/aether_sql.rs` | wykonawca SQL w piaskownicy (SQLite), bo komputer może nie mieć `sqlite3` |
| `userdb/mod.rs` | baza: migracje, WAL, klucze obce, kopia, odtworzenie, kontrola integralności, maskowanie sekretów |
| `userdb/auth.rs` | rejestracja i logowanie (Argon2id), sesje (wygasające, odwoływalne), klucze API z uprawnieniami, sesja lokalnego użytkownika CLI |
| `userdb/store.rs` | `UserData`: wszystkie operacje na danych, każde zapytanie sparametryzowane i ograniczone do `user_id` sesji. Limity zasobów. |
| `memory.rs` | pamięć rozmów na bazie (import starej `memory.sqlite3` jednorazowo, bez usuwania pliku) |
| `api.rs`, `bin/aether_server.rs` | HTTP API + strumieniowanie (SSE) + interfejs WWW; opis: `docs/API.md` |
| `cli.rs` | polecenia AIM: `/terminal`, `/projekt`, `/zadania`, `/eksport`, `/kopia` |

Zmodyfikowane: `assistant.rs` (trasa `CodeLoop`, komponenty, Fastmode, kontynuacja), `generate.rs` (przerywanie, `Prompt::Continue`), `effort.rs` (Fastmode), `memory.rs`, `bin/aim.rs`, `lib.rs`, `Cargo.toml`.

## Języki i kompilatory na tym komputerze (polecenie `tools`, sprawdzone 2026-12-04)

| język | narzędzie | stan |
|---|---|---|
| C++ / C | g++ / gcc 15.2.0 | działa w piaskownicy |
| Python | Python 3.14.4 | działa |
| JavaScript | node v22.22.1 | działa |
| Java | javac / java 21.0.13 | działa |
| SQL | aether_sql (SQLite 3.54.1) | działa |
| Rust, Go, TypeScript | — | **niedostępne w piaskownicy**: Rust jest w `~/.cargo`, a piaskownica celowo nie montuje `/home`; Go i `tsc` nie są zainstalowane. Nic nie jest instalowane automatycznie. |

## Piaskownica i limity
Warstwy, od zewnątrz:
1. `systemd-run --user --scope` (cgroup v2): `MemoryMax`, `MemorySwapMax=0`, `TasksMax`, `CPUQuota`.
2. `bwrap`: nowe przestrzenie nazw user/pid/net/ipc/uts/cgroup; `/usr` tylko do odczytu; bez `/home` i `/etc` (z wyjątkiem plików linkera); prywatny `/tmp`; zapisywalny jest tylko katalog zadania.
3. `aether_runner`: rlimity (rozmiar pliku, otwarte pliki, czas CPU).

Domyślne limity:

| zasób | limit |
|---|---|
| czas | 10 s |
| RAM | 512 MB |
| procesy | 64 |
| plik | 64 MB |
| CPU | 2 rdzenie |
| wyjście | 64 KiB na strumień |
| sieć | wyłączona |

Limity użytkownika (`resource_limits`, ustawia administrator):

| zasób | limit |
|---|---|
| sesje terminala | 4 |
| RAM | 1536 MB |
| kompilacja | 60 s |
| uruchomienie | 10 s |
| workspace | 2048 MB |
| projekty | 50 |
| równoległe zadania | 2 |

Bez `systemd-run` piaskownica przechodzi na same rlimity, a bez `bwrap` uruchamianie kodu jest wyłączone. Status mówi to wprost.

Sprawdzone dziś na żywo przez HTTP API, jako zwykły użytkownik:

| próba | wynik |
|---|---|
| `os.listdir('/home')` | `FileNotFoundError` |
| `urlopen(...)` | błąd sieci |
| alokacja 2 GB | `Killed`, kod 137 przy ~516 MB |
| `while true` | zabite po 10 001 ms |
| `exec a.cpp` | kompilacja 72 ms, wynik `42` |
| `cat ../../../../etc/passwd` | odmowa: „wychodzi poza workspace” |

## Baza danych (SQLite, migracje `001_core`, `002_ui`)
- **Tabele:** `users`, `sessions`, `conversations` (+`pinned`), `messages` (+`metadata` JSON), `user_memory` (typy long_term/project/preference/technical/task; rodzaje fact/preference/hypothesis/unconfirmed; `superseded_by`), `user_preferences`, `projects`, `terminal_sessions`, `terminal_commands`, `terminal_results`, `user_files` (hash, rozmiar), `user_knowledge`, `api_keys`, `audit_logs`, `tasks` (plan, checkpoint, `needs_confirmation`), `resource_limits`, `schema_migrations`.
- **Indeksy** są po `(user_id, …)` dla każdej tabeli z danymi.
- **Hasła i tokeny:** hasła jako Argon2id; tokeny i klucze tylko jako SHA-256 (pokazywane raz).
- **Sekrety:** maskowane przed zapisem do historii terminala i logów.
- **Kopia i odtworzenie:** `Db::backup` (spójna kopia online), `restore`, `integrity_check`; w AIM polecenie `/kopia` (tylko właściciel). Eksport wszystkich danych użytkownika do JSON (`/eksport`, `GET /api/user/export`). Usunięcie konta wymaga potwierdzenia loginem i usuwa dane z bazy i z dysku.

## Izolacja użytkowników
- **Sesja:** `UserData` da się zbudować wyłącznie z `Session`, a `Session` tworzy tylko moduł `auth` (token, klucz API albo lokalny użytkownik CLI).
- **Brak wycieku istnienia:** cudze identyfikatory zachowują się jak nieistniejące (`404`), więc nie zdradzają ani treści, ani istnienia.
- **Terminal i procesy:** sesje terminala są kluczowane parą (użytkownik, sesja). Procesy mają etykietę `u<id>:`, więc zatrzymać można tylko własne.
- **Generowanie:** odpowiedzi do zatrzymania są przypisane do właściciela.
- **Sprawdzone testami:** testy przez API i HTTP próbują sięgnąć po cudze rozmowy, projekty, pliki, terminal, pamięć, zadania, wiadomości (ocena, obcinanie, kontynuacja) i wyszukiwanie. Wszystkie te próby kończą się odmową.

## Pamięć i projekty
- **Automatycznie zapisywane:**
  - każda wymiana idzie do bieżącej rozmowy;
  - fakty podane przez użytkownika trafiają do `user_memory`, a nowsza wartość zastępuje starszą;
  - zadania z pętli kodu (plan, wynik, katalog) trafiają do `tasks`, więc przeżywają zamknięcie sesji i można je wznowić: `/zadania wznow <id>`, `POST /api/tasks/{id}/resume`.
- **Wyszukiwanie** zwraca tylko wpisy związane z pytaniem.
- **Projekty:**
  - mają własny katalog w workspace i listę plików z hashami;
  - aktywny projekt jest pamiętany;
  - kod, który przeszedł testy (albo przynajmniej się uruchomił), zapisuje się w aktywnym projekcie.

## Wyniki testów (`cargo test --release -p aether-app`, 2026-12-04)
**102 testy, 0 błędów:** 82 w bibliotece, 7 testów API (w tym przez prawdziwy serwer HTTP) i 13 regresji rozmowy.

Obejmują między innymi:
- izolację systemu plików i sieci;
- timeout całego drzewa procesów;
- limit pamięci;
- rozpoznawanie błędów kompilacji;
- kompilację i uruchomienie Rust i C++ w piaskownicy (test pomija języki, których nie ma);
- pętlę kodu, która znajduje błąd, poprawia i testuje ponownie;
- migracje;
- kopię i odtworzenie bazy;
- izolację użytkowników;
- wznawianie zadań;
- usuwanie konta.

## Stan

**Ukończone:**
- workspace;
- terminal;
- piaskownica z limitami;
- Compiler Manager;
- niezależne testy;
- analiza błędów;
- planer;
- pętla kodu w AIM i API;
- osobista baza (wszystkie tabele ze specyfikacji);
- uwierzytelnianie, sesje i klucze API;
- izolacja;
- limity zasobów;
- audyt;
- eksport, kopia, odtworzenie i usuwanie konta;
- zadania wznawialne;
- wspólne API dla CLI i WWW;
- interfejs WWW czatu (`docs/raport-interfejs-web.md`).

**Częściowo:**
- **pamięć:** automatycznie zapisywane są fakty i zadania. Typy preference/technical/task da się zapisać przez API, ale asystent nie wyciąga ich sam z rozmowy.
- **języki:** Rust, Go i TypeScript są obsługiwane w kodzie, ale tu niedostępne (opis wyżej).
- **interfejs WWW:** jest czat. Panele projektów i terminala ze specyfikacji (§12) mają API, ale nie mają jeszcze widoku.

**Niezaimplementowane:**
- backend PostgreSQL: SQL jest przenośny, ale jest tylko SQLite;
- moduły w C++: całość w Ruście;
- automatyczne instalowanie kompilatorów (celowo).

## Znane ograniczenia
- Jakość kodu pisanego przez model (20,5 mln parametrów) jest niska. Pętla uczciwie to raportuje: „niezgodność z wymaganiami”, „przechodzi 0/5 testów”. Piaskownica i testy działają, brakuje modelu, który pisze poprawny kod.
- `systemd-run --user` wymaga sesji systemd użytkownika. Na serwerze bez niej limity cgroup zastępują rlimity.

## Uruchomienie
```bash
cargo build --release -p aether-app
target/release/aim                                   # terminal: /terminal help, /projekt, /zadania
target/release/aether_server --allow-register        # http://127.0.0.1:8787/ — interfejs WWW i API
```
Wymagane pakiety: `bubblewrap`, systemd (opcjonalnie, dla cgroup) oraz kompilatory języków, których chcesz używać.
