# AETHER: interfejs WWW (raport, 2026-12-04)

`target/release/aether_server --allow-register` → **http://127.0.0.1:8787/**

Strona jest wbudowana w plik wykonywalny serwera (`include_str!` z `app/web`). Nie wymaga budowania frontendu, Node.js ani bibliotek z internetu.

## Moduły (`app/web/js`)

| moduł | plik | rola |
|---|---|---|
| UserManager | `user.js` | logowanie, rejestracja (gdy serwer pozwala), wylogowanie |
| SettingsManager | `settings.js` | ustawienia zapisywane lokalnie i w `user_preferences` na serwerze, okno Ustawień, eksport danych |
| PersistenceManager | `persistence.js` | szkice niewysłanych wiadomości (osobno dla każdej rozmowy) i ostatnio otwarta rozmowa |
| ConversationManager | `conversations.js` | panel boczny: grupy według daty (Przypięte, Dzisiaj, Wczoraj, 7 dni, 30 dni, miesiące), wyszukiwanie, zmiana nazwy, przypinanie, usuwanie |
| ChatManager | `chat.js` | historia (stronicowana), wysyłanie, pole wiadomości, akcje przy wiadomościach |
| StreamingManager | `streaming.js` | SSE przez `fetch` (z nagłówkiem Authorization) i Stop |
| ReasoningController, FastmodeController | `reasoning.js` | poziom rozumowania i Fastmode, wysyłane z każdą wiadomością |
| STTManager | `stt.js` | rozpoznawanie mowy (szczegóły niżej) |
| MessageProtocol | `render/protocol.js` | walidacja bloków `aether-msg/1` |
| MessageRenderer | `render/message.js` | komponenty |
| Markdown | `render/markdown.js` | bezpieczny Markdown → DOM |
| matematyka | `render/math.js` | TeX → MathML |

Backend: `api.rs` (trasy), `worker.rs` (wątek modelu, zdarzenia), `protocol.rs` (format wiadomości), `stt.rs`. Opis API: `docs/API.md`.

## Co działa (sprawdzone w Firefoksie bez okna, przez WebDriver: 23/23 sprawdzeń)
- **Logowanie i układ:**
  - ekran logowania;
  - panel boczny z historią;
  - powitanie „Hey, <login>. Ready to dive in?”;
  - pole wiadomości na środku, które po pierwszej wiadomości przechodzi na dół.
- **Poziomy rozumowania:**
  - menu 6 poziomów z opisami pobranymi z serwera;
  - wybór jest wysyłany do backendu (`effort`), który zmienia liczbę wariantów, fakty, weryfikację i budżet czasu;
  - niepoprawny poziom serwer odrzuca (`400`).
- **Fastmode:**
  - przełącznik obok selektora, z napisem „Fastmode · poziom”;
  - backend generuje wtedy jeden wariant, bez ponownych prób i weryfikacji;
  - panel „Myślenie” zaczyna się od informacji, że rozumowanie było ograniczone.
- **Prawdziwy streaming token po tokenie:**
  - zdarzenia przychodzą na bieżąco (zmierzone: rozłożone w czasie generowania, a nie paczką na końcu);
  - przy kilku wariantach widać szkic z podpisem „wariant N — szkic”, a ostateczną odpowiedź wybiera ranking;
  - renderowanie jest grupowane do klatek animacji;
  - widok nie przeskakuje, gdy czytasz wyżej.
- **Stop:**
  - przycisk wysyłania zmienia się w Stop, a serwer zatrzymuje model na następnym tokenie;
  - częściowa odpowiedź zostaje zapisana i oznaczona „zatrzymano”;
  - zamknięcie karty też przerywa generowanie (sprawdzone: następna odpowiedź nie czeka na porzuconą).
- **Statystyki pod odpowiedzią:**
  - czas, liczba tokenów, tok/s (tylko zmierzone przez backend), poziom, trasa i pewność;
  - powody pewności pojawiają się po najechaniu.
- **Akcje przy odpowiedzi:**
  - Kopiuj;
  - Wygeneruj ponownie (usuwa odpowiedź i pyta jeszcze raz);
  - Edytuj pytanie (usuwa późniejsze wiadomości, generuje nową odpowiedź);
  - **Kontynuuj**: model naprawdę pisze dalej od ostatniego tokena (`Prompt::Continue`), tylko dla swobodnego tekstu modelu;
  - dobra lub zła ocena, zapisana w metadanych wiadomości.
- **Bezpieczny Markdown:**
  - nagłówki, pogrubienie, kursywa, podkreślenie `++…++`, przekreślenie, wyróżnienie `==…==`;
  - kolor `[tekst]{.red}`;
  - listy zagnieżdżone i numerowane, listy zadań, cytaty, tabele, separatory;
  - linki: tylko http, https i mailto;
  - kod z podświetlaniem i kopiowaniem;
  - wzory `$…$` i `$$…$$` jako MathML.
- **Komponenty `aether-msg/1`:**
  - karta (info/success/warning/error), status, kod, wyjście terminala, testy, kroki, pasek postępu, statystyki;
  - tabela i porównanie, sekcja rozwijana, źródła, plik, obraz (tylko https lub data:image), przycisk (wysyła tekst), wskaźnik ładowania;
  - model może wstawić komponent blokiem ```` ```aether-component {json} ``` ````;
  - nieznany lub niepoprawny komponent wyświetla się jako tekst z wyjaśnieniem;
  - komponent w trakcie generowania pokazuje wskaźnik.
- **Bezpieczeństwo:**
  - nic z odpowiedzi nie trafia do `innerHTML`;
  - test potwierdził, że `<script>` i `javascript:` pokazują się jako zwykły tekst;
  - nagłówki: CSP `default-src 'none'; script-src 'self'…`, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy: no-referrer`.
- **Pole wiadomości:**
  - Enter wysyła, Shift+Enter dodaje nową linię (w Ustawieniach można przełączyć na Ctrl+Enter);
  - pole rośnie samo;
  - szkic przeżywa przełączenie rozmowy i odświeżenie strony.
- **Responsywność:**
  - przy szerokości telefonu (390 px) panel boczny jest wysuwany, jest górny pasek i nie ma przewijania w poziomie (sprawdzone);
  - tabele przewijają się w swoim pojemniku.
- **Długie rozmowy:**
  - historia jest doładowywana stronami po 30 przy przewijaniu w górę, z zachowaniem pozycji;
  - wiadomości mają `content-visibility: auto`, więc przeglądarka nie rysuje tych poza ekranem.
- **Skróty:** Ctrl+K otwiera wyszukiwanie, Ctrl+Shift+O zaczyna nową rozmowę.

## Rozpoznawanie mowy (STT)
AETHER nie ma własnego modelu mowy, więc moduł jest wymienny:
- **Silnik serwera (lokalny):**
  - whisper.cpp (`whisper-cli` + model `~/.aether/stt/*.bin`);
  - przeglądarka nagrywa dźwięk, zamienia go na WAV 16 kHz i wysyła do `POST /api/stt`;
  - obsługuje polski, angielski, niemiecki, francuski, hiszpański i wykrywanie automatyczne;
  - można anulować nagranie, a przy błędzie ponowić rozpoznanie tego samego nagrania;
  - rozpoznany tekst trafia do pola wiadomości, gdzie można go poprawić przed wysłaniem.
- **Silnik przeglądarki:** Web Speech API, tylko po włączeniu w Ustawieniach, bo Chrome wysyła wtedy dźwięk do Google.
- **Stan na tym komputerze:** whisper.cpp nie jest zainstalowany. Przycisk mikrofonu jest więc nieaktywny i w podpowiedzi wyjaśnia dlaczego, a API zwraca `501`.
  - Sprawdzone testami: odrzucanie złych danych, przekazywanie języka i pliku, zbieranie tekstu (z zastępczym programem w miejscu silnika).
  - **Nie sprawdzono rozpoznawania z prawdziwym silnikiem.** Żeby je włączyć: zbuduj whisper.cpp, połóż `whisper-cli` w `PATH` i model (np. `ggml-base.bin`) w `~/.aether/stt/`.

## Czego nie ma
- **Załączniki plików w czacie:** backend nie przyjmuje plików do rozmowy, więc nie ma też przycisku. Pliki projektu obsługuje `/api/projects/{id}/files`.
- **Panele projektów i terminala w WWW** (§12 specyfikacji środowiska): API istnieje, widoku jeszcze nie ma.
- **Historia wersji odpowiedzi** (przełączanie 1/2 po ponownym generowaniu): poprzednia odpowiedź jest usuwana, a nie przechowywana obok nowej.
