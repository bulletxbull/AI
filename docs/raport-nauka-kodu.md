# Nauka pisania kodu z projektów open source (2026-12-01)

## Dane
- Źródło: korpus kodu z ~41 projektów z GitHuba na licencjach permisywnych (MIT, Apache-2.0, BSD, …) oraz biblioteka standardowa Pythona. Licencja jest zapisana przy każdym przykładzie.
- Narzędzie: `aether_data code-sft` (Rust, tree-sitter). Pary „opis → funkcja” powstają z docstringów w Pythonie i komentarzy `///` w Ruście.
- Filtr (wersja 2): tylko samodzielne funkcje publiczne. Odrzucone są funkcje testowe (`test…`), prywatne (`_…`) i metody z `self`/`cls`. Wynik: 6987 funkcji w Pythonie i 1060 w Ruście.
- Mieszanka SFT (`aether_data mix`): pary kodu + 12 000 rozmów, żeby model nie zapomniał rozmawiać.

## Wyniki (12 poleceń, pełny potok AIM, effort HIGH; `benchmarks/kod-*.md`)

| model | odpowiedź zawiera kod | poprawna składnia (tree-sitter) | robi to, o co proszono |
|---|---:|---:|---|
| przed: model rozmowy bez przykładów kodu | 7/12* | **0/12** | 0/12 |
| SFT #1: 29 440 par (z testami i metodami) | 12/12 | 11/12 | 0/12: głównie funkcje testowe |
| SFT #2: 8 446 samodzielnych funkcji, 2 epoki | 12/12 | **12/12** | ~0/12: funkcje na temat, ale błędne (np. `a + b * (a - b)` dla „dodaje dwie liczby”) |

\* przed poprawką rozpoznawania prozy część „kodu” była zwykłym tekstem.

## Wnioski
- Model nauczył się **formy**: poprawnej składni, sygnatur i samodzielnych funkcji.
- Nie nauczył się **treści**: kod nie realizuje polecenia. Przyczyny:
  - rozmiar modelu (20,5 mln parametrów);
  - pretrening jest dopiero w połowie;
  - opisy w danych są po angielsku, a polecenia po polsku.
- System mówi to uczciwie: pewność dla kodu niepasującego do polecenia to LOW, a MEDIUM tylko przy poprawnej składni i pojęciach z polecenia w kodzie. Kod nie jest uruchamiany.

## Co może realnie pomóc dalej
1. Dokończenie pretreningu i wieczorne SFT (dane kodu w wersji 2 już w nim są).
2. Polskie opisy dla par kodu (tłumaczenie słownikowe nazw i opisów na pojęcia: add → dodaje, reverse → odwraca …).
3. Sprawdzanie kodu przez wykonanie testów w sandboksie (bubblewrap jest gotowy). Wymaga interpretera danego języka jako narzędzia zewnętrznego.
4. Większy model (preset `m`, 40 mln) w kolejnym pretreningu.
