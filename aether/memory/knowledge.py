"""Knowledge index: full-text search over the corpus (Wikipedia paragraphs), used by reasoning level ≥ 1.

SQLite FTS5 with diacritics folded. Polish is heavily inflected ("Kraków", "Krakowa", "Krakowie"), so
query words are matched by a prefix (a crude but effective stem): the word minus its last two letters,
4–6 letters long ("Wisła" → wisł*, "Kraków" → krako*, "Krakowie" → krakow*). Chunks containing all query terms are
preferred; if there are none, any term may match. Titles weigh 3× more than body text in BM25.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("""
a aby ale albo ani bardzo bez by być był była było były będzie co czy czyli dla do gdy gdzie go i ich ile
im inne jak jaka jaki jakie jako je jego jej jest jestem jeszcze jeśli już ją kiedy kto która które którego
której który których ma mają mi mnie mu na nad nam nas nie nim niż no o od oraz po pod przed przez przy
się sobie są ta tak tam te tego tej ten też to tu tylko tym u w we więc z za ze że żeby oraz lub czym czego
jakim kim kogo komu ty ja my wy on ona ono oni one mój twój nasz wasz swój the of and to in is was for on
with as by at an be this that from it or are which what who how why when where powiedz napisz opisz
wiesz wiem wiedzieć możesz można mogę chcę chcesz proszę opowiedz wyjaśnij wytłumacz podaj dlaczego
czemu kiedy ile jakie jakiej jakich którzy coś ktoś trochę dużo mało bardziej najbardziej temat tego
ciebie cię tobie tobą mną mi mnie nią niej nich nimi mój moja moje twoja twoje
działa działają robi robią oznacza znaczy nazywa wygląda powstał powstała powstało leży leżą znajduje mieści
odbyła odbył odbyło został została zostało zostały miał miała miało mam masz mamy
""".split())


def fold(text: str) -> str:
    """Lowercase and strip diacritics the same way SQLite's unicode61 tokenizer does: letters with a
    Unicode decomposition lose their accent (ą→a, ó→o, ś→s), while ł has none and stays ł."""
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


ROMAN = re.compile(r"^(II|III|IV|VI|VII|VIII|IX|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX|XXI)$")


def key_terms(text: str, max_terms: int = 12) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"\w+", text):
        w = raw.lower()
        if ROMAN.match(raw):  # "II wojna światowa": the numeral is what distinguishes it
            if w not in out:
                out.append(w)
            continue
        if len(w) < 3 or w in STOPWORDS or w.isdigit() and len(w) < 3:
            continue
        if w not in out:
            out.append(w)
    return out[:max_terms]


def stem(word: str) -> str:
    w = fold(word)
    if len(w) >= 5:  # wisła → wisł*, kraków → krako* (not krak*, which would match Kraken), krakowie → krakow*
        return w[:min(6, max(4, len(w) - 1 if len(w) <= 6 else 6))]
    return w[:3] if len(w) == 4 else w  # "pana" → pan*, "tatr" → tat*


def _chunks(doc: dict, chunk_chars: int) -> list[tuple]:
    """Split a document into paragraphs merged up to ~chunk_chars, each tagged with its source and license."""
    title, body = doc.get("title", ""), doc["text"]
    if body.startswith(title):
        body = body[len(title):]
    tag = (doc.get("url", ""), doc.get("source", ""), doc.get("license", ""))
    out, buf = [], ""
    for para in body.split("\n"):
        para = para.strip()
        if not para:
            continue
        if buf and len(buf) + len(para) > chunk_chars:
            out.append((title, buf, *tag))
            buf = ""
        buf = f"{buf}\n{para}" if buf else para
    if buf:
        out.append((title, buf, *tag))
    return out


def same_lemma(title_word: str, query_word: str) -> bool:
    """Crude test that a (nominative) title word and an inflected query word are forms of one word:
    Kraków ~ Krakowie, Wisła ~ Wisły, Tatry ~ Tatr, Pan ~ Pana; but not Krakowiak ~ Krakowie."""
    w, u = title_word, query_word
    if w == u:
        return True
    cp = 0
    for a, b in zip(w, u):
        if a != b:
            break
        cp += 1
    if cp < 3:
        return False
    if len(w) > len(u):  # title longer than the query form: only a dropped final vowel (Tatry ~ Tatr)
        return len(w) - len(u) == 1 and cp == len(u) and w[-1] in "aeiouy"
    # query form longer or equal: only a vowel ending of the title may change (Wisła ~ Wisły), not a consonant
    # (Krakon ≁ Kraków)
    return cp >= len(w) - 2 and all(c in "aeiouy" for c in w[cp:])


@dataclass
class Hit:
    title: str
    text: str
    url: str
    source: str
    license: str
    score: float


class KnowledgeIndex:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._create()

    def _create(self) -> None:
        self.db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(title, text, url UNINDEXED, source UNINDEXED, "
            "license UNINDEXED, tokenize='unicode61 remove_diacritics 2', prefix='4 5 6')")

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def build(self, jsonl_files: list[Path], chunk_chars: int = 700, log=print) -> dict:
        """(Re)build the index from corpus files. Paragraphs are merged up to ~chunk_chars."""
        t0 = time.time()
        with self.db:
            self.db.execute("DROP TABLE IF EXISTS chunks")
            self._create()
        n_docs = n_chunks = 0
        batch: list[tuple] = []
        for path in jsonl_files:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    batch.extend(_chunks(json.loads(line), chunk_chars))
                    n_docs += 1
                    if len(batch) >= 20_000:
                        self._insert(batch)
                        n_chunks += len(batch)
                        batch = []
                        log(f"  indeks: {n_docs} dokumentów, {n_chunks} fragmentów, {time.time() - t0:.0f}s")
        self._insert(batch)
        n_chunks += len(batch)
        with self.db:
            self.db.execute("INSERT INTO chunks(chunks) VALUES('optimize')")
        return {"documents": n_docs, "chunks": n_chunks, "seconds": round(time.time() - t0)}

    def _insert(self, rows: list[tuple]) -> None:
        with self.db:
            self.db.executemany("INSERT INTO chunks(title, text, url, source, license) VALUES (?,?,?,?,?)", rows)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        terms = key_terms(query)
        if not terms:
            return []
        parts = [f'"{stem(w)}"*' if len(w) >= 4 and not ROMAN.match(w.upper()) else f'"{fold(w)}"' for w in terms]
        try:
            hits = self._title_leads(parts, [fold(w) for w in terms], qwords_raw=terms)
            if hits:
                # an article about exactly what was asked: read further in it instead of mixing in other articles
                more = self.db.execute(
                    "SELECT title, text, url, source, license FROM chunks WHERE title = ? ORDER BY rowid LIMIT ?",
                    (hits[0].title, k + 1)).fetchall()
                seen = {h.text for h in hits}
                for r in more:
                    if len(hits) >= k:
                        break
                    if r[1] not in seen:
                        hits.append(Hit(*r, score=float("inf")))
                        seen.add(r[1])
                return hits[:k]
            rows: list = []
            for joiner in (" AND ", " OR "):  # all terms first; any term as a fallback
                rows = self.db.execute(
                    "SELECT title, text, url, source, license, bm25(chunks, 3.0, 1.0) AS r FROM chunks "
                    "WHERE chunks MATCH ? ORDER BY r LIMIT ?", (joiner.join(parts), 4 * k)).fetchall()
                if rows or len(parts) == 1:
                    break
        except sqlite3.OperationalError:
            return []
        stems = [stem(w) if len(w) >= 4 else fold(w) for w in terms]

        def coverage(title: str, text: str) -> float:
            words = {fold(w) for w in re.findall(r"\w+", f"{title} {text}")}
            return sum(any(w.startswith(s) for w in words) for s in stems) / len(stems)
        # a fragment matching only one of several query words is usually off-topic (OR fallback)
        min_cov = 1.0 if len(stems) <= 2 else 0.6
        rows = [r for r in rows if coverage(r[0], r[1]) >= min_cov]
        per_title: dict[str, int] = {}
        seen = {h.text for h in hits}
        for h in hits:
            per_title[h.title] = per_title.get(h.title, 0) + 1
        for r in rows:  # keep results diverse: at most two fragments per article
            if r[1] in seen or per_title.get(r[0], 0) >= 2:
                continue
            seen.add(r[1])
            per_title[r[0]] = per_title.get(r[0], 0) + 1
            hits.append(Hit(*r[:5], score=-r[5]))
        return hits[:k]

    def _title_leads(self, parts: list[str], qwords: list[str], max_titles: int = 2,
                     qwords_raw: list[str] | None = None) -> list[Hit]:
        qwords_raw = qwords_raw or qwords
        """Articles whose whole title is made of query concepts ("Kraków", "Pan Tadeusz"): their lead paragraph."""
        def covered(title: str) -> int:
            """Number of title words if every title word is a form of some query word, else 0."""
            raw_words = re.findall(r"\w+", title)
            words = [fold(w) for w in raw_words if ROMAN.match(w) or (len(w) >= 3 and w.lower() not in STOPWORDS)]
            return len(words) if words and all(any(same_lemma(w, q) for q in qwords) for w in words) else 0

        rows = self.db.execute("SELECT title, min(rowid) FROM chunks WHERE chunks MATCH ? GROUP BY title LIMIT 500",
                               ("title : (" + " OR ".join("^" + p for p in parts) + ")",)).fetchall()
        def exact(title: str) -> int:
            """Title words matching a query word with diacritics intact (Kraków beats the village Krąków)."""
            low = [w.lower() for w in qwords_raw]
            words = re.findall(r"\w+", title.lower())
            equal = sum(w in low for w in words)  # identical word forms count most ("światowa" ≠ "światów")
            close = sum(any(q.startswith(w[:max(3, len(w) - 2)]) for q in low) for w in words)
            return equal * 100 + close

        scored = [(covered(t), exact(t), t, rowid) for t, rowid in rows]
        best = max(((c, e) for c, e, _, _ in scored if c), default=(0, 0))
        # only the most specific matches ("Pan Tadeusz" beats "Tadeusz"), spelled like the question
        titles = [(t, rowid) for c, e, t, rowid in sorted(scored, key=lambda x: (-x[0], -x[1], x[3]))
                  if c and (c, e) == best]
        titles = titles[:max_titles]
        out = []
        for title, rowid in titles:
            r = self.db.execute("SELECT title, text, url, source, license FROM chunks WHERE rowid = ?", (rowid,)).fetchone()
            out.append(Hit(*r, score=float("inf")))
        return out
