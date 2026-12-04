"""Corpus sources. Each writes JSON Lines: {"text", "source", "title", "url", "license"}.

Only openly licensed material is kept, and its license is recorded per document.
"""
from __future__ import annotations

import bz2
import codecs
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .wikitext import clean, iter_pages

USER_AGENT = "AETHER-corpus-builder/0.1 (personal non-commercial research project)"


def _get(url: str, headers: dict | None = None, timeout: float = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


# Wikimedia projects: dump name suffix → (site domain, license of the text)
WIKI_PROJECTS = {
    "wiki": ("wikipedia.org", "CC BY-SA 4.0"),
    "wikisource": ("wikisource.org", "CC BY-SA 4.0 / domena publiczna"),
    "wikibooks": ("wikibooks.org", "CC BY-SA 4.0"),
    "wikiquote": ("wikiquote.org", "CC BY-SA 4.0"),
    "wikinews": ("wikinews.org", "CC BY 2.5"),
    "wikivoyage": ("wikivoyage.org", "CC BY-SA 4.0"),
}


def fetch_wikipedia(out: Path, megabytes: int, lang: str = "pl", min_chars: int = 400, log=print,
                    project: str = "wiki") -> dict:
    """Read the multistream article dump of a Wikimedia project (`megabytes` = 0: the whole dump,
    otherwise only its first `megabytes` via an HTTP Range request).

    The multistream dump is a concatenation of independent bz2 streams (~100 pages each),
    so a prefix can be decompressed without downloading the whole file.
    License: see WIKI_PROJECTS (attribution = the page URL).
    """
    domain, license_ = WIKI_PROJECTS[project]
    source = f"wikipedia-{lang}" if project == "wiki" else f"{project}-{lang}"
    url = f"https://dumps.wikimedia.org/{lang}{project}/latest/{lang}{project}-latest-pages-articles-multistream.xml.bz2"
    out.parent.mkdir(parents=True, exist_ok=True)
    dec = bz2.BZ2Decompressor()
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf, downloaded, written, chars, t0 = "", 0, 0, 0, time.time()

    def decompress(data: bytes) -> bytes:
        nonlocal dec
        parts = []
        while data:
            parts.append(dec.decompress(data))
            if dec.eof:
                data, dec = dec.unused_data, bz2.BZ2Decompressor()
            else:
                data = b""
        return b"".join(parts)

    tmp = out.with_suffix(".jsonl.part")
    headers = {"Range": f"bytes=0-{megabytes * 2**20 - 1}"} if megabytes else {}
    with _get(url, headers, timeout=120) as resp, tmp.open("w", encoding="utf-8") as f:
        while chunk := resp.read(1 << 20):
            downloaded += len(chunk)
            buf += utf8.decode(decompress(chunk))
            cut = buf.rfind("</page>")
            if cut == -1:
                continue
            ready, buf = buf[:cut + 7], buf[cut + 7:]
            for title, wikitext in iter_pages(ready):
                text = clean(wikitext)
                if len(text) < min_chars:
                    continue
                f.write(json.dumps({"text": f"{title}\n\n{text}", "source": source, "title": title,
                                    "url": f"https://{lang}.{domain}/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                                    "license": license_}, ensure_ascii=False) + "\n")
                written += 1
                chars += len(text)
            if downloaded % (20 << 20) < (1 << 20):
                log(f"  {source}: {downloaded >> 20}/{megabytes or 'całość'} MB, {written} stron, "
                    f"{chars / 1e6:.0f}M znaków, {time.time() - t0:.0f}s")
    tmp.replace(out)  # only a complete download replaces the previous file
    return {"articles": written, "chars": chars, "downloaded_mb": downloaded >> 20}


def _wl_license(footer: str) -> str | None:
    """License of the work itself. Every footer also has a line about the *annotations* being under
    the Free Art License; that line must not be mistaken for the license of the text."""
    if "domenie publicznej" in footer:
        return "public domain"
    for line in footer.splitlines():
        low = line.lower()
        if "ten utwór" in low and ("wolnej sztuki" in low or "creative commons" in low):
            return line.strip()[:200]
    return None


def fetch_wolnelektury(out: Path, max_books: int | None = None, delay: float = 0.3, log=print) -> dict:
    """Polish literature from wolnelektury.pl (public domain or free licenses). Resumable: skips books already in `out`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    seen_paragraphs: set[bytes] = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            d = json.loads(line)
            done.add(d["url"])
            seen_paragraphs.update(_paragraph_hashes(d["text"]))
    with _get("https://wolnelektury.pl/api/books/") as r:
        books = json.load(r)
    stats = {"written": 0, "skipped_license": 0, "skipped_duplicate": 0, "errors": 0, "already": len(done)}
    with out.open("a", encoding="utf-8") as f:
        for n, b in enumerate(books):
            if max_books is not None and stats["written"] >= max_books:
                break
            if b["url"] in done:
                continue
            slug = b["href"].rstrip("/").rsplit("/", 1)[-1]
            try:
                with _get(f"https://wolnelektury.pl/media/book/txt/{slug}.txt") as r:
                    raw = r.read().decode("utf-8", errors="replace").replace("\r\n", "\n")
            except Exception:
                stats["errors"] += 1
                continue
            finally:
                time.sleep(delay)
            body, _, footer = raw.partition("\n-----\n")
            lic = _wl_license(footer)
            if lic is None:
                stats["skipped_license"] += 1
                continue
            hashes = _paragraph_hashes(body)
            # collections list both the whole book and its parts; keep each text once
            if hashes and sum(h in seen_paragraphs for h in hashes) > len(hashes) / 2:
                stats["skipped_duplicate"] += 1
                continue
            seen_paragraphs.update(hashes)
            f.write(json.dumps({"text": body.strip(), "source": "wolnelektury", "title": b["title"],
                                "author": b.get("author", ""), "url": b["url"], "license": lic},
                               ensure_ascii=False) + "\n")
            stats["written"] += 1
            if stats["written"] % 100 == 0:
                log(f"  wolnelektury: {n + 1}/{len(books)} sprawdzonych, {stats}")
    return stats


def _paragraph_hashes(text: str) -> list[bytes]:
    return [hashlib.blake2b(p.strip().encode(), digest_size=8).digest()
            for p in text.split("\n\n") if len(p.strip()) >= 200]
