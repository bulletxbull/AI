"""MediaWiki markup → plain text, and page extraction from XML dumps."""
from __future__ import annotations

import html
import re
from xml.sax.saxutils import unescape as xml_unescape

DROP_LINK_PREFIXES = ("plik:", "file:", "image:", "grafika:", "kategoria:", "category:", "media:")
TAIL_SECTIONS = re.compile(r"^==+\s*(Przypisy|Bibliografia|Linki zewnętrzne|Zobacz też|References|External links|"
                           r"See also|Uwagi|Literatura)\s*==+\s*$", re.MULTILINE | re.IGNORECASE)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
BLOCK_TAGS = re.compile(r"<(math|gallery|timeline|score|syntaxhighlight|source|code|pre|imagemap|mapframe|chem)"
                        r"\b[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
EXT_LINK = re.compile(r"\[(?:https?:)?//[^\s\]]+\s*([^\]]*)\]")
HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
TAG = re.compile(r"</?[a-zA-Z][^>]*>")
MAGIC = re.compile(r"__[A-ZĄĆĘŁŃÓŚŹŻ]+__")
LIST_MARK = re.compile(r"^[*#:;]+\s*", re.MULTILINE)
BLANKS = re.compile(r"\n{3,}")


def _remove_nested(text: str, open_: str, close: str) -> str:
    """Remove balanced open_…close spans (templates {{…}}, tables {|…|}), including nested ones."""
    out, depth, i, start = [], 0, 0, 0
    n = len(text)
    while i < n:
        if text.startswith(open_, i):
            if depth == 0:
                out.append(text[start:i])
            depth += 1
            i += len(open_)
        elif depth and text.startswith(close, i):
            depth -= 1
            i += len(close)
            if depth == 0:
                start = i
        else:
            i += 1
    if depth == 0:
        out.append(text[start:])
    return "".join(out)


def _link(m: re.Match) -> str:
    inner = m.group(1)
    target = inner.split("|", 1)[0].strip().lower()
    if target.startswith(DROP_LINK_PREFIXES) or re.match(r"^[a-z\-]{2,12}:", target):
        return ""  # files, categories, interwiki
    return inner.rsplit("|", 1)[-1]


def clean(wikitext: str) -> str:
    t = wikitext
    m = TAIL_SECTIONS.search(t)
    if m:
        t = t[:m.start()]
    t = COMMENT.sub("", t)
    t = REF.sub("", t)
    t = BLOCK_TAGS.sub("", t)
    t = _remove_nested(t, "{{", "}}")
    t = _remove_nested(t, "{|", "|}")
    for _ in range(4):  # links nest inside file captions
        t, n = LINK.subn(_link, t)
        if not n:
            break
    t = EXT_LINK.sub(r"\1", t)
    t = t.replace("'''", "").replace("''", "")
    t = HEADING.sub(r"\1", t)
    t = TAG.sub("", t)
    t = MAGIC.sub("", t)
    t = LIST_MARK.sub("", t)
    t = html.unescape(t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if not ln.startswith(("|", "!", "{", "}"))]
    return BLANKS.sub("\n\n", "\n".join(lines)).strip()


PAGE = re.compile(r"<page>(.*?)</page>", re.DOTALL)
TITLE = re.compile(r"<title>(.*?)</title>")
NS = re.compile(r"<ns>(\d+)</ns>")
TEXT = re.compile(r"<text\b[^>]*>(.*?)</text>", re.DOTALL)


def iter_pages(xml: str):
    """Yield (title, wikitext) for main-namespace, non-redirect pages in an XML fragment."""
    for m in PAGE.finditer(xml):
        body = m.group(1)
        ns = NS.search(body)
        if not ns or ns.group(1) != "0" or "<redirect" in body:
            continue
        title, text = TITLE.search(body), TEXT.search(body)
        if title and text:
            yield xml_unescape(title.group(1), {"&quot;": '"'}), xml_unescape(text.group(1), {"&quot;": '"'})
