"""Terminal rendering for AIM: colors, layout, word-wrapped streaming, reasoning blocks."""
from __future__ import annotations

import os
import shutil
import sys
import textwrap

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str) -> str:
    return f"\033[{code}m" if COLOR else ""


R = _c("0")
BOLD = _c("1")
DIM = _c("2")
ITAL = _c("3")
ACCENT = _c("38;5;81")    # cyan
ACCENT2 = _c("38;5;141")  # violet
OK = _c("38;5;78")        # green
WARN = _c("38;5;214")     # amber
BAD = _c("38;5;203")      # red
MUTED = _c("38;5;245")    # grey
TEXT = _c("38;5;253")

EFFORT_COLORS = {"low": _c("38;5;245"), "medium": _c("38;5;81"), "high": _c("38;5;78"),
                 "very-high": _c("38;5;221"), "max": _c("38;5;208"), "ultra": _c("38;5;201")}

ICONS = {"pamięć": ("↺", ACCENT2), "niepewność": ("⚠", WARN), "rezygnacja": ("∅", WARN), "rozszerzenie": ("⤷", ACCENT), "rozmowa": ("◌", ACCENT2), "analiza": ("◆", ACCENT2), "fakt": ("≡", ACCENT), "obliczenie": ("∑", OK), "luka": ("∅", WARN),
         "kandydat": ("◇", MUTED), "wybór": ("★", WARN), "sprawdzenie": ("✓", OK)}


def width() -> int:
    return max(40, min(shutil.get_terminal_size((100, 24)).columns, 110))


def rl(s: str) -> str:
    """Wrap escape codes for readline so it measures the prompt correctly (line editing stays aligned)."""
    if not COLOR:
        return s
    out, i = [], 0
    while i < len(s):
        if s[i] == "\033":
            j = s.index("m", i) + 1
            out.append("\001" + s[i:j] + "\002")
            i = j
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: max(0, n - 1)] + "…"


def bar(value: float, cells: int = 5) -> str:
    """Square-root scale, so the small probabilities typical of a small model are still distinguishable."""
    full = max(0, min(cells, round((max(0.0, value) ** 0.5) * cells)))
    return "▰" * full + "▱" * (cells - full)


def confidence_label(p: float | None) -> str:
    if p is None:
        return ""
    if p >= 0.5:
        return f"{OK}●●●{R}{MUTED} wysoka"
    if p >= 0.25:
        return f"{WARN}●●○{R}{MUTED} średnia"
    return f"{BAD}●○○{R}{MUTED} niska"


def banner(lines: list[str], title: str = "AETHER") -> str:
    w = min(width(), 84)
    inner = w - 4
    top = f"{ACCENT}╭─ {BOLD}{title}{R}{ACCENT} " + "─" * (w - len(title) - 5) + f"╮{R}"
    body = []
    for ln in lines:
        visible = _strip(ln)
        pad = max(0, inner - len(visible))
        body.append(f"{ACCENT}│{R} {ln}{' ' * pad} {ACCENT}│{R}")
    bottom = f"{ACCENT}╰" + "─" * (w - 2) + f"╯{R}"
    return "\n".join([top, *body, bottom])


def _strip(s: str) -> str:
    import re
    return re.sub(r"\033\[[0-9;]*m", "", s)


TOKEN_STYLES = (_c("48;5;236"), _c("48;5;24"))  # alternating backgrounds that make token boundaries visible


class WrapWriter:
    """Streams text to the terminal with word wrapping and a left margin. A word may be made of several
    pieces in different styles (one token is often only part of a word)."""

    def __init__(self, indent: int = 2, out=sys.stdout):
        self.indent, self.out = indent, out
        self.width = width() - 1
        self.col = 0
        self.word: list[tuple[str, str]] = []  # (text, style) segments of the word being built

    def _newline(self):
        self.out.write("\n" + " " * self.indent)
        self.col = self.indent

    def start(self):
        self.out.write(" " * self.indent)
        self.col = self.indent

    def _word_len(self) -> int:
        return sum(len(t) for t, _ in self.word)

    def write(self, text: str, style: str = ""):
        for ch in text:
            if ch == "\n":
                self._flush_word()
                self._newline()
            elif ch == " ":
                self._flush_word()
                if self.col >= self.width:
                    self._newline()
                elif self.col > self.indent:
                    self.out.write(f"{style} {R}" if style.startswith("\033[48") else " ")
                    self.col += 1
            else:
                if self.word and self.word[-1][1] == style:
                    self.word[-1] = (self.word[-1][0] + ch, style)
                else:
                    self.word.append((ch, style))
                if self._word_len() > self.width - self.indent:  # very long token (URL, code): hard break
                    self._flush_word()
        self.out.flush()

    def _flush_word(self):
        if not self.word:
            return
        n = self._word_len()
        if self.col + n > self.width and self.col > self.indent:
            self._newline()
        self.out.write("".join(f"{st}{t}{R if st else ''}" for t, st in self.word))
        self.col += n
        self.word = []

    def end(self, style: str = ""):
        self._flush_word()
        self.out.write(R + "\n")
        self.out.flush()


def step_line(step) -> str:
    """One line of the reasoning block, clipped to the terminal width."""
    w = width() - 8
    icon, color = ICONS.get(step.kind, ("·", MUTED))
    d = step.data
    if step.kind == "analiza":
        body = f"{MUTED}pojęcia:{R} {clip(step.text, w - 10)}"
    elif step.kind == "fakt":
        title, _, rest = step.text.partition(" — ")
        if rest.startswith(title):  # article text usually opens with its own title
            rest = rest[len(title):].lstrip(" ,–-")
        body = f"{ACCENT}[{d.get('n')}]{R} {BOLD}{clip(title, 40)}{R} {MUTED}{clip(rest, max(10, w - len(title) - 6))}{R}"
    elif step.kind == "obliczenie":
        body = f"{OK}{step.text}{R}  {MUTED}obliczone dokładnie{R}"
    elif step.kind == "pamięć":
        body = f"{ACCENT2}{clip(step.text, w)}{R}"
    elif step.kind == "niepewność":
        body = f"{WARN}{clip(step.text, w)}{R}"
    elif step.kind == "rezygnacja":
        body = f"{WARN}{step.text}{R}"
    elif step.kind == "rozszerzenie":
        body = f"{MUTED}{clip(step.text, w)}{R}"
    elif step.kind == "rozmowa":
        body = f"{MUTED}{step.text}{R}"
    elif step.kind == "luka":
        body = f"{WARN}{step.text}{R}"
    elif step.kind == "kandydat":
        flags = []
        if d.get("quality", 0) <= -1.0:
            flags.append(f"{BAD}⚠ słaby tekst{R}")
        g = d.get("grounding")
        src = f"źródła {g:4.0%}" if g is not None else "źródła   –"
        sup = d.get("support")
        ver = f"oparte{sup:4.0%}  " if sup is not None else ""
        head = f"{d['n']:>2} {bar(d['confidence'])} {d['confidence']:.2f}  {src}  {ver}"
        snippet = clip(step.text, max(10, w - len(head) - (14 if flags else 0)))
        body = f"{MUTED}{head}{R}{snippet} {' '.join(flags)}"
    elif step.kind == "wybór":
        body = f"{WARN}wybrano wariant {d.get('n')}{R} {MUTED}(ocena {d.get('score', 0):.2f}){R}"
    elif step.kind == "sprawdzenie":
        mark = f"{OK}✔ oparte na źródle{R}" if d.get("ok") else f"{WARN}? bez oparcia w źródłach{R}"
        body = f"{mark} {MUTED}{clip(step.text, w - 22)}{R}"
    else:
        body = clip(step.text, w)
    if step.kind == "sprawdzenie":
        return f"  {MUTED}│{R} {body}"
    return f"  {MUTED}│{R} {color}{icon}{R} {body}"


def wrap_block(text: str, indent: int = 4, style: str = "") -> str:
    w = width() - indent - 1
    out = []
    for para in text.split("\n"):
        lines = textwrap.wrap(para.strip(), w) or [""]
        out += [" " * indent + f"{style}{ln}{R if style else ''}" for ln in lines]
    return "\n".join(out)
