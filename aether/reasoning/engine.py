"""Reasoning levels: what AETHER does before and after the model writes, all of it visible to the user.

  0  szybki      answer directly
  1  fakty       exact arithmetic when the question contains any; find relevant facts (knowledge index +
                 long-term memory) and put them in the model's context — a small model copies from context
                 far better than it recalls from its weights
  2  porównanie  + sample several candidate answers from the same context and pick the best one by the
                 model's confidence, agreement with the facts, and text quality (no loops, same language)
  3  weryfikacja + a per-sentence check of the chosen answer against the sources

Nothing here pretends to be more than it is: each step reports what was actually computed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterator

from ..lm.sft_data import facts_message, sentences
from ..memory.knowledge import KnowledgeIndex, key_terms, stem
from .calc import find_calculations, is_pure_calculation

LEVELS = {0: "szybki", 1: "fakty", 2: "porównanie", 3: "weryfikacja"}


@dataclass(frozen=True)
class Effort:
    """How much work goes into one answer. Each step up adds real computation."""
    name: str
    label: str
    level: int            # 0 direct · 1 facts · 2 candidates · 3 + verification
    candidates: int       # how many answers are sampled and compared
    facts: int            # how many facts are retrieved
    expand: bool = False  # second retrieval round with terms from the first facts
    two_temps: bool = False  # half the candidates sampled cooler (less random) for diversity of style
    description: str = ""


EFFORTS: dict[str, Effort] = {e.name: e for e in (
    Effort("low", "LOW", 0, 1, 0, description="odpowiedź od razu"),
    Effort("medium", "MEDIUM", 1, 1, 3, description="3 fakty z wiedzy i pamięci, dokładne obliczenia"),
    Effort("high", "HIGH", 2, 4, 3, description="+ 4 warianty, wybór najlepszego"),
    Effort("very-high", "VERY HIGH", 2, 8, 4, description="4 fakty, 8 wariantów"),
    Effort("max", "MAX", 3, 12, 5,
           description="5 faktów, 12 wariantów sprawdzanych w źródłach (potwierdzenie wpływa na wybór)"),
    Effort("ultra", "ULTRA", 3, 16, 5, expand=True, two_temps=True,
           description="+ rozszerzone wyszukiwanie, 16 wariantów w dwóch temperaturach"),
)}
EFFORT_ALIASES = {"niski": "low", "średni": "medium", "sredni": "medium", "wysoki": "high",
                  "very": "very-high", "veryhigh": "very-high", "very_high": "very-high", "bardzo-wysoki": "very-high",
                  "ultra": "ultra",  # there is deliberately no "maximum" level
                  "0": "low", "1": "medium", "2": "high", "3": "max"}


def effort_from(name: str) -> Effort | None:
    key = name.strip().lower().replace(" ", "-")
    key = EFFORT_ALIASES.get(key, key)
    return EFFORTS.get(key)


EFFORT_FOR_LEVEL = {0: "low", 1: "medium", 2: "high", 3: "max"}
REPEAT_PENALTY = 1.3
LOW_CONFIDENCE = 0.25
DONT_KNOW = re.compile(r"nie wiem|nie mam wiarygodnych|dotyczą czegoś innego|nie ma informacji|nie odpowiem pewnie")


@dataclass
class Step:
    kind: str     # analiza | fakt | obliczenie | luka | kandydat | wybór | sprawdzenie | podsumowanie
    text: str
    data: dict = field(default_factory=dict)


@dataclass
class Candidate:
    text: str
    mean_logprob: float
    grounding: float | None
    quality: float
    score: float


@dataclass
class Source:
    title: str
    text: str
    url: str
    license: str
    exact: bool = False   # the article is about exactly what was asked


@dataclass
class Result:
    text: str
    level: int
    steps: list[Step] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    support: float | None = None     # fraction of answer sentences confirmed by sources (level 3)
    confidence: float | None = None  # exp(mean token log-probability) of the delivered answer
    computed: bool = False           # answer comes from exact calculation, not from the model
    echo_prompt: bool = False        # text mode: the answer continues the user's words
    effort: str = ""
    low_confidence: bool = False     # the model's best attempt is shown, but it is likely wrong
    pieces: list[str] = field(default_factory=list)  # the answer as generated, token by token
    topic: list[str] = field(default_factory=list)   # key terms of the (effective) question
    followup_of: str = ""            # previous question this one was read as a follow-up to
    streamed: bool = False           # text was already delivered through on_token


def content_stems(text: str) -> set[str]:
    return {stem(w) for w in key_terms(text, max_terms=1000) if len(w) > 3}


def grounding(answer: str, fact_stems: set[str] | list[set[str]]) -> float | None:
    """Share of the answer's content words found in the facts. Given a list of per-fact stem sets,
    the best single fact counts: words scattered over unrelated facts do not add up."""
    words = content_stems(answer)
    sets = fact_stems if isinstance(fact_stems, list) else [fact_stems]
    sets = [f for f in sets if f]
    if not words or not sets:
        return None
    return max(len(words & f) / len(words) for f in sets)


def proper_nouns(sentence: str) -> set[str]:
    """Capitalised words (names of places, people, …). The first word of a sentence is capitalised anyway,
    so it counts only when it is not a common word — erring on the strict side."""
    from ..memory.knowledge import STOPWORDS
    words = re.findall(r"\w+", sentence)
    names = {stem(w) for w in words[1:] if w[:1].isupper() and len(w) > 2}
    if words and words[0][:1].isupper() and len(words[0]) > 3 and words[0].lower() not in STOPWORDS:
        names.add(stem(words[0]))
    return names


def confirmed_by(sentence: str, facts_stems: list[set[str]]) -> bool:
    """A sentence counts as source-based only if one single fact contains most of its content words and
    every name it mentions — "a club in Warsaw" is not supported by an article about Kraków.
    This is a lexical check, not proof: a wrong relation between correct words is not detected."""
    words = content_stems(sentence)
    if len(words) < 2:
        return False
    names = proper_nouns(sentence)
    for f in facts_stems:
        if len(words & f) / len(words) >= 0.6 and names <= f:
            return True
    return False


def symbol_ratio(text: str) -> float:
    """Share of characters typical of code/markup rather than prose."""
    if not text:
        return 0.0
    return sum(c in "(){}[]_=<>\\|#$@*/;\"'`" for c in text) / len(text)


def quality(text: str, tokens: list[int], prompt: str, small_talk: bool = False) -> float:
    """0 = fine; negative = degenerate. Penalizes loops (few distinct 3-grams), runs of one character,
    and switching from prose to code-like text."""
    q = 0.0
    if len(tokens) >= 6:
        grams = list(zip(tokens, tokens[1:], tokens[2:]))
        q -= 3.0 * (1.0 - len(set(grams)) / len(grams))
    if re.search(r"(.)\1{5,}", text):
        q -= 1.5
    if symbol_ratio(prompt) < 0.05 and symbol_ratio(text) > 0.08:
        q -= 2.0 * min(1.0, symbol_ratio(text) / 0.2)
    if len(text.strip()) < 3:
        q -= 2.0
    if small_talk and re.search(r"źród|fakt|informacj|haśle", text.lower()):
        q -= 2.0  # no facts were given in small talk: talking about "the sources" would be made up
    if small_talk and re.search(r" – |położon|województw|\((ang|niem|łac)\.|\bur\.|\bgmin", text):
        q -= 2.0  # an encyclopedia-style entry is not a reply in a conversation
    letters = [c for c in text if c.isalpha()]
    prompt_letters = [c for c in prompt if c.isalpha()]
    if letters and (not prompt_letters or all(ord(c) < 0x250 for c in prompt_letters)):
        foreign = sum(ord(c) >= 0x250 for c in letters) / len(letters)  # beyond Latin (Cyrillic, CJK, …)
        q -= 3.0 * foreign
    return q


def until_paragraph(pairs: Iterator[tuple[int, float]], decode, min_chars: int = 40, soft_tokens: int = 60):
    """Pass (token, logprob) pairs through until a natural end: a blank line after at least `min_chars`
    characters, or — once `soft_tokens` tokens have been produced — the end of the current sentence.
    Answers then end on a complete sentence instead of being cut mid-word by the token limit."""
    ids: list[int] = []
    for t, lp in pairs:
        ids.append(t)
        text = decode(ids)
        if text.find("\n\n", min_chars) != -1:
            return
        yield t, lp
        if len(ids) >= soft_tokens and re.search(r"[.!?…](\s|$)", text[-3:]) and len(text) > min_chars:
            return


def until_newline(pairs, decode, min_chars: int = 2):
    """One dialogue line: stop at the first line break once something has been said."""
    ids: list[int] = []
    for t, lp in pairs:
        ids.append(t)
        text = decode(ids)
        if "\n" in text and len(text.split("\n")[0].strip()) >= min_chars:
            return
        yield t, lp


GREETINGS = set("""
hej hejka cześć czesc siema siemka witaj witam elo hello hi dzięki dziękuję dziekuje ok okej oki dobra spoko
pa dobranoc nieważne super aha acha hmm mhm huh hę he eee yyy ee ha haha hahaha lol xd xD wow łał ojej o kurde
brawo serio naprawdę słabo dobrze fajnie nice""".split())

# Words that alone never make a knowledge question (single words, not phrases split apart).
SMALLTALK = GREETINGS | set("""
dzień dobry wieczór słychać leci ważne widzenia razie pomoc pomóc odpowiedź info
super fajnie extra serio naprawdę aha acha hmm mhm no tak nie wiem jasne rozumiem sorry przepraszam
myśli myśleć myślisz myślę sens chodzi znaczy gadasz gadać mówisz mówić powiesz rozumiesz wiesz umiesz
głupoty głupota bzdury bzdura żartujesz nonsens głupi głupie dziwne mam masz jesteś jestem ty twoje
""".split())


def is_smalltalk(text: str) -> bool:
    """Greetings, reactions and chit-chat: questions that need conversation, not encyclopedia facts."""
    words = re.findall(r"\w+", text.lower())
    if not words:
        return True  # "?", "!!", emoji
    from ..memory.knowledge import STOPWORDS
    if all(w in SMALLTALK or w in STOPWORDS for w in words):
        return True
    if len(words) <= 3 and words[0] in GREETINGS and all(w in SMALLTALK or w in STOPWORDS for w in words[1:]):
        return True
    return addressed_to_me(text)


SECOND_PERSON = re.compile(r"^(?:\w+(?:esz|isz|ysz|asz|esz)|jesteś|byłeś|byłaś|powinieneś|powinnaś|mógłbyś|"
                           r"mogłabyś|chciałbyś|zrobiłbyś|ty|cię|ciebie|tobie|twój|twoja|twoje|twoim|twojej)$")


def addressed_to_me(text: str) -> bool:
    """A remark or task aimed at AETHER itself ("czemu tak gadasz", "jak podejmiesz decyzję", "jak ustalisz…"):
    it calls for AETHER's own reply, not for an encyclopedia entry. Short messages need one 2nd-person form,
    longer ones two (so "Czy wiesz, kim był Kopernik?" still counts as a knowledge question)."""
    raw = re.findall(r"\w+", text)
    # the first word of each sentence is capitalised anyway ("Masz 3 pudełka."); other capitalised words are
    # names ("Tomasz", "Łukasz") and must not count as verbs
    starts = {m.group(1) for m in re.finditer(r"(?:^|[.!?]\s+)(\w+)", text)}
    words = [w.lower() for w in raw if w.islower() or w in starts]
    hits = sum(bool(SECOND_PERSON.match(w)) for w in words if len(w) >= 2)
    return hits >= (1 if len(raw) <= 5 else 2)


def token_pieces(tok, ids: list[int]) -> list[str]:
    """Split generated ids into the text each token added (multi-byte characters stay whole)."""
    pieces, shown, buf = [], 0, []
    for t in ids:
        buf.append(t)
        text = tok.decode(buf)
        if text.endswith("\ufffd"):
            continue
        pieces.append(text[shown:])
        shown = len(text)
    return pieces


class Reasoner:
    def __init__(self, lm, knowledge: KnowledgeIndex | None = None, memory=None, n_candidates: int = 4,
                 n_facts: int = 3):
        self.lm, self.knowledge, self.memory = lm, knowledge, memory
        self.n_candidates, self.n_facts = n_candidates, n_facts

    # ------------------------------------------------------------------ helpers

    def _facts(self, prompt: str, emit, k: int | None = None, expand: bool = False) -> list[Source]:
        k = self.n_facts if k is None else k
        facts: list[Source] = []
        if self.memory is not None:
            for m in self.memory.search(prompt, limit=2):
                if m.confidence >= 0.5 and m.kind.value == "semantic":
                    facts.append(Source("Pamięć", m.content, f"pamięć #{m.id}", f"pewność {m.confidence:.2f}"))
        if self.knowledge is not None:
            hits = self.knowledge.search(prompt, k=k)
            if expand and hits and hits[0].score != float("inf"):  # no need when the exact article was found
                # second round: the question plus the main concepts of the best fact (e.g. its title)
                extra_q = f"{prompt} {hits[0].title} {' '.join(key_terms(hits[0].text, max_terms=3))}"
                emit("rozszerzenie", f"drugie wyszukiwanie: {', '.join(key_terms(extra_q, max_terms=6))}")
                seen = {h.text for h in hits}
                hits += [h for h in self.knowledge.search(extra_q, k=k) if h.text not in seen]
            for h in hits[:k]:
                facts.append(Source(h.title, h.text, h.url, h.license, exact=h.score == float("inf")))
        for i, f in enumerate(facts, 1):
            emit("fakt", f"{f.title} — {' '.join(f.text.split())}", n=i, url=f.url)
        return facts

    def _context_ids(self, prompt: str, facts: list[Source], max_new_tokens: int) -> list[int]:
        """Text mode: facts first, then the prompt, trimmed to fit the context window."""
        tok = self.lm.tokenizer
        prompt_ids = tok.encode(prompt)
        budget = self.lm.max_seq_len - len(prompt_ids) - max_new_tokens - 8
        ctx: list[int] = []
        for f in facts:
            if budget <= 32:
                break
            ids = tok.encode(f"{f.title}\n{f.text}\n\n")[:budget]
            ctx += ids
            budget -= len(ids)
        return ctx + prompt_ids

    def _chat_ids(self, prompt: str, facts: list[Source], history: list[dict], max_new_tokens: int) -> list[int]:
        """Chat mode: facts in a system message (same format as the SFT data), then the conversation.
        The oldest turns are dropped first if it does not fit."""
        tok = self.lm.tokenizer
        sp = tok.special

        def render(messages):
            ids: list[int] = []
            for m in messages:
                ids += [sp[f"<|{m['role']}|>"], *tok.encode(m["content"]), sp["<|end|>"]]
            return ids + [sp["<|assistant|>"]]

        system = [{"role": "system", "content": facts_message([(f.title, f.text) for f in facts])}] if facts else []
        turns = list(history) + [{"role": "user", "content": prompt}]
        limit = self.lm.max_seq_len - max_new_tokens - 4
        while True:
            ids = render(system + turns)
            if len(ids) <= limit or (len(turns) <= 1 and not system):
                return ids[-limit:]
            if len(turns) > 1:
                turns = turns[2:] if len(turns) > 2 else turns[1:]  # drop the oldest exchange
            else:
                system = []  # facts do not fit next to the question

    def _pairs(self, ctx, max_new_tokens, temperature, mode: str):
        """mode: "text" (stop at a paragraph / sentence), "line" (one dialogue line), "chat" (stop at <|end|>)."""
        tok = self.lm.tokenizer
        stops = {tok.eos_id}
        if mode == "chat":
            stops |= {tok.special["<|end|>"]}
        raw = self.lm.continue_from_prime(ctx, max_new_tokens, temperature, 50, 0.95, stops, REPEAT_PENALTY)
        if mode == "text":
            return until_paragraph(raw, tok.decode)
        if mode == "line":
            return until_newline(raw, tok.decode)
        return raw

    def _stream(self, ctx, max_new_tokens, temperature, mode, on_token, res: Result) -> str:
        """Generate and deliver text as it is produced; records the answer's confidence."""
        lps: list[float] = []

        def ids():
            for t, lp in self._pairs(ctx, max_new_tokens, temperature, mode):
                lps.append(lp)
                yield t
        out = []
        for piece in self.lm.text_stream(ids()):
            out.append(piece)
            if on_token:
                on_token(piece)
        res.pieces = out
        res.streamed = on_token is not None
        res.confidence = math.exp(sum(lps) / len(lps)) if lps else None
        return "".join(out).strip() if mode != "text" else "".join(out).rstrip()

    # ------------------------------------------------------------------ main entry

    def answer(self, prompt: str, level: int = 2, max_new_tokens: int = 150, temperature: float = 0.8,
               on_step: Callable[[Step], None] | None = None,
               on_token: Callable[[str], None] | None = None,
               history: list[dict] | None = None, effort: Effort | str | None = None,
               conversation=None, on_candidate: Callable[[str, int, str], None] | None = None) -> Result:
        """`history` (list of {"role", "content"}) switches to chat mode; requires a model after SFT to make sense.
        `effort` (preferred) or `level` decides how much work goes into the answer."""
        if isinstance(effort, str):
            effort = effort_from(effort)
        if effort is None:
            effort = EFFORTS[EFFORT_FOR_LEVEL[max(0, min(3, level))]]
            effort = Effort(effort.name, effort.label, effort.level, self.n_candidates, self.n_facts,
                            effort.expand, effort.two_temps, effort.description)
        level = effort.level
        res = Result(text="", level=level, effort=effort.name)
        chat = history is not None

        def emit(kind: str, text: str, **data):
            s = Step(kind, text, data)
            res.steps.append(s)
            if on_step:
                on_step(s)

        tok = self.lm.tokenizer
        small = is_smalltalk(prompt)
        query, prev = (conversation.search_query(prompt) if conversation is not None and not small
                       else (prompt, None))
        if conversation is not None and history is None and self.lm.is_chat_model:
            history = conversation.history(1 if small else 2)  # working memory of the dialogue
            chat = True
        # how the model is prompted: chat template, a dialogue line (pre-trained model + small talk), or plain text
        mode = "chat" if chat else ("line" if small else "text")
        res.echo_prompt = mode == "text"
        mode = "chat" if chat else mode

        def build(facts):
            if mode == "chat":
                # small talk is answered on its own: a small model drifts when it sees earlier factual turns
                return self._chat_ids(prompt, facts, history[-4:], max_new_tokens)
            if mode == "line":  # literary dialogue framing: the model replies with the next line of a dialogue
                # no trailing space: words carry their leading space, so the reply starts on a word boundary
                return tok.encode(f"— {prompt.strip()}\n—")
            return self._context_ids(prompt, facts, max_new_tokens)

        if level == 0:
            res.text = self._stream(self.lm.prime(build([])), max_new_tokens, temperature, mode, on_token, res)
            return res

        calcs = find_calculations(prompt)
        for expr, value in calcs:
            emit("obliczenie", f"{expr} = {value}", expr=expr, value=value)
        if calcs and is_pure_calculation(prompt):
            res.text = "\n".join(f"{e} = {v}" for e, v in calcs)
            res.computed = True
            return res

        terms = key_terms(query)
        facts: list[Source] = []
        if small:
            why = ("pytanie skierowane do mnie, nie o fakt — odpowiadam bez encyklopedii" if addressed_to_me(prompt)
                   else "pogawędka — wiedza z indeksu nie jest potrzebna")
            emit("rozmowa", why)
        elif terms:
            if prev is not None:
                emit("pamięć", f"dopytanie do „{prev.user}” — szukam razem z tamtym tematem", previous=prev.user)
                res.followup_of = prev.user
            emit("analiza", ", ".join(terms), terms=terms)
            res.topic = terms
            facts = self._facts(query, emit, k=effort.facts, expand=effort.expand)
            if not facts:
                emit("luka", "brak wiedzy na ten temat — zapisano jako lukę do zbadania")
                if self.memory is not None:
                    self.memory.record_episode(task=prompt[:300], decision=f"poziom {level}", outcome="brak faktów",
                                               success=False, details={"gap": True, "terms": terms})
        res.sources = list(facts)
        if calcs:
            facts.insert(0, Source("Obliczenia", "\n".join(f"{e} = {v}" for e, v in calcs), "", "obliczenie"))
        fact_stems = [content_stems(f"{f.title} {f.text}") for f in facts]  # one set per fact
        exact_article = any(f.exact for f in facts)
        if facts and not small and mode == "chat":
            temperature = temperature * 0.4  # answering from facts: copy faithfully rather than improvise
        ctx = self.lm.prime(build(facts))

        if level == 1:
            res.text = self._stream(ctx, max_new_tokens, temperature, mode, on_token, res)
            return res

        # level ≥ 2: several candidates from the same primed context, scored
        def check(text):  # per-sentence confirmation in the sources
            sents = [x.strip() for part in text.split("\n") for x in sentences(part) if len(x.strip()) > 15]
            return sents, [confirmed_by(x, fact_stems) for x in sents]

        verify = level >= 3 and bool(facts)
        supports: list[float | None] = []
        cand_tokens: list[list[int]] = []
        for i in range(effort.candidates):
            temp = temperature * 0.6 if effort.two_temps and i % 2 else temperature
            if on_candidate:
                on_candidate("start", i + 1, "")
            pairs = []
            shown = ""
            for t, lp in self._pairs(ctx, max_new_tokens, temp, mode):
                pairs.append((t, lp))
                if on_candidate:  # show the variant being written, token by token
                    now = tok.decode([p for p, _ in pairs])
                    if not now.endswith("\ufffd"):
                        on_candidate("token", i + 1, now[len(shown):])
                        shown = now
            tokens = [t for t, _ in pairs]
            cand_tokens.append(tokens)
            text = tok.decode(tokens).strip() if mode != "text" else tok.decode(tokens).rstrip()
            mlp = sum(lp for _, lp in pairs) / len(pairs) if pairs else -99.0
            g = grounding(text, fact_stems)
            q = quality(text, tokens, prompt, small_talk=small)
            if exact_article and DONT_KNOW.search(text.lower()):
                q -= 2.5  # the facts are about exactly what was asked: "I don't know" is the wrong answer
            score = mlp + (2.0 * g if g is not None else 0.0) + q
            sup = None
            if verify:
                sents, oks = check(text)
                sup = sum(oks) / len(oks) if oks else None
                if sup is not None:
                    score += 1.5 * sup  # confirmed sentences make a candidate more trustworthy
            supports.append(sup)
            if len(re.sub(r"\W", "", text)) < 2:
                score = float("-inf")  # an empty answer is never the best one
            res.candidates.append(Candidate(text, mlp, g, q, score))
            emit("kandydat", " ".join(text.split()), n=i + 1, confidence=math.exp(mlp), grounding=g, quality=q,
                 score=score, support=sup, temperature=temp)
        best = max(res.candidates, key=lambda c: c.score)
        idx = res.candidates.index(best) + 1
        emit("wybór", f"wariant {idx}", n=idx, score=best.score)
        res.text, res.confidence = best.text, math.exp(best.mean_logprob)
        res.pieces = token_pieces(tok, cand_tokens[idx - 1])
        if best.score == float("-inf") or res.confidence < LOW_CONFIDENCE or best.quality <= -2.0:
            # always the model's own words — but say plainly that it is probably guessing
            emit("niepewność", f"najlepszy wariant ma pewność {res.confidence:.2f} — model najpewniej zgaduje")
            res.low_confidence = True

        if verify:
            sents, oks = check(best.text)
            for x, ok in zip(sents, oks):
                emit("sprawdzenie", x, ok=ok)
            res.support = sum(oks) / len(oks) if oks else None
        res.effort = effort.name
        return res
