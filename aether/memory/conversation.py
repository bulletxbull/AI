"""Conversation memory (working memory of a dialogue).

Keeps the exchanges of the current conversation and the *topic* of the last factual question, so that a
follow-up such as "ale kiedy się zaczęła?" is searched together with "II wojna światowa" from the previous
turn. Every exchange is also written to long-term episodic memory (MemoryStore), so a conversation survives
closing AIM: recent exchanges are restored on the next start.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .knowledge import STOPWORDS, key_terms

FOLLOWUP_START = {"a", "ale", "i", "to", "więc", "czyli", "no", "oraz", "tylko", "jeszcze", "też", "także", "only",
                  "and", "but", "dlaczego", "czemu", "kiedy", "gdzie", "jak", "ile", "kto", "co"}
REFERRING = {"on", "ona", "ono", "oni", "one", "jego", "jej", "ich", "nim", "niej", "niego", "nią", "tam", "wtedy",
             "ten", "ta", "tego", "tej", "tym", "tę", "go", "mu", "tamten", "tamta", "tamto", "to"}


@dataclass
class Turn:
    user: str
    answer: str
    topic: list[str] = field(default_factory=list)   # key terms of the effective question (empty for small talk)
    source_title: str = ""                            # title of the main fact used, if any
    time: float = field(default_factory=time.time)


class Conversation:
    def __init__(self, memory=None, session: str | None = None, restore_minutes: float = 30.0):
        self.turns: list[Turn] = []
        self.memory = memory
        self.session = session or time.strftime("%Y%m%d-%H%M%S")
        self.restored = 0
        if memory is not None and restore_minutes > 0:
            self._restore(restore_minutes)

    # ------------------------------------------------------------------ follow-ups

    def is_followup(self, text: str) -> bool:
        """A short message that leans on the previous turn: starts with a connective/question word or refers
        back with a pronoun, and does not name a new subject of its own."""
        if not self.last_topic():
            return False
        words = re.findall(r"\w+", text.lower())
        if not words or len(words) > 8:
            return False
        own = [w for w in key_terms(text) if w not in REFERRING]
        names = [w for w in re.findall(r"\w+", text)[1:] if w[:1].isupper()]
        leans = words[0] in FOLLOWUP_START or any(w in REFERRING for w in words)
        return leans and not names and len(own) <= 2

    def last_topic(self) -> Turn | None:
        for t in reversed(self.turns):
            if t.topic:
                return t
        return None

    def search_query(self, text: str) -> tuple[str, Turn | None]:
        """The query used for retrieval: the message itself, or — for a follow-up — the message plus the
        topic of the last factual question."""
        if not self.is_followup(text):
            return text, None
        prev = self.last_topic()
        extra = " ".join([*prev.topic, prev.source_title])
        return f"{text} {extra}".strip(), prev

    # ------------------------------------------------------------------ history

    def history(self, exchanges: int = 2) -> list[dict]:
        out: list[dict] = []
        for t in self.turns[-exchanges:]:
            out += [{"role": "user", "content": t.user}, {"role": "assistant", "content": t.answer}]
        return out

    def add(self, user: str, answer: str, topic: list[str] | None = None, source_title: str = "",
            effort: str = "") -> None:
        turn = Turn(user, answer, list(topic or []), source_title)
        self.turns.append(turn)
        if self.memory is not None:
            self.memory.record_episode(
                task=user[:500], decision=f"rozmowa (effort {effort})" if effort else "rozmowa",
                outcome=answer[:1000], success=True,
                details={"kind": "rozmowa", "session": self.session, "topic": turn.topic,
                         "source_title": source_title, "time": turn.time})

    def clear(self) -> None:
        self.turns.clear()

    def _restore(self, minutes: float) -> None:
        """Bring back the last exchanges if the previous conversation ended recently."""
        cutoff = time.time() - minutes * 60
        rows = self.memory.db.execute(
            "SELECT meta FROM memories WHERE kind = 'episodic' AND status = 'active' AND created >= ? "
            "ORDER BY id DESC LIMIT 4", (cutoff,)).fetchall()
        restored = []
        for (meta,) in rows:
            m = json.loads(meta)
            if m.get("kind") == "rozmowa":
                restored.append(Turn(m.get("task", ""), m.get("outcome", ""), m.get("topic", []),
                                     m.get("source_title", ""), m.get("time", 0.0)))
        self.turns = list(reversed(restored))
        self.restored = len(self.turns)


__all__ = ["Conversation", "Turn", "STOPWORDS"]
