"""Claim assessment: AETHER's own verdict on a statement, derived from evidence, not from who said it.

This module is the deterministic aggregation layer. It does NOT extract
evidence from text — that needs a language model (later phase). Given
evidence items, it:

* weighs each item by the learned reliability of its source,
* counts several items from one source as one (no source can win by repetition),
* treats a bare assertion (by the user or the teacher) as weak evidence, never as proof,
* produces one of: AGREE / DISAGREE / PARTIAL / INSUFFICIENT / CONFLICTING,
  with a confidence and the limitations of the current evidence.

Adding better evidence changes the verdict — that is how AETHER changes its mind.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class Stance(StrEnum):
    SUPPORTS = "supports"
    REFUTES = "refutes"


class Verdict(StrEnum):
    AGREE = "agree"
    DISAGREE = "disagree"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class Evidence:
    text: str
    source: str
    stance: Stance
    # How directly the item bears on the claim: 1.0 = states it outright, lower = indirect.
    relevance: float = 1.0


@dataclass
class Assessment:
    claim: str
    verdict: Verdict
    confidence: float          # posterior probability that the claim is true
    support_weight: float
    refute_weight: float
    supporting: list[Evidence]
    refuting: list[Evidence]
    limitations: list[str]
    parts: list["Assessment"] = field(default_factory=list)

    def explain(self) -> str:
        lines = [f"Teza: {self.claim}", f"Werdykt: {self.verdict} (P(prawda)≈{self.confidence:.2f})"]
        for label, items in (("Za", self.supporting), ("Przeciw", self.refuting)):
            for e in items:
                lines.append(f"  {label}: {e.text} — [{e.source}]")
        for lim in self.limitations:
            lines.append(f"  Ograniczenie: {lim}")
        return "\n".join(lines)


class SourceReliability:
    """Per-source reliability learned from a verification track record (Beta posterior).

    Priors encode only a starting point. The teacher model gets a high but not
    perfect prior and is updated like any other source each time one of its
    claims is independently verified or refuted.
    """

    DEFAULT_PRIORS: dict[str, tuple[float, float]] = {
        "user_assertion": (3, 2),        # ~0.60: a claim, not evidence
        "teacher": (8, 2),               # ~0.80: good, fallible
        "self_reasoning": (3, 2),        # ~0.60
        "verified_computation": (49, 1), # ~0.98: e.g. a passing test or a symbolic check
        "peer_reviewed": (9, 2),         # ~0.82
        "official_docs": (9, 2),         # ~0.82
        "encyclopedia": (7, 3),          # ~0.70
        "web": (3, 2),                   # ~0.60
        "unknown": (2, 2),               # 0.50: carries no information
    }
    # Sources are named "<kind>:<identifier>", e.g. "encyclopedia:pl.wikipedia.org/wiki/Foton".
    # Each identifier gets its own track record, starting from its kind's prior.

    def __init__(self, priors: dict[str, tuple[float, float]] | None = None):
        self.priors = {**self.DEFAULT_PRIORS, **(priors or {})}
        self.counts: dict[str, list[float]] = {}

    def _ab(self, source: str) -> list[float]:
        if source not in self.counts:
            kind = source.split(":", 1)[0]
            self.counts[source] = list(self.priors.get(source) or self.priors.get(kind) or self.priors["unknown"])
        return self.counts[source]

    def reliability(self, source: str) -> float:
        a, b = self._ab(source)
        return a / (a + b)

    def record(self, source: str, was_correct: bool) -> float:
        ab = self._ab(source)
        ab[0 if was_correct else 1] += 1
        return self.reliability(source)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.counts, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SourceReliability":
        sr = cls()
        p = Path(path)
        if p.exists():
            sr.counts = {k: list(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        return sr


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def assess(claim: str, evidence: list[Evidence], reliability: SourceReliability | None = None, *,
           prior: float = 0.5, agree_at: float = 0.85, min_weight: float = 1.0,
           conflict_ratio: float = 0.5) -> Assessment:
    rel = reliability or SourceReliability()

    # One vote per (source, stance): the strongest item from that source counts, repeats don't.
    best: dict[tuple[str, Stance], float] = {}
    for e in evidence:
        w = max(0.0, _logit(rel.reliability(e.source))) * max(0.0, min(1.0, e.relevance))
        key = (e.source, e.stance)
        best[key] = max(best.get(key, 0.0), w)

    support = sum(w for (_, s), w in best.items() if s is Stance.SUPPORTS)
    refute = sum(w for (_, s), w in best.items() if s is Stance.REFUTES)
    posterior = 1 / (1 + math.exp(-(_logit(prior) + support - refute)))

    supporting = [e for e in evidence if e.stance is Stance.SUPPORTS]
    refuting = [e for e in evidence if e.stance is Stance.REFUTES]
    independent = {src for src, _ in best}
    limitations: list[str] = []
    if len(independent) < 2:
        limitations.append("mniej niż dwa niezależne źródła")
    if all(src.split(":", 1)[0] in ("user_assertion", "teacher", "self_reasoning") for src in independent):
        limitations.append("brak źródeł zewnętrznych lub weryfikacji obliczeniowej — tylko twierdzenia")

    total = support + refute
    if total < min_weight:
        verdict = Verdict.INSUFFICIENT
    elif min(support, refute) >= min_weight and min(support, refute) >= conflict_ratio * max(support, refute):
        verdict = Verdict.CONFLICTING
        limitations.append("źródła są ze sobą sprzeczne")
    elif posterior >= agree_at:
        verdict = Verdict.AGREE
    elif posterior <= 1 - agree_at:
        verdict = Verdict.DISAGREE
    else:
        verdict = Verdict.INSUFFICIENT

    return Assessment(claim, verdict, posterior, support, refute, supporting, refuting, limitations)


def assess_compound(claim: str, parts: list[Assessment]) -> Assessment:
    """Combine assessments of sub-claims (a claim decomposed into independent parts)."""
    if not parts:
        raise ValueError("compound claim needs at least one part")
    verdicts = {p.verdict for p in parts}
    if verdicts == {Verdict.AGREE}:
        verdict = Verdict.AGREE
    elif verdicts == {Verdict.DISAGREE}:
        verdict = Verdict.DISAGREE
    elif Verdict.AGREE in verdicts and Verdict.DISAGREE in verdicts:
        verdict = Verdict.PARTIAL
    elif Verdict.CONFLICTING in verdicts:
        verdict = Verdict.CONFLICTING
    elif Verdict.DISAGREE in verdicts:
        verdict = Verdict.DISAGREE  # a conjunction with a false part is false
    else:
        verdict = Verdict.INSUFFICIENT
    confidence = math.prod(p.confidence for p in parts)  # P(all parts true), assuming independence
    limitations = sorted({f"{p.claim}: {lim}" for p in parts for lim in p.limitations})
    return Assessment(claim, verdict, confidence,
                      sum(p.support_weight for p in parts), sum(p.refute_weight for p in parts),
                      [e for p in parts for e in p.supporting], [e for p in parts for e in p.refuting],
                      limitations, parts=parts)
