"""Self-profile: what AETHER can actually do right now.

The static table is the honest implementation status and is checked by tests
(every IMPLEMENTED entry must import). `probe()` adds live facts: is a model
server reachable, does the sandbox work, what GPU is present.
"""
from __future__ import annotations

import importlib
import shutil
import subprocess
from dataclasses import dataclass
from enum import StrEnum


class Status(StrEnum):
    IMPLEMENTED = "implemented"
    PARTIAL = "partial"
    NOT_IMPLEMENTED = "not_implemented"


@dataclass(frozen=True)
class Capability:
    key: str
    status: Status
    module: str | None
    note: str


CAPABILITIES: tuple[Capability, ...] = (
    Capability("audit_log", Status.IMPLEMENTED, "aether.core.audit", "dziennik działań z łańcuchem hashy"),
    Capability("permissions", Status.IMPLEMENTED, "aether.core.permissions", "ryzyko → allow/ask/deny, zgody"),
    Capability("kill_switch", Status.IMPLEMENTED, "aether.core.killswitch", "plik STOP, zabija procesy sandboxa"),
    Capability("sandbox", Status.IMPLEMENTED, "aether.tools.sandbox", "bubblewrap, bez sieci, limity CPU/RAM/plików"),
    Capability("tools.code_exec", Status.IMPLEMENTED, "aether.tools.builtin", "python_exec, shell_exec (w sandboxie)"),
    Capability("tools.files", Status.IMPLEMENTED, "aether.tools.builtin", "read/list/write/delete w obrębie workspace"),
    Capability("memory.working", Status.IMPLEMENTED, "aether.memory.store", "ograniczony bufor zadania"),
    Capability("memory.long_term", Status.IMPLEMENTED, "aether.memory.store",
               "SQLite+FTS5: semantic/episodic/procedural, supersede/retract/expire/consolidate"),
    Capability("memory.knowledge_index", Status.IMPLEMENTED, "aether.memory.knowledge",
               "indeks pełnotekstowy Wikipedii (1,3 mln fragmentów), polskie rdzenie, źródło i licencja"),
    Capability("memory.vector_search", Status.NOT_IMPLEMENTED, None, "wymaga wytrenowanego modelu embeddingowego"),
    Capability("reasoning.claim_assessment", Status.PARTIAL, "aether.reasoning.claims",
               "agregacja dowodów i werdykt działa; ekstrakcja dowodów z tekstu wymaga LLM"),
    Capability("lm.tokenizer", Status.IMPLEMENTED, "aether.lm.tokenizer", "własny byte-level BPE, rdzeń w Ruście"),
    Capability("lm.model", Status.IMPLEMENTED, "aether.lm.model",
               "własny transformer od zera (RoPE, SwiGLU, RMSNorm, GQA, KV-cache)"),
    Capability("lm.pretraining", Status.IMPLEMENTED, "aether.lm.train", "trening od losowych wag, wznawialny, STOP"),
    Capability("lm.inference", Status.IMPLEMENTED, "aether.lm.inference", "generowanie (PyTorch), embeddingi, backend"),
    Capability("lm.engine_rust", Status.IMPLEMENTED, "aether.lm.fast",
               "własny silnik inferencji w Ruście: SIMD, int8, ~560 tok/s, start 0.1 s"),
    Capability("ui.terminal", Status.IMPLEMENTED, "aether.aim", "komenda AIM: interaktywny terminal, strumieniowanie"),
    Capability("lm.sft", Status.IMPLEMENTED, "aether.lm.sft",
               "nauka rozmowy: oasst2 + Aya + pytania z Wikipedii + „nie wiem”; strata tylko na odpowiedziach"),
    Capability("lm.chat", Status.PARTIAL, "aether.lm.sft_data",
               "kod gotowy; model rozmowy powstanie automatycznie po pretreningu (runs/chat)"),
    Capability("corpus.sources", Status.IMPLEMENTED, "aether.corpus.sources",
               "Wikipedia PL (zrzut), Wolne Lektury — z licencją per dokument"),
    Capability("corpus.code", Status.IMPLEMENTED, "aether.corpus.code",
               "kod open source tylko na licencjach permisywnych (MIT/Apache/BSD/…), weryfikacja licencji"),
    Capability("models.backend_interface", Status.IMPLEMENTED, "aether.models.backend",
               "klient OpenAI-compatible dla opcjonalnych modeli zewnętrznych (np. nauczyciel)"),
    Capability("models.registry", Status.IMPLEMENTED, "aether.models.registry", "role specjalistów z models.toml"),
    Capability("models.routing", Status.NOT_IMPLEMENTED, None, "wybór specjalisty przez model główny"),
    Capability("core.agent_loop", Status.NOT_IMPLEMENTED, None, "wymaga modelu po SFT"),
    Capability("reasoning.levels", Status.IMPLEMENTED, "aether.reasoning.engine",
               "poziomy 0–3: fakty w kontekście, porównanie wariantów, weryfikacja; przebieg widoczny"),
    Capability("reasoning.exact_math", Status.IMPLEMENTED, "aether.reasoning.calc", "dokładne obliczenia (AST)"),
    Capability("reasoning.trained_thinking", Status.NOT_IMPLEMENTED, None,
               "tokeny <|think|> gotowe; trening na zapisach rozumowania po SFT"),
    Capability("reasoning.decomposition", Status.NOT_IMPLEMENTED, None, "rozkład problemu na podproblemy"),
    Capability("research.engine", Status.NOT_IMPLEMENTED, None, "faza 2"),
    Capability("security.prompt_injection", Status.NOT_IMPLEMENTED, None, "faza 2 (razem z research)"),
    Capability("eval.reasoning_gain", Status.IMPLEMENTED, "aether.eval.reasoning_gain",
               "pomiar: czy rozumowanie zwiększa P(poprawnej odpowiedzi)"),
    Capability("eval.harness", Status.NOT_IMPLEMENTED, None, "pełny zestaw testów z §14 specyfikacji"),
    Capability("learning.sft_lora", Status.NOT_IMPLEMENTED, None, "faza 4"),
    Capability("learning.dpo", Status.NOT_IMPLEMENTED, None, "faza 4"),
    Capability("learning.versioning", Status.NOT_IMPLEMENTED, None, "faza 4"),
    Capability("teacher", Status.NOT_IMPLEMENTED, None, "faza 5"),
    Capability("planning.task_manager", Status.NOT_IMPLEMENTED, None, "faza 6"),
    Capability("learning.active_gap_detection", Status.NOT_IMPLEMENTED, None, "faza 6"),
    Capability("self_improvement", Status.NOT_IMPLEMENTED, None, "faza 7"),
    Capability("ui.desktop", Status.NOT_IMPLEMENTED, None, "faza 8"),
)


def _core_model_status() -> str:
    from ..config import Config
    run = Config.load().runs_dir / "main"
    if (run / "best.pt").exists():
        return f"własny model: {run}"
    return f"brak wytrenowanego modelu ({run})"


def probe() -> dict[str, str]:
    from ..tools.sandbox import sandbox_available

    facts = {
        "sandbox": "ok" if sandbox_available() else "brak bwrap/prlimit",
        "core_model": _core_model_status(),
    }
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,compute_cap",
                                  "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip()
            facts["gpu"] = out or "nieznane"
        except (subprocess.SubprocessError, OSError):
            facts["gpu"] = "błąd nvidia-smi"
    else:
        facts["gpu"] = "brak"
    return facts


def importable(cap: Capability) -> bool:
    if cap.module is None:
        return False
    try:
        importlib.import_module(cap.module)
        return True
    except ImportError:
        return False
