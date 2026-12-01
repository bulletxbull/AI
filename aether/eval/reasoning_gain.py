"""Does reasoning actually help? Measured, not assumed.

For each fact question, compare the model's probability of the correct answer:
  level 0: prompt alone
  level 1: facts retrieved from the knowledge index placed before the prompt
and whether greedy decoding produces the answer. Arithmetic is measured separately: the model's own guess
versus the exact calculator used at level 3.

    python -m aether.eval.reasoning_gain
"""
from __future__ import annotations

import json
import math
import sys
import time

from ..config import Config

FACTS = [
    ("Stolicą Polski jest", " Warszawa"),
    ("Najdłuższą rzeką Polski jest", " Wisła"),
    ("Bitwa pod Grunwaldem odbyła się w roku", " 1410"),
    ("Autorem „Pana Tadeusza” jest Adam", " Mickiewicz"),
    ("Kraków leży nad rzeką", " Wisłą"),
    ("Fotosynteza zachodzi w", " chloroplastach"),
    ("Najwyższym szczytem Tatr jest", " Gerlach"),
    ("Mikołaj Kopernik stworzył teorię", " heliocentryczną"),
    ("Chrzest Polski miał miejsce w roku", " 966"),
    ("Stolicą Francji jest", " Paryż"),
    ("Wawel znajduje się w", " Krakowie"),
    ("Polska przystąpiła do Unii Europejskiej w roku", " 2004"),
    ("Pierwszym królem Polski był Bolesław", " Chrobry"),
    ("Konstytucja 3 maja została uchwalona w roku", " 1791"),
    ("Jednostką natężenia prądu elektrycznego jest", " amper"),
    ("Największą planetą Układu Słonecznego jest", " Jowisz"),
    ("Gdańsk leży nad Morzem", " Bałtyckim"),
    ("Maria Skłodowska-Curie otrzymała Nagrodę", " Nobla"),
    ("Stolicą Niemiec jest", " Berlin"),
    ("Pierwiastek chemiczny o symbolu Fe to", " żelazo"),
]
ARITHMETIC = [("17 razy 23 to", " 391"), ("125 + 389 =", " 514"), ("12 * 12 =", " 144"), ("1000 - 357 =", " 643")]


def run(run_name: str = "main", log=print) -> dict:
    cfg = Config.load()
    run_dir = cfg.runs_dir / run_name
    from ..lm.fast import FastLM, needs_export
    if needs_export(run_dir):
        from ..lm.export import export_aew
        export_aew(run_dir)
    lm = FastLM(run_dir, quantize=False, seed=0)
    from ..memory.knowledge import KnowledgeIndex
    from ..reasoning.calc import find_calculations
    from ..reasoning.engine import Reasoner
    reasoner = Reasoner(lm, KnowledgeIndex(cfg.knowledge_db))
    tok = lm.tokenizer

    def measure(ctx_ids: list[int], answer: str) -> tuple[float, bool]:
        ans = tok.encode(answer)
        lm.prime(ctx_ids)
        lp = lm.engine.score(ans)
        greedy = [t for t, _ in lm.continue_from_prime(lm.prime(ctx_ids), len(ans) + 2, 0.0, 0, 1.0, set())]
        return lp, tok.decode(greedy).strip().startswith(answer.strip())

    rows = []
    for prompt, answer in FACTS:
        lp0, ok0 = measure(tok.encode(prompt), answer)
        facts = reasoner._facts(prompt, lambda *_: None)
        lp1, ok1 = measure(reasoner._context_ids(prompt, facts, 16), answer)
        rows.append({"prompt": prompt, "answer": answer, "p_level0": math.exp(lp0), "p_level1": math.exp(lp1),
                     "greedy_level0": ok0, "greedy_level1": ok1, "facts": [f[0] for f in facts]})
        log(f"  {prompt + answer:58} P: {math.exp(lp0):7.4f} → {math.exp(lp1):7.4f}   "
            f"zachłannie: {'✔' if ok0 else '✘'} → {'✔' if ok1 else '✘'}")
    n = len(rows)
    arith_model = sum(measure(tok.encode(p), a)[1] for p, a in ARITHMETIC)
    arith_calc = sum(any(v == a.strip() for _, v in find_calculations(p)) for p, a in ARITHMETIC)
    summary = {
        "step": lm.step,
        "facts_questions": n,
        "mean_p_level0": sum(r["p_level0"] for r in rows) / n,
        "mean_p_level1": sum(r["p_level1"] for r in rows) / n,
        "geo_mean_gain": math.exp(sum(math.log(r["p_level1"] / r["p_level0"]) for r in rows) / n),
        "greedy_correct_level0": sum(r["greedy_level0"] for r in rows),
        "greedy_correct_level1": sum(r["greedy_level1"] for r in rows),
        "arithmetic_model": f"{arith_model}/{len(ARITHMETIC)}",
        "arithmetic_level3": f"{arith_calc}/{len(ARITHMETIC)}",
        "time": time.time(),
    }
    out = run_dir / "reasoning_eval.jsonl"
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False) + "\n")
    log(f"\nkrok {summary['step']}: średnie P(poprawna odpowiedź) {summary['mean_p_level0']:.4f} → "
        f"{summary['mean_p_level1']:.4f} (mediana wzrostu ×{summary['geo_mean_gain']:.1f}); "
        f"poprawne zachłannie {summary['greedy_correct_level0']}/{n} → {summary['greedy_correct_level1']}/{n}; "
        f"arytmetyka: model {summary['arithmetic_model']}, poziom 3 {summary['arithmetic_level3']}")
    return summary


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "main")
