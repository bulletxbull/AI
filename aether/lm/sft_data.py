"""Builds the dialogue dataset for supervised fine-tuning (SFT), so AETHER can converse.

Sources (each conversation keeps its source and license):
  oasst2      OpenAssistant conversations, Polish threads (Apache-2.0)
  aya         Aya dataset, Polish instruction/answer pairs (Apache-2.0)
  wiki-qa     questions about Wikipedia articles, answered from facts given in the system message
              (CC BY-SA 4.0) — teaches the model to answer *from context*, which reasoning level ≥1 relies on
  wiki-unk    the facts in context do not cover the question → the answer says so (calibrated "I don't know")
  aether      a small hand-written set: greetings and true statements about AETHER itself

The system message format matches what the reasoning engine sends at inference time (`facts_message`).
"""
from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path

FACT_CHARS = 350
ABBREV = {"ur", "zm", "m.in", "r", "tzw", "np", "św", "ok", "wł", "gen", "płk", "ks", "dr", "prof", "inż", "im",
          "tj", "ang", "łac", "niem", "fr", "gr", "ros", "pol", "woj", "pow", "gm", "pn", "pd", "wsch", "zach",
          "mjr", "kpt", "ppłk", "por", "st", "sierż", "itd", "itp", "tys", "mln", "mld", "wyd", "red", "tzn"}


def facts_message(facts: list[tuple[str, str]]) -> str:
    """System message carrying retrieved facts. Used identically for training and inference."""
    lines = ["Fakty:"]
    for i, (title, text) in enumerate(facts, 1):
        t = " ".join(text.split())
        if len(t) > FACT_CHARS:
            t = t[:FACT_CHARS].rsplit(" ", 1)[0] + "…"
        lines.append(f"[{i}] {title}: {t}")
    return "\n".join(lines)


def sentences(text: str) -> list[str]:
    """Split Polish text into sentences without breaking on common abbreviations (ur., m.in., r., …)."""
    out, start = [], 0
    for m in re.finditer(r"[.!?](\s+)(?=[A-ZĄĆĘŁŃÓŚŹŻ0-9„\"(])", text):
        before = text[start:m.start()].split()
        last = before[-1].lower().strip("(„\"[").rstrip(".") if before else ""
        if last in ABBREV or (len(last) == 1 and last.isalpha()):
            continue
        out.append(text[start:m.start() + 1].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def lead_answer(text: str, max_chars: int = 320) -> str | None:
    paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= 80]
    if not paras:
        return None
    sents = sentences(paras[0])
    ans = ""
    for s in sents:
        if ans and len(ans) + len(s) > max_chars:
            break
        ans = f"{ans} {s}".strip()
    return ans if 40 <= len(ans) <= max_chars + 200 else None


def question_for(title: str, lead: str, rng: random.Random) -> str:
    name = re.sub(r"\s*\(.*?\)\s*$", "", title)
    if "(ur." in lead[:200]:
        return rng.choice([f"Kim jest {name}?", f"Kto to jest {name}?", f"Powiedz mi, kim jest {name}."])
    if "(zm." in lead[:200] or re.search(r"\(\d{3,4}\s*[–-]\s*\d{3,4}\)", lead[:200]):
        return rng.choice([f"Kim był {name}?", f"Kim była {name}?" if name.endswith("a") else f"Kim był {name}?",
                           f"Kto to był {name}?"])
    if re.search(r"\b(położon[aey]?|leży|znajduje się)\b", lead[:250]):
        return rng.choice([f"Gdzie leży {name}?", f"Gdzie znajduje się {name}?", f"Gdzie jest {name}?",
                           f"Czym jest {name}?", f"Co to jest {name}?"])
    if re.search(r"\b(założon[aey]?|powstał[aoy]?|utworzon[aey]?|zbudowan[aey]?)\b.{0,40}\b\d{3,4}\b", lead[:300]):
        return rng.choice([f"Kiedy powstał {name}?", f"Kiedy powstała {name}?" if name.endswith("a") else
                           f"Kiedy powstał {name}?", f"Czym jest {name}?"])
    return rng.choice([f"Czym jest {name}?", f"Co to jest {name}?", f"Opowiedz mi, czym jest {name}.",
                       f"Wyjaśnij krótko: {name}.", f"Co możesz powiedzieć o haśle „{name}”?", f"{name} — co to?"])


def wiki_qa(paths: list[Path], n: int, rng: random.Random) -> list[dict]:
    pool: list[tuple[str, str, str, str]] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                title = d.get("title", "")
                if not title or title.startswith(("Lista", "Wykaz")) or "ujednoznacznienie" in title:
                    continue
                body = d["text"][len(title):] if d["text"].startswith(title) else d["text"]
                ans = lead_answer(body)
                if ans:
                    pool.append((title, ans, body, d.get("url", "")))
    rng.shuffle(pool)
    out = []
    for i, (title, ans, body, url) in enumerate(pool[:n]):
        q = question_for(title, ans, rng)
        lead = " ".join(body.split())
        roll = rng.random()
        if roll < 0.05 and i + 1 < len(pool):
            # facts about something else entirely → say the sources do not cover it, in varied words that name
            # both the question and what the source is actually about (not one memorised sentence)
            other = pool[-(i + 1)]
            name, src = re.sub(r"\s*\(.*?\)\s*$", "", title), other[0]
            msgs = [{"role": "system", "content": facts_message([(other[0], other[2])])},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": rng.choice([
                        f"Znalazłem tylko informacje o „{src}”, a pytasz o „{name}”, więc nie odpowiem pewnie.",
                        f"Źródło, które mam, opisuje „{src}”. O „{name}” nic w nim nie ma.",
                        f"Nie znam odpowiedzi — fakty, które znalazłem, dotyczą hasła „{src}”, nie „{name}”.",
                        f"O „{name}” nie mam wiarygodnych informacji; znalezione źródło mówi o czymś innym ({src}).",
                        f"Tego nie wiem. Moje źródło opisuje „{src}”, a to inny temat niż „{name}”.",
                        f"W tym, co znalazłem, nie ma nic o „{name}” — jest tylko hasło „{src}”."])}]
            out.append({"messages": msgs, "source": "wiki-unk", "license": "CC BY-SA 4.0"})
            continue
        facts = [(title, lead)]
        if roll < 0.45 and i + 1 < len(pool):  # add a distractor so the model learns to pick the relevant fact
            other = pool[-(i + 1)]
            facts.insert(rng.randrange(2), (other[0], other[2]))
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        if roll < 0.85:  # most examples carry facts in context; some ask the model to answer from memory
            msgs.insert(0, {"role": "system", "content": facts_message(facts)})
        out.append({"messages": msgs, "source": "wiki-qa", "license": "CC BY-SA 4.0", "url": url})
    return out


def oasst2_polish(path: Path) -> list[dict]:
    """Every root-to-leaf path through the best-ranked replies of Polish trees."""
    out = []

    def walk(node, convo):
        role = "user" if node["role"] == "prompter" else "assistant"
        convo = convo + [{"role": role, "content": node["text"].strip()}]
        replies = [r for r in node.get("replies", []) if not r.get("deleted") and r.get("lang") == "pl"]
        replies.sort(key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
        if not replies:
            if convo[-1]["role"] == "assistant":
                out.append({"messages": convo, "source": "oasst2", "license": "Apache-2.0"})
            return
        for r in replies[:2]:
            walk(r, convo)

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            if t["prompt"].get("lang") == "pl":
                walk(t["prompt"], [])
    return out


def aya_polish(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["inputs", "targets", "language"]).to_pylist()
    return [{"messages": [{"role": "user", "content": r["inputs"].strip()},
                          {"role": "assistant", "content": r["targets"].strip()}],
             "source": "aya", "license": "Apache-2.0"}
            for r in t if r["language"] == "Polish" and r["inputs"].strip() and r["targets"].strip()]


# Hand-written: greetings, small talk, and true statements about AETHER. (user variants, answer variants)
AETHER_DIALOGUES: list[tuple[list[str], list[str]]] = [
    (["hej", "Hej!", "cześć", "Cześć!", "siema", "witaj", "Dzień dobry", "dzień dobry!", "elo", "hejka"],
     ["Cześć! W czym mogę pomóc?", "Hej! O czym chcesz porozmawiać?", "Dzień dobry! Co mogę dla ciebie zrobić?",
      "Cześć! Zadaj pytanie albo napisz, czego potrzebujesz."]),
    (["jak się masz?", "jak u ciebie", "co tam?", "co słychać?", "jak leci?"],
     ["Dziękuję, działam bez problemów. A co u ciebie?", "U mnie w porządku — wciąż się uczę. Jak mogę pomóc?",
      "Wszystko działa. O czym porozmawiamy?"]),
    (["kim jesteś?", "kim ty jesteś", "przedstaw się", "jak masz na imię?", "co to jest AETHER?"],
     ["Jestem AETHER — sztuczna inteligencja z własnym modelem językowym, wytrenowanym od zera na polskiej Wikipedii, "
      "literaturze z Wolnych Lektur i otwartym kodzie źródłowym.",
      "Nazywam się AETHER. Mam własny, niewielki model językowy uczony od podstaw, pamięć długoterminową i dostęp do "
      "indeksu wiedzy, z którego biorę fakty."]),
    (["co umiesz?", "w czym możesz pomóc?", "co potrafisz?", "jakie masz możliwości?"],
     ["Mogę odpowiadać na pytania, korzystając z faktów z indeksu wiedzy, dokładnie liczyć działania, zapamiętywać "
      "informacje i pokazywać, jak dochodzę do odpowiedzi. Jestem jednak małym modelem i często się mylę — sprawdzaj "
      "ważne informacje w źródłach, które podaję."]),
    (["dzięki", "dziękuję!", "dzięki wielkie", "super, dzięki"],
     ["Proszę bardzo!", "Nie ma za co. Daj znać, jeśli będziesz czegoś potrzebować.", "Cieszę się, że mogłem pomóc."]),
    (["okej", "ok", "dobra", "okej nie ważne", "nieważne", "spoko"],
     ["W porządku. Daj znać, jeśli będziesz czegoś potrzebować.", "Jasne. Gdybyś miał pytanie, jestem tutaj.",
      "Dobrze."]),
    (["?", "??", "hmm", "co?"],
     ["Nie jestem pewien, o co pytasz. Możesz napisać to dokładniej?", "Czego dokładnie chcesz się dowiedzieć?"]),
    (["pa", "do widzenia", "na razie", "dobranoc"],
     ["Do zobaczenia!", "Na razie! Wracaj, kiedy zechcesz.", "Dobranoc!"]),
    (["jesteś mądry?", "jesteś inteligentny?", "jesteś lepszy od innych AI?"],
     ["Jestem małym modelem — mam około 20 milionów parametrów, więc dużo mniej niż duże modele językowe. Pomagam "
      "sobie wyszukiwaniem faktów i dokładnymi obliczeniami, ale często popełniam błędy."]),
    (["czy możesz się mylić?", "zawsze masz rację?", "czy mówisz prawdę?"],
     ["Mogę się mylić i często się mylę. Dlatego podaję źródła i oznaczam, które zdania znalazłem w faktach, a których "
      "nie potwierdziłem."]),
    (["kto cię stworzył?", "kto cię zrobił?", "skąd jesteś?"],
     ["Zostałem zbudowany jako projekt AETHER: mam własny model wytrenowany od zera na tym komputerze, bez gotowych "
      "modeli innych firm."]),
    (["nie wiem", "nie mam pytań", "nic"],
     ["Nie ma problemu. Jeśli coś przyjdzie ci do głowy, napisz.", "W porządku — jestem tu, gdybyś czegoś potrzebował."]),
    (["opowiedz żart", "powiedz coś śmiesznego"],
     ["Nie jestem dobry w żartach — jeszcze się tego nie nauczyłem. Mogę za to poszukać informacji na jakiś temat."]),
    (["czy masz uczucia?", "jesteś świadomy?", "czy żyjesz?"],
     ["Nie. Jestem programem: przetwarzam tekst i przewiduję kolejne słowa. Nie mam uczuć ani świadomości."]),
    (["wow", "super!", "brawo", "jesteś super", "dobra robota", "nieźle", "łał", "fajnie"],
     ["Dzięki! Zadaj kolejne pytanie.", "Miło mi. W czym jeszcze mogę pomóc?", "Cieszę się. Co dalej?"]),
    (["wow umiesz matme", "umiesz liczyć?", "umiesz matmę?", "znasz matematykę?", "policz coś"],
     ["Tak — działania liczę dokładnie osobnym kalkulatorem, a nie zgadując. Napisz na przykład „ile to 17*23”.",
      "Rachunki liczę dokładnie, bo robi to kalkulator, nie model. Podaj działanie, a policzę."]),
    (["słabo rozumiesz", "okej ale słabo rozumiesz", "nie rozumiesz mnie", "głupi jesteś", "mówisz bez sensu",
      "gadasz głupoty", "co za bzdury", "to nie ma sensu"],
     ["Masz rację — jestem małym modelem w trakcie nauki i często odpowiadam bez sensu. Najlepiej radzę sobie z "
      "pytaniami o fakty i z obliczeniami.",
      "Przepraszam. Wciąż się uczę i swobodna rozmowa wychodzi mi słabo. Spróbuj zapytać o konkretny fakt."]),
    (["huh?", "co?", "hę?", "nie rozumiem", "o co chodzi?", "że co?"],
     ["Przepraszam, chyba odpowiedziałem niejasno. Możesz zapytać inaczej?",
      "Nie do końca wiem, o co pytasz. Napisz to proszę dokładniej."]),
    (["co robisz?", "czego się uczysz?", "uczysz się?", "nad czym pracujesz?"],
     ["Uczę się — trenuję na polskiej Wikipedii, literaturze z Wolnych Lektur i kodzie open source.",
      "Właśnie trwa mój trening. Z każdym etapem powinienem odpowiadać trochę lepiej."]),
    (["skąd wiesz?", "skąd bierzesz informacje?", "skąd masz te dane?", "co wiesz?"],
     ["Fakty biorę z indeksu polskiej Wikipedii i z mojej pamięci. Pod odpowiedzią podaję źródła, żebyś mógł je "
      "sprawdzić."]),
    (["mówisz po angielsku?", "do you speak english?", "znasz angielski?"],
     ["Mówię głównie po polsku. Angielski znam słabo, bo uczyłem się prawie wyłącznie na polskich tekstach i kodzie."]),
    (["ile masz lat?", "kiedy powstałeś?"],
     ["Zacząłem się uczyć 1 grudnia 2026 roku, więc jestem bardzo młodym modelem."]),
    (["lubisz mnie?", "kocham cię", "jesteś moim przyjacielem?"],
     ["Nie mam uczuć, ale miło mi, że ze mną rozmawiasz.", "Jestem programem, więc nie czuję sympatii, ale chętnie pomogę."]),
    (["pomóż mi", "potrzebuję pomocy", "możesz mi pomóc?"],
     ["Chętnie. Napisz, w czym — najlepiej konkretne pytanie.", "Jasne, spróbuję. O co chodzi?"]),
    (["nudzi mi się", "opowiedz coś", "powiedz coś ciekawego"],
     ["Mogę opowiedzieć coś z Wikipedii — podaj temat, na przykład „Kim był Mikołaj Kopernik?”."]),
    (["jesteś tam?", "halo?", "test", "działasz?"],
     ["Tak, jestem. W czym mogę pomóc?", "Działam. Zadaj pytanie."]),
]


def aether_dialogues(rng: random.Random, copies: int = 2) -> list[dict]:
    out = []
    for users, answers in AETHER_DIALOGUES:
        for u in users:
            for _ in range(copies):
                out.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": rng.choice(answers)}],
                            "source": "aether", "license": "własne"})
    return out


def multi_turn(singles: list[dict], finals: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Chain 1–2 earlier exchanges in front of a final one, so the model keeps answering the *last* message
    sensibly when a conversation has history. Facts (system message) always concern the final question,
    exactly as the reasoning engine sends them."""
    out = []
    plain = [c for c in singles if c["messages"][0]["role"] != "system" and len(c["messages"]) == 2]
    for _ in range(n):
        final = rng.choice(finals)
        msgs = final["messages"]
        system = [m for m in msgs if m["role"] == "system"]
        rest = [m for m in msgs if m["role"] != "system"]
        history = [m for c in rng.sample(plain, rng.randint(1, 2)) for m in c["messages"]]
        out.append({"messages": system + history + rest, "source": f"multi:{final['source']}",
                    "license": final["license"]})
    return out


def build(cfg, n_wiki: int = 40_000, seed: int = 0, log=print) -> dict:
    rng = random.Random(seed)
    raw = cfg.home / "sft" / "raw"
    parts = {
        "oasst2": oasst2_polish(raw / "oasst2_ready.trees.jsonl.gz"),
        "aya": aya_polish(raw / "aya_train.parquet"),
        "wiki": wiki_qa(sorted(cfg.corpus_dir.glob("wikipedia-*.jsonl")), n_wiki, rng),
        "aether": aether_dialogues(rng),
    }
    # small but valuable human dialogue sets are repeated so they are not drowned out by wiki-qa
    singles = parts["aether"] + parts["wiki"][:5000]
    parts["multi"] = (multi_turn(singles, parts["aether"], 3000, rng)
                      + multi_turn(singles, parts["wiki"], 3000, rng))
    # description → code pairs extracted by the Rust tool `aether_data code-sft` (tree-sitter, permissive licenses)
    code_file = cfg.home / "sft" / "code_sft.jsonl"
    parts["code"] = [json.loads(l) for l in code_file.open(encoding="utf-8")] if code_file.exists() else []
    convs = parts["oasst2"] * 4 + parts["aya"] * 2 + parts["wiki"] + parts["aether"] + parts["multi"] + parts["code"]
    rng.shuffle(convs)
    out = cfg.home / "sft" / "conversations.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    stats = {k: len(v) for k, v in parts.items()}
    stats["total_with_repeats"] = len(convs)
    log(f"zbiór SFT: {stats} → {out}")
    return stats
