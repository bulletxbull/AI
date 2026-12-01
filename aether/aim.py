"""AIM: AETHER's terminal interface. Start it by typing `AIM` in a terminal."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from . import ui
from .config import Config
from .ui import ACCENT, ACCENT2, BAD, BOLD, MUTED, OK, R, TEXT, WARN

COMMANDS = {
    "/pomoc": "lista poleceń",
    "/effort": "ile pracy w odpowiedź: low · medium · high · very-high · max · ultra   (/e max)",
    "/poziom": "stary skrót: 0–3 = low · medium · high · max",
    "/pokaz": "pokaż / ukryj przebieg rozumowania   (on | off)",
    "/ostatnie": "pełny przebieg ostatniej odpowiedzi, z treścią wszystkich wariantów",
    "/zrodlo": "pełna treść źródła z ostatniej odpowiedzi   (/zrodlo 1)",
    "/temp": "temperatura: 0 = przewidywalnie, 1 = różnorodnie   (/temp 0.8)",
    "/dlugosc": "maksymalna długość odpowiedzi w tokenach   (/dlugosc 150)",
    "/tryb": "rozmowa | tekst",
    "/nowa": "zacznij rozmowę od nowa (AETHER zapomina bieżący wątek)",
    "/historia": "ostatnie wymiany z pamięci rozmowy",
    "/tokeny": "pokaż, z jakich tokenów (kawałków słów) model złożył odpowiedź   (on | off)",
    "/pamiec": "szukaj w pamięci długoterminowej   (/pamiec Kraków)",
    "/zapamietaj": "zapisz fakt w pamięci (jako twierdzenie do weryfikacji)",
    "/status": "model, trening, pamięć, STOP",
    "/wyczysc": "wyczyść ekran",
    "/wyjscie": "zakończ   (albo Ctrl-D)",
}
ALIASES = {"/e": "/effort", "/wysiłek": "/effort", "/wysilek": "/effort", "/p": "/poziom", "/level": "/poziom", "/reasoning": "/poziom", "/help": "/pomoc", "/?": "/pomoc",
           "/q": "/wyjscie", "/exit": "/wyjscie", "/quit": "/wyjscie", "/wyjście": "/wyjscie", "/pokaż": "/pokaz",
           "/rozumowanie": "/pokaz", "/źródło": "/zrodlo", "/zródło": "/zrodlo", "/długość": "/dlugosc",
           "/pamięć": "/pamiec", "/zapamiętaj": "/zapamietaj", "/wyczyść": "/wyczysc", "/clear": "/wyczysc"}


def training_status(run: Path) -> str:
    m = run / "metrics.jsonl"
    if not m.exists():
        return "trening nie był uruchamiany"
    rows = [json.loads(l) for l in m.open(encoding="utf-8") if l.strip()]
    steps = [r for r in rows if "loss" in r]
    vals = [r for r in rows if "val_loss" in r]
    if not steps:
        return "trening uruchomiony, brak jeszcze pomiarów"
    last = steps[-1]
    age = time.time() - last["time"]
    state = f"{OK}trwa{R}" if age < 120 else f"zatrzymany {age / 3600:.1f} h temu"
    s = f"trening {state}: krok {last['step']}, {last['tokens_seen'] / 1e6:.0f}M tokenów"
    if vals:
        best = min(v["val_loss"] for v in vals)
        s += f", perplexity {math.exp(best):.0f}"
    return s


def help_text() -> str:
    lines = [f"{BOLD}Polecenia{R}  {MUTED}(Tab uzupełnia){R}"]
    for c, d in COMMANDS.items():
        lines.append(f"  {ACCENT}{c:<12}{R} {MUTED}{d}{R}")
    lines.append(f"\n{BOLD}Effort{R}  {MUTED}(ile pracy AETHER wkłada w odpowiedź){R}")
    from .reasoning.engine import EFFORTS
    for e in EFFORTS.values():
        lines.append(f"  {ui.EFFORT_COLORS[e.name]}{e.name:<10}{R} {e.label:<14} {MUTED}{e.description}{R}")
    lines.append(f"\n{MUTED}„Oparte na źródle” znaczy: słowa i nazwy zdania są w jednym ze znalezionych fragmentów.\n"
                 f"To nie jest dowód prawdziwości — przekręconej relacji między nimi sprawdzenie nie wykryje.{R}")
    lines.append(f"\n{MUTED}Ctrl-C przerywa odpowiedź · Ctrl-D kończy · ↑/↓ historia{R}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="AIM", description="AETHER w terminalu")
    ap.add_argument("--run", default=None,
                    help="nazwa modelu w ~/.aether/runs (domyślnie: chat, jeśli istnieje, inaczej main)")
    ap.add_argument("--f32", action="store_true", help="pełna precyzja zamiast int8 (wolniej, ~2×)")
    ap.add_argument("-e", "--effort", default="high",
                    help="low, medium, high (domyślnie), very-high, max, ultra")
    ap.add_argument("-p", "--poziom", type=int, choices=range(4), help="stary skrót: 0–3 = low/medium/high/max")
    ap.add_argument("--ukryj", action="store_true", help="nie pokazuj przebiegu rozumowania")
    ap.add_argument("prompt", nargs="*", help="jednorazowe zapytanie bez trybu interaktywnego")
    args = ap.parse_args(argv)

    cfg = Config.load()
    if args.run is None:  # prefer the conversational model once fine-tuning has produced one
        args.run = "chat" if (cfg.runs_dir / "chat" / "best.pt").exists() else "main"
    run = cfg.runs_dir / args.run
    if not ((run / "best.pt").exists() or (run / "latest.pt").exists()):
        print(f"{BOLD}AETHER{R}: nie mam jeszcze wytrenowanego modelu ({run}).\n{training_status(run)}\n"
              f"{MUTED}Trening: .venv/bin/python -m aether.lm train --preset s   (z katalogu ~/aether){R}")
        return 1

    t0 = time.time()
    from .lm.fast import FastLM, needs_export
    if needs_export(run):
        print(f"{MUTED}nowy checkpoint — przygotowuję wagi dla silnika Rust…{R}", end="\r", flush=True)
        from .lm.export import export_aew
        export_aew(run)
        print(" " * 60, end="\r")
    lm = FastLM(run, quantize=not args.f32)
    from .memory.store import Kind, MemoryStore
    memory = MemoryStore(cfg.memory_db)
    knowledge = None
    if cfg.knowledge_db.exists():
        from .memory.knowledge import KnowledgeIndex
        knowledge = KnowledgeIndex(cfg.knowledge_db)
    from .reasoning.engine import EFFORT_FOR_LEVEL, EFFORTS, LEVELS, Reasoner, effort_from, is_smalltalk
    reasoner = Reasoner(lm, knowledge, memory)
    from .memory.conversation import Conversation
    conv = Conversation(memory)  # restores the last exchanges if the previous conversation ended < 30 min ago
    load_s = time.time() - t0

    start_effort = effort_from(EFFORT_FOR_LEVEL[args.poziom] if args.poziom is not None else args.effort) \
        or EFFORTS["high"]
    st = {"effort": start_effort, "show": not args.ukryj, "chat": lm.is_chat_model, "temp": 0.8, "max": 150,
          "last": None, "last_prompt": "", "tokens": False}
    tty = sys.stdout.isatty()

    # ------------------------------------------------------------------ one answer

    def respond(text: str) -> None:
        t = time.time()
        print()
        effort, show = st["effort"], st["show"]
        level = effort.level
        ecol = ui.EFFORT_COLORS[effort.name]
        state = {"steps": 0, "answer": False, "writer": None, "thinking": False, "seen": {}, "dups": 0,
                 "live": "", "n_tok": 0}

        def thinking(on: bool):
            if not sys.stdout.isatty():
                return
            if on and not state["thinking"]:
                print(f"  {MUTED}… myślę{R}", end="\r", flush=True)
            elif not on and state["thinking"]:
                print("\r\033[K", end="", flush=True)
            state["thinking"] = on

        def on_step(step):
            if not show:
                return
            thinking(False)
            if step.kind == "kandydat" and tty:
                print("\r\033[K", end="")  # replace the live line of this variant with its summary
            if state["steps"] == 0:
                print(f"  {MUTED}┌ rozumowanie · effort {R}{ecol}{effort.name}{R}{MUTED} · {effort.description}{R}")
            if step.kind == "kandydat":  # identical variants (common at low temperature) are shown once
                key = " ".join(step.text.split())
                if key in state["seen"]:
                    state["dups"] += 1
                    return
                state["seen"][key] = step.data.get("n")
            if step.kind == "wybór" and state["dups"]:
                print(f"  {MUTED}│   + {state['dups']} wariantów identycznych z pokazanymi{R}")
            state["steps"] += 1
            print(ui.step_line(step), flush=True)

        def start_answer():
            if state["answer"]:
                return
            thinking(False)
            if state["steps"]:
                print(f"  {MUTED}└{R}")
            print(f"\n  {ACCENT}{BOLD}AETHER{R}")
            w = ui.WrapWriter(indent=2)
            w.start()
            if not st["chat"] and not is_smalltalk(text):
                w.write(text, MUTED)  # text mode continues the user's words: show them dimmed, then the continuation
            state["writer"], state["answer"] = w, True

        def on_token(piece):
            start_answer()
            style = ui.TOKEN_STYLES[state["n_tok"] % 2] if st["tokens"] else TEXT
            state["n_tok"] += 1
            state["writer"].write(piece, style)

        def on_candidate(event, n, piece):
            """Show each variant while the model writes it, token by token."""
            if not show or not tty:
                return
            if event == "start":
                state["live"] = ""
            else:
                state["live"] += piece
            line = ui.clip(state["live"], ui.width() - 16)
            print(f"\r\033[K  {MUTED}│ ✎ {n:>2}{R} {TEXT}{line}{R}", end="", flush=True)

        if not show and level >= 1:
            thinking(True)
        try:
            res = reasoner.answer(text, level, st["max"], st["temp"], on_step=on_step, on_token=on_token,
                                  effort=effort, conversation=conv, on_candidate=on_candidate)
        except KeyboardInterrupt:
            thinking(False)
            if state["writer"]:
                state["writer"].end()
            print(f"  {MUTED}[przerwano]{R}\n")
            return
        thinking(False)

        if res.computed:
            if state["steps"]:
                print(f"  {MUTED}└{R}")
            print(f"\n  {ACCENT}{BOLD}AETHER{R}")
            for line in res.text.splitlines():
                print(f"  {OK}{BOLD}{line}{R}")
        else:
            if not res.streamed:
                start_answer()
                for piece in res.pieces or [res.text]:
                    on_token(piece)
            state["writer"].end()
            if res.low_confidence:
                print(f"  {ui.WARN}⚠ niska pewność — to najlepsza próba modelu, ale najpewniej zgaduje{R}")

        if res.sources:
            refs = " · ".join(f"{ACCENT}[{i}]{R}{MUTED} {ui.clip(s.title, 30)}" for i, s in enumerate(res.sources, 1))
            print(f"\n  {MUTED}źródła: {refs}{R}")
        bits = [f"{time.time() - t:.1f} s", f"effort {R}{ecol}{effort.name}{R}{MUTED}"]
        if res.computed:
            bits.append(f"{OK}obliczone dokładnie{R}{MUTED}")
        elif res.confidence is not None:
            bits.append("pewność " + ui.confidence_label(res.confidence))
        if st["tokens"] and res.pieces:
            bits.append(f"{len(res.pieces)} tokenów")
        if res.followup_of:
            bits.append("↺ pamięta poprzednie pytanie")
        if res.support is not None:
            bits.append(f"oparte na źródłach {res.support:.0%}")
        print(f"  {MUTED}{' · '.join(bits)}{R}")
        st["last"], st["last_prompt"] = res, text
        main = next((s for s in res.sources if s.exact), res.sources[0] if res.sources else None)
        conv.add(text, res.text, topic=res.topic, source_title=main.title if main else "", effort=effort.name)

    # ------------------------------------------------------------------ one-shot

    if args.prompt:
        respond(" ".join(args.prompt))
        return 0

    # ------------------------------------------------------------------ interactive

    try:
        import readline
        hist = cfg.home / "aim_history"
        if hist.exists():
            readline.read_history_file(hist)
        readline.set_history_length(1000)
        names = sorted(set(COMMANDS) | set(ALIASES))

        def complete(prefix, i):
            buf = readline.get_line_buffer()
            if buf.startswith(("/effort ", "/e ")):
                opts = [e for e in EFFORTS if e.startswith(prefix)]
            else:
                opts = [c + " " for c in names if c.startswith(prefix)] if prefix.startswith("/") else []
            return opts[i] if i < len(opts) else None
        readline.set_completer(complete)
        readline.set_completer_delims(" ")
        readline.parse_and_bind("tab: complete")
    except (ImportError, OSError):
        readline = None

    mode = "rozmowa" if st["chat"] else "dopisywanie tekstu"
    kn = f"{OK}●{R} indeks wiedzy" if knowledge else f"{WARN}○{R} brak indeksu wiedzy"
    print(ui.banner([
        f"{TEXT}własny model {lm.n_params / 1e6:.1f}M{R} {MUTED}· krok {lm.step} · silnik Rust "
        f"{'f32' if args.f32 else 'int8'} · start {load_s:.1f} s{R}",
        f"{MUTED}tryb{R} {mode}  {MUTED}·  effort{R} {ui.EFFORT_COLORS[st['effort'].name]}{st['effort'].name}{R}  "
        f"{MUTED}·{R}  {kn}",
        f"{MUTED}/pomoc — polecenia · Tab uzupełnia · Ctrl-D kończy{R}",
    ]))
    if conv.restored:
        print(f"  {ACCENT2}↺{R} {MUTED}pamiętam ostatnie {conv.restored} wymiany z poprzedniej rozmowy "
              f"(/historia pokazuje, /nowa zaczyna od nowa){R}")
    if not st["chat"]:
        sft = (f"model rozmowy powstaje — {training_status(cfg.runs_dir / 'chat')}" if (cfg.runs_dir / "chat").exists()
               else "nauka rozmowy (SFT) ruszy automatycznie po pretreningu")
        print(f"  {WARN}⚠{R} {MUTED}To model po pretreningu: dopisuje dalszy ciąg tekstu, a na pogawędkę odpowiada\n"
              f"    kwestią z dialogu. Nie rozmawia jeszcze naprawdę — {sft}.\n"
              f"    Najlepiej działa początek zdania, np. {R}{TEXT}Kraków leży nad{R}{MUTED}, albo działanie: "
              f"{R}{TEXT}ile to 17*23{R}")

    while True:
        print()  # spacing printed separately: a newline inside a readline prompt breaks its redisplay
        prompt = ui.rl(f"{ui.EFFORT_COLORS[st['effort'].name]}{st['effort'].name}{R} {ACCENT}{BOLD}❯{R} ")
        try:
            line = input(prompt).strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print(f"\n  {MUTED}(Ctrl-D albo /wyjscie, żeby zakończyć){R}")
            continue
        if not line:
            continue
        if not line.startswith("/"):
            respond(line)
            continue
        cmd, _, arg = line.partition(" ")
        cmd, arg = ALIASES.get(cmd.lower(), cmd.lower()), arg.strip()
        if cmd == "/wyjscie":
            break
        elif cmd in ("/pomoc", "/"):
            print(help_text())
        elif cmd in ("/effort", "/poziom"):
            if arg:
                e = effort_from(arg)
                if e is None:
                    print(f"  {BAD}nieznany effort „{arg}”{R} {MUTED}— low · medium · high · very-high · max · ultra{R}")
                else:
                    st["effort"] = e
            e = st["effort"]
            print(f"  effort: {ui.EFFORT_COLORS[e.name]}{e.name}{R} ({e.label}) {MUTED}— {e.description}{R}")
            if not arg:
                print(f"  {MUTED}dostępne: " + " · ".join(EFFORTS) + f"   (np. /effort ultra){R}")
        elif cmd == "/pokaz":
            if arg in ("on", "off", "tak", "nie"):
                st["show"] = arg in ("on", "tak")
            else:
                st["show"] = not st["show"]
            print(f"  przebieg rozumowania: {'widoczny' if st['show'] else 'ukryty'}")
        elif cmd == "/ostatnie":
            res = st["last"]
            if res is None:
                print(f"  {MUTED}brak ostatniej odpowiedzi{R}")
                continue
            print(f"  {MUTED}┌ pełny przebieg · „{ui.clip(st['last_prompt'], 50)}”{R}")
            for step in res.steps:
                print(ui.step_line(step))
            for i, c in enumerate(res.candidates, 1):
                g = f"{c.grounding:.0%}" if c.grounding is not None else "–"
                print(f"\n  {MUTED}wariant {i}: pewność {math.exp(c.mean_logprob):.2f} · źródła {g} · "
                      f"jakość {c.quality:+.1f} · ocena {c.score:.2f}{R}")
                print(ui.wrap_block(c.text, 4, TEXT))
            print(f"  {MUTED}└{R}")
        elif cmd == "/zrodlo":
            res = st["last"]
            if res is None or not res.sources:
                print(f"  {MUTED}ostatnia odpowiedź nie miała źródeł{R}")
            elif not arg.isdigit() or not 1 <= int(arg) <= len(res.sources):
                print(f"  {MUTED}użycie: /zrodlo 1…{len(res.sources)}{R}")
            else:
                s = res.sources[int(arg) - 1]
                print(f"\n  {ACCENT}[{arg}]{R} {BOLD}{s.title}{R}  {MUTED}{s.license}{R}\n  {MUTED}{s.url}{R}\n")
                print(ui.wrap_block(s.text, 4, TEXT))
        elif cmd == "/temp":
            try:
                st["temp"] = max(0.0, min(2.0, float(arg.replace(",", "."))))
                print(f"  temperatura: {st['temp']}")
            except ValueError:
                print(f"  {MUTED}użycie: /temp 0.8   (teraz {st['temp']}){R}")
        elif cmd == "/dlugosc":
            if arg.isdigit() and int(arg) > 0:
                st["max"] = min(int(arg), lm.max_seq_len // 2)
                print(f"  maks. długość: {st['max']} tokenów")
            else:
                print(f"  {MUTED}użycie: /dlugosc 150   (teraz {st['max']}){R}")
        elif cmd == "/tryb":
            if arg == "rozmowa":
                st["chat"] = True
                conv.clear()
                if not lm.is_chat_model:
                    print(f"  {WARN}⚠{R} {MUTED}ten model nie był uczony rozmowy — odpowiedzi będą przypadkowe{R}")
            elif arg == "tekst":
                st["chat"] = False
            print(f"  tryb: {'rozmowa' if st['chat'] else 'dopisywanie tekstu'}")
        elif cmd == "/nowa":
            conv.clear()
            print(f"  {MUTED}nowa rozmowa — bieżący wątek zapomniany (zapisy zostają w pamięci długoterminowej){R}")
        elif cmd == "/historia":
            if not conv.turns:
                print(f"  {MUTED}pamięć rozmowy jest pusta{R}")
            for i, turn in enumerate(conv.turns[-6:], 1):
                print(f"  {ACCENT2}{i}{R} {BOLD}Ty:{R} {ui.clip(turn.user, ui.width() - 14)}")
                print(f"    {MUTED}AETHER: {ui.clip(turn.answer, ui.width() - 14)}{R}")
        elif cmd == "/tokeny":
            st["tokens"] = (arg in ("on", "tak")) if arg in ("on", "off", "tak", "nie") else not st["tokens"]
            hint = f"{MUTED} — każdy kolorowy kawałek to jeden krok generowania modelu{R}" if st["tokens"] else ""
            print(f"  podział na tokeny: {'widoczny' if st['tokens'] else 'ukryty'}{hint}")
        elif cmd == "/status":
            stop = f"{BAD}ZAŁĄCZONY{R}" if cfg.killswitch_file.exists() else "nie"
            stats = memory.stats()
            n_mem = sum(sum(v.values()) for v in stats.values())
            print(f"  {MUTED}model{R}    {lm.n_params / 1e6:.1f}M parametrów · krok {lm.step} · {lm.device}\n"
                  f"  {MUTED}trening{R}  {training_status(run)}\n"
                  f"  {MUTED}pamięć{R}   {n_mem} wpisów {MUTED}{stats}{R}\n"
                  f"  {MUTED}wiedza{R}   {'indeks Wikipedii' if knowledge else 'brak'}\n"
                  f"  {MUTED}STOP{R}     {stop}")
        elif cmd == "/pamiec":
            hits = memory.search(arg) if arg else []
            for m in hits:
                print(f"  {ACCENT}#{m.id}{R} {MUTED}{m.kind} · pewność {m.confidence:.2f}{R}  "
                      f"{ui.clip(m.content, ui.width() - 30)}")
            if not hits:
                print(f"  {MUTED}brak wyników{R}")
        elif cmd == "/zapamietaj":
            if arg:
                mid = memory.add(Kind.SEMANTIC, arg, confidence=0.6, sources=["user_assertion"])
                print(f"  {OK}zapisano #{mid}{R} {MUTED}(pewność 0.60 — twierdzenie użytkownika, do weryfikacji){R}")
            else:
                print(f"  {MUTED}użycie: /zapamietaj <fakt>{R}")
        elif cmd == "/wyczysc":
            print("\033[2J\033[H", end="")
        else:
            close = [c for c in COMMANDS if c.startswith(cmd[:3])]
            hint = f" — może {ACCENT}{close[0]}{R}{MUTED}?" if close else ""
            print(f"  {MUTED}nieznane polecenie {cmd}{hint} (/pomoc){R}")

    if readline:
        try:
            readline.write_history_file(cfg.home / "aim_history")
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # output piped into e.g. `head`, which closed early
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
