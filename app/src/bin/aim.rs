//! AIM — AETHER 2.0 terminal (Rust). Start it by typing `AIM`.

use aether::assistant::{Assistant, Event, Response, Route};
use aether::confidence::Level as Conf;
use aether::config::{self, Settings};
use aether::effort::{Level, ALL};
use aether::generate::{aew_meta, Generator, LmGenerator};
use aether::knowledge::Knowledge;
use aether::memory::MemoryDb;
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::validate::Validator;
use rustyline::{Config, Context, Editor, Helper};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const R: &str = "\x1b[0m";
const B: &str = "\x1b[1m";
const MUTED: &str = "\x1b[38;5;245m";
const ACCENT: &str = "\x1b[38;5;81m";
const ACCENT2: &str = "\x1b[38;5;141m";
const OK: &str = "\x1b[38;5;78m";
const WARN: &str = "\x1b[38;5;214m";
const BAD: &str = "\x1b[38;5;203m";
const TEXT: &str = "\x1b[38;5;253m";

const COMMANDS: &[(&str, &str)] = &[
    ("/pomoc", "lista poleceń (też /help)"),
    ("/effort", "poziom pracy: low · medium · high · very-high · max · ultra"),
    ("/pokaz", "pokaż / ukryj przebieg rozumowania (on | off)"),
    ("/diag", "tryb diagnostyczny: pełny przebieg przetwarzania (on | off)"),
    ("/ostatnie", "pełny przebieg ostatniej odpowiedzi"),
    ("/zrodlo", "pełna treść źródła z ostatniej odpowiedzi (/zrodlo 1)"),
    ("/nowa", "nowa rozmowa — AETHER zapomina bieżący wątek (też /new)"),
    ("/historia", "ostatnie wymiany (też /history)"),
    ("/pamiec", "szukaj w pamięci długoterminowej (też /memory)"),
    ("/terminal", "prawdziwy terminal w Twoim workspace (piaskownica): /terminal help"),
    ("/projekt", "projekty: lista · nowy <nazwa> · <nazwa> (przełącz) · pliki · archiwizuj · usun"),
    ("/zadania", "zapisane zadania · /zadania <id> · /zadania wznow <id>"),
    ("/eksport", "eksport wszystkich Twoich danych do JSON"),
    ("/kopia", "kopia zapasowa bazy (właściciel)"),
    ("/status", "stan modelu, wiedzy, pamięci i ustawień"),
    ("/wyczysc", "wyczyść ekran (też /clear)"),
    ("/wyjscie", "zakończ (też /exit, /q, Ctrl-D)"),
];
const ALIASES: &[(&str, &str)] = &[("/help", "/pomoc"), ("/new", "/nowa"), ("/history", "/historia"), ("/memory", "/pamiec"),
    ("/clear", "/wyczysc"), ("/exit", "/wyjscie"), ("/q", "/wyjscie"), ("/quit", "/wyjscie"), ("/e", "/effort"),
    ("/pokaż", "/pokaz"), ("/pamięć", "/pamiec"), ("/źródło", "/zrodlo"), ("/wyjście", "/wyjscie"), ("/wyczyść", "/wyczysc")];

struct AimHelper;

impl Completer for AimHelper {
    type Candidate = Pair;
    fn complete(&self, line: &str, pos: usize, _: &Context<'_>) -> rustyline::Result<(usize, Vec<Pair>)> {
        let line = &line[..pos];
        if let Some(arg) = line.strip_prefix("/effort ").or_else(|| line.strip_prefix("/e ")) {
            let start = pos - arg.len();
            return Ok((start, ALL.iter().filter(|l| l.name().starts_with(&arg.to_lowercase()))
                .map(|l| Pair { display: format!("{:<10} {}", l.name(), l.profile().description), replacement: l.name().into() }).collect()));
        }
        for cmd in ["/pokaz ", "/diag "] {
            if let Some(arg) = line.strip_prefix(cmd) {
                let start = pos - arg.len();
                return Ok((start, ["on", "off"].iter().filter(|o| o.starts_with(arg)).map(|o| Pair { display: o.to_string(), replacement: o.to_string() }).collect()));
            }
        }
        if line.starts_with('/') && !line.contains(' ') {
            let mut v: Vec<Pair> = COMMANDS.iter().filter(|(c, _)| c.starts_with(line))
                .map(|(c, d)| Pair { display: format!("{c:<11} {d}"), replacement: format!("{c} ") }).collect();
            v.extend(ALIASES.iter().filter(|(a, _)| a.starts_with(line) && line.len() > 1).map(|(a, _)| Pair { display: a.to_string(), replacement: format!("{a} ") }));
            return Ok((0, v));
        }
        Ok((pos, vec![]))
    }
}

impl Hinter for AimHelper {
    type Hint = String;
    fn hint(&self, line: &str, pos: usize, _: &Context<'_>) -> Option<String> {
        if pos < line.len() || !line.starts_with('/') || line.contains(' ') || line.len() < 2 {
            return None;
        }
        COMMANDS.iter().find(|(c, _)| c.starts_with(line) && *c != line).map(|(c, _)| c[line.len()..].to_string())
    }
}

impl Highlighter for AimHelper {
    fn highlight_hint<'h>(&self, hint: &'h str) -> std::borrow::Cow<'h, str> {
        std::borrow::Cow::Owned(format!("{MUTED}{hint}{R}"))
    }
}
impl Validator for AimHelper {}
impl Helper for AimHelper {}

fn width() -> usize {
    std::env::var("COLUMNS").ok().and_then(|c| c.parse().ok()).unwrap_or(100).clamp(40, 110)
}

fn clip(s: &str, n: usize) -> String {
    let s: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() <= n { s } else { format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>()) }
}

fn wrap(text: &str, indent: usize) -> String {
    let w = width() - indent - 1;
    let mut out = vec![];
    for para in text.split('\n') {
        let mut line = String::new();
        for word in para.split_whitespace() {
            if !line.is_empty() && line.chars().count() + 1 + word.chars().count() > w {
                out.push(format!("{}{line}", " ".repeat(indent)));
                line.clear();
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        out.push(format!("{}{line}", " ".repeat(indent)));
    }
    out.join("\n")
}

fn conf_badge(c: Conf) -> String {
    match c {
        Conf::High => format!("{OK}●●● HIGH{R}"),
        Conf::Medium => format!("{WARN}●●○ MEDIUM{R}"),
        Conf::Low => format!("{BAD}●○○ LOW{R}"),
        Conf::Unknown => format!("{MUTED}○○○ UNKNOWN{R}"),
    }
}

fn effort_color(l: Level) -> &'static str {
    match l {
        Level::Low => "\x1b[38;5;245m",
        Level::Medium => "\x1b[38;5;81m",
        Level::High => "\x1b[38;5;78m",
        Level::VeryHigh => "\x1b[38;5;221m",
        Level::Max => "\x1b[38;5;208m",
        Level::Ultra => "\x1b[38;5;201m",
    }
}


fn print_trace(r: &Response, full: bool) {
    let t = &r.trace;
    let line = |icon: &str, text: String| println!("  {MUTED}│{R} {icon} {text}");
    println!("  {MUTED}┌ przebieg{R}");
    let intents = t.intents.iter().take(if full { 6 } else { 3 }).map(|(i, s)| format!("{i} {s:.2}")).collect::<Vec<_>>().join(", ");
    line(&format!("{ACCENT2}◆{R}"), format!("{MUTED}intencja:{R} {intents}"));
    if full {
        for reason in &t.reasons {
            line(" ", format!("{MUTED}{reason}{R}"));
        }
    }
    if t.resolution != "Standalone" || !t.context_notes.is_empty() {
        line(&format!("{ACCENT2}↺{R}"), format!("{MUTED}kontekst:{R} {} {}", t.resolution, t.context_notes.join("; ")));
    }
    if let Some(g) = &t.gate {
        let s = if g.retrieve { format!("{OK}ON{R}") } else { format!("{MUTED}OFF{R}") };
        line(&format!("{ACCENT}≡{R}"), format!("{MUTED}wyszukiwanie:{R} {s} {MUTED}— {}{R}{}", g.reason,
                                               if g.retrieve { format!(" · źródeł: {}", t.sources) } else { String::new() }));
    }
    for (i, h) in r.sources.iter().enumerate().take(if full { 10 } else { 3 }) {
        line(" ", format!("{ACCENT}[{}]{R} {B}{}{R} {MUTED}{}{R}", i + 1, clip(&h.title, 40), clip(&h.text, width().saturating_sub(60))));
    }
    if t.requested > 0 {
        line(&format!("{MUTED}◇{R}"), format!("{MUTED}warianty: zamówione {} · wygenerowane {} · unikalne {} · duplikaty {} · trudność {:.1}{R}",
                                             t.requested, t.generated, t.unique, t.duplicates, t.difficulty));
        for row in t.ranking.iter().take(if full { 20 } else { 4 }) {
            let mark = if row.rejected.is_some() { format!("{BAD}✗{R}") } else { format!("{OK}✓{R}") };
            line(" ", format!("{mark} {:>2} {MUTED}ocena {:+.2}{R} {}", row.index + 1, row.total, clip(&row.preview, width().saturating_sub(30))));
            if full {
                line(" ", format!("     {MUTED}{}{}{R}", row.criteria, row.rejected.as_ref().map(|r| format!(" · odrzucony: {r}")).unwrap_or_default()));
            }
        }
    }
    for s in t.steps.iter().take(if full { 30 } else { 6 }) {
        line(&format!("{OK}∑{R}"), format!("{MUTED}{s}{R}"));
    }
    if !t.choice.is_empty() {
        line(&format!("{WARN}★{R}"), format!("{MUTED}wybór:{R} {}", t.choice));
    }
    line(&format!("{MUTED}◎{R}"), format!("{MUTED}pewność:{R} {} {MUTED}— {}{R}", r.confidence.level.label(), r.confidence.reasons.join("; ")));
    if full {
        let tm = t.timings.iter().map(|(k, v)| format!("{k} {v:.1} ms")).collect::<Vec<_>>().join(" · ");
        line(&format!("{MUTED}⏱{R}"), format!("{MUTED}{tm}{R}"));
    }
    println!("  {MUTED}└{R}");
}

fn main() {
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        // decoding is many small parallel products; hyper-threads only add overhead (measured: 6 > 12 threads)
        let physical = std::thread::available_parallelism().map(|n| n.get() / 2).unwrap_or(4).max(1);
        std::env::set_var("RAYON_NUM_THREADS", physical.to_string());
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".aether");
    let (mut settings, warning) = config::load(&home);
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(i) = args.iter().position(|a| a == "-e" || a == "--effort") {
        if let Some(l) = args.get(i + 1).and_then(|s| Level::parse(s)) {
            settings.effort = l.name().into();
        }
    }
    let one_shot: Vec<&String> = args.iter().enumerate().filter(|(i, a)| !a.starts_with('-') && !(*i > 0 && (args[i - 1] == "-e" || args[i - 1] == "--effort"))).map(|(_, a)| a).collect();

    // model
    let t0 = Instant::now();
    let run = ["chat", "main"].iter().map(|r| home.join("runs").join(r)).find(|r| r.join("model.aew").exists());
    let (generator, model_info): (Option<Box<dyn Generator>>, String) = match &run {
        Some(run) => match LmGenerator::load(&run.join("model.aew"), &run.join("tokenizer.json"), true) {
            Ok(g) => {
                let meta = aew_meta(&run.join("model.aew")).unwrap_or_default();
                let stale = run.join("best.pt").metadata().and_then(|b| b.modified()).ok()
                    .zip(run.join("model.aew").metadata().and_then(|a| a.modified()).ok()).is_some_and(|(b, a)| b > a);
                let info = format!("model {:.1}M · krok {} · {}{}", meta["n_params"].as_f64().unwrap_or(0.0) / 1e6,
                                   meta["step"].as_i64().unwrap_or(0), run.file_name().unwrap().to_string_lossy(),
                                   if stale { format!(" {WARN}(jest nowszy checkpoint — wagi .aew zapisze trening){R}") } else { String::new() });
                (Some(Box::new(g)), info)
            }
            Err(e) => (None, format!("{BAD}model nie wczytany: {e}{R}")),
        },
        None => (None, format!("{BAD}brak modelu (~/.aether/runs/*/model.aew){R}")),
    };
    let knowledge = Knowledge::open(&home.join("data/knowledge.sqlite3")).ok();
    let memory = match MemoryDb::open_local(&home) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("  pamięć niedostępna: {e}");
            None
        }
    };
    let restored = memory.as_ref().map(|m| m.recent_exchanges(30.0, 4)).unwrap_or_default();
    let (has_model, has_knowledge, has_memory) = (generator.is_some(), knowledge.is_some(), memory.is_some());
    let mut a = Assistant::new(generator, knowledge, memory, settings.effort());
    if let Some(m) = &a.memory {
        match aether::cli::setup_exec(&home, m) {
            Ok(env) => a.exec = Some(env),
            Err(e) => eprintln!("  środowisko wykonawcze niedostępne: {e}"),
        }
    }
    let mut wb = a.exec.as_ref().map(|env| aether::cli::workbench(env, a.memory.as_ref()));
    for ex in &restored {
        a.state.record(&ex.user, &ex.answer, aether::intent::Intent::SmallTalk, None);
    }
    let load_ms = t0.elapsed().as_millis();

    let mut last: Option<Response> = None;
    let respond = |a: &mut Assistant, text: &str, settings: &Settings, last: &mut Option<Response>| {
        println!();
        let t = Instant::now();
        let mut live = String::new();
        let tty = std::io::IsTerminal::is_terminal(&std::io::stdout());
        let r = a.respond(text, &mut |e| match e {
            Event::Stage(s) if tty && settings.show_reasoning => {
                print!("\r\x1b[K  {MUTED}… {s}{R}");
                let _ = std::io::stdout().flush();
            }
            Event::CandidateStart(_) => live.clear(),
            Event::CandidateToken(i, p) if tty && settings.show_reasoning => {
                live.push_str(p);
                print!("\r\x1b[K  {MUTED}✎ {:>2}{R} {TEXT}{}{R}", i + 1, clip(&live, width().saturating_sub(12)));
                let _ = std::io::stdout().flush();
            }
            _ => {}
        });
        if tty {
            print!("\r\x1b[K");
        }
        if settings.show_reasoning || settings.diagnostics {
            print_trace(&r, settings.diagnostics);
        }
        println!("\n  {ACCENT}{B}AETHER{R}");
        if r.code.as_ref().is_some_and(|c| c.code_likeness >= 0.5) {
            let c = r.code.as_ref().unwrap();
            let intro = r.text.split('\n').next().filter(|l| l.starts_with("Nie udało")).map(|l| format!("  {WARN}{l}{R}\n")).unwrap_or_default();
            print!("{intro}");
            println!("  {MUTED}┌─ {} {}{R}", c.language, if c.checked { if c.syntax_ok { format!("{OK}· składnia OK{R}") } else { format!("{BAD}· błędy składni: {}{R}", c.error_nodes) } } else { "· składnia niesprawdzona".into() });
            for l in c.code.lines() {
                println!("  {MUTED}│{R} {TEXT}{l}{R}");
            }
            if let Route::CodeLoop { verified } = r.route {
                // status and test results follow the code block in the response text
                let after = r.text.rsplit_once("```").map(|(_, t)| t.trim()).unwrap_or("");
                let mut lines = after.lines();
                if let Some(status) = lines.next() {
                    println!("  {MUTED}└─{R} {}{status}{R}", if verified { OK } else if status.starts_with('◐') { WARN } else { BAD });
                }
                for l in lines {
                    let col = if l.trim_start().starts_with('✔') { OK } else if l.trim_start().starts_with('✘') { BAD } else { MUTED };
                    println!("  {col}{l}{R}");
                }
            } else {
                println!("  {MUTED}└─ kod nie był uruchamiany (piaskownica niedostępna){R}");
            }
        } else {
            let color = if matches!(r.route, Route::Calculator | Route::LogicSolver | Route::ContextFacts) { OK } else { TEXT };
            println!("{color}{}{R}", wrap(&r.text, 2));
        }
        if !r.sources.is_empty() {
            let refs = r.sources.iter().enumerate().map(|(i, s)| format!("{ACCENT}[{}]{R}{MUTED} {}", i + 1, clip(&s.title, 30))).collect::<Vec<_>>().join(" · ");
            println!("\n  {MUTED}źródła: {refs}{R}");
        }
        let route = match r.quoted_source {
            Some(n) => format!("cytat ze źródła [{}]", n + 1),
            None => r.route.label().to_string(),
        };
        println!("  {MUTED}{:.1} s · effort {}{}{R}{MUTED} · {route} · pewność {}{MUTED}{R}", t.elapsed().as_secs_f64(), effort_color(a.effort), a.effort.label(),
                 conf_badge(r.confidence.level));
        *last = Some(r);
    };

    if !one_shot.is_empty() {
        let text = one_shot.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ");
        respond(&mut a, &text, &settings, &mut last);
        return;
    }

    let dot = |b: bool| if b { format!("{OK}●{R}") } else { format!("{BAD}○{R}") };
    let w = 84usize.min(width());
    let row = |s: String| {
        let vis = strip_ansi(&s).chars().count();
        println!("{ACCENT}│{R} {s}{} {ACCENT}│{R}", " ".repeat(w.saturating_sub(4 + vis)));
    };
    println!("{ACCENT}╭─ {B}AETHER 2.0{R}{ACCENT} {}╮{R}", "─".repeat(w.saturating_sub(16)));
    row(format!("{TEXT}{}{R} {MUTED}· Rust int8 · start {load_ms} ms{R}", strip_ansi(&model_info).chars().take(60).collect::<String>()));
    row(format!("EFFORT {}{}{R} {MUTED}·{R} model {} {MUTED}·{R} wiedza {} {MUTED}·{R} pamięć {} {MUTED}·{R} internet {}",
                effort_color(a.effort), a.effort.label(), dot(has_model), dot(has_knowledge), dot(has_memory), format!("{MUTED}○ offline{R}")));
    row(format!("{MUTED}/pomoc — polecenia · Tab uzupełnia · /diag — pełny przebieg · Ctrl-D kończy{R}"));
    println!("{ACCENT}╰{}╯{R}", "─".repeat(w.saturating_sub(2)));
    if model_info.contains('(') {
        println!("  {model_info}");
    }
    if let Some(wn) = warning {
        println!("  {WARN}⚠ {wn}{R}");
    }
    if !restored.is_empty() {
        println!("  {ACCENT2}↺{R} {MUTED}pamiętam ostatnie {} wymiany z poprzedniej rozmowy (/historia, /nowa){R}", restored.len());
    }

    let mut rl: Editor<AimHelper, rustyline::history::FileHistory> =
        Editor::with_config(Config::builder().completion_type(rustyline::CompletionType::List).auto_add_history(true).build()).expect("terminal");
    rl.set_helper(Some(AimHelper));
    let hist = home.join("aim2_history");
    let _ = rl.load_history(&hist);
    loop {
        println!();
        let prompt = format!("{}{}{R} {ACCENT}{B}❯{R} ", effort_color(a.effort), a.effort.name());
        let line = match rl.readline(&prompt) {
            Ok(l) => l.trim().to_string(),
            Err(ReadlineError::Interrupted) => {
                println!("  {MUTED}(Ctrl-D albo /wyjscie, żeby zakończyć){R}");
                continue;
            }
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }
        if !line.starts_with('/') {
            respond(&mut a, &line, &settings, &mut last);
            continue;
        }
        let (cmd, arg) = line.split_once(' ').map(|(c, a)| (c.to_lowercase(), a.trim().to_string())).unwrap_or((line.to_lowercase(), String::new()));
        let cmd = ALIASES.iter().find(|(al, _)| *al == cmd).map(|(_, c)| c.to_string()).unwrap_or(cmd);
        match cmd.as_str() {
            "/wyjscie" => break,
            "/pomoc" | "/" => {
                println!("{B}Polecenia{R}  {MUTED}(Tab uzupełnia, też argumenty){R}");
                for (c, d) in COMMANDS {
                    println!("  {ACCENT}{c:<11}{R} {MUTED}{d}{R}");
                }
                println!("\n{B}Effort{R}");
                for l in ALL {
                    println!("  {}{:<10}{R} {MUTED}{}{R}", effort_color(l), l.label(), l.profile().description);
                }
                println!("\n{MUTED}Pewność: HIGH — narzędzie / sprawdzone · MEDIUM — prawdopodobne, częściowo sprawdzone · LOW — niesprawdzone · UNKNOWN — brak danych{R}");
            }
            "/effort" => {
                if arg.is_empty() {
                    println!("  effort: {}{}{R} {MUTED}— {}{R}", effort_color(a.effort), a.effort.label(), a.effort.profile().description);
                    println!("  {MUTED}dostępne: {}{R}", ALL.iter().map(|l| l.name()).collect::<Vec<_>>().join(" · "));
                } else if let Some(l) = Level::parse(&arg) {
                    println!("  {MUTED}[EFFORT]{R} {} → {}{}{R}", a.effort.label(), effort_color(l), l.label());
                    a.effort = l;
                    settings.effort = l.name().into();
                    let _ = config::save(&home, &settings);
                } else {
                    println!("  {BAD}nieznany poziom „{arg}”{R} {MUTED}— low · medium · high · very-high · max · ultra{R}");
                }
            }
            "/pokaz" | "/diag" => {
                let field = if cmd == "/pokaz" { &mut settings.show_reasoning } else { &mut settings.diagnostics };
                *field = match arg.as_str() { "on" | "tak" => true, "off" | "nie" => false, _ => !*field };
                println!("  {}: {}", if cmd == "/pokaz" { "przebieg rozumowania" } else { "tryb diagnostyczny" }, if *field { "włączony" } else { "wyłączony" });
                let _ = config::save(&home, &settings);
            }
            "/ostatnie" => match &last {
                Some(r) => print_trace(r, true),
                None => println!("  {MUTED}brak ostatniej odpowiedzi{R}"),
            },
            "/zrodlo" => match &last {
                Some(r) if !r.sources.is_empty() => match arg.parse::<usize>().ok().filter(|n| *n >= 1 && *n <= r.sources.len()) {
                    Some(n) => {
                        let s = &r.sources[n - 1];
                        println!("\n  {ACCENT}[{n}]{R} {B}{}{R}  {MUTED}{}{R}\n  {MUTED}{}{R}\n", s.title, s.license, s.url);
                        println!("{TEXT}{}{R}", wrap(&s.text, 4));
                    }
                    None => println!("  {MUTED}użycie: /zrodlo 1…{}{R}", r.sources.len()),
                },
                _ => println!("  {MUTED}ostatnia odpowiedź nie miała źródeł{R}"),
            },
            "/terminal" => match wb.as_mut() {
                Some(w) => print_block(&aether::cli::terminal_cmd(&a, w, if arg.is_empty() { "help" } else { &arg })),
                None => println!("  {BAD}terminal niedostępny{R}"),
            },
            "/projekt" => match wb.as_mut() {
                Some(w) => print_block(&aether::cli::project_cmd(&mut a, w, &arg)),
                None => println!("  {BAD}workspace niedostępny{R}"),
            },
            "/zadania" => print_block(&aether::cli::tasks_cmd(&a, &arg)),
            "/eksport" => print_block(&aether::cli::export_cmd(&a)),
            "/kopia" => print_block(&aether::cli::backup_cmd(&home, &a)),
            "/nowa" => {
                a.state = aether::context::ConversationState { facts: a.state.facts.clone(), ..Default::default() };
                println!("  {MUTED}nowa rozmowa — bieżący wątek zapomniany (zapamiętane fakty zostają){R}");
            }
            "/historia" => {
                if a.state.turns.is_empty() {
                    println!("  {MUTED}pamięć rozmowy jest pusta{R}");
                }
                for (i, t) in a.state.turns.iter().rev().take(6).rev().enumerate() {
                    println!("  {ACCENT2}{}{R} {B}Ty:{R} {}", i + 1, clip(&t.user, width() - 14));
                    println!("    {MUTED}AETHER: {}{R}", clip(&t.answer, width() - 14));
                }
                if let Some(task) = &a.state.current_task {
                    println!("  {MUTED}bieżące zadanie: {}{R}", task.instruction);
                }
            }
            "/pamiec" => match &a.memory {
                Some(m) if !arg.is_empty() => {
                    let hits = m.search(&arg, 8);
                    if hits.is_empty() {
                        println!("  {MUTED}brak wyników{R}");
                    }
                    for (k, c) in hits {
                        println!("  {MUTED}{k}{R} {}", clip(&c, width() - 16));
                    }
                }
                Some(m) => {
                    println!("  {MUTED}pamięć: {}{R}", m.stats().iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join(" · "));
                    for f in &a.state.facts {
                        println!("  {MUTED}fakt:{R} {} — {}: {}", f.subject, f.attribute, f.value);
                    }
                    println!("  {MUTED}szukanie: /pamiec <zapytanie>{R}");
                }
                None => println!("  {BAD}pamięć niedostępna{R}"),
            },
            "/status" => {
                let rss = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).map(|l| l.to_string())).unwrap_or_default();
                println!("  {MUTED}model{R}     {}", strip_ansi(&model_info));
                println!("  {MUTED}silnik{R}    Rust int8 · wątki {}", std::env::var("RAYON_NUM_THREADS").unwrap_or_default());
                println!("  {MUTED}effort{R}    {} — {}", a.effort.label(), a.effort.profile().description);
                println!("  {MUTED}wiedza{R}    {}", if has_knowledge { "indeks Wikipedii" } else { "brak" });
                println!("  {MUTED}pamięć{R}    {}", if has_memory { "baza osobista ~/.aether/data/aether.sqlite3" } else { "brak" });
                println!("  {MUTED}internet{R}  offline (moduł Research niezaimplementowany)");
                println!("  {MUTED}proces{R}    {}", rss.split_whitespace().skip(1).collect::<Vec<_>>().join(" "));
            }
            "/wyczysc" => print!("\x1b[2J\x1b[H"),
            _ => {
                let close = COMMANDS.iter().find(|(c, _)| c.starts_with(&cmd[..cmd.len().min(3)])).map(|(c, _)| format!(" — może {ACCENT}{c}{R}{MUTED}?")).unwrap_or_default();
                println!("  {MUTED}nieznane polecenie {cmd}{close} (/pomoc){R}");
            }
        }
    }
    let _ = rl.save_history(&hist);
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::new();
    let mut esc = false;
    for c in s.chars() {
        if c == '\x1b' {
            esc = true;
        } else if esc {
            if c == 'm' {
                esc = false;
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Indented multi-line output of a command.
fn print_block(s: &str) {
    for l in s.lines() {
        println!("  {l}");
    }
}
