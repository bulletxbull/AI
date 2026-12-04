//! AIM w przeglądarce — lokalny serwer HTTP (tylko 127.0.0.1) nad tym samym silnikiem co terminal `AIM`.
//! Start: `aim-web` (domyślnie http://127.0.0.1:8484, port: `--port N` albo AIM_WEB_PORT).

use aether::assistant::{Assistant, Event, Response};
use aether::config;
use aether::effort::{Level, ALL};
use aether::generate::{aew_meta, Generator, LmGenerator};
use aether::knowledge::Knowledge;
use aether::memory::MemoryDb;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Instant;

const PAGE: &str = include_str!("../../web/index.html");

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> Option<Request> {
    let mut r = BufReader::new(stream);
    let mut first = String::new();
    r.read_line(&mut first).ok()?;
    let mut parts = first.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.split('?').next()?.to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).ok()? == 0 {
            break;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    if len > 1 << 20 {
        return None;
    }
    let mut body = vec![0; len];
    r.read_exact(&mut body).ok()?;
    Some(Request { method, path, body })
}

fn send(mut s: &TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let _ = write!(s, "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len());
    let _ = s.write_all(body);
}

fn send_json(s: &TcpStream, v: Value) {
    send(s, "200 OK", "application/json; charset=utf-8", v.to_string().as_bytes());
}

fn response_json(r: &Response, a: &Assistant, secs: f64, session: (usize, usize)) -> Value {
    let t = &r.trace;
    let tk = &t.tokens;
    json!({
        "tokens": { "prompt": tk.prompt, "generated": tk.generated, "answer": tk.answer, "total": tk.total(),
                    "context_window": tk.context_window, "calls": tk.calls,
                    "decode_ms": tk.decode_ms, "prefill_ms": tk.prefill_ms, "tokens_per_s": tk.tokens_per_s() },
        "session_tokens": { "prompt": session.0, "generated": session.1, "total": session.0 + session.1 },
        "type": "done",
        "text": r.text,
        "route": match r.quoted_source { Some(n) => format!("cytat ze źródła [{}]", n + 1), None => r.route.label().to_string() },
        "plain_tool": matches!(r.route, aether::assistant::Route::Calculator | aether::assistant::Route::LogicSolver | aether::assistant::Route::ContextFacts),
        "confidence": { "level": r.confidence.level.label(), "reasons": r.confidence.reasons },
        "sources": r.sources.iter().map(|h| json!({"title": h.title, "text": h.text, "url": h.url, "license": h.license})).collect::<Vec<_>>(),
        "code": r.code.as_ref().filter(|c| c.code_likeness >= 0.5).map(|c| json!({
            "language": c.language, "code": c.code, "checked": c.checked, "syntax_ok": c.syntax_ok, "error_nodes": c.error_nodes })),
        "effort": a.effort.name(),
        "seconds": secs,
        "trace": {
            "intents": t.intents,
            "reasons": t.reasons,
            "resolution": t.resolution,
            "context_notes": t.context_notes,
            "gate": t.gate.as_ref().map(|g| json!({"retrieve": g.retrieve, "reason": g.reason})),
            "sources": t.sources,
            "difficulty": t.difficulty,
            "requested": t.requested, "generated": t.generated, "unique": t.unique, "duplicates": t.duplicates,
            "ranking": t.ranking.iter().map(|row| json!({"index": row.index, "total": row.total, "criteria": row.criteria, "rejected": row.rejected, "preview": row.preview})).collect::<Vec<_>>(),
            "choice": t.choice,
            "steps": t.steps,
            "timings": t.timings,
        }
    })
}

fn main() {
    if std::env::var("RAYON_NUM_THREADS").is_err() {
        let physical = std::thread::available_parallelism().map(|n| n.get() / 2).unwrap_or(4).max(1);
        std::env::set_var("RAYON_NUM_THREADS", physical.to_string());
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let port: u16 = args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1)).cloned()
        .or_else(|| std::env::var("AIM_WEB_PORT").ok()).and_then(|p| p.parse().ok()).unwrap_or(8484);
    let open_browser = !args.iter().any(|a| a == "--no-open");

    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".aether");
    let (mut settings, _) = config::load(&home);
    let t0 = Instant::now();
    let run = ["chat", "main"].iter().map(|r| home.join("runs").join(r)).find(|r| r.join("model.aew").exists());
    let (generator, model_info): (Option<Box<dyn Generator>>, String) = match &run {
        Some(run) => match LmGenerator::load(&run.join("model.aew"), &run.join("tokenizer.json"), true) {
            Ok(g) => {
                let meta = aew_meta(&run.join("model.aew")).unwrap_or_default();
                let info = format!("model {:.1}M · krok {} · {}", meta["n_params"].as_f64().unwrap_or(0.0) / 1e6,
                                   meta["step"].as_i64().unwrap_or(0), run.file_name().unwrap().to_string_lossy());
                (Some(Box::new(g)), info)
            }
            Err(e) => (None, format!("model nie wczytany: {e}")),
        },
        None => (None, "brak modelu (~/.aether/runs/*/model.aew)".into()),
    };
    let knowledge = Knowledge::open(&home.join("data/knowledge.sqlite3")).ok();
    let memory = MemoryDb::open(&home.join("data/memory.sqlite3")).ok();
    let restored = memory.as_ref().map(|m| m.recent_exchanges(30.0, 4)).unwrap_or_default();
    let (has_model, has_knowledge, has_memory) = (generator.is_some(), knowledge.is_some(), memory.is_some());
    let mut a = Assistant::new(generator, knowledge, memory, settings.effort());
    for ex in &restored {
        a.state.record(&ex.user, &ex.answer, aether::intent::Intent::SmallTalk, None);
    }
    let load_ms = t0.elapsed().as_millis();
    let mut session: (usize, usize) = (0, 0);

    let addr = format!("127.0.0.1:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("nie mogę otworzyć {addr}: {e} (inny port: aim-web --port 8485)");
            std::process::exit(1);
        }
    };
    let url = format!("http://{addr}");
    println!("AETHER w przeglądarce: {url}  ({model_info}, start {load_ms} ms) · Ctrl-C kończy");
    if open_browser {
        let _ = std::process::Command::new("xdg-open").arg(&url)
            .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn();
    }

    // one request at a time: the model is single-user and generation already uses all cores
    for stream in listener.incoming().flatten() {
        let Some(req) = read_request(&stream) else { continue };
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/") | ("GET", "/index.html") => send(&stream, "200 OK", "text/html; charset=utf-8", PAGE.as_bytes()),
            ("GET", "/api/status") => send_json(&stream, json!({
                "model": model_info, "has_model": has_model, "has_knowledge": has_knowledge, "has_memory": has_memory,
                "session_tokens": { "prompt": session.0, "generated": session.1, "total": session.0 + session.1 },
                "effort": a.effort.name(), "show_reasoning": settings.show_reasoning, "load_ms": load_ms as u64,
                "levels": ALL.iter().map(|l| json!({"name": l.name(), "label": l.label(), "description": l.profile().description})).collect::<Vec<_>>(),
                "history": a.state.turns.iter().map(|t| json!({"user": t.user, "answer": t.answer})).collect::<Vec<_>>(),
            })),
            ("POST", "/api/new") => {
                a.state = aether::context::ConversationState { facts: a.state.facts.clone(), ..Default::default() };
                send_json(&stream, json!({"ok": true}));
            }
            ("POST", "/api/effort") => {
                let v: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                match v["effort"].as_str().and_then(Level::parse) {
                    Some(l) => {
                        a.effort = l;
                        settings.effort = l.name().into();
                        let _ = config::save(&home, &settings);
                        send_json(&stream, json!({"ok": true, "effort": l.name()}));
                    }
                    None => send(&stream, "400 Bad Request", "application/json", br#"{"ok":false}"#),
                }
            }
            ("POST", "/api/ask") => {
                let v: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                let text = v["text"].as_str().unwrap_or("").trim().to_string();
                if text.is_empty() {
                    send(&stream, "400 Bad Request", "application/json", br#"{"error":"puste pytanie"}"#);
                    continue;
                }
                let mut s = &stream;
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n");
                let mut emit = |v: Value| {
                    let _ = s.write_all(format!("{v}\n").as_bytes());
                    let _ = s.flush();
                };
                let t = Instant::now();
                let r = a.respond(&text, &mut |e| match e {
                    Event::Stage(st) => emit(json!({"type": "stage", "text": st})),
                    Event::CandidateStart(i) => emit(json!({"type": "start", "i": i})),
                    Event::CandidateToken(i, p) => emit(json!({"type": "token", "i": i, "t": p})),
                    Event::CandidateDone(_) => {}
                });
                session.0 += r.trace.tokens.prompt;
                session.1 += r.trace.tokens.generated;
                emit(response_json(&r, &a, t.elapsed().as_secs_f64(), session));
            }
            _ => send(&stream, "404 Not Found", "text/plain", b"404"),
        }
    }
}
