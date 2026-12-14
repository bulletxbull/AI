//! aether_server — the AETHER API over HTTP and the AETHER web interface.
//!
//!   aether_server [--port 8787] [--allow-register] [--no-model]
//!
//! `http://127.0.0.1:8787/` serves the chat UI (files from `app/web`, built into the binary);
//! `/api/…` is the API (`docs/API.md`). Listens on 127.0.0.1 only. Exposing it to a network needs TLS
//! in front of it (reverse proxy) — not configured here on purpose.
//!
//! Every request runs on its own thread, so a streaming answer never blocks the sidebar, login or
//! the Stop button; the model itself runs on one worker thread (`aether::worker`).
use aether::api::{Api, Reply};
use aether::assistant::Assistant;
use aether::effort::Level;
use aether::generate::LmGenerator;
use aether::knowledge::Knowledge;
use aether::stt::Stt;
use aether::userdb::Db;
use aether::worker::{ModelWorker, StreamEvent};
use std::io::{Read, Write};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;

/// The web UI, compiled in: (URL path, content type, bytes).
const ASSETS: &[(&str, &str, &str)] = &[
    ("/", "text/html; charset=utf-8", include_str!("../../web/index.html")),
    ("/static/app.css", "text/css; charset=utf-8", include_str!("../../web/app.css")),
    ("/static/js/app.js", "text/javascript; charset=utf-8", include_str!("../../web/js/app.js")),
    ("/static/js/api.js", "text/javascript; charset=utf-8", include_str!("../../web/js/api.js")),
    ("/static/js/dom.js", "text/javascript; charset=utf-8", include_str!("../../web/js/dom.js")),
    ("/static/js/user.js", "text/javascript; charset=utf-8", include_str!("../../web/js/user.js")),
    ("/static/js/settings.js", "text/javascript; charset=utf-8", include_str!("../../web/js/settings.js")),
    ("/static/js/persistence.js", "text/javascript; charset=utf-8", include_str!("../../web/js/persistence.js")),
    ("/static/js/conversations.js", "text/javascript; charset=utf-8", include_str!("../../web/js/conversations.js")),
    ("/static/js/chat.js", "text/javascript; charset=utf-8", include_str!("../../web/js/chat.js")),
    ("/static/js/streaming.js", "text/javascript; charset=utf-8", include_str!("../../web/js/streaming.js")),
    ("/static/js/reasoning.js", "text/javascript; charset=utf-8", include_str!("../../web/js/reasoning.js")),
    ("/static/js/stt.js", "text/javascript; charset=utf-8", include_str!("../../web/js/stt.js")),
    ("/static/js/render/markdown.js", "text/javascript; charset=utf-8", include_str!("../../web/js/render/markdown.js")),
    ("/static/js/render/math.js", "text/javascript; charset=utf-8", include_str!("../../web/js/render/math.js")),
    ("/static/js/render/protocol.js", "text/javascript; charset=utf-8", include_str!("../../web/js/render/protocol.js")),
    ("/static/js/render/message.js", "text/javascript; charset=utf-8", include_str!("../../web/js/render/message.js")),
    ("/static/favicon.svg", "image/svg+xml", include_str!("../../web/favicon.svg")),
];

const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: https:; connect-src 'self'; \
                   font-src 'self'; media-src 'self' blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

fn header(s: &str) -> tiny_http::Header {
    s.parse::<tiny_http::Header>().unwrap()
}

fn json_response(reply: Reply) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    tiny_http::Response::from_string(reply.body.to_string()).with_status_code(reply.status)
        .with_header(header("Content-Type: application/json; charset=utf-8"))
        .with_header(header("X-Content-Type-Options: nosniff"))
        .with_header(header("Cache-Control: no-store"))
}

/// Server-Sent Events from the worker's channel, written straight to the socket (status line,
/// headers, chunked framing) and a flush after every event (tiny_http's own encoder buffers 8 KiB, which would
/// hold tokens back). Ends after `final` / `error`; a comment line goes out after 15 s of silence.
/// A failed write means the client went away: the generation is cancelled.
fn pump_sse(mut out: Box<dyn Write + Send>, rx: Receiver<StreamEvent>, api: &Api) {
    let mut generation = 0;
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\n\
                X-Content-Type-Options: nosniff\r\nX-Accel-Buffering: no\r\nTransfer-Encoding: chunked\r\n\r\n";
    if out.write_all(head.as_bytes()).and_then(|_| out.flush()).is_err() {
        api.finish_generation(generation, true);
        return;
    }
    let mut chunk = |data: &[u8]| -> bool {
        out.write_all(format!("{:x}\r\n", data.len()).as_bytes()).is_ok() && out.write_all(data).is_ok()
            && out.write_all(b"\r\n").is_ok() && out.flush().is_ok()
    };
    loop {
        let (bytes, last) = match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(e) => {
                if let StreamEvent::Start(id) = e {
                    generation = id;
                }
                let last = matches!(e, StreamEvent::Final(_) | StreamEvent::Error(_));
                (e.sse().into_bytes(), last)
            }
            Err(RecvTimeoutError::Timeout) => (b": ping\n\n".to_vec(), false),
            Err(RecvTimeoutError::Disconnected) => (StreamEvent::Error("generowanie przerwane".into()).sse().into_bytes(), true),
        };
        if !chunk(&bytes) {
            api.finish_generation(generation, true); // client went away: stop the model
            return;
        }
        if last {
            api.finish_generation(generation, false);
            chunk(b"");
            return;
        }
    }
}

fn serve(api: Arc<Api>, mut req: tiny_http::Request) {
    let method = req.method().to_string();
    let url = req.url().to_string();
    let path = url.split('?').next().unwrap_or("").to_string();
    let auth = req.headers().iter().find(|h| h.field.equiv("Authorization")).map(|h| h.value.as_str().to_string());

    if method == "GET" && !path.starts_with("/api/") {
        let page = if path == "/index.html" { "/" } else { path.as_str() };
        let r = match ASSETS.iter().find(|(p, _, _)| *p == page) {
            Some((_, mime, body)) => {
                let mut r = tiny_http::Response::from_string(*body).with_header(header(&format!("Content-Type: {mime}")))
                    .with_header(header("X-Content-Type-Options: nosniff")).with_header(header("Referrer-Policy: no-referrer"))
                    .with_header(header("Cache-Control: no-cache"));
                if page == "/" {
                    r = r.with_header(header(&format!("Content-Security-Policy: {CSP}"))).with_header(header("X-Frame-Options: DENY"))
                        .with_header(header("Permissions-Policy: microphone=(self), camera=(), geolocation=()"));
                }
                r
            }
            None => tiny_http::Response::from_string("404").with_status_code(404),
        };
        let _ = req.respond(r);
        return;
    }

    let limit = if path == "/api/stt" { aether::stt::MAX_AUDIO } else { aether::api::MAX_BODY };
    let mut body = vec![];
    let too_big = req.as_reader().take(limit as u64 + 1).read_to_end(&mut body).is_err() || body.len() > limit;
    if too_big {
        eprintln!("{method} {path} → 413");
        let _ = req.respond(json_response(Reply { status: 413, body: serde_json::json!({"error": "za duże żądanie"}) }));
        return;
    }
    if method == "POST" && path == "/api/stt" {
        let reply = api.speech_to_text(&url, auth.as_deref(), &body);
        eprintln!("{method} {path} → {}", reply.status);
        let _ = req.respond(json_response(reply));
        return;
    }
    if let Some(started) = api.stream(&method, &url, auth.as_deref(), &body) {
        match started {
            Ok(rx) => {
                eprintln!("{method} {path} → 200 (stream)");
                // the raw writer: status line, headers and chunked body are written (and flushed) by pump_sse
                pump_sse(req.into_writer(), rx, &api);
            }
            Err(reply) => {
                eprintln!("{method} {path} → {}", reply.status);
                let _ = req.respond(json_response(reply));
            }
        }
        return;
    }
    let reply = api.handle(&method, &url, auth.as_deref(), &body);
    // never log bodies or tokens
    eprintln!("{method} {path} → {}", reply.status);
    let _ = req.respond(json_response(reply));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let port: u16 = args.iter().position(|a| a == "--port").and_then(|i| args.get(i + 1)).and_then(|p| p.parse().ok()).unwrap_or(8787);
    let home = std::path::PathBuf::from(std::env::var("HOME").expect("HOME")).join(".aether");
    let db = Db::open(&home.join("data/aether.sqlite3")).expect("baza danych");
    let worker = if args.iter().any(|a| a == "--no-model") { None } else {
        let h = home.clone();
        ModelWorker::spawn(db.clone(), home.join("users"), move || {
            let dir = ["chat", "main"].iter().map(|r| h.join("runs").join(r)).find(|d| d.join("model.aew").is_file())?;
            let g = LmGenerator::load(&dir.join("model.aew"), &dir.join("tokenizer.json"), true).ok()?;
            Some(Assistant::new(Some(Box::new(g)), Knowledge::open(&h.join("data/knowledge.sqlite3")).ok(), None, Level::High))
        })
    };
    eprintln!("model: {}", worker.as_ref().map(|w| w.description.clone()).unwrap_or_else(|| "brak (czat niedostępny)".into()));
    let mut api = Api::new(db, home.join("users"), worker, args.iter().any(|a| a == "--allow-register"));
    api.stt = Stt::detect(&home);
    eprintln!("rozpoznawanie mowy: {}", api.stt.as_ref().map(|s| s.describe()).unwrap_or_else(|| "brak silnika".into()));
    let api = Arc::new(api);
    let server = tiny_http::Server::http(("127.0.0.1", port)).expect("nie można otworzyć portu");
    eprintln!("AETHER: http://127.0.0.1:{port}/  (API: /api, tylko lokalnie)");
    for req in server.incoming_requests() {
        let api = api.clone();
        std::thread::spawn(move || serve(api, req));
    }
}
