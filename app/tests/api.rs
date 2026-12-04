//! API integration tests: authentication, isolation between users, terminal over the API, API keys,
//! session resumption, account deletion — through `Api::handle` and once over real HTTP.
use aether::api::{Api, Reply};
use aether::userdb::Db;
use serde_json::{json, Value};

fn api(tag: &str) -> (Api, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("aether-api-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db = Db::open(&dir.join("aether.sqlite3")).unwrap();
    (Api::new(db, dir.join("users"), None, true), dir)
}

fn call(a: &Api, method: &str, path: &str, token: Option<&str>, body: Value) -> Reply {
    let auth = token.map(|t| format!("Bearer {t}"));
    a.handle(method, path, auth.as_deref(), body.to_string().as_bytes())
}

fn user(a: &Api, name: &str) -> String {
    assert_eq!(call(a, "POST", "/api/auth/register", None, json!({"username": name, "password": format!("{name}-dlugie-haslo")})).status, 201);
    let r = call(a, "POST", "/api/auth/login", None, json!({"username": name, "password": format!("{name}-dlugie-haslo")}));
    assert_eq!(r.status, 200);
    r.body["token"].as_str().unwrap().to_string()
}

#[test]
fn authentication_is_required_and_verified() {
    let (a, _) = api("auth");
    assert_eq!(call(&a, "GET", "/api/conversations", None, json!({})).status, 401);
    assert_eq!(call(&a, "GET", "/api/conversations", Some("aes_podrobiony"), json!({})).status, 401);
    let t = user(&a, "ola");
    assert_eq!(call(&a, "GET", "/api/user", Some(&t), json!({})).body["username"], "ola");
    assert_eq!(call(&a, "POST", "/api/auth/login", None, json!({"username": "ola", "password": "zle-haslo-xx"})).status, 401);
    assert_eq!(call(&a, "POST", "/api/auth/logout", Some(&t), json!({})).status, 200);
    assert_eq!(call(&a, "GET", "/api/user", Some(&t), json!({})).status, 401, "token po wylogowaniu nie działa");
    assert_eq!(a.handle("POST", "/api/conversations", None, b"{nie json").status, 400);
}

#[test]
fn users_cannot_reach_each_other_through_the_api() {
    let (a, _) = api("iso");
    let ta = user(&a, "alicja");
    let tb = user(&a, "bartek");
    let cid = call(&a, "POST", "/api/conversations", Some(&ta), json!({"title": "tajna"})).body["id"].as_i64().unwrap();
    let pid = call(&a, "POST", "/api/projects", Some(&ta), json!({"name": "Projekt A"})).body["id"].as_i64().unwrap();
    assert_eq!(call(&a, "POST", &format!("/api/projects/{pid}/files"), Some(&ta), json!({"path": "sekret.txt", "content": "dane Alicji"})).status, 200);
    let ts = call(&a, "POST", "/api/terminal/sessions", Some(&ta), json!({"project_id": pid}));
    assert_eq!(ts.status, 201, "{:?}", ts.body);
    let tsid = ts.body["id"].as_i64().unwrap();
    let ex = call(&a, "POST", "/api/terminal/execute", Some(&ta), json!({"session_id": tsid, "command": "run cat sekret.txt"}));
    assert_eq!(ex.body["result"]["stdout"], "dane Alicji", "{:?}", ex.body);
    let cmd = ex.body["command_id"].as_i64().unwrap();
    let mid = call(&a, "POST", "/api/user/memory", Some(&ta), json!({"content": "Alicja lubi herbatę", "kind": "preference", "memory_type": "preference"})).body["id"].as_i64().unwrap();
    let task = call(&a, "POST", "/api/tasks", Some(&ta), json!({"title": "zadanie A"})).body["id"].as_i64().unwrap();

    for (m, p, body) in [
        ("GET", format!("/api/conversations/{cid}"), json!({})),
        ("DELETE", format!("/api/conversations/{cid}"), json!({})),
        ("POST", format!("/api/conversations/{cid}/messages"), json!({"content": "x"})),
        ("GET", format!("/api/projects/{pid}"), json!({})),
        ("GET", format!("/api/projects/{pid}/files"), json!({})),
        ("POST", format!("/api/projects/{pid}/files"), json!({"path": "x", "content": "y"})),
        ("DELETE", format!("/api/projects/{pid}"), json!({})),
        ("POST", "/api/terminal/execute".into(), json!({"session_id": tsid, "command": "run cat sekret.txt"})),
        ("GET", format!("/api/terminal/sessions/{tsid}"), json!({})),
        ("GET", format!("/api/terminal/results/{cmd}"), json!({})),
        ("DELETE", format!("/api/user/memory/{mid}"), json!({})),
        ("GET", format!("/api/tasks/{task}"), json!({})),
        ("POST", format!("/api/tasks/{task}/resume"), json!({"confirm": true})),
    ] {
        let r = call(&a, m, &p, Some(&tb), body);
        assert_eq!(r.status, 404, "{m} {p} → {:?}", r.body);
    }
    // Bartek's own terminal cannot read Alicja's files either
    let tb_ts = call(&a, "POST", "/api/terminal/sessions", Some(&tb), json!({})).body["id"].as_i64().unwrap();
    let r = call(&a, "POST", "/api/terminal/execute", Some(&tb), json!({"session_id": tb_ts, "command": "run cat ../../../u1/workspace/projects/p1/sekret.txt; ls /"}));
    assert!(!r.body.to_string().contains("dane Alicji"), "{:?}", r.body);
    let r = call(&a, "POST", "/api/terminal/execute", Some(&tb), json!({"session_id": tb_ts, "command": "cat ../../u1/workspace/projects/p1/sekret.txt"}));
    assert!(!r.body.to_string().contains("dane Alicji"));
    let ex = call(&a, "GET", "/api/user/export", Some(&tb), json!({}));
    assert!(!ex.body.to_string().contains("Alicj") && !ex.body.to_string().contains("herbat"));
    assert!(call(&a, "GET", "/api/conversations", Some(&tb), json!({})).body.as_array().unwrap().is_empty());
    // Alicja's data is intact
    assert_eq!(call(&a, "GET", &format!("/api/conversations/{cid}"), Some(&ta), json!({})).status, 200);
}

#[test]
fn api_keys_are_limited_to_their_permissions() {
    let (a, _) = api("keys");
    let t = user(&a, "celina");
    let k = call(&a, "POST", "/api/api-keys", Some(&t), json!({"permissions": ["conversations"]}));
    let key = k.body["key"].as_str().unwrap().to_string();
    assert_eq!(call(&a, "GET", "/api/conversations", Some(&key), json!({})).status, 200);
    assert_eq!(call(&a, "POST", "/api/terminal/sessions", Some(&key), json!({})).status, 403);
    assert_eq!(call(&a, "GET", "/api/user/memory", Some(&key), json!({})).status, 403);
    assert_eq!(call(&a, "DELETE", &format!("/api/api-keys/{}", k.body["id"]), Some(&t), json!({})).status, 200);
    assert_eq!(call(&a, "GET", "/api/conversations", Some(&key), json!({})).status, 401);
}

/// Spec: create a project, close the session, log in again, find the project and its context, continue.
#[test]
fn project_and_task_survive_logout_and_resume() {
    let (a, _) = api("resume");
    let t1 = user(&a, "darek");
    let pid = call(&a, "POST", "/api/projects", Some(&t1), json!({"name": "Aplikacja Rust", "description": "backend"})).body["id"].as_i64().unwrap();
    call(&a, "POST", &format!("/api/projects/{pid}/files"), Some(&t1), json!({"path": "src/main.rs", "content": "fn main() {}"}));
    let task = call(&a, "POST", "/api/tasks", Some(&t1), json!({"title": "backend", "project_id": pid, "plan": {"steps": ["plan", "kod", "testy"]}})).body["id"].as_i64().unwrap();
    call(&a, "POST", "/api/auth/logout", Some(&t1), json!({}));
    let t2 = call(&a, "POST", "/api/auth/login", None, json!({"username": "darek", "password": "darek-dlugie-haslo"})).body["token"].as_str().unwrap().to_string();
    let projects = call(&a, "GET", "/api/projects", Some(&t2), json!({})).body;
    assert_eq!(projects[0]["name"], "Aplikacja Rust");
    let files = call(&a, "GET", &format!("/api/projects/{pid}/files"), Some(&t2), json!({})).body;
    assert_eq!(files[0]["file_path"], "src/main.rs");
    let tk = call(&a, "GET", &format!("/api/tasks/{task}"), Some(&t2), json!({})).body;
    assert_eq!(tk["plan"]["steps"][1], "kod");
    assert_eq!(call(&a, "POST", &format!("/api/tasks/{task}/resume"), Some(&t2), json!({})).body["status"], "running");
}

#[test]
fn account_deletion_needs_confirmation_and_removes_everything() {
    let (a, dir) = api("del");
    let t = user(&a, "edek");
    call(&a, "POST", "/api/projects", Some(&t), json!({"name": "P"}));
    assert_eq!(call(&a, "DELETE", "/api/user", Some(&t), json!({})).status, 400, "bez potwierdzenia");
    let r = call(&a, "DELETE", "/api/user", Some(&t), json!({"confirm": "edek"}));
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(r.body["projects"], 1);
    assert!(!dir.join("users/u1").exists());
    assert_eq!(call(&a, "GET", "/api/user", Some(&t), json!({})).status, 401);
}

/// The real server binary over HTTP (no model): health, login, 401, isolation headers.
#[test]
fn http_server_roundtrip() {
    use std::io::{Read, Write};
    let home = std::env::temp_dir().join(format!("aether-http-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let port = 18000 + (std::process::id() % 2000) as u16;
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_aether_server"))
        .args(["--port", &port.to_string(), "--allow-register", "--no-model"]).env("HOME", &home)
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let req = |raw: String| -> String {
        for _ in 0..100 {
            if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                s.write_all(raw.as_bytes()).unwrap();
                let mut out = String::new();
                let _ = s.read_to_string(&mut out);
                return out;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("serwer nie wystartował");
    };
    let health = req("GET /api/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".into());
    assert!(health.starts_with("HTTP/1.1 200") && health.contains("\"ok\"") && health.contains("nosniff"), "{health}");
    let body = r#"{"username":"http_user","password":"bardzo-dlugie-haslo"}"#;
    let reg = req(format!("POST /api/auth/register HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()));
    assert!(reg.starts_with("HTTP/1.1 201"), "{reg}");
    let denied = req("GET /api/conversations HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".into());
    assert!(denied.starts_with("HTTP/1.1 401"));
    let _ = child.kill();
    let _ = child.wait();
}

/// Chat-UI endpoints without a model: rename/pin, search by query string, feedback, truncate
/// (edit/regenerate), Stop, streaming without a model, public /info, STT without an engine.
#[test]
fn chat_ui_endpoints_work_and_stay_isolated() {
    use aether::userdb::{auth, store::UserData};
    let (a, _) = api("ui");
    let ta = user(&a, "alicja");
    let tb = user(&a, "bartek");
    let cid = call(&a, "POST", "/api/conversations", Some(&ta), json!({"title": "o kotach"})).body["id"].as_i64().unwrap();
    // messages as the worker would store them (no model in tests)
    let (_, sa) = auth::login(&a.db, "alicja", "alicja-dlugie-haslo", "t").unwrap();
    let ud = UserData::new(&a.db, &sa);
    let u1 = ud.add_message(cid, "user", "Czy koty śpią dużo?", json!({})).unwrap();
    let m1 = ud.add_message(cid, "assistant", "Tak, kot śpi 12–16 godzin.", json!({"route": "model"})).unwrap();
    let _u2 = ud.add_message(cid, "user", "A psy?", json!({})).unwrap();
    let _m2 = ud.add_message(cid, "assistant", "Psy około 12 godzin.", json!({"route": "model"})).unwrap();

    // rename + pin
    let r = call(&a, "PATCH", &format!("/api/conversations/{cid}"), Some(&ta), json!({"title": "Sen zwierząt", "pinned": true}));
    assert_eq!((r.status, r.body["title"].as_str(), r.body["pinned"].as_bool()), (200, Some("Sen zwierząt"), Some(true)));
    assert_eq!(call(&a, "PATCH", &format!("/api/conversations/{cid}"), Some(&tb), json!({"title": "przejęte"})).status, 404);
    // search through the query string: title and message content, only own conversations
    let found = a.handle("GET", "/api/conversations?q=godzin", Some(&format!("Bearer {ta}")), b"");
    assert_eq!(found.body.as_array().map(|v| v.len()), Some(1), "{:?}", found.body);
    let none = a.handle("GET", "/api/conversations?q=godzin", Some(&format!("Bearer {tb}")), b"");
    assert_eq!(none.body.as_array().map(|v| v.len()), Some(0));
    let pct = a.handle("GET", "/api/conversations?q=%25", Some(&format!("Bearer {ta}")), b"");
    assert_eq!(pct.body.as_array().map(|v| v.len()), Some(0), "% is a literal, not a wildcard");

    // feedback: only good|bad|null, only on answers, only own
    let fb = call(&a, "POST", &format!("/api/messages/{m1}/feedback"), Some(&ta), json!({"value": "good"}));
    assert_eq!(fb.body["metadata"]["feedback"], "good");
    assert_eq!(fb.body["metadata"]["route"], "model", "metadata is merged, not replaced");
    assert_eq!(call(&a, "POST", &format!("/api/messages/{m1}/feedback"), Some(&ta), json!({"value": "super"})).status, 400);
    assert_eq!(call(&a, "POST", &format!("/api/messages/{u1}/feedback"), Some(&ta), json!({"value": "bad"})).status, 400);
    assert_eq!(call(&a, "POST", &format!("/api/messages/{m1}/feedback"), Some(&tb), json!({"value": "bad"})).status, 404);
    assert_eq!(call(&a, "POST", &format!("/api/messages/{m1}/feedback"), Some(&ta), json!({"value": null})).body["metadata"]["feedback"], Value::Null);

    // truncate (edit the first question): it and everything after it disappear — not for others
    assert_eq!(call(&a, "POST", &format!("/api/messages/{u1}/truncate"), Some(&tb), json!({})).status, 404);
    assert_eq!(call(&a, "POST", &format!("/api/messages/{m1}/truncate"), Some(&ta), json!({})).body["removed"], 3);
    let left = call(&a, "GET", &format!("/api/conversations/{cid}"), Some(&ta), json!({}));
    assert_eq!(left.body["messages"].as_array().unwrap().len(), 1);

    // no model: streaming answers 503 (after auth and ownership checks), Stop of an unknown generation 404
    let bearer = format!("Bearer {ta}");
    match a.stream("POST", &format!("/api/conversations/{cid}/stream"), Some(&bearer), br#"{"content":"hej"}"#) {
        Some(Err(r)) => assert_eq!(r.status, 503),
        _ => panic!("stream endpoint not recognised"),
    }
    match a.stream("POST", &format!("/api/conversations/{cid}/stream"), Some(&format!("Bearer {tb}")), br#"{"content":"hej"}"#) {
        Some(Err(r)) => assert_eq!(r.status, 404, "someone else's conversation"),
        _ => panic!(),
    }
    match a.stream("POST", &format!("/api/conversations/{cid}/stream"), Some(&bearer), br#"{"content":"hej","effort":"turbo"}"#) {
        Some(Err(r)) => assert_eq!(r.status, 400),
        _ => panic!(),
    }
    assert!(a.stream("GET", "/api/conversations", Some(&bearer), b"").is_none());
    assert_eq!(call(&a, "POST", "/api/generations/7/stop", Some(&ta), json!({})).status, 404);

    // public info: levels with descriptions, no user data; STT: 401 without login, 501 without an engine
    let info = a.handle("GET", "/api/info", None, b"");
    assert_eq!(info.body["effort_levels"].as_array().unwrap().len(), 6);
    assert_eq!(info.body["stt"]["available"], false);
    assert_eq!(a.speech_to_text("/api/stt?lang=pl", None, b"RIFF").status, 401);
    assert_eq!(a.speech_to_text("/api/stt?lang=pl", Some(&bearer), b"RIFF").status, 501);
}
