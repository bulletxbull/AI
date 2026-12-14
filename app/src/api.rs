//! AETHER API — the backend contract shared by the CLI and the web client (`app/web`).
//!
//! [`Api::handle`] is a pure request → response function (tested without a network); `aether_server`
//! serves it over HTTP on 127.0.0.1. Identity comes only from `Authorization: Bearer <token>` verified
//! by `userdb::auth` — never from ids in the request. Terminal execution always goes through the sandbox.
//! Chat answers come from the [`ModelWorker`] (one thread owns the model); [`Api::stream`] returns
//! the worker's events for Server-Sent Events. Endpoints are listed in `docs/API.md`.
use crate::effort::{self, Level};
use crate::exec::terminal::Terminal;
use crate::exec::workspace::Workspace;
use crate::exec::ExecEnv;
use crate::stt::Stt;
use crate::userdb::auth::{self, Session};
use crate::userdb::store::{NewMemory, UserData};
use crate::userdb::{Db, DbError};
use crate::worker::{ChatJob, JobKind, ModelWorker, StreamEvent};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};

pub const MAX_BODY: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub body: Value,
}

fn ok(body: Value) -> Reply {
    Reply { status: 200, body }
}

fn err(status: u16, msg: &str) -> Reply {
    Reply { status, body: json!({"error": msg}) }
}

impl From<DbError> for Reply {
    fn from(e: DbError) -> Reply {
        let status = match &e {
            DbError::NotFound => 404,
            DbError::Denied(_) => 403,
            DbError::AuthFailed => 401,
            DbError::Invalid(_) => 400,
            DbError::Conflict(_) => 409,
            DbError::Sql(_) | DbError::Io(_) => 500,
        };
        // internal details stay in the server log, not in the response
        let msg = if status == 500 { "błąd serwera".to_string() } else { e.to_string() };
        err(status, &msg)
    }
}

pub struct Api {
    pub db: Db,
    /// ~/.aether/users
    pub users_dir: PathBuf,
    pub allow_register: bool,
    /// one model shared by all users, owned by its own thread; None = chat unavailable (503)
    pub worker: Option<ModelWorker>,
    /// speech-to-text engine, when one is installed (see `stt`)
    pub stt: Option<Stt>,
    /// running generations: id → (owner, cancel flag) — the Stop button
    generations: Mutex<HashMap<u64, (i64, Arc<AtomicBool>)>>,
    next_generation: AtomicU64,
    /// open terminal sessions: (user id, terminal session id) → terminal
    terminals: Mutex<HashMap<(i64, i64), Terminal>>,
}

/// Query string → JSON object (values that parse as integers become numbers).
fn query_params(path: &str) -> Value {
    let mut o = serde_json::Map::new();
    if let Some(q) = path.split_once('?').map(|(_, q)| q) {
        for pair in q.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            let v = percent_decode(&v.replace('+', " "));
            o.insert(percent_decode(k), v.parse::<i64>().map(Value::from).unwrap_or(Value::String(v)));
        }
    }
    Value::Object(o)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && s.is_char_boundary(i + 3) {
            if let Ok(x) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(x);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn levels() -> Vec<Value> {
    effort::ALL.iter().map(|l| json!({"name": l.name(), "label": l.label(), "description": l.profile().description})).collect()
}


fn s(v: &Value, k: &str) -> String {
    v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string()
}

impl Api {
    pub fn new(db: Db, users_dir: PathBuf, worker: Option<ModelWorker>, allow_register: bool) -> Api {
        Api { db, users_dir, allow_register, worker, stt: None, generations: Mutex::new(HashMap::new()), next_generation: AtomicU64::new(1),
              terminals: Mutex::new(HashMap::new()) }
    }

    fn session(&self, auth_header: Option<&str>) -> Result<Session, Reply> {
        let token = auth_header.and_then(|h| h.strip_prefix("Bearer ")).map(str::trim).unwrap_or("");
        auth::verify(&self.db, token).map_err(|_| err(401, "wymagane zalogowanie (Authorization: Bearer <token>)"))
    }

    /// Public description of this server for the UI (no user data).
    pub fn info(&self) -> Value {
        json!({
            "name": "AETHER", "version": env!("CARGO_PKG_VERSION"),
            "model": {"available": self.worker.is_some(), "description": self.worker.as_ref().map(|w| w.description.clone())},
            "effort_levels": levels(), "default_effort": Level::High.name(),
            "fastmode": "jeden wariant, bez ponownych prób i bez rund weryfikacji — szybciej, rozumowanie ograniczone",
            "allow_register": self.allow_register,
            "stt": {"available": self.stt.is_some(), "engine": self.stt.as_ref().map(|s| s.describe()), "languages": crate::stt::LANGUAGES},
            "protocol": crate::protocol::PROTOCOL,
        })
    }

    /// Streaming endpoints (Server-Sent Events). Returns None when the request is not one of them:
    ///   POST /api/conversations/{id}/stream   {content, effort?, fast?}
    ///   POST /api/messages/{id}/continue      {effort?}
    /// The first event is `start` with the generation id (for `POST /api/generations/{id}/stop`).
    pub fn stream(&self, method: &str, path: &str, auth_header: Option<&str>, body: &[u8]) -> Option<Result<Receiver<StreamEvent>, Reply>> {
        let p = path.split('?').next().unwrap_or(path);
        let parts: Vec<&str> = p.trim_matches('/').split('/').collect();
        let target = match (method, parts.as_slice()) {
            ("POST", ["api", "conversations", id, "stream"]) => (id.to_string(), false),
            ("POST", ["api", "messages", id, "continue"]) => (id.to_string(), true),
            _ => return None,
        };
        Some((|| {
            if body.len() > MAX_BODY {
                return Err(err(413, "za duże żądanie"));
            }
            let body: Value = if body.is_empty() { json!({}) } else { serde_json::from_slice(body).map_err(|_| err(400, "niepoprawny JSON"))? };
            let sess = self.session(auth_header)?;
            let ud = UserData::new(&self.db, &sess);
            let id: i64 = target.0.parse().map_err(|_| err(400, "id"))?;
            let (conversation_id, kind, content) = if target.1 {
                let m = ud.message(id)?;
                (m.conversation_id, JobKind::Continue { message_id: id }, String::new())
            } else {
                ud.conversation(id)?; // ownership first
                let content = s(&body, "content");
                if content.trim().is_empty() {
                    return Err(err(400, "pusta wiadomość"));
                }
                (id, JobKind::Message, content)
            };
            let effort = match body.get("effort").and_then(|e| e.as_str()) {
                Some(e) => Level::parse(e).ok_or_else(|| err(400, "nieznany poziom rozumowania"))?,
                None => Level::High,
            };
            self.start(sess, conversation_id, kind, content, effort, body["fast"].as_bool().unwrap_or(false))
        })())
    }

    fn start(&self, session: Session, conversation_id: i64, kind: JobKind, content: String, effort: Level, fast: bool) -> Result<Receiver<StreamEvent>, Reply> {
        let Some(worker) = &self.worker else { return Err(err(503, "model nie jest załadowany")) };
        let busy = self.generations.lock().unwrap().values().filter(|(u, _)| *u == session.user_id).count();
        if busy >= 2 {
            return Err(err(429, "masz już generowane odpowiedzi — poczekaj albo zatrzymaj je"));
        }
        let gid = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        self.generations.lock().unwrap().insert(gid, (session.user_id, cancel.clone()));
        let (tx, rx) = channel();
        let _ = tx.send(StreamEvent::Start(gid));
        let job = ChatJob { kind, session, conversation_id, content, effort, fast, cancel, events: tx };
        if let Err(e) = worker.submit(job) {
            self.generations.lock().unwrap().remove(&gid);
            return Err(err(503, &e));
        }
        Ok(rx)
    }

    /// The stream ended (final/error delivered or the client went away).
    pub fn finish_generation(&self, id: u64, client_gone: bool) {
        if let Some((_, cancel)) = self.generations.lock().unwrap().remove(&id) {
            if client_gone {
                cancel.store(true, Ordering::Relaxed);
            }
        }
    }

    /// POST /api/stt?lang=pl with a WAV body (binary, not JSON).
    pub fn speech_to_text(&self, path: &str, auth_header: Option<&str>, audio: &[u8]) -> Reply {
        let sess = match self.session(auth_header) {
            Ok(s) => s,
            Err(r) => return r,
        };
        let Some(stt) = &self.stt else {
            return err(501, "brak silnika rozpoznawania mowy — zainstaluj whisper.cpp (whisper-cli) i model w ~/.aether/stt/");
        };
        let lang = query_params(path)["lang"].as_str().unwrap_or("pl").to_string();
        let t = std::time::Instant::now();
        let r = match stt.transcribe(audio, &lang) {
            Ok(text) => ok(json!({"text": text, "language": lang, "time_ms": t.elapsed().as_millis() as u64, "engine": stt.describe()})),
            Err(e) => err(422, &e),
        };
        UserData::new(&self.db, &sess).audit("stt", &lang, if r.status == 200 { "ok" } else { "error" });
        r
    }

    fn workspace(&self, sess: &Session) -> Result<Workspace, Reply> {
        let q = UserData::new(&self.db, sess).quotas().map_err(Reply::from)?;
        Workspace::open(&self.users_dir, &format!("u{}", sess.user_id), q.max_workspace_mb * 1024 * 1024).map_err(|e| err(500, &e.to_string()))
    }

    /// Handle one request. `auth_header` is the raw `Authorization` header value.
    pub fn handle(&self, method: &str, path: &str, auth_header: Option<&str>, body: &[u8]) -> Reply {
        if body.len() > MAX_BODY {
            return err(413, "za duże żądanie");
        }
        let body: Value = if body.is_empty() { json!({}) } else {
            match serde_json::from_slice(body) {
                Ok(v) => v,
                Err(_) => return err(400, "niepoprawny JSON"),
            }
        };
        let body = if method == "GET" && body.as_object().is_some_and(|o| o.is_empty()) { query_params(path) } else { body };
        let path = path.split('?').next().unwrap_or(path);
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        if parts.first() != Some(&"api") {
            return err(404, "nie ma takiego zasobu");
        }
        let rest = &parts[1..];
        // public endpoints
        match (method, rest) {
            ("POST", ["auth", "register"]) => {
                if !self.allow_register {
                    return err(403, "rejestracja wyłączona (aether_server --allow-register)");
                }
                return match auth::register(&self.db, &s(&body, "username"), body.get("email").and_then(|e| e.as_str()), &s(&body, "password")) {
                    Ok(id) => Reply { status: 201, body: json!({"id": id}) },
                    Err(e) => e.into(),
                };
            }
            ("POST", ["auth", "login"]) => {
                return match auth::login(&self.db, &s(&body, "username"), &s(&body, "password"), "api") {
                    Ok((token, sess)) => ok(json!({"token": token, "user": {"id": sess.user_id, "username": sess.username}, "expires_in": auth::SESSION_TTL_S})),
                    Err(e) => e.into(),
                };
            }
            ("GET", ["health"]) => return ok(json!({"status": "ok"})),
            ("GET", ["info"]) => return ok(self.info()),
            _ => {}
        }
        // everything else needs a verified session
        let sess = match self.session(auth_header) {
            Ok(s) => s,
            Err(r) => return r,
        };
        let ud = UserData::new(&self.db, &sess);
        let r = self.route(method, rest, &body, &sess, &ud);
        if r.status == 403 || r.status == 401 {
            ud.audit("api_denied", &format!("{method} {path}"), "denied");
        }
        r
    }

    fn route(&self, method: &str, rest: &[&str], body: &Value, sess: &Session, ud: &UserData) -> Reply {
        let res: Result<Reply, Reply> = (|| {
            Ok(match (method, rest) {
                ("POST", ["auth", "logout"]) => {
                    auth::logout(&self.db, sess)?;
                    ok(json!({"ok": true}))
                }
                ("GET", ["user"]) => ok(json!({"id": sess.user_id, "username": sess.username, "role": sess.role, "quotas": ud.quotas()?})),
                ("GET", ["user", "preferences"]) => ok(json!(ud.preferences()?.into_iter().collect::<HashMap<_, _>>())),
                ("PUT", ["user", "preferences"]) => {
                    for (k, v) in body.as_object().cloned().unwrap_or_default() {
                        ud.set_preference(&k, v.as_str().unwrap_or(&v.to_string()))?;
                    }
                    ok(json!({"ok": true}))
                }
                ("GET", ["user", "memory"]) => ok(json!(ud.memories(None, 200)?)),
                ("POST", ["user", "memory"]) => {
                    let id = ud.remember(&NewMemory {
                        memory_type: body["memory_type"].as_str().unwrap_or("long_term"), kind: body["kind"].as_str().unwrap_or("fact"),
                        category: body["category"].as_str().unwrap_or(""), content: body["content"].as_str().unwrap_or(""),
                        importance: body["importance"].as_f64().unwrap_or(0.5), confidence: body["confidence"].as_f64().unwrap_or(1.0),
                        source: "użytkownik (API)", project_id: body["project_id"].as_i64(),
                    })?;
                    Reply { status: 201, body: json!({"id": id}) }
                }
                ("DELETE", ["user", "memory", id]) => {
                    ud.forget(id.parse().map_err(|_| err(400, "id"))?)?;
                    ok(json!({"ok": true}))
                }
                ("GET", ["user", "export"]) => ok(ud.export(self.workspace(sess).ok().as_ref())?),
                ("DELETE", ["user"]) => {
                    if body["confirm"].as_str() != Some(sess.username.as_str()) {
                        return Err(err(400, "potwierdź usunięcie konta: {\"confirm\": \"<twój login>\"}"));
                    }
                    let ws = self.workspace(sess)?;
                    self.terminals.lock().unwrap().retain(|(u, _), _| *u != sess.user_id);
                    ok(UserData::new(&self.db, sess).delete_account(ws)?)
                }

                ("GET", ["conversations"]) => match body["q"].as_str().filter(|q| !q.trim().is_empty()) {
                    Some(q) => ok(json!(ud.search_conversations(q, body["limit"].as_i64().unwrap_or(50))?)),
                    None => ok(json!(ud.conversations(body["limit"].as_i64().unwrap_or(50), body["offset"].as_i64().unwrap_or(0))?)),
                },
                ("PATCH", ["conversations", id]) => {
                    let id: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    ud.conversation(id)?;
                    if let Some(t) = body["title"].as_str() {
                        ud.rename_conversation(id, t)?;
                    }
                    if let Some(p) = body["pinned"].as_bool() {
                        ud.pin_conversation(id, p)?;
                    }
                    ok(json!(ud.conversation(id)?))
                }
                ("POST", ["conversations"]) => Reply { status: 201, body: json!({"id": ud.create_conversation(&s(body, "title"), body["project_id"].as_i64())?}) },
                ("GET", ["conversations", id]) => {
                    let id: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    ok(json!({"conversation": ud.conversation(id)?, "messages": ud.messages(id, body["limit"].as_i64().unwrap_or(50), body["before_id"].as_i64())?}))
                }
                ("DELETE", ["conversations", id]) => {
                    ud.delete_conversation(id.parse().map_err(|_| err(400, "id"))?)?;
                    ok(json!({"ok": true}))
                }
                ("POST", ["conversations", id, "messages"]) => self.chat(sess, ud, id.parse().map_err(|_| err(400, "id"))?, body)?,
                ("POST", ["messages", id, "feedback"]) => {
                    let id: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    let v = match body["value"].as_str() {
                        Some(v @ ("good" | "bad")) => json!(v),
                        None if body["value"].is_null() => Value::Null,
                        _ => return Err(err(400, "value: good | bad | null")),
                    };
                    if ud.message(id)?.role != "assistant" {
                        return Err(err(400, "ocenić można tylko odpowiedź AETHER"));
                    }
                    ok(json!(ud.update_message_metadata(id, &json!({"feedback": v}))?))
                }
                // editing a prompt / regenerating: the message and everything after it are removed
                ("POST", ["messages", id, "truncate"]) => {
                    let id: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    let conv = ud.message(id)?.conversation_id;
                    let n = ud.truncate_from(id)?;
                    if let Some(w) = &self.worker {
                        w.invalidate(conv);
                    }
                    ok(json!({"removed": n}))
                }
                ("POST", ["generations", id, "stop"]) => {
                    let id: u64 = id.parse().map_err(|_| err(400, "id"))?;
                    match self.generations.lock().unwrap().get(&id) {
                        Some((owner, cancel)) if *owner == sess.user_id => cancel.store(true, Ordering::Relaxed),
                        _ => return Err(err(404, "nie znaleziono")),
                    }
                    ok(json!({"ok": true}))
                }

                ("GET", ["projects"]) => ok(json!(ud.projects(true)?)),
                ("POST", ["projects"]) => Reply { status: 201, body: json!(ud.create_project(&self.workspace(sess)?, &s(body, "name"), &s(body, "description"))?) },
                ("GET", ["projects", id]) => ok(json!(ud.project(id.parse().map_err(|_| err(400, "id"))?)?)),
                ("DELETE", ["projects", id]) => {
                    let n = ud.delete_project(&self.workspace(sess)?, id.parse().map_err(|_| err(400, "id"))?)?;
                    ok(json!({"ok": true, "files_removed": n}))
                }
                ("GET", ["projects", id, "files"]) => {
                    let pid: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    ok(json!(ud.sync_project_files(&self.workspace(sess)?, pid)?))
                }
                ("POST", ["projects", id, "files"]) => {
                    let p = ud.project(id.parse().map_err(|_| err(400, "id"))?)?;
                    let ws = self.workspace(sess)?;
                    let rel = format!("{}/{}", p.workspace_path, s(body, "path"));
                    ws.write(&rel, &s(body, "content")).map_err(|e| err(400, &e.to_string()))?;
                    ok(json!(ud.sync_project_files(&ws, p.id)?))
                }

                ("POST", ["terminal", "sessions"]) => {
                    if !sess.allows("terminal") {
                        return Err(err(403, "brak uprawnienia terminal"));
                    }
                    let project = body["project_id"].as_i64();
                    let tsid = ud.open_terminal_session(project)?;
                    let ws = self.workspace(sess)?;
                    let env = ExecEnv::new(ws.clone());
                    let mut t = Terminal::new(ws, env.sandbox, env.toolchains);
                    t.limits = ud.quotas()?.run_limits();
                    t.label_prefix = format!("u{}:", sess.user_id);
                    if let Some(pid) = project {
                        t.cwd = ud.project(pid)?.workspace_path;
                    }
                    let isolation = t.sandbox.isolation.describe();
                    self.terminals.lock().unwrap().insert((sess.user_id, tsid), t);
                    Reply { status: 201, body: json!({"id": tsid, "isolation": isolation}) }
                }
                ("POST", ["terminal", "execute"]) => {
                    let tsid = body["session_id"].as_i64().ok_or_else(|| err(400, "session_id"))?;
                    let command = s(body, "command");
                    // the terminal is looked up under the caller's own id: other users' sessions are invisible
                    let out = {
                        let mut terms = self.terminals.lock().unwrap();
                        let t = terms.get_mut(&(sess.user_id, tsid)).ok_or_else(|| err(404, "nie znaleziono"))?;
                        t.exec(&command)
                    };
                    let (stdout, stderr, code, time, status) = match &out.exec {
                        Some(e) => (e.stdout.clone(), e.stderr.clone(), e.exit_code, Some(e.time_ms as i64), e.status.name().to_string()),
                        None => (out.text.clone(), String::new(), None, None, if out.ok { "ok".into() } else { "error".into() }),
                    };
                    let cid = ud.log_command(tsid, command.lines().next().unwrap_or(""), code, time, &stdout, &stderr, &status)?;
                    ok(json!({"command_id": cid, "ok": out.ok, "needs_confirmation": out.needs_confirmation, "text": out.text,
                              "result": out.exec.as_ref().map(|e| e.to_json())}))
                }
                ("POST", ["terminal", "stop"]) => {
                    let pid = body["process_id"].as_u64().ok_or_else(|| err(400, "process_id"))?;
                    let mine = crate::exec::sandbox::processes().into_iter().any(|p| p.id == pid && p.label.starts_with(&format!("u{}:", sess.user_id)));
                    if !mine || !crate::exec::sandbox::stop(pid) {
                        return Err(err(404, "nie znaleziono"));
                    }
                    ok(json!({"ok": true}))
                }
                ("GET", ["terminal", "processes"]) => {
                    let prefix = format!("u{}:", sess.user_id);
                    ok(json!(crate::exec::sandbox::processes().into_iter().filter(|p| p.label.starts_with(&prefix))
                        .map(|p| json!({"id": p.id, "label": p.label.trim_start_matches(&prefix), "running_s": p.started.elapsed().as_secs()})).collect::<Vec<_>>()))
                }
                ("GET", ["terminal", "sessions", id]) => ok(json!(ud.terminal_commands(id.parse().map_err(|_| err(400, "id"))?, 100)?)),
                ("DELETE", ["terminal", "sessions", id]) => {
                    let tsid: i64 = id.parse().map_err(|_| err(400, "id"))?;
                    ud.close_terminal_session(tsid)?;
                    self.terminals.lock().unwrap().remove(&(sess.user_id, tsid));
                    ok(json!({"ok": true}))
                }
                ("GET", ["terminal", "results", id]) => ok(json!(ud.terminal_result(id.parse().map_err(|_| err(400, "id"))?)?)),

                ("GET", ["tasks"]) => ok(json!(ud.tasks(false, 100)?)),
                ("POST", ["tasks"]) => Reply { status: 201, body: json!({"id": ud.create_task(&s(body, "title"), body["project_id"].as_i64(), &body["plan"])?}) },
                ("GET", ["tasks", id]) => ok(json!(ud.task(id.parse().map_err(|_| err(400, "id"))?)?)),
                ("POST", ["tasks", id, "resume"]) => ok(json!(ud.resume_task(id.parse().map_err(|_| err(400, "id"))?, body["confirm"].as_bool().unwrap_or(false))?)),

                ("POST", ["api-keys"]) => {
                    let perms: Vec<String> = body["permissions"].as_array().map(|a| a.iter().filter_map(|p| p.as_str().map(String::from)).collect()).unwrap_or_default();
                    let perm_refs: Vec<&str> = perms.iter().map(String::as_str).collect();
                    let (key, id) = auth::create_api_key(&self.db, sess, &perm_refs, body["ttl_s"].as_i64())?;
                    Reply { status: 201, body: json!({"id": id, "key": key, "note": "klucz jest pokazany tylko raz"}) }
                }
                ("DELETE", ["api-keys", id]) => {
                    auth::revoke_api_key(&self.db, sess, id.parse().map_err(|_| err(400, "id"))?)?;
                    ok(json!({"ok": true}))
                }
                ("GET", ["audit"]) => ok(json!(ud.audit_log(100)?.into_iter().map(|(t, a, r, s)| json!({"timestamp": t, "action": a, "resource": r, "status": s})).collect::<Vec<_>>())),
                _ => err(404, "nie ma takiego zasobu"),
            })
        })();
        res.unwrap_or_else(|e| e)
    }

    /// One chat turn without streaming (CLI tools, tests): the same worker job, collected until it ends.
    fn chat(&self, sess: &Session, ud: &UserData, conversation_id: i64, body: &Value) -> Result<Reply, Reply> {
        ud.conversation(conversation_id)?; // ownership first
        let content = s(body, "content");
        if content.trim().is_empty() {
            return Err(err(400, "pusta wiadomość"));
        }
        let effort = body["effort"].as_str().and_then(Level::parse).unwrap_or(Level::High);
        let rx = self.start(sess.clone(), conversation_id, JobKind::Message, content, effort, body["fast"].as_bool().unwrap_or(false))?;
        let mut gid = 0;
        for e in rx {
            match e {
                StreamEvent::Start(id) => gid = id,
                StreamEvent::Final(m) => {
                    self.finish_generation(gid, false);
                    return Ok(ok(m));
                }
                StreamEvent::Error(e) => {
                    self.finish_generation(gid, false);
                    return Err(err(500, &e));
                }
                _ => {}
            }
        }
        self.finish_generation(gid, false);
        Err(err(500, "generowanie przerwane"))
    }
}
