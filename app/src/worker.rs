//! ModelWorker — the one thread that owns the language model. Requests from any HTTP thread are sent
//! to it as jobs; it streams events back (thinking steps, candidate drafts token by token, the final
//! structured message). Each job runs with the requesting user's own memory, workspace and
//! conversation state; nothing of one user stays in the assistant when the next job starts.
use crate::assistant::{Assistant, Event};
use crate::context::ConversationState;
use crate::effort::Level;
use crate::exec::workspace::Workspace;
use crate::exec::ExecEnv;
use crate::memory::MemoryDb;
use crate::protocol;
use crate::userdb::auth::Session;
use crate::userdb::store::UserData;
use crate::userdb::Db;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// generation id (for the Stop button)
    Start(u64),
    /// a step of the pipeline, as it happens
    Thinking(String),
    DraftStart(usize),
    Draft(usize, String),
    DraftDone(usize),
    /// the stored assistant message, with blocks, thinking, stats
    Final(Value),
    Error(String),
}

impl StreamEvent {
    pub fn sse(&self) -> String {
        let (name, data) = match self {
            StreamEvent::Start(id) => ("start", json!({"generation_id": id})),
            StreamEvent::Thinking(t) => ("thinking", json!({"text": t})),
            StreamEvent::DraftStart(i) => ("draft_start", json!({"index": i})),
            StreamEvent::Draft(i, t) => ("draft", json!({"index": i, "text": t})),
            StreamEvent::DraftDone(i) => ("draft_done", json!({"index": i})),
            StreamEvent::Final(m) => ("final", m.clone()),
            StreamEvent::Error(e) => ("error", json!({"error": e})),
        };
        format!("event: {name}\ndata: {data}\n\n")
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JobKind {
    /// a new user message (`content`) answered by the full pipeline
    Message,
    /// continue the stored assistant answer `message_id` from its last token
    Continue { message_id: i64 },
}

pub struct ChatJob {
    pub kind: JobKind,
    pub session: Session,
    pub conversation_id: i64,
    pub content: String,
    pub effort: Level,
    pub fast: bool,
    pub cancel: Arc<AtomicBool>,
    pub events: Sender<StreamEvent>,
}

pub struct ModelWorker {
    tx: Mutex<Sender<ChatJob>>,
    /// conversations whose cached state must be rebuilt (history edited)
    invalid: Arc<Mutex<Vec<i64>>>,
    pub description: String,
}

impl ModelWorker {
    /// Start the worker; `factory` builds the assistant inside the worker thread (the model never
    /// crosses threads). Returns None when no model could be loaded.
    pub fn spawn(db: Db, users_dir: PathBuf, factory: impl FnOnce() -> Option<Assistant> + Send + 'static) -> Option<ModelWorker> {
        let (tx, rx) = channel::<ChatJob>();
        let (ready_tx, ready_rx) = channel::<Option<String>>();
        let invalid: Arc<Mutex<Vec<i64>>> = Arc::new(Mutex::new(vec![]));
        let inv = invalid.clone();
        std::thread::spawn(move || {
            let Some(mut a) = factory() else {
                let _ = ready_tx.send(None);
                return;
            };
            let _ = ready_tx.send(Some(a.generator.as_ref().map(|g| g.description()).unwrap_or_default()));
            let mut states: HashMap<i64, ConversationState> = HashMap::new();
            for job in rx {
                for c in inv.lock().unwrap().drain(..) {
                    states.remove(&c);
                }
                run_job(&mut a, &db, &users_dir, &mut states, job);
            }
        });
        let description = ready_rx.recv().ok().flatten()?;
        Some(ModelWorker { tx: Mutex::new(tx), invalid, description })
    }

    pub fn submit(&self, job: ChatJob) -> Result<(), String> {
        self.tx.lock().unwrap().send(job).map_err(|_| "wątek modelu nie działa".to_string())
    }

    /// Forget the cached state of a conversation (after its history was edited).
    pub fn invalidate(&self, conversation_id: i64) {
        self.invalid.lock().unwrap().push(conversation_id);
    }
}

fn run_job(a: &mut Assistant, db: &Db, users_dir: &PathBuf, states: &mut HashMap<i64, ConversationState>, job: ChatJob) {
    if let JobKind::Continue { message_id } = job.kind {
        states.remove(&job.conversation_id); // the stored answer changes: rebuild the context next time
        return run_continue(a, db, job, message_id);
    }
    let t0 = Instant::now();
    let ev = job.events.clone();
    let ud = UserData::new(db, &job.session);
    let memory = MemoryDb::for_user(db.clone(), job.session.clone());
    memory.set_conversation(job.conversation_id);
    if let Ok(conv) = ud.conversation(job.conversation_id) {
        memory.project.set(conv.project_id);
        if conv.title.trim().is_empty() {
            // automatic title from the first message
            let t: String = job.content.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(60).collect();
            let _ = ud.rename_conversation(job.conversation_id, &t);
        }
    }
    // conversation state: cached per conversation, rebuilt from stored messages when missing
    let mut state = states.remove(&job.conversation_id).unwrap_or_else(|| {
        let mut s = ConversationState::default();
        let msgs = ud.messages(job.conversation_id, 8, None).unwrap_or_default();
        for pair in msgs.windows(2).filter(|w| w[0].role == "user" && w[1].role == "assistant") {
            s.record(&pair[0].content, &pair[1].content, crate::intent::Intent::SmallTalk, None);
        }
        s
    });
    if state.facts.is_empty() {
        state.facts = memory.load_facts();
    }
    let quota_mb = ud.quotas().map(|q| q.max_workspace_mb).unwrap_or(2048);
    let exec = Workspace::open(users_dir, &format!("u{}", job.session.user_id), quota_mb * 1024 * 1024).ok().map(ExecEnv::new);
    a.state = state;
    a.memory = Some(memory);
    a.exec = exec;
    a.effort = job.effort;
    a.fast = job.fast;
    if let Some(g) = a.generator.as_mut() {
        g.set_cancel(Some(job.cancel.clone()));
    }
    let r = a.respond(&job.content, &mut |e| {
        let _ = match e {
            Event::Stage(s) => ev.send(StreamEvent::Thinking(s.to_string())),
            Event::CandidateStart(i) => ev.send(StreamEvent::DraftStart(i)),
            Event::CandidateToken(i, t) => ev.send(StreamEvent::Draft(i, t.to_string())),
            Event::CandidateDone(i) => ev.send(StreamEvent::DraftDone(i)),
        };
    });
    // take the user's parts back out of the shared assistant
    if let Some(g) = a.generator.as_mut() {
        g.set_cancel(None);
    }
    a.memory = None;
    a.exec = None;
    a.fast = false;
    states.insert(job.conversation_id, std::mem::take(&mut a.state));

    let stopped = job.cancel.load(Ordering::Relaxed);
    let gen_ms = r.trace.timings.iter().find(|(n, _)| *n == "generowanie").map(|(_, ms)| *ms);
    let meta = json!({
        "protocol": protocol::PROTOCOL,
        "blocks": protocol::blocks(&r),
        "thinking": protocol::thinking(&r.trace, job.fast),
        "stats": protocol::stats(&r.trace, t0.elapsed().as_millis() as u64, gen_ms),
        "effort": job.effort.name(), "fast": job.fast,
        "state": if stopped { "stopped" } else { "complete" },
        "route": r.route.label(),
        "confidence": {"level": r.confidence.level.label(), "reasons": r.confidence.reasons},
    });
    // record_exchange (inside respond) stored the user message and the answer; attach the metadata
    let stored = ud.messages(job.conversation_id, 1, None).ok().and_then(|v| v.into_iter().next()).filter(|m| m.role == "assistant");
    match stored.and_then(|m| ud.update_message_metadata(m.id, &meta).ok()) {
        Some(mut m) => {
            m.metadata = ud.message(m.id).map(|x| x.metadata).unwrap_or(meta);
            let _ = job.events.send(StreamEvent::Final(json!(m)));
        }
        None => {
            let _ = job.events.send(StreamEvent::Error("nie udało się zapisać odpowiedzi".into()));
        }
    }
}

/// "Continue generation": the model writes on from the end of a stored answer; the message is updated
/// in place and its metadata records how much was added and that it was continued.
fn run_continue(a: &mut Assistant, db: &Db, job: ChatJob, message_id: i64) {
    let t0 = Instant::now();
    let ud = UserData::new(db, &job.session);
    let fail = |e: &str| {
        let _ = job.events.send(StreamEvent::Error(e.to_string()));
    };
    let Ok(msg) = ud.message(message_id) else { return fail("nie znaleziono wiadomości") };
    if msg.conversation_id != job.conversation_id || msg.role != "assistant" {
        return fail("można kontynuować tylko odpowiedź AETHER z tej rozmowy");
    }
    // only free model text can be continued: code-loop results, calculator answers etc. are complete
    let model_text = msg.metadata["route"].as_str().is_some_and(|r| r.starts_with("model") && !r.contains("piaskownic"));
    if !model_text {
        return fail("tej odpowiedzi nie da się kontynuować — nie jest swobodnym tekstem modelu");
    }
    let earlier = ud.messages(job.conversation_id, 9, Some(message_id)).unwrap_or_default();
    let Some(user) = earlier.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()) else {
        return fail("brak pytania, na które odpowiada ta wiadomość");
    };
    let history: Vec<(String, String)> = earlier.windows(2).filter(|w| w[0].role == "user" && w[1].role == "assistant")
        .map(|w| (w[0].content.clone(), w[1].content.clone())).collect();
    let history = history[history.len().saturating_sub(2)..].to_vec();
    let prev_effort = a.effort;
    a.effort = job.effort;
    if let Some(g) = a.generator.as_mut() {
        g.set_cancel(Some(job.cancel.clone()));
    }
    let ev = job.events.clone();
    let cont = a.continue_answer(&user, &msg.content, history, &mut |e| {
        let _ = match e {
            Event::Stage(s) => ev.send(StreamEvent::Thinking(s.to_string())),
            Event::CandidateStart(i) => ev.send(StreamEvent::DraftStart(i)),
            Event::CandidateToken(i, t) => ev.send(StreamEvent::Draft(i, t.to_string())),
            Event::CandidateDone(i) => ev.send(StreamEvent::DraftDone(i)),
        };
    });
    if let Some(g) = a.generator.as_mut() {
        g.set_cancel(None);
    }
    a.effort = prev_effort;
    let Some(c) = cont else { return fail("model nie jest dostępny") };
    let text = format!("{}{}", msg.content, c.added);
    if ud.update_message_content(message_id, &text).is_err() {
        return fail("nie udało się zapisać odpowiedzi");
    }
    let mut blocks: Vec<Value> = msg.metadata["blocks"].as_array().cloned().unwrap_or_default();
    match blocks.iter_mut().find(|b| b["type"] == "markdown") {
        Some(b) => b["text"] = json!(text),
        None => blocks.insert(0, json!({"type": "markdown", "text": text})),
    }
    let mut thinking: Vec<Value> = msg.metadata["thinking"].as_array().cloned().unwrap_or_default();
    thinking.push(json!(format!("Kontynuacja: model dopisał {} tokenów do przerwanej odpowiedzi (jeden wariant, bez oceny)", c.tokens)));
    let mut stats = json!({"time_ms": t0.elapsed().as_millis() as u64, "tokens": c.tokens});
    if c.tokens > 0 && c.generation_ms > 0.0 {
        stats["generated_tokens"] = json!(c.tokens);
        stats["tokens_per_s"] = json!(((c.tokens as f64) / (c.generation_ms / 1000.0) * 10.0).round() / 10.0);
    }
    let stopped = job.cancel.load(Ordering::Relaxed);
    let patch = json!({"blocks": blocks, "thinking": thinking, "stats": stats, "continued": msg.metadata["continued"].as_i64().unwrap_or(0) + 1,
                       "state": if stopped { "stopped" } else { "complete" }});
    match ud.update_message_metadata(message_id, &patch) {
        Ok(mut m) => {
            m.content = text;
            let _ = job.events.send(StreamEvent::Final(json!(m)));
        }
        Err(_) => fail("nie udało się zapisać odpowiedzi"),
    }
}
