//! Conversation memory of one user, stored in the Personal Database (`~/.aether/data/aether.sqlite3`):
//!
//! * every exchange goes into the user's current conversation (`conversations` / `messages`);
//! * facts the user stated go into `user_memory` (type long_term, kind fact, source "wypowiedź
//!   użytkownika"); a newer value of the same subject/attribute supersedes the old one;
//! * search returns only memories related to the query, never the whole store.
//!
//! The old single-user database (`memory.sqlite3`) is imported once into the local account, so nothing
//! remembered by earlier versions is lost; the old file is left untouched.
use crate::context::Fact;
use crate::userdb::auth::{self, Session};
use crate::userdb::store::{NewMemory, UserData};
use crate::userdb::{Db, DbResult};
use serde_json::json;
use std::cell::Cell;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Exchange {
    pub user: String,
    pub answer: String,
    pub time: f64,
}

pub struct MemoryDb {
    pub db: Db,
    pub session: Session,
    conversation: Cell<Option<i64>>,
    /// active project (conversations and project memory are attached to it)
    pub project: Cell<Option<i64>>,
}

fn fact_category(f: &Fact) -> String {
    format!("fakt:{}|{}", f.subject, f.attribute)
}

impl MemoryDb {
    pub fn for_user(db: Db, session: Session) -> MemoryDb {
        MemoryDb { db, session, conversation: Cell::new(None), project: Cell::new(None) }
    }

    /// The local terminal user (OS account) on `~/.aether/data/aether.sqlite3`.
    pub fn open_local(home: &Path) -> DbResult<MemoryDb> {
        let db = Db::open(&home.join("data/aether.sqlite3"))?;
        let os_user = std::env::var("USER").unwrap_or_else(|_| "local".into());
        let session = auth::cli_session(&db, &os_user)?;
        let m = MemoryDb::for_user(db, session);
        let legacy = home.join("data/memory.sqlite3");
        if legacy.is_file() && m.data().preference("legacy_memory_imported")?.is_none() {
            let n = m.import_legacy(&legacy).unwrap_or(0);
            m.data().set_preference("legacy_memory_imported", &n.to_string())?;
        }
        if let Ok(Some(p)) = m.data().active_project() {
            m.project.set(Some(p.id));
        }
        Ok(m)
    }

    pub fn data(&self) -> UserData<'_> {
        UserData::new(&self.db, &self.session)
    }

    /// Start a new conversation (the next exchange opens it).
    pub fn new_conversation(&self) {
        self.conversation.set(None);
    }

    /// Continue an existing conversation (the API chooses it per request).
    pub fn set_conversation(&self, id: i64) {
        self.conversation.set(Some(id));
    }

    pub fn conversation_id(&self) -> Option<i64> {
        self.conversation.get()
    }

    pub fn record_exchange(&self, user: &str, answer: &str, intent: &str, effort: &str) -> DbResult<()> {
        let d = self.data();
        let cid = match self.conversation.get() {
            Some(c) => c,
            None => {
                let title: String = user.chars().take(60).collect();
                let c = d.create_conversation(&title, self.project.get())?;
                self.conversation.set(Some(c));
                c
            }
        };
        d.add_message(cid, "user", user, json!({}))?;
        d.add_message(cid, "assistant", answer, json!({"intent": intent, "effort": effort}))?;
        Ok(())
    }

    /// The last exchanges, if they are younger than `minutes` (context restored at start).
    pub fn recent_exchanges(&self, minutes: f64, n: usize) -> Vec<Exchange> {
        let since = crate::userdb::now() - (minutes * 60.0) as i64;
        let msgs = self.data().recent_messages(since, (n * 2) as i64).unwrap_or_default();
        let mut out = vec![];
        let mut i = 0;
        while i + 1 < msgs.len() {
            if msgs[i].role == "user" && msgs[i + 1].role == "assistant" && msgs[i].conversation_id == msgs[i + 1].conversation_id {
                out.push(Exchange { user: msgs[i].content.clone(), answer: msgs[i + 1].content.clone(), time: msgs[i].created_at as f64 });
                i += 2;
            } else {
                i += 1;
            }
        }
        out
    }

    pub fn save_fact(&self, f: &Fact) -> DbResult<()> {
        let content = if f.qualifier.is_empty() { format!("{} — {}: {}", f.subject, f.attribute, f.value) } else { format!("{} — {}: {} ({})", f.subject, f.attribute, f.value, f.qualifier) };
        self.data().remember(&NewMemory {
            memory_type: if f.subject.contains("projekt") { "project" } else { "long_term" },
            kind: "fact", category: &fact_category(f), content: &content, importance: 0.7, confidence: 0.9,
            source: "wypowiedź użytkownika", project_id: if f.subject.contains("projekt") { self.project.get() } else { None },
        })?;
        Ok(())
    }

    pub fn load_facts(&self) -> Vec<Fact> {
        let d = self.data();
        let mut v: Vec<Fact> = ["long_term", "project"].iter().flat_map(|t| d.memories(Some(t), 200).unwrap_or_default())
            .filter(|m| m.kind == "fact" && m.category.starts_with("fakt:"))
            .filter_map(|m| {
                let (subject, attribute) = m.category.trim_start_matches("fakt:").split_once('|')?;
                let rest = m.content.split_once(": ").map(|(_, v)| v).unwrap_or("");
                let (value, qualifier) = match rest.rsplit_once(" (") {
                    Some((v, q)) if q.ends_with(')') => (v.to_string(), q.trim_end_matches(')').to_string()),
                    _ => (rest.to_string(), String::new()),
                };
                Some(Fact { subject: subject.into(), attribute: attribute.into(), value, qualifier, turn: 0 })
            }).collect();
        v.dedup_by(|a, b| a.subject == b.subject && a.attribute == b.attribute);
        v
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<(String, String)> {
        let d = self.data();
        let mut hits: Vec<(String, String)> = d.recall(query, self.project.get(), limit as i64).unwrap_or_default().into_iter()
            .map(|m| (format!("{} · {}", m.memory_type, m.kind), m.content)).collect();
        // also past conversation lines containing the query words
        let words: Vec<String> = query.to_lowercase().split_whitespace().filter(|w| w.chars().count() >= 4).map(|w| w.chars().take(6).collect()).collect();
        if !words.is_empty() && hits.len() < limit {
            for m in d.recent_messages(0, 200).unwrap_or_default().into_iter().rev() {
                let lc = m.content.to_lowercase();
                if m.role == "user" && words.iter().any(|w| lc.contains(w.as_str())) {
                    hits.push(("rozmowa".into(), m.content));
                    if hits.len() >= limit {
                        break;
                    }
                }
            }
        }
        hits
    }

    pub fn stats(&self) -> Vec<(String, i64)> {
        let c = match self.db.conn() {
            Ok(c) => c,
            Err(_) => return vec![],
        };
        let q = |sql: &str| c.query_row(sql, [self.session.user_id], |r| r.get::<_, i64>(0)).unwrap_or(0);
        vec![
            ("rozmowy".into(), q("SELECT count(*) FROM conversations WHERE user_id = ?1")),
            ("wiadomości".into(), q("SELECT count(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = ?1")),
            ("pamięć".into(), q("SELECT count(*) FROM user_memory WHERE user_id = ?1 AND superseded_by IS NULL")),
            ("projekty".into(), q("SELECT count(*) FROM projects WHERE user_id = ?1")),
        ]
    }

    /// One-time import of the pre-2.1 single-user memory (episodic exchanges and semantic facts).
    fn import_legacy(&self, path: &Path) -> DbResult<usize> {
        let old = rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut st = old.prepare("SELECT kind, meta FROM memories WHERE status = 'active' ORDER BY id")?;
        let rows: Vec<(String, String)> = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.filter_map(Result::ok).collect();
        let d = self.data();
        let mut n = 0;
        let mut conv: Option<(String, i64)> = None;
        for (kind, meta) in rows {
            let Ok(m) = serde_json::from_str::<serde_json::Value>(&meta) else { continue };
            if kind == "episodic" && m["kind"] == "rozmowa" {
                let session = m["session"].as_str().unwrap_or("").to_string();
                let cid = match &conv {
                    Some((s, c)) if *s == session => *c,
                    _ => {
                        let c = d.create_conversation(&format!("import: {}", m["task"].as_str().unwrap_or("").chars().take(50).collect::<String>()), None)?;
                        conv = Some((session, c));
                        c
                    }
                };
                d.add_message(cid, "user", m["task"].as_str().unwrap_or(""), json!({"imported": true}))?;
                d.add_message(cid, "assistant", m["outcome"].as_str().unwrap_or(""), json!({"imported": true, "intent": m["intent"]}))?;
                n += 1;
            } else if kind == "semantic" && m["fact"].is_object() {
                let f = &m["fact"];
                self.save_fact(&Fact { subject: f["subject"].as_str().unwrap_or("").into(), attribute: f["attribute"].as_str().unwrap_or("").into(),
                                       value: f["value"].as_str().unwrap_or("").into(), qualifier: f["qualifier"].as_str().unwrap_or("").into(), turn: 0 })?;
                n += 1;
            }
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchanges_and_facts_persist_per_user() {
        let db = crate::userdb::test_db("memory");
        let s = auth::cli_session(&db, "ola").unwrap();
        let m = MemoryDb::for_user(db.clone(), s);
        m.record_exchange("hej", "Cześć!", "GREETING", "HIGH").unwrap();
        m.record_exchange("co u ciebie", "W porządku.", "SMALL_TALK", "HIGH").unwrap();
        let r = m.recent_exchanges(5.0, 4);
        assert_eq!(r.len(), 2);
        assert_eq!(r[1].answer, "W porządku.");
        m.save_fact(&Fact { subject: "ja".into(), attribute: "imię".into(), value: "Ola".into(), qualifier: String::new(), turn: 1 }).unwrap();
        m.save_fact(&Fact { subject: "ja".into(), attribute: "imię".into(), value: "Aleksandra".into(), qualifier: String::new(), turn: 2 }).unwrap();
        let facts = m.load_facts();
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].value, "Aleksandra");
        assert!(m.search("jak mam na imię", 5).iter().any(|(_, c)| c.contains("Aleksandra")));
        // another user sees none of it
        auth::register(&db, "obcy", None, "haslo-obcego-123").unwrap();
        let (_, other) = auth::login(&db, "obcy", "haslo-obcego-123", "t").unwrap();
        let o = MemoryDb::for_user(db, other);
        assert!(o.recent_exchanges(5.0, 4).is_empty() && o.load_facts().is_empty() && o.search("Aleksandra imię", 5).is_empty());
    }
}
