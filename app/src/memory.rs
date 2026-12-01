//! Long-term memory on disk: the same SQLite database (`~/.aether/data/memory.sqlite3`, table `memories`)
//! the earlier versions used, so nothing remembered before is lost.
//!
//! * exchanges are stored as episodic memories (restored at start if the last conversation was recent),
//! * facts the user stated are stored as semantic memories; a newer value for the same subject/attribute
//!   supersedes the old one (kept for history, not used),
//! * search uses the full-text index over memories.

use crate::context::Fact;
use crate::knowledge::{key_terms, stem};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use std::path::Path;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('semantic','episodic','procedural')),
    content TEXT NOT NULL, subject TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1), sources TEXT NOT NULL DEFAULT '[]',
    created REAL NOT NULL, updated REAL NOT NULL, valid_until REAL, status TEXT NOT NULL DEFAULT 'active',
    superseded_by INTEGER REFERENCES memories(id), meta TEXT NOT NULL DEFAULT '{}');
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(content, subject, content='memories', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, subject) VALUES (new.id, new.content, new.subject); END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, subject) VALUES ('delete', old.id, old.content, old.subject); END;
"#;

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub struct MemoryDb {
    db: Connection,
    pub session: String,
}

#[derive(Clone, Debug)]
pub struct Exchange {
    pub user: String,
    pub answer: String,
    pub time: f64,
}

impl MemoryDb {
    pub fn open(path: &Path) -> rusqlite::Result<MemoryDb> {
        let db = Connection::open(path)?;
        db.execute_batch("PRAGMA journal_mode = WAL; PRAGMA foreign_keys = ON;")?;
        db.execute_batch(SCHEMA)?;
        Ok(MemoryDb { db, session: format!("{:.0}", now()) })
    }

    pub fn record_exchange(&self, user: &str, answer: &str, intent: &str, effort: &str) -> rusqlite::Result<()> {
        let t = now();
        let content = format!("Zadanie: {user}\nDecyzja: rozmowa (effort {effort})\nWynik: {answer}");
        let meta = json!({"kind": "rozmowa", "task": user, "outcome": answer, "intent": intent, "session": self.session,
                          "time": t, "success": true});
        self.db.execute("INSERT INTO memories (kind, content, subject, confidence, created, updated, meta) VALUES ('episodic', ?1, '', 1.0, ?2, ?2, ?3)",
                        params![content, t, meta.to_string()])?;
        Ok(())
    }

    /// The last exchanges, if the newest is younger than `minutes`.
    pub fn recent_exchanges(&self, minutes: f64, n: usize) -> Vec<Exchange> {
        let cutoff = now() - minutes * 60.0;
        let mut st = match self.db.prepare("SELECT meta FROM memories WHERE kind='episodic' AND status='active' AND created >= ?1 ORDER BY id DESC LIMIT ?2") {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let rows: Vec<String> = st.query_map(params![cutoff, n as i64], |r| r.get(0)).map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default();
        let mut out: Vec<Exchange> = rows.iter().filter_map(|m| serde_json::from_str::<Value>(m).ok())
            .filter(|m| m["kind"] == "rozmowa")
            .map(|m| Exchange { user: m["task"].as_str().unwrap_or("").into(), answer: m["outcome"].as_str().unwrap_or("").into(),
                                time: m["time"].as_f64().unwrap_or(0.0) })
            .collect();
        out.reverse();
        out
    }

    pub fn save_fact(&self, f: &Fact) -> rusqlite::Result<()> {
        let t = now();
        self.db.execute("UPDATE memories SET status='superseded', updated=?1 WHERE kind='semantic' AND status='active' AND subject=?2 AND json_extract(meta, '$.fact.attribute')=?3",
                        params![t, f.subject, f.attribute])?;
        let meta = json!({"fact": {"subject": f.subject, "attribute": f.attribute, "value": f.value, "qualifier": f.qualifier}});
        self.db.execute("INSERT INTO memories (kind, content, subject, confidence, sources, created, updated, meta) VALUES ('semantic', ?1, ?2, 0.9, '[\"user_statement\"]', ?3, ?3, ?4)",
                        params![format!("{} — {}: {}", f.subject, f.attribute, f.value), f.subject, t, meta.to_string()])?;
        Ok(())
    }

    pub fn load_facts(&self) -> Vec<Fact> {
        let Ok(mut st) = self.db.prepare("SELECT meta FROM memories WHERE kind='semantic' AND status='active' AND json_extract(meta, '$.fact') IS NOT NULL ORDER BY id") else { return vec![] };
        let rows: Vec<String> = st.query_map([], |r| r.get(0)).map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default();
        rows.iter().filter_map(|m| serde_json::from_str::<Value>(m).ok()).map(|m| {
            let f = &m["fact"];
            Fact { subject: f["subject"].as_str().unwrap_or("").into(), attribute: f["attribute"].as_str().unwrap_or("").into(),
                   value: f["value"].as_str().unwrap_or("").into(), qualifier: f["qualifier"].as_str().unwrap_or("").into(), turn: 0 }
        }).collect()
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<(String, String)> {
        let terms: Vec<String> = key_terms(query, 8).iter().map(|w| format!("\"{}\"*", stem(w))).collect();
        if terms.is_empty() {
            return vec![];
        }
        let Ok(mut st) = self.db.prepare("SELECT m.kind, m.content FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid WHERE memories_fts MATCH ?1 AND m.status='active' ORDER BY bm25(memories_fts) LIMIT ?2") else { return vec![] };
        st.query_map(params![terms.join(" OR "), limit as i64], |r| Ok((r.get(0)?, r.get(1)?))).map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default()
    }

    pub fn stats(&self) -> Vec<(String, i64)> {
        let Ok(mut st) = self.db.prepare("SELECT kind, count(*) FROM memories WHERE status='active' GROUP BY kind") else { return vec![] };
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchanges_and_facts_persist() {
        let path = std::env::temp_dir().join(format!("aether_mem_{}.sqlite3", std::process::id()));
        let _ = std::fs::remove_file(&path);
        {
            let m = MemoryDb::open(&path).unwrap();
            m.record_exchange("Mój projekt nazywa się AETHER.", "Zapamiętałem.", "STATEMENT", "high").unwrap();
            let f = Fact { subject: "mój projekt".into(), attribute: "język".into(), value: "Python".into(), qualifier: String::new(), turn: 0 };
            m.save_fact(&f).unwrap();
            m.save_fact(&Fact { value: "Rust".into(), ..f }).unwrap();
        }
        let m = MemoryDb::open(&path).unwrap(); // "restart"
        assert_eq!(m.recent_exchanges(30.0, 4)[0].user, "Mój projekt nazywa się AETHER.");
        let facts = m.load_facts();
        assert_eq!(facts.len(), 1);
        assert_eq!(facts[0].value, "Rust"); // the newer value superseded the old one
        assert!(!m.search("projekt AETHER", 5).is_empty());
        std::fs::remove_file(&path).ok();
    }
}
