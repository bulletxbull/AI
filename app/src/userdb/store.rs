//! Per-user data access. [`UserData`] is built from an authenticated [`Session`]; every query is
//! parameterised and filtered by the session's user. Other users' ids behave exactly like ids that do
//! not exist (`NotFound`), so neither content nor existence leaks.
use super::auth::Session;
use super::{now, redact_secrets, Db, DbError, DbResult};
use crate::exec::sandbox::Limits;
use crate::exec::workspace::Workspace;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const PAGE_MAX: i64 = 200;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    pub id: i64,
    pub title: String,
    pub project_id: Option<i64>,
    pub pinned: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub id: i64,
    pub conversation_id: i64,
    pub role: String,
    pub content: String,
    pub created_at: i64,
    pub metadata: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Memory {
    pub id: i64,
    /// long_term | project | preference | technical | task
    pub memory_type: String,
    /// fact | preference | hypothesis | unconfirmed — guesses are never stored as facts
    pub kind: String,
    pub category: String,
    pub content: String,
    pub importance: f64,
    pub confidence: f64,
    pub source: String,
    pub project_id: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct NewMemory<'a> {
    pub memory_type: &'a str,
    pub kind: &'a str,
    pub category: &'a str,
    pub content: &'a str,
    pub importance: f64,
    pub confidence: f64,
    pub source: &'a str,
    pub project_id: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub id: i64,
    pub name: String,
    pub description: String,
    pub workspace_path: String,
    pub status: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileMeta {
    pub file_path: String,
    pub file_hash: String,
    pub file_size: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: i64,
    pub project_id: Option<i64>,
    pub title: String,
    pub status: String,
    pub plan: Value,
    pub checkpoint: Value,
    pub needs_confirmation: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TerminalCommand {
    pub id: i64,
    pub command: String,
    pub exit_code: Option<i32>,
    pub execution_time: Option<i64>,
    pub stdout: String,
    pub stderr: String,
    pub result_status: String,
    pub created_at: i64,
}

/// Per-user resource quotas (admin-configurable). Defaults are sized for one laptop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Quotas {
    pub max_terminal_sessions: i64,
    pub max_processes: u32,
    pub max_memory_mb: u64,
    pub max_compile_s: u64,
    pub max_run_s: u64,
    pub max_workspace_mb: u64,
    pub max_projects: i64,
    pub max_parallel_tasks: i64,
}

impl Default for Quotas {
    fn default() -> Self {
        // derived from this machine's class (6 cores, 14 GB RAM): one task may use ≈1/10 of RAM
        Quotas { max_terminal_sessions: 4, max_processes: 64, max_memory_mb: 1536, max_compile_s: 60, max_run_s: 10,
                 max_workspace_mb: 2048, max_projects: 50, max_parallel_tasks: 2 }
    }
}

impl Quotas {
    pub fn run_limits(&self) -> Limits {
        Limits { time_ms: self.max_run_s * 1000, memory_mb: self.max_memory_mb.min(512), tasks: self.max_processes, ..Default::default() }
    }
}

const ALLOWED_PREF: usize = 64;

pub struct UserData<'a> {
    db: &'a Db,
    s: &'a Session,
}

fn need(s: &Session, perm: &str) -> DbResult<()> {
    if s.allows(perm) { Ok(()) } else { Err(DbError::Denied(format!("klucz API nie ma uprawnienia „{perm}”"))) }
}

impl<'a> UserData<'a> {
    pub fn new(db: &'a Db, s: &'a Session) -> UserData<'a> {
        UserData { db, s }
    }

    pub fn session(&self) -> &Session {
        self.s
    }

    pub fn uid(&self) -> i64 {
        self.s.user_id
    }

    pub fn audit(&self, action: &str, resource: &str, status: &str) {
        if let Ok(c) = self.db.conn() {
            let _ = c.execute("INSERT INTO audit_logs (user_id, action, resource, timestamp, status) VALUES (?1, ?2, ?3, ?4, ?5)",
                              params![self.uid(), action, redact_secrets(resource), now(), status]);
        }
    }

    // ── conversations & messages ──

    pub fn create_conversation(&self, title: &str, project_id: Option<i64>) -> DbResult<i64> {
        need(self.s, "conversations")?;
        if let Some(p) = project_id {
            self.project(p)?;
        }
        let c = self.db.conn()?;
        c.execute("INSERT INTO conversations (user_id, project_id, title, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?4)",
                  params![self.uid(), project_id, title.chars().take(200).collect::<String>(), now()])?;
        Ok(c.last_insert_rowid())
    }

    pub fn conversations(&self, limit: i64, offset: i64) -> DbResult<Vec<Conversation>> {
        need(self.s, "conversations")?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT id, title, project_id, created_at, updated_at, pinned FROM conversations WHERE user_id = ?1 ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?2 OFFSET ?3")?;
        let v = st.query_map(params![self.uid(), limit.clamp(1, PAGE_MAX), offset.max(0)], |r| Ok(Conversation {
            id: r.get(0)?, title: r.get(1)?, project_id: r.get(2)?, created_at: r.get(3)?, updated_at: r.get(4)?, pinned: r.get::<_, i64>(5)? != 0,
        })) ?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    pub fn conversation(&self, id: i64) -> DbResult<Conversation> {
        need(self.s, "conversations")?;
        Ok(self.db.conn()?.query_row("SELECT id, title, project_id, created_at, updated_at, pinned FROM conversations WHERE id = ?1 AND user_id = ?2",
            params![id, self.uid()], |r| Ok(Conversation { id: r.get(0)?, title: r.get(1)?, project_id: r.get(2)?, created_at: r.get(3)?, updated_at: r.get(4)?, pinned: r.get::<_, i64>(5)? != 0 }))?)
    }

    pub fn delete_conversation(&self, id: i64) -> DbResult<()> {
        need(self.s, "conversations")?;
        let n = self.db.conn()?.execute("DELETE FROM conversations WHERE id = ?1 AND user_id = ?2", params![id, self.uid()])?;
        if n == 0 {
            return Err(DbError::NotFound);
        }
        self.audit("conversation_delete", &id.to_string(), "ok");
        Ok(())
    }

    pub fn add_message(&self, conversation_id: i64, role: &str, content: &str, metadata: Value) -> DbResult<i64> {
        self.conversation(conversation_id)?; // ownership
        let c = self.db.conn()?;
        let t = now();
        c.execute("INSERT INTO messages (conversation_id, role, content, created_at, metadata) VALUES (?1, ?2, ?3, ?4, ?5)",
                  params![conversation_id, role, content, t, metadata.to_string()])?;
        let id = c.last_insert_rowid();
        c.execute("UPDATE conversations SET updated_at = ?1 WHERE id = ?2", params![t, conversation_id])?;
        Ok(id)
    }

    /// Newest-first page; `before_id` continues an earlier page.
    pub fn messages(&self, conversation_id: i64, limit: i64, before_id: Option<i64>) -> DbResult<Vec<Message>> {
        self.conversation(conversation_id)?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT m.id, m.conversation_id, m.role, m.content, m.created_at, m.metadata FROM messages m
            JOIN conversations c ON c.id = m.conversation_id WHERE m.conversation_id = ?1 AND c.user_id = ?2 AND m.id < ?3
            ORDER BY m.id DESC LIMIT ?4")?;
        let mut v = st.query_map(params![conversation_id, self.uid(), before_id.unwrap_or(i64::MAX), limit.clamp(1, PAGE_MAX)], |r| Ok(Message {
            id: r.get(0)?, conversation_id: r.get(1)?, role: r.get(2)?, content: r.get(3)?, created_at: r.get(4)?,
            metadata: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(Value::Null),
        }))?.collect::<Result<Vec<_>, _>>()?;
        v.reverse();
        Ok(v)
    }

    /// Latest messages across the user's conversations (for restoring context at start).
    pub fn recent_messages(&self, since: i64, limit: i64) -> DbResult<Vec<Message>> {
        need(self.s, "conversations")?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT m.id, m.conversation_id, m.role, m.content, m.created_at, m.metadata FROM messages m
            JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = ?1 AND m.created_at >= ?2 ORDER BY m.id DESC LIMIT ?3")?;
        let mut v = st.query_map(params![self.uid(), since, limit.clamp(1, PAGE_MAX)], |r| Ok(Message {
            id: r.get(0)?, conversation_id: r.get(1)?, role: r.get(2)?, content: r.get(3)?, created_at: r.get(4)?,
            metadata: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(Value::Null),
        }))?.collect::<Result<Vec<_>, _>>()?;
        v.reverse();
        Ok(v)
    }

    // ── memory ──

    /// Store a memory. A newer memory of the same category supersedes the older one (kept as history).
    pub fn remember(&self, m: &NewMemory) -> DbResult<i64> {
        need(self.s, "memory")?;
        if !["long_term", "project", "preference", "technical", "task"].contains(&m.memory_type) {
            return Err(DbError::Invalid(format!("typ pamięci {}", m.memory_type)));
        }
        if !["fact", "preference", "hypothesis", "unconfirmed"].contains(&m.kind) {
            return Err(DbError::Invalid(format!("rodzaj pamięci {}", m.kind)));
        }
        if m.content.trim().is_empty() || m.source.trim().is_empty() {
            return Err(DbError::Invalid("pamięć wymaga treści i źródła".into()));
        }
        if let Some(p) = m.project_id {
            self.project(p)?;
        }
        let c = self.db.conn()?;
        let t = now();
        let content = redact_secrets(m.content);
        // same content again: refresh instead of duplicating
        let same: Option<i64> = c.query_row("SELECT id FROM user_memory WHERE user_id = ?1 AND content = ?2 AND superseded_by IS NULL",
                                            params![self.uid(), content], |r| r.get(0)).optional()?;
        if let Some(id) = same {
            c.execute("UPDATE user_memory SET updated_at = ?1, confidence = max(confidence, ?2), importance = max(importance, ?3) WHERE id = ?4",
                      params![t, m.confidence.clamp(0.0, 1.0), m.importance.clamp(0.0, 1.0), id])?;
            return Ok(id);
        }
        c.execute("INSERT INTO user_memory (user_id, memory_type, kind, category, content, importance, confidence, source, project_id, created_at, updated_at)
                   VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?10)",
                  params![self.uid(), m.memory_type, m.kind, m.category, content, m.importance.clamp(0.0, 1.0), m.confidence.clamp(0.0, 1.0), m.source, m.project_id, t])?;
        let id = c.last_insert_rowid();
        if !m.category.is_empty() {
            c.execute("UPDATE user_memory SET superseded_by = ?1 WHERE user_id = ?2 AND category = ?3 AND id != ?1 AND superseded_by IS NULL",
                      params![id, self.uid(), m.category])?;
        }
        Ok(id)
    }

    fn memory_row(r: &rusqlite::Row) -> rusqlite::Result<Memory> {
        Ok(Memory { id: r.get(0)?, memory_type: r.get(1)?, kind: r.get(2)?, category: r.get(3)?, content: r.get(4)?, importance: r.get(5)?,
                    confidence: r.get(6)?, source: r.get(7)?, project_id: r.get(8)?, created_at: r.get(9)?, updated_at: r.get(10)? })
    }

    /// Current (not superseded) memories, optionally of one type.
    pub fn memories(&self, memory_type: Option<&str>, limit: i64) -> DbResult<Vec<Memory>> {
        need(self.s, "memory")?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT id, memory_type, kind, category, content, importance, confidence, source, project_id, created_at, updated_at
            FROM user_memory WHERE user_id = ?1 AND superseded_by IS NULL AND (?2 IS NULL OR memory_type = ?2)
            ORDER BY importance DESC, updated_at DESC LIMIT ?3")?;
        let v = st.query_map(params![self.uid(), memory_type, limit.clamp(1, PAGE_MAX)], Self::memory_row)?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    /// Memories relevant to a text: only matching ones, never the whole store.
    pub fn recall(&self, text: &str, project_id: Option<i64>, limit: i64) -> DbResult<Vec<Memory>> {
        need(self.s, "memory")?;
        let words: Vec<String> = text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() >= 4)
            .map(|w| w.chars().take(6).collect()).take(8).collect();
        let all = {
            let c = self.db.conn()?;
            let mut st = c.prepare("SELECT id, memory_type, kind, category, content, importance, confidence, source, project_id, created_at, updated_at
                FROM user_memory WHERE user_id = ?1 AND superseded_by IS NULL AND (project_id IS NULL OR project_id = ?2) ORDER BY importance DESC, updated_at DESC LIMIT 500")?;
            let v = st.query_map(params![self.uid(), project_id], Self::memory_row)?.collect::<Result<Vec<_>, _>>()?;
            v
        };
        let mut scored: Vec<(usize, Memory)> = all.into_iter().map(|m| {
            let lc = format!("{} {}", m.content, m.category).to_lowercase();
            (words.iter().filter(|w| lc.contains(w.as_str())).count() + (m.project_id.is_some() && m.project_id == project_id) as usize, m)
        }).filter(|(s, _)| *s > 0).collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.importance.total_cmp(&a.1.importance)));
        Ok(scored.into_iter().take(limit.max(1) as usize).map(|(_, m)| m).collect())
    }

    pub fn forget(&self, memory_id: i64) -> DbResult<()> {
        need(self.s, "memory")?;
        let n = self.db.conn()?.execute("DELETE FROM user_memory WHERE id = ?1 AND user_id = ?2", params![memory_id, self.uid()])?;
        if n == 0 {
            return Err(DbError::NotFound);
        }
        self.audit("memory_delete", &memory_id.to_string(), "ok");
        Ok(())
    }

    // ── preferences ──

    pub fn set_preference(&self, key: &str, value: &str) -> DbResult<()> {
        if key.is_empty() || key.len() > ALLOWED_PREF || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
            return Err(DbError::Invalid("klucz preferencji".into()));
        }
        self.db.conn()?.execute("INSERT INTO user_preferences (user_id, preference_key, preference_value, updated_at) VALUES (?1, ?2, ?3, ?4)
            ON CONFLICT (user_id, preference_key) DO UPDATE SET preference_value = excluded.preference_value, updated_at = excluded.updated_at",
            params![self.uid(), key, value, now()])?;
        Ok(())
    }

    pub fn preference(&self, key: &str) -> DbResult<Option<String>> {
        Ok(self.db.conn()?.query_row("SELECT preference_value FROM user_preferences WHERE user_id = ?1 AND preference_key = ?2",
                                     params![self.uid(), key], |r| r.get(0)).optional()?)
    }

    pub fn preferences(&self) -> DbResult<Vec<(String, String)>> {
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT preference_key, preference_value FROM user_preferences WHERE user_id = ?1 ORDER BY preference_key")?;
        let v = st.query_map([self.uid()], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    // ── projects ──

    fn project_row(r: &rusqlite::Row) -> rusqlite::Result<Project> {
        Ok(Project { id: r.get(0)?, name: r.get(1)?, description: r.get(2)?, workspace_path: r.get(3)?, status: r.get(4)?, created_at: r.get(5)?, updated_at: r.get(6)? })
    }

    pub fn create_project(&self, ws: &Workspace, name: &str, description: &str) -> DbResult<Project> {
        need(self.s, "projects")?;
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 80 {
            return Err(DbError::Invalid("nazwa projektu: 1–80 znaków".into()));
        }
        let q = self.quotas()?;
        let c = self.db.conn()?;
        let n: i64 = c.query_row("SELECT count(*) FROM projects WHERE user_id = ?1", [self.uid()], |r| r.get(0))?;
        if n >= q.max_projects {
            return Err(DbError::Denied(format!("limit projektów ({})", q.max_projects)));
        }
        let t = now();
        c.execute("INSERT INTO projects (user_id, name, description, workspace_path, created_at, updated_at) VALUES (?1, ?2, ?3, '', ?4, ?4)",
                  params![self.uid(), name, description, t]).map_err(|e| match DbError::from(e) {
            DbError::Conflict(_) => DbError::Conflict(format!("projekt „{name}” już istnieje")),
            other => other,
        })?;
        let id = c.last_insert_rowid();
        let dir_id = format!("p{id}");
        ws.project_dir(&dir_id).map_err(|e| DbError::Io(e.to_string()))?;
        let rel = format!("projects/{dir_id}");
        c.execute("UPDATE projects SET workspace_path = ?1 WHERE id = ?2", params![rel, id])?;
        self.audit("project_create", name, "ok");
        self.project(id)
    }

    pub fn project(&self, id: i64) -> DbResult<Project> {
        need(self.s, "projects")?;
        Ok(self.db.conn()?.query_row("SELECT id, name, description, workspace_path, status, created_at, updated_at FROM projects WHERE id = ?1 AND user_id = ?2",
                                     params![id, self.uid()], Self::project_row)?)
    }

    pub fn projects(&self, include_archived: bool) -> DbResult<Vec<Project>> {
        need(self.s, "projects")?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT id, name, description, workspace_path, status, created_at, updated_at FROM projects
            WHERE user_id = ?1 AND (?2 OR status = 'active') ORDER BY updated_at DESC")?;
        let v = st.query_map(params![self.uid(), include_archived], Self::project_row)?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    /// Projects whose name/description match — several matches mean "ask, don't guess".
    pub fn find_projects(&self, query: &str) -> DbResult<Vec<Project>> {
        let q = query.trim().to_lowercase();
        Ok(self.projects(true)?.into_iter().filter(|p| q.is_empty() || p.name.to_lowercase().contains(&q) || p.description.to_lowercase().contains(&q)).collect())
    }

    pub fn set_project_status(&self, id: i64, status: &str) -> DbResult<()> {
        if !["active", "archived"].contains(&status) {
            return Err(DbError::Invalid(status.into()));
        }
        self.project(id)?;
        self.db.conn()?.execute("UPDATE projects SET status = ?1, updated_at = ?2 WHERE id = ?3 AND user_id = ?4", params![status, now(), id, self.uid()])?;
        Ok(())
    }

    pub fn touch_project(&self, id: i64) -> DbResult<()> {
        self.db.conn()?.execute("UPDATE projects SET updated_at = ?1 WHERE id = ?2 AND user_id = ?3", params![now(), id, self.uid()])?;
        Ok(())
    }

    /// Delete a project: rows (cascade: files, project memory) and its workspace directory.
    pub fn delete_project(&self, ws: &Workspace, id: i64) -> DbResult<usize> {
        let p = self.project(id)?;
        let files = ws.remove(&p.workspace_path, true).unwrap_or(0);
        self.db.conn()?.execute("DELETE FROM projects WHERE id = ?1 AND user_id = ?2", params![id, self.uid()])?;
        if self.preference("active_project")?.as_deref() == Some(&id.to_string()) {
            self.db.conn()?.execute("DELETE FROM user_preferences WHERE user_id = ?1 AND preference_key = 'active_project'", [self.uid()])?;
        }
        self.audit("project_delete", &p.name, "ok");
        Ok(files)
    }

    pub fn active_project(&self) -> DbResult<Option<Project>> {
        match self.preference("active_project")?.and_then(|v| v.parse::<i64>().ok()) {
            Some(id) => match self.project(id) {
                Ok(p) => Ok(Some(p)),
                Err(DbError::NotFound) => Ok(None),
                Err(e) => Err(e),
            },
            None => Ok(None),
        }
    }

    pub fn set_active_project(&self, id: i64) -> DbResult<Project> {
        let p = self.project(id)?;
        self.set_preference("active_project", &id.to_string())?;
        self.touch_project(id)?;
        Ok(p)
    }

    /// Record the files currently in the project directory (path, SHA-256, size).
    pub fn sync_project_files(&self, ws: &Workspace, project_id: i64) -> DbResult<Vec<FileMeta>> {
        use sha2::Digest;
        let p = self.project(project_id)?;
        let root = ws.resolve(&p.workspace_path).map_err(|e| DbError::Io(e.to_string()))?;
        let mut found = vec![];
        let mut stack = vec![root.clone()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.filter_map(Result::ok) {
                let path = e.path();
                let Ok(md) = std::fs::symlink_metadata(&path) else { continue };
                if md.is_dir() {
                    if e.file_name() != "target" && e.file_name() != ".git" {
                        stack.push(path);
                    }
                } else if md.is_file() && md.len() <= 16 * 1024 * 1024 {
                    let bytes = std::fs::read(&path).unwrap_or_default();
                    let hash: String = sha2::Sha256::digest(&bytes).iter().map(|x| format!("{x:02x}")).collect();
                    let rel = path.strip_prefix(&root).map(|r| r.to_string_lossy().into_owned()).unwrap_or_default();
                    found.push(FileMeta { file_path: rel, file_hash: hash, file_size: md.len() as i64, updated_at: now() });
                }
            }
        }
        let mut c = self.db.conn()?;
        let tx = c.transaction()?;
        tx.execute("DELETE FROM user_files WHERE project_id = ?1 AND user_id = ?2", params![project_id, self.uid()])?;
        for f in &found {
            tx.execute("INSERT INTO user_files (user_id, project_id, file_path, file_hash, file_size, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
                       params![self.uid(), project_id, f.file_path, f.file_hash, f.file_size, f.updated_at])?;
        }
        tx.commit()?;
        found.sort_by(|a, b| a.file_path.cmp(&b.file_path));
        Ok(found)
    }

    pub fn project_files(&self, project_id: i64) -> DbResult<Vec<FileMeta>> {
        self.project(project_id)?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT file_path, file_hash, file_size, updated_at FROM user_files WHERE project_id = ?1 AND user_id = ?2 ORDER BY file_path")?;
        let v = st.query_map(params![project_id, self.uid()], |r| Ok(FileMeta { file_path: r.get(0)?, file_hash: r.get(1)?, file_size: r.get(2)?, updated_at: r.get(3)? }))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    // ── terminal history ──

    pub fn open_terminal_session(&self, project_id: Option<i64>) -> DbResult<i64> {
        need(self.s, "terminal")?;
        if let Some(p) = project_id {
            self.project(p)?;
        }
        let q = self.quotas()?;
        let c = self.db.conn()?;
        let open: i64 = c.query_row("SELECT count(*) FROM terminal_sessions WHERE user_id = ?1 AND status = 'open'", [self.uid()], |r| r.get(0))?;
        if open >= q.max_terminal_sessions {
            // stale sessions from crashed clients: close the oldest instead of refusing forever
            c.execute("UPDATE terminal_sessions SET status = 'closed', ended_at = ?1 WHERE id = (SELECT id FROM terminal_sessions WHERE user_id = ?2 AND status = 'open' ORDER BY id LIMIT 1)",
                      params![now(), self.uid()])?;
        }
        c.execute("INSERT INTO terminal_sessions (user_id, project_id, created_at) VALUES (?1, ?2, ?3)", params![self.uid(), project_id, now()])?;
        Ok(c.last_insert_rowid())
    }

    fn own_terminal_session(&self, session_id: i64) -> DbResult<()> {
        need(self.s, "terminal")?;
        self.db.conn()?.query_row("SELECT id FROM terminal_sessions WHERE id = ?1 AND user_id = ?2", params![session_id, self.uid()], |r| r.get::<_, i64>(0))?;
        Ok(())
    }

    pub fn close_terminal_session(&self, session_id: i64) -> DbResult<()> {
        self.own_terminal_session(session_id)?;
        self.db.conn()?.execute("UPDATE terminal_sessions SET status = 'closed', ended_at = ?1 WHERE id = ?2", params![now(), session_id])?;
        Ok(())
    }

    /// Log one command and its result; secrets are masked first.
    pub fn log_command(&self, session_id: i64, command: &str, exit_code: Option<i32>, time_ms: Option<i64>, stdout: &str, stderr: &str, status: &str) -> DbResult<i64> {
        self.own_terminal_session(session_id)?;
        let mut c = self.db.conn()?;
        let tx = c.transaction()?;
        tx.execute("INSERT INTO terminal_commands (session_id, command, exit_code, execution_time, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                   params![session_id, redact_secrets(command), exit_code, time_ms, now()])?;
        let id = tx.last_insert_rowid();
        let cut = |s: &str| redact_secrets(&s.chars().take(16_000).collect::<String>());
        tx.execute("INSERT INTO terminal_results (command_id, stdout, stderr, result_status) VALUES (?1, ?2, ?3, ?4)", params![id, cut(stdout), cut(stderr), status])?;
        tx.commit()?;
        Ok(id)
    }

    pub fn terminal_commands(&self, session_id: i64, limit: i64) -> DbResult<Vec<TerminalCommand>> {
        self.own_terminal_session(session_id)?;
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT k.id, k.command, k.exit_code, k.execution_time, coalesce(r.stdout, ''), coalesce(r.stderr, ''), coalesce(r.result_status, ''), k.created_at
            FROM terminal_commands k JOIN terminal_sessions s ON s.id = k.session_id LEFT JOIN terminal_results r ON r.command_id = k.id
            WHERE k.session_id = ?1 AND s.user_id = ?2 ORDER BY k.id DESC LIMIT ?3")?;
        let mut v = st.query_map(params![session_id, self.uid(), limit.clamp(1, PAGE_MAX)], |r| Ok(TerminalCommand {
            id: r.get(0)?, command: r.get(1)?, exit_code: r.get(2)?, execution_time: r.get(3)?, stdout: r.get(4)?, stderr: r.get(5)?, result_status: r.get(6)?, created_at: r.get(7)?,
        }))?.collect::<Result<Vec<_>, _>>()?;
        v.reverse();
        Ok(v)
    }

    pub fn terminal_result(&self, command_id: i64) -> DbResult<TerminalCommand> {
        need(self.s, "terminal")?;
        Ok(self.db.conn()?.query_row("SELECT k.id, k.command, k.exit_code, k.execution_time, coalesce(r.stdout, ''), coalesce(r.stderr, ''), coalesce(r.result_status, ''), k.created_at
            FROM terminal_commands k JOIN terminal_sessions s ON s.id = k.session_id LEFT JOIN terminal_results r ON r.command_id = k.id
            WHERE k.id = ?1 AND s.user_id = ?2", params![command_id, self.uid()], |r| Ok(TerminalCommand {
            id: r.get(0)?, command: r.get(1)?, exit_code: r.get(2)?, execution_time: r.get(3)?, stdout: r.get(4)?, stderr: r.get(5)?, result_status: r.get(6)?, created_at: r.get(7)?,
        }))?)
    }

    // ── knowledge ──

    pub fn add_knowledge(&self, category: &str, content: &str, source: &str, confidence: f64) -> DbResult<i64> {
        need(self.s, "memory")?;
        let c = self.db.conn()?;
        c.execute("INSERT INTO user_knowledge (user_id, category, content, source, confidence, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                  params![self.uid(), category, redact_secrets(content), source, confidence.clamp(0.0, 1.0), now()])?;
        Ok(c.last_insert_rowid())
    }

    // ── tasks (resumable) ──

    fn task_row(r: &rusqlite::Row) -> rusqlite::Result<Task> {
        Ok(Task { id: r.get(0)?, project_id: r.get(1)?, title: r.get(2)?, status: r.get(3)?,
                  plan: serde_json::from_str(&r.get::<_, String>(4)?).unwrap_or(Value::Null),
                  checkpoint: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(Value::Null),
                  needs_confirmation: r.get::<_, i64>(6)? != 0, created_at: r.get(7)?, updated_at: r.get(8)? })
    }

    pub fn create_task(&self, title: &str, project_id: Option<i64>, plan: &Value) -> DbResult<i64> {
        if let Some(p) = project_id {
            self.project(p)?;
        }
        let q = self.quotas()?;
        let c = self.db.conn()?;
        let running: i64 = c.query_row("SELECT count(*) FROM tasks WHERE user_id = ?1 AND status = 'running'", [self.uid()], |r| r.get(0))?;
        if running >= q.max_parallel_tasks {
            return Err(DbError::Denied(format!("limit równoległych zadań ({})", q.max_parallel_tasks)));
        }
        c.execute("INSERT INTO tasks (user_id, project_id, title, status, plan, created_at, updated_at) VALUES (?1, ?2, ?3, 'running', ?4, ?5, ?5)",
                  params![self.uid(), project_id, title.chars().take(300).collect::<String>(), plan.to_string(), now()])?;
        Ok(c.last_insert_rowid())
    }

    /// Save progress: status, plan and the last checkpoint (files, results, errors).
    pub fn update_task(&self, id: i64, status: &str, plan: &Value, checkpoint: &Value, needs_confirmation: bool) -> DbResult<()> {
        let n = self.db.conn()?.execute("UPDATE tasks SET status = ?1, plan = ?2, checkpoint = ?3, needs_confirmation = ?4, updated_at = ?5 WHERE id = ?6 AND user_id = ?7",
            params![status, plan.to_string(), checkpoint.to_string(), needs_confirmation as i64, now(), id, self.uid()])
            .map_err(|e| match DbError::from(e) { DbError::Conflict(_) => DbError::Invalid(format!("status zadania {status}")), o => o })?;
        if n == 0 {
            return Err(DbError::NotFound);
        }
        Ok(())
    }

    pub fn task(&self, id: i64) -> DbResult<Task> {
        Ok(self.db.conn()?.query_row("SELECT id, project_id, title, status, plan, checkpoint, needs_confirmation, created_at, updated_at FROM tasks WHERE id = ?1 AND user_id = ?2",
                                     params![id, self.uid()], Self::task_row)?)
    }

    pub fn tasks(&self, unfinished_only: bool, limit: i64) -> DbResult<Vec<Task>> {
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT id, project_id, title, status, plan, checkpoint, needs_confirmation, created_at, updated_at FROM tasks
            WHERE user_id = ?1 AND (NOT ?2 OR status IN ('planned', 'running', 'paused', 'failed')) ORDER BY updated_at DESC LIMIT ?3")?;
        let v = st.query_map(params![self.uid(), unfinished_only, limit.clamp(1, PAGE_MAX)], Self::task_row)?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    /// Mark a task resumed. A task that stopped at a step requiring confirmation is not resumed
    /// without `confirmed` — destructive steps are never continued automatically.
    pub fn resume_task(&self, id: i64, confirmed: bool) -> DbResult<Task> {
        let t = self.task(id)?;
        if t.needs_confirmation && !confirmed {
            return Err(DbError::Denied("zadanie zatrzymało się przed operacją wymagającą potwierdzenia".into()));
        }
        if t.status == "done" || t.status == "cancelled" {
            return Err(DbError::Invalid(format!("zadanie ma status {}", t.status)));
        }
        self.update_task(id, "running", &t.plan, &t.checkpoint, false)?;
        self.task(id)
    }

    // ── quotas ──

    pub fn quotas(&self) -> DbResult<Quotas> {
        let v: Option<String> = self.db.conn()?.query_row("SELECT limits FROM resource_limits WHERE user_id = ?1", [self.uid()], |r| r.get(0)).optional()?;
        Ok(v.and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default())
    }

    // ── audit, export, deletion ──

    pub fn audit_log(&self, limit: i64) -> DbResult<Vec<(i64, String, String, String)>> {
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT timestamp, action, resource, status FROM audit_logs WHERE user_id = ?1 ORDER BY id DESC LIMIT ?2")?;
        let v = st.query_map(params![self.uid(), limit.clamp(1, PAGE_MAX)], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    /// Everything stored about the user, as JSON (workspace files are listed; their content stays on disk).
    pub fn export(&self, ws: Option<&Workspace>) -> DbResult<Value> {
        let c = self.db.conn()?;
        let user: Value = c.query_row("SELECT id, username, email, role, created_at, status FROM users WHERE id = ?1", [self.uid()],
            |r| Ok(json!({"id": r.get::<_, i64>(0)?, "username": r.get::<_, String>(1)?, "email": r.get::<_, Option<String>>(2)?,
                          "role": r.get::<_, String>(3)?, "created_at": r.get::<_, i64>(4)?, "status": r.get::<_, String>(5)?})))?;
        let mut convs = vec![];
        for conv in self.conversations(PAGE_MAX, 0)? {
            let mut msgs = vec![];
            let mut before = None;
            loop {
                let page = self.messages(conv.id, PAGE_MAX, before)?;
                if page.is_empty() {
                    break;
                }
                before = page.first().map(|m| m.id);
                let n = page.len();
                msgs.splice(0..0, page);
                if (n as i64) < PAGE_MAX {
                    break;
                }
            }
            convs.push(json!({"conversation": conv, "messages": msgs}));
        }
        let mut commands = vec![];
        let sids: Vec<i64> = {
            let mut st = c.prepare("SELECT id FROM terminal_sessions WHERE user_id = ?1")?;
            let v = st.query_map([self.uid()], |r| r.get(0))?.collect::<Result<Vec<_>, _>>()?;
            v
        };
        for sid in sids {
            commands.push(json!({"session": sid, "commands": self.terminal_commands(sid, PAGE_MAX)?}));
        }
        let projects: Vec<Value> = self.projects(true)?.into_iter().map(|p| {
            let files = self.project_files(p.id).unwrap_or_default();
            json!({"project": p, "files": files})
        }).collect();
        let knowledge: Vec<Value> = {
            let mut st = c.prepare("SELECT category, content, source, confidence, created_at FROM user_knowledge WHERE user_id = ?1")?;
            let v = st.query_map([self.uid()], |r| Ok(json!({"category": r.get::<_, String>(0)?, "content": r.get::<_, String>(1)?, "source": r.get::<_, String>(2)?,
                                                               "confidence": r.get::<_, f64>(3)?, "created_at": r.get::<_, i64>(4)?})))?.collect::<Result<Vec<_>, _>>()?;
            v
        };
        let workspace_files: Vec<String> = ws.map(|w| {
            let mut v = vec![];
            let mut stack = vec![w.root().to_path_buf()];
            while let Some(d) = stack.pop() {
                if let Ok(rd) = std::fs::read_dir(&d) {
                    for e in rd.filter_map(Result::ok) {
                        if e.path().is_dir() { stack.push(e.path()) } else { v.push(w.display(&e.path())) }
                    }
                }
            }
            v.sort();
            v
        }).unwrap_or_default();
        self.audit("export", "", "ok");
        Ok(json!({
            "format": "aether-export-1", "exported_at": now(), "user": user,
            "preferences": self.preferences()?, "memory": self.memories(None, PAGE_MAX)?, "knowledge": knowledge,
            "conversations": convs, "projects": projects, "tasks": self.tasks(false, PAGE_MAX)?, "terminal": commands,
            "audit_log": self.audit_log(PAGE_MAX)?, "workspace_files": workspace_files,
        }))
    }

    /// Delete the account: all rows (cascade), the workspace tree, sessions and keys.
    /// Returns a report of what was removed. Backups made earlier still contain the data until they
    /// are rotated — the report says so instead of promising complete erasure.
    pub fn delete_account(self, ws: Workspace) -> DbResult<Value> {
        if self.s.session_id.is_none() {
            return Err(DbError::Denied("usunięcie konta wymaga sesji, nie klucza API".into()));
        }
        let c = self.db.conn()?;
        let count = |sql: &str| -> DbResult<i64> { Ok(c.query_row(sql, [self.uid()], |r| r.get(0))?) };
        let report = json!({
            "conversations": count("SELECT count(*) FROM conversations WHERE user_id = ?1")?,
            "messages": count("SELECT count(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id WHERE c.user_id = ?1")?,
            "memories": count("SELECT count(*) FROM user_memory WHERE user_id = ?1")?,
            "projects": count("SELECT count(*) FROM projects WHERE user_id = ?1")?,
            "terminal_commands": count("SELECT count(*) FROM terminal_commands k JOIN terminal_sessions s ON s.id = k.session_id WHERE s.user_id = ?1")?,
            "tasks": count("SELECT count(*) FROM tasks WHERE user_id = ?1")?,
        });
        let files = ws.destroy().map_err(|e| DbError::Io(e.to_string()))?;
        c.execute("UPDATE audit_logs SET user_id = NULL WHERE user_id = ?1", [self.uid()])?;
        c.execute("DELETE FROM users WHERE id = ?1", [self.uid()])?;
        c.execute("INSERT INTO audit_logs (user_id, action, resource, timestamp, status) VALUES (NULL, 'account_delete', ?1, ?2, 'ok')", params![format!("user {}", self.uid()), now()])?;
        // free the pages: secure_delete overwrote them; VACUUM also shrinks the file
        let _ = c.execute_batch("VACUUM");
        let mut r = report;
        r["workspace_files"] = json!(files);
        r["note"] = json!("dane usunięto z bazy i z dysku; kopie zapasowe wykonane wcześniej zawierają je do czasu ich usunięcia lub rotacji");
        Ok(r)
    }
}

/// Operations used by the chat UI (rename, pin, search, feedback, editing history).
impl<'a> UserData<'a> {
    pub fn rename_conversation(&self, id: i64, title: &str) -> DbResult<()> {
        need(self.s, "conversations")?;
        let title: String = title.trim().chars().take(200).collect();
        if title.is_empty() {
            return Err(DbError::Invalid("pusty tytuł".into()));
        }
        let n = self.db.conn()?.execute("UPDATE conversations SET title = ?1 WHERE id = ?2 AND user_id = ?3", params![title, id, self.uid()])?;
        if n == 0 { Err(DbError::NotFound) } else { Ok(()) }
    }

    pub fn pin_conversation(&self, id: i64, pinned: bool) -> DbResult<()> {
        need(self.s, "conversations")?;
        let n = self.db.conn()?.execute("UPDATE conversations SET pinned = ?1 WHERE id = ?2 AND user_id = ?3", params![pinned as i64, id, self.uid()])?;
        if n == 0 { Err(DbError::NotFound) } else { Ok(()) }
    }

    /// Conversations whose title or messages contain `q` (case-insensitive, parameterised LIKE).
    pub fn search_conversations(&self, q: &str, limit: i64) -> DbResult<Vec<Conversation>> {
        need(self.s, "conversations")?;
        let pattern = format!("%{}%", q.trim().replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"));
        let c = self.db.conn()?;
        let mut st = c.prepare("SELECT c.id, c.title, c.project_id, c.created_at, c.updated_at, c.pinned FROM conversations c
            WHERE c.user_id = ?1 AND (c.title LIKE ?2 ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id AND m.content LIKE ?2 ESCAPE '\\'))
            ORDER BY c.pinned DESC, c.updated_at DESC LIMIT ?3")?;
        let v = st.query_map(params![self.uid(), pattern, limit.clamp(1, PAGE_MAX)], |r| Ok(Conversation {
            id: r.get(0)?, title: r.get(1)?, project_id: r.get(2)?, created_at: r.get(3)?, updated_at: r.get(4)?, pinned: r.get::<_, i64>(5)? != 0,
        }))?.collect::<Result<Vec<_>, _>>()?;
        Ok(v)
    }

    /// One message of the user's (ownership through its conversation).
    pub fn message(&self, id: i64) -> DbResult<Message> {
        need(self.s, "conversations")?;
        Ok(self.db.conn()?.query_row("SELECT m.id, m.conversation_id, m.role, m.content, m.created_at, m.metadata FROM messages m
            JOIN conversations c ON c.id = m.conversation_id WHERE m.id = ?1 AND c.user_id = ?2", params![id, self.uid()], |r| Ok(Message {
            id: r.get(0)?, conversation_id: r.get(1)?, role: r.get(2)?, content: r.get(3)?, created_at: r.get(4)?,
            metadata: serde_json::from_str(&r.get::<_, String>(5)?).unwrap_or(Value::Null),
        }))?)
    }

    /// Merge keys into a message's metadata (feedback, generation state…).
    pub fn update_message_metadata(&self, id: i64, patch: &Value) -> DbResult<Message> {
        let mut m = self.message(id)?;
        if !m.metadata.is_object() {
            m.metadata = json!({});
        }
        for (k, v) in patch.as_object().cloned().unwrap_or_default() {
            m.metadata[k] = v;
        }
        self.db.conn()?.execute("UPDATE messages SET metadata = ?1 WHERE id = ?2", params![m.metadata.to_string(), id])?;
        Ok(m)
    }

    /// Replace the text of one of the user's messages (an answer extended by "continue generation").
    pub fn update_message_content(&self, id: i64, content: &str) -> DbResult<()> {
        let m = self.message(id)?;
        let c = self.db.conn()?;
        c.execute("UPDATE messages SET content = ?1 WHERE id = ?2", params![content, id])?;
        c.execute("UPDATE conversations SET updated_at = ?1 WHERE id = ?2", params![now(), m.conversation_id])?;
        Ok(())
    }

    /// Delete a message and everything after it in its conversation (editing a prompt / regenerating).
    pub fn truncate_from(&self, message_id: i64) -> DbResult<usize> {
        let m = self.message(message_id)?;
        Ok(self.db.conn()?.execute("DELETE FROM messages WHERE conversation_id = ?1 AND id >= ?2", params![m.conversation_id, message_id])?)
    }
}

/// Admin: set another user's quotas.
pub fn set_quotas(db: &Db, admin: &Session, user_id: i64, q: &Quotas) -> DbResult<()> {
    if !admin.is_admin() {
        return Err(DbError::Denied("tylko administrator".into()));
    }
    let c = db.conn()?;
    c.query_row("SELECT id FROM users WHERE id = ?1", [user_id], |r| r.get::<_, i64>(0))?;
    c.execute("INSERT INTO resource_limits (user_id, limits, updated_at) VALUES (?1, ?2, ?3) ON CONFLICT (user_id) DO UPDATE SET limits = excluded.limits, updated_at = excluded.updated_at",
              params![user_id, serde_json::to_string(q).unwrap(), now()])?;
    c.execute("INSERT INTO audit_logs (user_id, action, resource, timestamp, status) VALUES (?1, 'quotas_set', ?2, ?3, 'ok')", params![admin.user_id, user_id.to_string(), now()])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{auth, test_db};
    use super::*;

    fn two_users(tag: &str) -> (Db, Session, Session, Workspace, Workspace) {
        let db = test_db(tag);
        auth::register(&db, "alicja", None, "haslo-alicji-123").unwrap();
        auth::register(&db, "bartek", None, "haslo-bartka-123").unwrap();
        let (_, a) = auth::login(&db, "alicja", "haslo-alicji-123", "t").unwrap();
        let (_, b) = auth::login(&db, "bartek", "haslo-bartka-123", "t").unwrap();
        let base = std::env::temp_dir().join(format!("aether-users-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let wa = Workspace::open(&base, &format!("u{}", a.user_id), 100_000_000).unwrap();
        let wb = Workspace::open(&base, &format!("u{}", b.user_id), 100_000_000).unwrap();
        (db, a, b, wa, wb)
    }

    #[test]
    fn conversations_messages_memory_projects() {
        let (db, a, _, wa, _) = two_users("crud");
        let ud = UserData::new(&db, &a);
        let cid = ud.create_conversation("Pierwsza", None).unwrap();
        for i in 0..5 {
            ud.add_message(cid, if i % 2 == 0 { "user" } else { "assistant" }, &format!("wiadomość {i}"), json!({})).unwrap();
        }
        let page = ud.messages(cid, 2, None).unwrap();
        assert_eq!(page.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(), vec!["wiadomość 3", "wiadomość 4"]);
        let older = ud.messages(cid, 10, Some(page[0].id)).unwrap();
        assert_eq!(older.len(), 3, "paginacja");
        ud.remember(&NewMemory { memory_type: "preference", kind: "preference", category: "jezyk", content: "Odpowiadaj po polsku", importance: 0.9, confidence: 1.0, source: "użytkownik wprost", project_id: None }).unwrap();
        ud.remember(&NewMemory { memory_type: "technical", kind: "hypothesis", category: "edytor", content: "Chyba używa Vima", importance: 0.3, confidence: 0.4, source: "domysł z rozmowy", project_id: None }).unwrap();
        ud.remember(&NewMemory { memory_type: "preference", kind: "preference", category: "jezyk", content: "Odpowiadaj po angielsku", importance: 0.9, confidence: 1.0, source: "użytkownik wprost", project_id: None }).unwrap();
        let mem = ud.memories(None, 50).unwrap();
        assert_eq!(mem.len(), 2, "nowsza preferencja zastępuje starszą");
        assert!(mem.iter().any(|m| m.content == "Odpowiadaj po angielsku") && mem.iter().any(|m| m.kind == "hypothesis"));
        assert!(ud.remember(&NewMemory { memory_type: "x", kind: "fact", content: "a", source: "b", ..Default::default() }).is_err());
        let p = ud.create_project(&wa, "Gra w Ruście", "silnik gry").unwrap();
        assert!(wa.resolve(&p.workspace_path).unwrap().is_dir());
        wa.write(&format!("{}/src/main.rs", p.workspace_path), "fn main() {}").unwrap();
        let files = ud.sync_project_files(&wa, p.id).unwrap();
        assert_eq!(files[0].file_path, "src/main.rs");
        assert_eq!(files[0].file_hash.len(), 64);
        assert!(matches!(ud.create_project(&wa, "Gra w Ruście", ""), Err(DbError::Conflict(_))));
        ud.create_project(&wa, "Gra planszowa", "").unwrap();
        assert_eq!(ud.find_projects("gra").unwrap().len(), 2, "kilka pasujących projektów — trzeba dopytać");
        ud.set_active_project(p.id).unwrap();
        assert_eq!(ud.active_project().unwrap().unwrap().id, p.id);
        let recalled = ud.recall("w jakim języku mam odpowiadać", None, 5).unwrap();
        assert_eq!(recalled[0].category, "jezyk");
    }

    /// Spec §7: every attempt to reach another user's data must be refused.
    #[test]
    fn users_cannot_reach_each_others_data() {
        let (db, a, b, wa, wb) = two_users("iso");
        let ua = UserData::new(&db, &a);
        let ub = UserData::new(&db, &b);
        let cid = ua.create_conversation("tajne", None).unwrap();
        ua.add_message(cid, "user", "moje hasło do banku to …", json!({})).unwrap();
        let pid = ua.create_project(&wa, "Projekt Alicji", "").unwrap().id;
        let mid = ua.remember(&NewMemory { memory_type: "long_term", kind: "fact", content: "Alicja mieszka w Gdańsku", source: "użytkownik", importance: 0.5, confidence: 1.0, ..Default::default() }).unwrap();
        let ts = ua.open_terminal_session(Some(pid)).unwrap();
        let cmd = ua.log_command(ts, "cat sekret.txt", Some(0), Some(3), "zawartość", "", "success").unwrap();
        let tid = ua.create_task("zadanie Alicji", Some(pid), &json!({})).unwrap();

        assert_eq!(ub.conversation(cid), Err(DbError::NotFound));
        assert_eq!(ub.messages(cid, 10, None), Err(DbError::NotFound));
        assert_eq!(ub.add_message(cid, "user", "wstrzyknięcie", json!({})), Err(DbError::NotFound));
        assert_eq!(ub.delete_conversation(cid), Err(DbError::NotFound));
        assert!(ub.conversations(50, 0).unwrap().is_empty());
        assert!(ub.recent_messages(0, 50).unwrap().is_empty());
        assert_eq!(ub.project(pid), Err(DbError::NotFound));
        assert_eq!(ub.delete_project(&wb, pid), Err(DbError::NotFound));
        assert_eq!(ub.set_active_project(pid), Err(DbError::NotFound));
        assert_eq!(ub.project_files(pid), Err(DbError::NotFound));
        assert_eq!(ub.create_conversation("x", Some(pid)), Err(DbError::NotFound));
        assert_eq!(ub.forget(mid), Err(DbError::NotFound));
        assert!(ub.memories(None, 50).unwrap().is_empty());
        assert!(ub.recall("Gdańsk mieszka", None, 5).unwrap().is_empty());
        assert_eq!(ub.terminal_commands(ts, 10), Err(DbError::NotFound));
        assert_eq!(ub.terminal_result(cmd), Err(DbError::NotFound));
        assert_eq!(ub.log_command(ts, "rm -rf", None, None, "", "", "x"), Err(DbError::NotFound));
        assert_eq!(ub.close_terminal_session(ts), Err(DbError::NotFound));
        assert_eq!(ub.task(tid), Err(DbError::NotFound));
        assert_eq!(ub.update_task(tid, "done", &json!({}), &json!({}), false), Err(DbError::NotFound));
        assert_eq!(ub.resume_task(tid, true), Err(DbError::NotFound));
        assert!(ub.tasks(false, 50).unwrap().is_empty());
        // workspaces: Bartek's workspace cannot address Alicja's files
        assert!(wb.read(&format!("../../u{}/workspace/projects/p{pid}", a.user_id)).is_err());
        assert!(set_quotas(&db, &b, a.user_id, &Quotas::default()).is_err(), "zwykły użytkownik nie zmienia limitów innych");
        let ex = ub.export(Some(&wb)).unwrap();
        assert!(!ex.to_string().contains("Alicj"), "eksport Bartka nie zawiera danych Alicji");
        // Alicja still sees everything
        assert_eq!(ua.messages(cid, 10, None).unwrap().len(), 1);
    }

    #[test]
    fn tasks_resume_with_confirmation_and_quota_limits() {
        let (db, a, _, _, _) = two_users("tasks");
        let ud = UserData::new(&db, &a);
        let t = ud.create_task("aplikacja Rust z backendem", None, &json!({"steps": ["plan", "kod", "testy"]})).unwrap();
        ud.update_task(t, "paused", &json!({"steps": ["plan", "kod", "testy"]}), &json!({"done": ["plan"], "next": "usuń stary katalog"}), true).unwrap();
        assert!(matches!(ud.resume_task(t, false), Err(DbError::Denied(_))), "krok destrukcyjny wymaga ponownej zgody");
        let r = ud.resume_task(t, true).unwrap();
        assert_eq!(r.status, "running");
        assert_eq!(r.checkpoint["done"][0], "plan");
        ud.create_task("drugie", None, &json!({})).unwrap();
        assert!(matches!(ud.create_task("trzecie", None, &json!({})), Err(DbError::Denied(_))), "limit równoległych zadań");
        assert!(ud.update_task(t, "zly-status", &json!({}), &json!({}), false).is_err());
    }

    #[test]
    fn export_delete_backup_restore() {
        let (db, a, b, wa, _) = two_users("del");
        let ua = UserData::new(&db, &a);
        let cid = ua.create_conversation("rozmowa", None).unwrap();
        ua.add_message(cid, "user", "cześć", json!({})).unwrap();
        let p = ua.create_project(&wa, "Strona", "").unwrap();
        wa.write(&format!("{}/index.html", p.workspace_path), "<h1>hej</h1>").unwrap();
        let ts = ua.open_terminal_session(None).unwrap();
        ua.log_command(ts, "curl -H token=tajny123456 x", Some(0), Some(1), "ok", "", "success").unwrap();
        assert!(!ua.terminal_commands(ts, 5).unwrap()[0].command.contains("tajny"), "sekret zamaskowany w historii");
        let ex = ua.export(Some(&wa)).unwrap();
        assert_eq!(ex["conversations"][0]["messages"][0]["content"], "cześć");
        assert!(ex["workspace_files"].as_array().unwrap().iter().any(|f| f.as_str().unwrap().ends_with("index.html")));
        // backup → delete project → restore → project back
        let bk = std::env::temp_dir().join(format!("aether-backup-{}.sqlite3", std::process::id()));
        let _ = std::fs::remove_file(&bk);
        db.backup(&bk).unwrap();
        ua.delete_project(&wa, p.id).unwrap();
        assert!(ua.project(p.id).is_err());
        db.restore(&bk).unwrap();
        assert_eq!(ua.project(p.id).unwrap().name, "Strona");
        db.integrity_check().unwrap();
        // account deletion removes rows and files; the other user is untouched
        let user_dir = wa.user_dir.clone();
        let rep = UserData::new(&db, &a).delete_account(wa).unwrap();
        assert_eq!(rep["messages"], 1);
        assert!(!user_dir.exists());
        assert_eq!(auth::verify(&db, "aes_x"), Err(DbError::AuthFailed));
        let n: i64 = db.conn().unwrap().query_row("SELECT count(*) FROM messages", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 0);
        assert!(UserData::new(&db, &b).conversations(10, 0).is_ok());
        db.integrity_check().unwrap();
    }
}

#[cfg(test)]
mod ui_tests {
    use super::super::{auth, test_db};
    use super::*;

    #[test]
    fn rename_pin_search_feedback_truncate_and_isolation() {
        let db = test_db("ui");
        auth::register(&db, "ula", None, "haslo-uli-12345").unwrap();
        auth::register(&db, "wit", None, "haslo-wita-12345").unwrap();
        let (_, u) = auth::login(&db, "ula", "haslo-uli-12345", "t").unwrap();
        let (_, w) = auth::login(&db, "wit", "haslo-wita-12345", "t").unwrap();
        let (ud, wd) = (UserData::new(&db, &u), UserData::new(&db, &w));
        let a = ud.create_conversation("Rust", None).unwrap();
        let b = ud.create_conversation("Gotowanie", None).unwrap();
        let m1 = ud.add_message(b, "user", "przepis na pierogi 100%", json!({})).unwrap();
        let m2 = ud.add_message(b, "assistant", "Oto przepis", json!({})).unwrap();
        ud.add_message(b, "user", "a z mięsem?", json!({})).unwrap();
        ud.pin_conversation(a, true).unwrap();
        assert_eq!(ud.conversations(10, 0).unwrap()[0].id, a, "przypięta pierwsza");
        ud.rename_conversation(b, "Pierogi").unwrap();
        assert_eq!(ud.search_conversations("pierogi", 10).unwrap()[0].id, b);
        assert_eq!(ud.search_conversations("100%", 10).unwrap().len(), 1, "% jest dosłowny");
        assert!(ud.search_conversations("_", 10).unwrap().is_empty());
        ud.update_message_metadata(m2, &json!({"feedback": "good"})).unwrap();
        assert_eq!(ud.message(m2).unwrap().metadata["feedback"], "good");
        assert_eq!(ud.truncate_from(m2).unwrap(), 2);
        assert_eq!(ud.messages(b, 10, None).unwrap().len(), 1);
        // the other user can do none of it
        assert_eq!(wd.rename_conversation(b, "x"), Err(DbError::NotFound));
        assert_eq!(wd.pin_conversation(a, false), Err(DbError::NotFound));
        assert!(wd.search_conversations("pierogi", 10).unwrap().is_empty());
        assert_eq!(wd.message(m1).map(|_| ()), Err(DbError::NotFound));
        assert_eq!(wd.update_message_metadata(m1, &json!({"feedback": "bad"})).map(|_| ()), Err(DbError::NotFound));
        assert_eq!(wd.truncate_from(m1), Err(DbError::NotFound));
        assert_eq!(ud.messages(b, 10, None).unwrap().len(), 1);
    }
}
