//! AETHER Personal Database: users, sessions, per-user data, migrations, backup and recovery.
//!
//! Isolation model: every table with user data carries `user_id`; all access goes through
//! [`store::UserData`], which can only be built from an authenticated [`auth::Session`] — a type that
//! code outside `auth` cannot construct. Every query is parameterised and scoped to the session's user.
//! Storage: SQLite (WAL, foreign keys, one connection per operation — no global lock). The SQL used by
//! the store is portable; a PostgreSQL backend would implement the same [`Db`] surface (not implemented).
pub mod auth;
pub mod store;

use rusqlite::Connection;
use std::fmt;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum DbError {
    /// unknown id — also returned for other users' ids, so existence is not revealed
    NotFound,
    Denied(String),
    Invalid(String),
    Conflict(String),
    AuthFailed,
    Sql(String),
    Io(String),
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            DbError::NotFound => write!(f, "nie znaleziono"),
            DbError::Denied(w) => write!(f, "brak uprawnień: {w}"),
            DbError::Invalid(w) => write!(f, "niepoprawne dane: {w}"),
            DbError::Conflict(w) => write!(f, "konflikt: {w}"),
            DbError::AuthFailed => write!(f, "nieprawidłowy login, hasło albo sesja"),
            DbError::Sql(e) => write!(f, "błąd bazy danych: {e}"),
            DbError::Io(e) => write!(f, "błąd pliku: {e}"),
        }
    }
}

impl From<rusqlite::Error> for DbError {
    fn from(e: rusqlite::Error) -> Self {
        match e {
            rusqlite::Error::QueryReturnedNoRows => DbError::NotFound,
            rusqlite::Error::SqliteFailure(f, msg) if f.code == rusqlite::ErrorCode::ConstraintViolation => {
                DbError::Conflict(msg.unwrap_or_else(|| "naruszenie ograniczenia".into()))
            }
            other => DbError::Sql(other.to_string()),
        }
    }
}

impl From<std::io::Error> for DbError {
    fn from(e: std::io::Error) -> Self {
        DbError::Io(e.to_string())
    }
}

pub type DbResult<T> = Result<T, DbError>;

pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Ordered migrations; applied once each, recorded in `schema_migrations`.
const MIGRATIONS: &[(&str, &str)] = &[
    ("001_core", r#"
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE CHECK (length(username) BETWEEN 3 AND 32),
    email TEXT,
    password_hash TEXT,              -- NULL: account usable only through the local CLI session
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin', 'owner')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'disabled', 'deleted'))
);
CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL UNIQUE,
    client TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    revoked_at INTEGER
);
CREATE INDEX idx_sessions_user ON sessions(user_id);
CREATE TABLE conversations (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    title TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX idx_conversations_user ON conversations(user_id, updated_at);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX idx_messages_conversation ON messages(conversation_id, id);
CREATE TABLE user_memory (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    memory_type TEXT NOT NULL CHECK (memory_type IN ('long_term', 'project', 'preference', 'technical', 'task')),
    kind TEXT NOT NULL CHECK (kind IN ('fact', 'preference', 'hypothesis', 'unconfirmed')),
    category TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5 CHECK (importance BETWEEN 0 AND 1),
    confidence REAL NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
    source TEXT NOT NULL,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    superseded_by INTEGER REFERENCES user_memory(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX idx_memory_user ON user_memory(user_id, memory_type, category);
CREATE TABLE user_preferences (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    preference_key TEXT NOT NULL,
    preference_value TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE (user_id, preference_key)
);
CREATE TABLE projects (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 80),
    description TEXT NOT NULL DEFAULT '',
    workspace_path TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE (user_id, name)
);
CREATE INDEX idx_projects_user ON projects(user_id, status);
CREATE TABLE terminal_sessions (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    created_at INTEGER NOT NULL,
    ended_at INTEGER,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed'))
);
CREATE INDEX idx_term_sessions_user ON terminal_sessions(user_id);
CREATE TABLE terminal_commands (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES terminal_sessions(id) ON DELETE CASCADE,
    command TEXT NOT NULL,
    exit_code INTEGER,
    execution_time INTEGER,
    created_at INTEGER NOT NULL
);
CREATE INDEX idx_term_commands_session ON terminal_commands(session_id, id);
CREATE TABLE terminal_results (
    id INTEGER PRIMARY KEY,
    command_id INTEGER NOT NULL UNIQUE REFERENCES terminal_commands(id) ON DELETE CASCADE,
    stdout TEXT NOT NULL DEFAULT '',
    stderr TEXT NOT NULL DEFAULT '',
    result_status TEXT NOT NULL
);
CREATE TABLE user_files (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE (project_id, file_path)
);
CREATE INDEX idx_files_user ON user_files(user_id, project_id);
CREATE TABLE user_knowledge (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    category TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.5,
    created_at INTEGER NOT NULL
);
CREATE INDEX idx_knowledge_user ON user_knowledge(user_id, category);
CREATE TABLE api_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    key_hash TEXT NOT NULL UNIQUE,
    key_prefix TEXT NOT NULL,
    permissions TEXT NOT NULL DEFAULT '[]',
    created_at INTEGER NOT NULL,
    expires_at INTEGER,
    revoked_at INTEGER
);
CREATE INDEX idx_api_keys_user ON api_keys(user_id);
CREATE TABLE audit_logs (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    resource TEXT NOT NULL DEFAULT '',
    timestamp INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE INDEX idx_audit_user ON audit_logs(user_id, timestamp);
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned' CHECK (status IN ('planned', 'running', 'paused', 'done', 'failed', 'cancelled')),
    plan TEXT NOT NULL DEFAULT '{}',
    checkpoint TEXT NOT NULL DEFAULT '{}',
    needs_confirmation INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX idx_tasks_user ON tasks(user_id, status, updated_at);
CREATE TABLE resource_limits (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    limits TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
"#),
    ("002_ui", r#"
ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0;
CREATE INDEX idx_conversations_pinned ON conversations(user_id, pinned, updated_at);
"#),
];

#[derive(Debug, Clone)]
pub struct Db {
    path: PathBuf,
}

impl Db {
    /// Open (creating and migrating if needed). The file is created with owner-only permissions.
    pub fn open(path: &Path) -> DbResult<Db> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let db = Db { path: path.to_path_buf() };
        let mut c = db.conn()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        }
        db.migrate(&mut c)?;
        Ok(db)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A fresh connection (cheap for SQLite; WAL allows concurrent readers and one writer).
    pub fn conn(&self) -> DbResult<Connection> {
        let c = Connection::open(&self.path)?;
        c.busy_timeout(std::time::Duration::from_secs(5))?;
        c.execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA secure_delete = ON;")?;
        Ok(c)
    }

    fn migrate(&self, c: &mut Connection) -> DbResult<()> {
        c.execute_batch("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at INTEGER NOT NULL)")?;
        for (name, sql) in MIGRATIONS {
            let done: bool = c.query_row("SELECT count(*) FROM schema_migrations WHERE name = ?1", [name], |r| r.get::<_, i64>(0))? > 0;
            if done {
                continue;
            }
            let tx = c.transaction()?;
            tx.execute_batch(sql)?;
            tx.execute("INSERT INTO schema_migrations (name, applied_at) VALUES (?1, ?2)", rusqlite::params![name, now()])?;
            tx.commit()?;
        }
        Ok(())
    }

    pub fn migrations_applied(&self) -> DbResult<Vec<String>> {
        let c = self.conn()?;
        let mut st = c.prepare("SELECT name FROM schema_migrations ORDER BY name")?;
        let v = st.query_map([], |r| r.get(0))?.collect::<Result<Vec<String>, _>>()?;
        Ok(v)
    }

    /// Consistent online backup (SQLite backup API) to `dest`.
    pub fn backup(&self, dest: &Path) -> DbResult<()> {
        let src = self.conn()?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut dst = Connection::open(dest)?;
        rusqlite::backup::Backup::new(&src, &mut dst)?.run_to_completion(256, std::time::Duration::from_millis(0), None)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    /// Replace the database content with a backup (after checking the backup's integrity).
    pub fn restore(&self, src: &Path) -> DbResult<()> {
        let from = Connection::open(src)?;
        let ok: String = from.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if ok != "ok" {
            return Err(DbError::Invalid(format!("kopia uszkodzona: {ok}")));
        }
        let mut to = self.conn()?;
        rusqlite::backup::Backup::new(&from, &mut to)?.run_to_completion(256, std::time::Duration::from_millis(0), None)?;
        Ok(())
    }

    /// `PRAGMA integrity_check` + `foreign_key_check`: Ok(()) or the problems found.
    pub fn integrity_check(&self) -> DbResult<()> {
        let c = self.conn()?;
        let ok: String = c.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if ok != "ok" {
            return Err(DbError::Invalid(ok));
        }
        let fk: i64 = c.query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |r| r.get(0))?;
        if fk > 0 {
            return Err(DbError::Invalid(format!("{fk} naruszeń kluczy obcych")));
        }
        Ok(())
    }
}

/// Mask secrets before anything is written to logs or terminal history.
pub fn redact_secrets(s: &str) -> String {
    use std::sync::OnceLock;
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(
        r#"(?i)(aek_[A-Za-z0-9]{8,}|aes_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|((?:password|passwd|hasło|haslo|secret|token|api[_-]?key)\s*[=:]\s*)("[^"]*"|'[^']*'|\S+))"#).unwrap());
    re.replace_all(s, |c: &regex::Captures| match c.get(2) {
        Some(prefix) => format!("{}[UKRYTO]", prefix.as_str()),
        None => "[UKRYTO]".to_string(),
    }).into_owned()
}

#[cfg(test)]
pub(crate) fn test_db(tag: &str) -> Db {
    let p = std::env::temp_dir().join(format!("aether-db-{tag}-{}.sqlite3", std::process::id()));
    for ext in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{ext}", p.display()));
    }
    Db::open(&p).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_are_idempotent_and_integrity_holds() {
        let db = test_db("mig");
        assert_eq!(db.migrations_applied().unwrap(), vec!["001_core", "002_ui"]);
        let again = Db::open(db.path()).unwrap();
        assert_eq!(again.migrations_applied().unwrap().len(), 2);
        db.integrity_check().unwrap();
    }

    #[test]
    fn secrets_are_redacted() {
        let s = redact_secrets("export GITHUB=ghp_abcdefghijklmnopqrstuvwxyz123 && curl -H token=abc123 --password: \"tajne\" aek_ABCDEFGH12345678");
        assert!(!s.contains("ghp_abc") && !s.contains("abc123") && !s.contains("tajne") && !s.contains("aek_ABCD"), "{s}");
        assert_eq!(redact_secrets("ls -la"), "ls -la");
    }
}
