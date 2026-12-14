//! Authentication: registration, login, sessions (expiring, revocable), API keys.
//!
//! - passwords: Argon2id (RustCrypto `argon2`, default parameters m=19 MiB, t=2, p=1) with a random salt;
//! - session tokens and API keys: 32 random bytes from the OS, shown once, stored only as SHA-256;
//! - [`Session`] cannot be constructed outside this module: the only way to act as a user is to present
//!   a valid token / key (or to be the local OS user of the CLI, see [`cli_session`]).
use super::{now, Db, DbError, DbResult};
use argon2::password_hash::{PasswordHash, PasswordHasher, PasswordVerifier, SaltString};
use argon2::Argon2;
use rusqlite::{params, OptionalExtension};
use sha2::{Digest, Sha256};

pub const SESSION_TTL_S: i64 = 7 * 24 * 3600;
pub const MIN_PASSWORD_LEN: usize = 10;

#[derive(Debug, Clone, PartialEq)]
pub struct Session {
    pub user_id: i64,
    pub username: String,
    pub role: String,
    /// sessions table id (None for API-key access)
    pub session_id: Option<i64>,
    /// empty = full access of the user; otherwise the API key's permissions
    pub permissions: Vec<String>,
    _sealed: (),
}

impl Session {
    pub fn is_admin(&self) -> bool {
        self.role == "admin" || self.role == "owner"
    }

    /// Does this session allow `perm` ("terminal", "memory", "projects", "conversations", …)?
    pub fn allows(&self, perm: &str) -> bool {
        self.permissions.is_empty() || self.permissions.iter().any(|p| p == perm || p == "*")
    }
}

fn random_token(prefix: &str) -> DbResult<String> {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).map_err(|e| DbError::Io(format!("brak losowości systemowej: {e}")))?;
    Ok(format!("{prefix}{}", b.iter().map(|x| format!("{x:02x}")).collect::<String>()))
}

pub fn sha256_hex(s: &str) -> String {
    Sha256::digest(s.as_bytes()).iter().map(|x| format!("{x:02x}")).collect()
}

pub fn hash_password(password: &str) -> DbResult<String> {
    let mut salt = [0u8; 16];
    getrandom::getrandom(&mut salt).map_err(|e| DbError::Io(e.to_string()))?;
    let salt = SaltString::encode_b64(&salt).map_err(|e| DbError::Invalid(e.to_string()))?;
    Argon2::default().hash_password(password.as_bytes(), &salt).map(|h| h.to_string()).map_err(|e| DbError::Invalid(e.to_string()))
}

fn verify_password(password: &str, hash: &str) -> bool {
    PasswordHash::new(hash).is_ok_and(|h| Argon2::default().verify_password(password.as_bytes(), &h).is_ok())
}

pub fn valid_username(u: &str) -> bool {
    (3..=32).contains(&u.len()) && u.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c)) && u.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
}

fn audit(db: &Db, user: Option<i64>, action: &str, resource: &str, status: &str) {
    if let Ok(c) = db.conn() {
        let _ = c.execute("INSERT INTO audit_logs (user_id, action, resource, timestamp, status) VALUES (?1, ?2, ?3, ?4, ?5)",
                          params![user, action, resource, now(), status]);
    }
}

pub fn register(db: &Db, username: &str, email: Option<&str>, password: &str) -> DbResult<i64> {
    if !valid_username(username) {
        return Err(DbError::Invalid("login: 3–32 znaki, litery, cyfry, _ . -".into()));
    }
    if password.chars().count() < MIN_PASSWORD_LEN {
        return Err(DbError::Invalid(format!("hasło musi mieć co najmniej {MIN_PASSWORD_LEN} znaków")));
    }
    if email.is_some_and(|e| !e.contains('@') || e.len() > 254) {
        return Err(DbError::Invalid("adres e-mail".into()));
    }
    let hash = hash_password(password)?;
    let c = db.conn()?;
    let t = now();
    c.execute("INSERT INTO users (username, email, password_hash, role, created_at, updated_at) VALUES (?1, ?2, ?3, 'user', ?4, ?4)",
              params![username, email, hash, t]).map_err(|e| match DbError::from(e) {
        DbError::Conflict(_) => DbError::Conflict("taki login już istnieje".into()),
        other => other,
    })?;
    let id = c.last_insert_rowid();
    audit(db, Some(id), "register", "", "ok");
    Ok(id)
}

fn new_session(db: &Db, user_id: i64, client: &str, ttl: i64) -> DbResult<(String, Session)> {
    let token = random_token("aes_")?;
    let c = db.conn()?;
    let t = now();
    c.execute("INSERT INTO sessions (user_id, token_hash, client, created_at, expires_at) VALUES (?1, ?2, ?3, ?4, ?5)",
              params![user_id, sha256_hex(&token), client, t, t + ttl])?;
    let sid = c.last_insert_rowid();
    let (username, role): (String, String) = c.query_row("SELECT username, role FROM users WHERE id = ?1", [user_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok((token, Session { user_id, username, role, session_id: Some(sid), permissions: vec![], _sealed: () }))
}

/// Password login → (token shown once, session).
pub fn login(db: &Db, username: &str, password: &str, client: &str) -> DbResult<(String, Session)> {
    let c = db.conn()?;
    let row: Option<(i64, Option<String>, String)> = c.query_row(
        "SELECT id, password_hash, status FROM users WHERE username = ?1", [username], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).optional()?;
    // verify against a dummy hash when the user does not exist (similar timing, no user enumeration)
    static DUMMY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let dummy = DUMMY.get_or_init(|| hash_password("aether-dummy-password").unwrap_or_default());
    let ok = match &row {
        Some((_, Some(h), status)) => verify_password(password, h) && status == "active",
        _ => {
            let _ = verify_password(password, dummy);
            false
        }
    };
    if !ok {
        audit(db, row.as_ref().map(|r| r.0), "login", "", "failed");
        return Err(DbError::AuthFailed);
    }
    let uid = row.unwrap().0;
    audit(db, Some(uid), "login", client, "ok");
    new_session(db, uid, client, SESSION_TTL_S)
}

/// Token (session `aes_…` or API key `aek_…`) → session. The only way the API learns who is calling.
pub fn verify(db: &Db, token: &str) -> DbResult<Session> {
    let c = db.conn()?;
    let h = sha256_hex(token.trim());
    if token.starts_with("aek_") {
        let row: Option<(i64, String, String, String)> = c.query_row(
            "SELECT u.id, u.username, u.role, k.permissions FROM api_keys k JOIN users u ON u.id = k.user_id
             WHERE k.key_hash = ?1 AND k.revoked_at IS NULL AND (k.expires_at IS NULL OR k.expires_at > ?2) AND u.status = 'active'",
            params![h, now()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).optional()?;
        let (user_id, username, role, perms) = row.ok_or(DbError::AuthFailed)?;
        let permissions: Vec<String> = serde_json::from_str(&perms).unwrap_or_default();
        // an API key never carries admin rights
        let role = if role == "user" { role } else { "user".into() };
        return Ok(Session { user_id, username, role, session_id: None, permissions, _sealed: () });
    }
    let row: Option<(i64, i64, String, String)> = c.query_row(
        "SELECT s.id, u.id, u.username, u.role FROM sessions s JOIN users u ON u.id = s.user_id
         WHERE s.token_hash = ?1 AND s.revoked_at IS NULL AND s.expires_at > ?2 AND u.status = 'active'",
        params![h, now()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).optional()?;
    let (sid, user_id, username, role) = row.ok_or(DbError::AuthFailed)?;
    Ok(Session { user_id, username, role, session_id: Some(sid), permissions: vec![], _sealed: () })
}

pub fn logout(db: &Db, s: &Session) -> DbResult<()> {
    if let Some(sid) = s.session_id {
        db.conn()?.execute("UPDATE sessions SET revoked_at = ?1 WHERE id = ?2 AND user_id = ?3", params![now(), sid, s.user_id])?;
    }
    audit(db, Some(s.user_id), "logout", "", "ok");
    Ok(())
}

/// Revoke every session of the user (e.g. after a password change).
pub fn revoke_all(db: &Db, s: &Session) -> DbResult<usize> {
    Ok(db.conn()?.execute("UPDATE sessions SET revoked_at = ?1 WHERE user_id = ?2 AND revoked_at IS NULL", params![now(), s.user_id])?)
}

pub fn change_password(db: &Db, s: &Session, old: &str, new: &str) -> DbResult<()> {
    let c = db.conn()?;
    let h: Option<String> = c.query_row("SELECT password_hash FROM users WHERE id = ?1", [s.user_id], |r| r.get(0))?;
    if h.is_some_and(|h| !verify_password(old, &h)) {
        return Err(DbError::AuthFailed);
    }
    if new.chars().count() < MIN_PASSWORD_LEN {
        return Err(DbError::Invalid(format!("hasło musi mieć co najmniej {MIN_PASSWORD_LEN} znaków")));
    }
    c.execute("UPDATE users SET password_hash = ?1, updated_at = ?2 WHERE id = ?3", params![hash_password(new)?, now(), s.user_id])?;
    revoke_all(db, s)?;
    Ok(())
}

/// New API key for the session's user: (plaintext key shown once, key id).
pub fn create_api_key(db: &Db, s: &Session, permissions: &[&str], ttl_s: Option<i64>) -> DbResult<(String, i64)> {
    if s.session_id.is_none() {
        return Err(DbError::Denied("klucz API nie może tworzyć kolejnych kluczy".into()));
    }
    let key = random_token("aek_")?;
    let c = db.conn()?;
    c.execute("INSERT INTO api_keys (user_id, key_hash, key_prefix, permissions, created_at, expires_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
              params![s.user_id, sha256_hex(&key), &key[..10], serde_json::to_string(permissions).unwrap(), now(), ttl_s.map(|t| now() + t)])?;
    let id = c.last_insert_rowid();
    audit(db, Some(s.user_id), "api_key_create", &key[..10], "ok");
    Ok((key, id))
}

pub fn revoke_api_key(db: &Db, s: &Session, key_id: i64) -> DbResult<()> {
    let n = db.conn()?.execute("UPDATE api_keys SET revoked_at = ?1 WHERE id = ?2 AND user_id = ?3 AND revoked_at IS NULL", params![now(), key_id, s.user_id])?;
    if n == 0 {
        return Err(DbError::NotFound);
    }
    Ok(())
}

/// The local terminal user: the OS account running `AIM` *is* the authentication (whoever can run it
/// can read ~/.aether anyway). The account has no password, so it cannot be used over the network API
/// unless a password is set. The first local user becomes the owner (admin rights for this machine).
pub fn cli_session(db: &Db, os_user: &str) -> DbResult<Session> {
    let name: String = os_user.chars().filter(|c| c.is_ascii_alphanumeric() || "_.-".contains(*c)).take(32).collect();
    let name = if valid_username(&name) { name } else { "local".to_string() };
    let c = db.conn()?;
    let existing: Option<i64> = c.query_row("SELECT id FROM users WHERE username = ?1", [&name], |r| r.get(0)).optional()?;
    let uid = match existing {
        Some(id) => id,
        None => {
            let owners: i64 = c.query_row("SELECT count(*) FROM users WHERE role = 'owner'", [], |r| r.get(0))?;
            let t = now();
            c.execute("INSERT INTO users (username, password_hash, role, created_at, updated_at) VALUES (?1, NULL, ?2, ?3, ?3)",
                      params![name, if owners == 0 { "owner" } else { "user" }, t])?;
            c.last_insert_rowid()
        }
    };
    let status: String = c.query_row("SELECT status FROM users WHERE id = ?1", [uid], |r| r.get(0))?;
    if status != "active" {
        return Err(DbError::Denied("konto lokalne jest wyłączone".into()));
    }
    // a short-lived DB session so that terminal sessions etc. have a session id; the token is discarded
    let (_token, s) = new_session(db, uid, "cli", 24 * 3600)?;
    Ok(s)
}

/// Admin: enable/disable an account.
pub fn set_user_status(db: &Db, admin: &Session, user_id: i64, status: &str) -> DbResult<()> {
    if !admin.is_admin() {
        return Err(DbError::Denied("tylko administrator".into()));
    }
    if !["active", "disabled"].contains(&status) {
        return Err(DbError::Invalid(status.into()));
    }
    let n = db.conn()?.execute("UPDATE users SET status = ?1, updated_at = ?2 WHERE id = ?3 AND role != 'owner'", params![status, now(), user_id])?;
    if n == 0 {
        return Err(DbError::NotFound);
    }
    audit(db, Some(admin.user_id), "user_status", &format!("{user_id}:{status}"), "ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_db;
    use super::*;

    #[test]
    fn register_login_verify_logout() {
        let db = test_db("auth");
        let id = register(&db, "ola", Some("ola@example.com"), "bardzo-dlugie-haslo").unwrap();
        let stored: String = db.conn().unwrap().query_row("SELECT password_hash FROM users WHERE id = ?1", [id], |r| r.get(0)).unwrap();
        assert!(stored.starts_with("$argon2id$") && !stored.contains("bardzo"), "hasło tylko jako hash Argon2id");
        assert_eq!(register(&db, "ola", None, "inne-dlugie-haslo"), Err(DbError::Conflict("taki login już istnieje".into())));
        assert!(matches!(register(&db, "x", None, "bardzo-dlugie-haslo"), Err(DbError::Invalid(_))));
        assert!(matches!(register(&db, "janek", None, "krotkie"), Err(DbError::Invalid(_))));
        assert_eq!(login(&db, "ola", "zle-haslo-123", "test"), Err(DbError::AuthFailed));
        assert_eq!(login(&db, "nieistnieje", "bardzo-dlugie-haslo", "test"), Err(DbError::AuthFailed));
        let (token, s) = login(&db, "ola", "bardzo-dlugie-haslo", "test").unwrap();
        let in_db: i64 = db.conn().unwrap().query_row("SELECT count(*) FROM sessions WHERE token_hash = ?1", [&token], |r| r.get(0)).unwrap();
        assert_eq!(in_db, 0, "token nie jest zapisany jawnie");
        assert_eq!(verify(&db, &token).unwrap().user_id, s.user_id);
        logout(&db, &s).unwrap();
        assert_eq!(verify(&db, &token), Err(DbError::AuthFailed));
        assert_eq!(verify(&db, "aes_falszywy"), Err(DbError::AuthFailed));
    }

    #[test]
    fn sessions_expire_and_api_keys_are_scoped() {
        let db = test_db("auth2");
        register(&db, "basia", None, "bardzo-dlugie-haslo").unwrap();
        let (token, s) = login(&db, "basia", "bardzo-dlugie-haslo", "t").unwrap();
        db.conn().unwrap().execute("UPDATE sessions SET expires_at = 1 WHERE id = ?1", [s.session_id]).unwrap();
        assert_eq!(verify(&db, &token), Err(DbError::AuthFailed), "wygasła sesja");
        let (_, s) = login(&db, "basia", "bardzo-dlugie-haslo", "t").unwrap();
        let (key, kid) = create_api_key(&db, &s, &["conversations"], None).unwrap();
        let ks = verify(&db, &key).unwrap();
        assert!(ks.allows("conversations") && !ks.allows("terminal"));
        assert!(create_api_key(&db, &ks, &["*"], None).is_err(), "klucz nie tworzy kluczy");
        revoke_api_key(&db, &s, kid).unwrap();
        assert_eq!(verify(&db, &key), Err(DbError::AuthFailed));
        change_password(&db, &s, "bardzo-dlugie-haslo", "nowe-dlugie-haslo").unwrap();
        assert!(login(&db, "basia", "bardzo-dlugie-haslo", "t").is_err());
        assert!(login(&db, "basia", "nowe-dlugie-haslo", "t").is_ok());
    }

    #[test]
    fn cli_user_is_owner_without_password() {
        let db = test_db("cli");
        let s = cli_session(&db, "ola").unwrap();
        assert_eq!(s.role, "owner");
        assert_eq!(cli_session(&db, "ola").unwrap().user_id, s.user_id);
        assert_eq!(login(&db, "ola", "", "t"), Err(DbError::AuthFailed), "konto lokalne bez hasła nie loguje się przez API");
    }
}
