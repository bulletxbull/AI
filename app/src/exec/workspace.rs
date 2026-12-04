//! Workspace Manager: one private file tree per user, every path checked against escapes.
//!
//! Layout (under `~/.aether/users/<user_id>/`):
//!   workspace/{projects,temporary,tests}  databases/  memory/  logs/
//!
//! Every path the AI or the user names is *relative to the workspace*. Absolute paths, `..` that leaves
//! the workspace and symlinks pointing outside it are refused. Deleting many files needs confirmation.
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Deleting more files than this in one operation requires explicit confirmation.
pub const CONFIRM_DELETE_OVER: usize = 20;
/// Largest file read back into memory/context.
pub const MAX_READ_BYTES: u64 = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum WsError {
    /// path leaves the workspace (absolute, `..`, symlink outside)
    Escape(String),
    InvalidName(String),
    NotFound(String),
    TooLarge { path: String, bytes: u64 },
    /// workspace quota would be exceeded
    Quota { used: u64, limit: u64 },
    /// destructive operation over the threshold: repeat with confirmation
    NeedsConfirmation { files: usize },
    /// `edit`: the text to replace occurs `n` times (must be exactly once)
    NotUnique(usize),
    Io(String),
}

impl fmt::Display for WsError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            WsError::Escape(p) => write!(f, "ścieżka „{p}” wychodzi poza workspace — odmowa"),
            WsError::InvalidName(p) => write!(f, "niedozwolona nazwa „{p}”"),
            WsError::NotFound(p) => write!(f, "nie ma „{p}”"),
            WsError::TooLarge { path, bytes } => write!(f, "„{path}” jest za duży ({bytes} B)"),
            WsError::Quota { used, limit } => write!(f, "przekroczony limit workspace ({used} / {limit} B)"),
            WsError::NeedsConfirmation { files } => write!(f, "usunięcie {files} plików wymaga potwierdzenia"),
            WsError::NotUnique(0) => write!(f, "tekstu do zamiany nie ma w pliku"),
            WsError::NotUnique(n) => write!(f, "tekst do zamiany występuje {n} razy (musi dokładnie raz)"),
            WsError::Io(e) => write!(f, "błąd pliku: {e}"),
        }
    }
}

impl From<std::io::Error> for WsError {
    fn from(e: std::io::Error) -> Self {
        WsError::Io(e.to_string())
    }
}

pub type WsResult<T> = Result<T, WsError>;

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub name: String,
    pub is_dir: bool,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Workspace {
    /// ~/.aether/users/<id>
    pub user_dir: PathBuf,
    /// ~/.aether/users/<id>/workspace (canonical)
    root: PathBuf,
    pub quota_bytes: u64,
}

/// User and project ids become directory names: only a safe alphabet.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        && !id.starts_with('-')
}

/// Lexical normalisation of a relative path; None when it is absolute or climbs above the start.
pub fn normalize_relative(rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::Normal(s) => out.push(s),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

impl Workspace {
    pub fn open(users_base: &Path, user_id: &str, quota_bytes: u64) -> WsResult<Workspace> {
        if !valid_id(user_id) {
            return Err(WsError::InvalidName(user_id.into()));
        }
        let user_dir = users_base.join(user_id);
        for d in ["workspace/projects", "workspace/temporary", "workspace/tests", "databases", "memory", "logs"] {
            fs::create_dir_all(user_dir.join(d))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&user_dir, fs::Permissions::from_mode(0o700));
        }
        let root = fs::canonicalize(user_dir.join("workspace"))?;
        Ok(Workspace { user_dir, root, quota_bytes })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Directory of a project (created on demand).
    pub fn project_dir(&self, project_id: &str) -> WsResult<PathBuf> {
        if !valid_id(project_id) {
            return Err(WsError::InvalidName(project_id.into()));
        }
        let d = self.root.join("projects").join(project_id);
        fs::create_dir_all(&d)?;
        Ok(d)
    }

    /// Resolve a workspace-relative path to an absolute one *inside* the workspace.
    /// Checks lexical escapes and, for the existing part of the path, symlink escapes.
    pub fn resolve(&self, rel: &str) -> WsResult<PathBuf> {
        let rel = rel.trim();
        if rel.contains('\0') {
            return Err(WsError::InvalidName(rel.into()));
        }
        let norm = normalize_relative(rel).ok_or_else(|| WsError::Escape(rel.into()))?;
        let full = self.root.join(&norm);
        // deepest existing ancestor must canonicalise inside the root (catches symlinks)
        let mut probe = full.clone();
        loop {
            if fs::symlink_metadata(&probe).is_ok() {
                let canon = fs::canonicalize(&probe).map_err(|_| WsError::Escape(rel.into()))?;
                if !canon.starts_with(&self.root) {
                    return Err(WsError::Escape(rel.into()));
                }
                break;
            }
            if !probe.pop() || !probe.starts_with(&self.root) {
                break;
            }
        }
        Ok(full)
    }

    /// Path relative to the workspace root, for display.
    pub fn display(&self, abs: &Path) -> String {
        abs.strip_prefix(&self.root).map(|p| p.display().to_string()).unwrap_or_else(|_| "?".into())
    }

    pub fn usage_bytes(&self) -> u64 {
        dir_size(&self.root)
    }

    fn check_quota(&self, adding: u64) -> WsResult<()> {
        let used = self.usage_bytes();
        if used + adding > self.quota_bytes {
            return Err(WsError::Quota { used: used + adding, limit: self.quota_bytes });
        }
        Ok(())
    }

    pub fn write(&self, rel: &str, content: &str) -> WsResult<PathBuf> {
        let p = self.resolve(rel)?;
        if p == self.root {
            return Err(WsError::InvalidName(rel.into()));
        }
        let old = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        self.check_quota((content.len() as u64).saturating_sub(old))?;
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&p, content)?;
        Ok(p)
    }

    pub fn read(&self, rel: &str) -> WsResult<String> {
        let p = self.resolve(rel)?;
        let m = fs::metadata(&p).map_err(|_| WsError::NotFound(rel.into()))?;
        if m.is_dir() {
            return Err(WsError::InvalidName(format!("{rel} (katalog)")));
        }
        if m.len() > MAX_READ_BYTES {
            return Err(WsError::TooLarge { path: rel.into(), bytes: m.len() });
        }
        Ok(String::from_utf8_lossy(&fs::read(&p)?).into_owned())
    }

    /// Replace `old` with `new`; `old` must occur exactly once.
    pub fn edit(&self, rel: &str, old: &str, new: &str) -> WsResult<()> {
        let text = self.read(rel)?;
        let n = if old.is_empty() { 0 } else { text.matches(old).count() };
        if n != 1 {
            return Err(WsError::NotUnique(n));
        }
        self.write(rel, &text.replacen(old, new, 1))?;
        Ok(())
    }

    pub fn mkdir(&self, rel: &str) -> WsResult<PathBuf> {
        let p = self.resolve(rel)?;
        fs::create_dir_all(&p)?;
        Ok(p)
    }

    pub fn list(&self, rel: &str) -> WsResult<Vec<Entry>> {
        let p = self.resolve(rel)?;
        let rd = fs::read_dir(&p).map_err(|_| WsError::NotFound(rel.into()))?;
        let mut v: Vec<Entry> = rd.filter_map(Result::ok).map(|e| {
            let m = e.metadata().ok();
            Entry {
                name: e.file_name().to_string_lossy().into_owned(),
                is_dir: m.as_ref().is_some_and(|m| m.is_dir()),
                bytes: m.map(|m| m.len()).unwrap_or(0),
            }
        }).collect();
        v.sort_by(|a, b| (!a.is_dir, &a.name).cmp(&(!b.is_dir, &b.name)));
        Ok(v)
    }

    pub fn rename(&self, from: &str, to: &str) -> WsResult<()> {
        let (a, b) = (self.resolve(from)?, self.resolve(to)?);
        if !a.exists() {
            return Err(WsError::NotFound(from.into()));
        }
        if let Some(parent) = b.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::rename(a, b)?;
        Ok(())
    }

    pub fn copy(&self, from: &str, to: &str) -> WsResult<()> {
        let (a, b) = (self.resolve(from)?, self.resolve(to)?);
        if !a.is_file() {
            return Err(WsError::NotFound(from.into()));
        }
        self.check_quota(fs::metadata(&a)?.len())?;
        if let Some(parent) = b.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(a, b)?;
        Ok(())
    }

    /// Delete a file or directory. Over `CONFIRM_DELETE_OVER` files needs `confirmed`.
    /// Returns the number of files removed.
    pub fn remove(&self, rel: &str, confirmed: bool) -> WsResult<usize> {
        let p = self.resolve(rel)?;
        if p == self.root || normalize_relative(rel).is_some_and(|n| n.components().count() == 1 && ["projects", "temporary", "tests"].contains(&rel.trim_matches('/'))) {
            return Err(WsError::InvalidName(format!("{rel} (katalog systemowy workspace)")));
        }
        let m = fs::symlink_metadata(&p).map_err(|_| WsError::NotFound(rel.into()))?;
        if m.is_dir() {
            let n = count_files(&p);
            if n > CONFIRM_DELETE_OVER && !confirmed {
                return Err(WsError::NeedsConfirmation { files: n });
            }
            fs::remove_dir_all(&p)?;
            Ok(n)
        } else {
            fs::remove_file(&p)?;
            Ok(1)
        }
    }

    /// Text search: (relative path, line number, line) for lines containing `needle`.
    pub fn search(&self, rel: &str, needle: &str, limit: usize) -> WsResult<Vec<(String, usize, String)>> {
        let start = self.resolve(rel)?;
        let mut out = vec![];
        let mut stack = vec![start];
        while let Some(d) = stack.pop() {
            if out.len() >= limit {
                break;
            }
            let Ok(md) = fs::symlink_metadata(&d) else { continue };
            if md.is_dir() {
                if let Ok(rd) = fs::read_dir(&d) {
                    let mut kids: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
                    kids.sort();
                    kids.reverse();
                    stack.extend(kids);
                }
            } else if md.is_file() && md.len() <= MAX_READ_BYTES {
                let Ok(bytes) = fs::read(&d) else { continue };
                if bytes.contains(&0) {
                    continue; // binary
                }
                for (i, line) in String::from_utf8_lossy(&bytes).lines().enumerate() {
                    if line.contains(needle) {
                        out.push((self.display(&d), i + 1, line.chars().take(200).collect()));
                        if out.len() >= limit {
                            break;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fresh scratch directory for one task under `temporary/`.
    pub fn scratch(&self, name: &str) -> WsResult<PathBuf> {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_micros()).unwrap_or(0);
        let safe: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').take(32).collect();
        let d = self.root.join("temporary").join(format!("{safe}-{stamp}"));
        fs::create_dir_all(&d)?;
        Ok(d)
    }

    /// Remove the user's whole tree (account deletion). Returns files removed.
    pub fn destroy(self) -> WsResult<usize> {
        let n = count_files(&self.user_dir);
        fs::remove_dir_all(&self.user_dir)?;
        Ok(n)
    }
}

pub fn dir_size(p: &Path) -> u64 {
    let Ok(md) = fs::symlink_metadata(p) else { return 0 };
    if md.is_file() {
        return md.len();
    }
    if !md.is_dir() {
        return 0;
    }
    fs::read_dir(p).map(|rd| rd.filter_map(Result::ok).map(|e| dir_size(&e.path())).sum()).unwrap_or(0)
}

pub fn count_files(p: &Path) -> usize {
    let Ok(md) = fs::symlink_metadata(p) else { return 0 };
    if !md.is_dir() {
        return 1;
    }
    fs::read_dir(p).map(|rd| rd.filter_map(Result::ok).map(|e| count_files(&e.path())).sum()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(tag: &str) -> Workspace {
        let base = std::env::temp_dir().join(format!("aether-ws-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        Workspace::open(&base, "user_001", 10 * 1024 * 1024).unwrap()
    }

    #[test]
    fn create_read_edit_list() {
        let w = ws("crud");
        w.write("projects/demo/main.rs", "fn main() { println!(\"a\"); }\n").unwrap();
        assert!(w.read("projects/demo/main.rs").unwrap().contains("println"));
        w.edit("projects/demo/main.rs", "\"a\"", "\"b\"").unwrap();
        assert!(w.read("projects/demo/main.rs").unwrap().contains("\"b\""));
        assert_eq!(w.edit("projects/demo/main.rs", "zzz", "y"), Err(WsError::NotUnique(0)));
        let l = w.list("projects/demo").unwrap();
        assert_eq!(l[0].name, "main.rs");
        assert_eq!(w.search("projects", "println", 10).unwrap()[0].1, 1);
        w.copy("projects/demo/main.rs", "tests/copy.rs").unwrap();
        w.rename("tests/copy.rs", "tests/moved.rs").unwrap();
        assert!(w.read("tests/moved.rs").is_ok());
        let _ = fs::remove_dir_all(w.user_dir.parent().unwrap());
    }

    #[test]
    fn escapes_are_refused() {
        let w = ws("escape");
        for bad in ["/etc/passwd", "../../etc/passwd", "projects/../../x", "../user_002/workspace/a"] {
            assert!(matches!(w.resolve(bad), Err(WsError::Escape(_))), "{bad}");
        }
        // a symlink inside the workspace pointing outside must not be followed
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", w.root().join("temporary/etc")).unwrap();
            assert!(matches!(w.read("temporary/etc/hostname"), Err(WsError::Escape(_))));
            assert!(matches!(w.write("temporary/etc/x", "a"), Err(WsError::Escape(_))));
        }
        assert!(Workspace::open(w.user_dir.parent().unwrap(), "../evil", 1).is_err());
        let _ = fs::remove_dir_all(w.user_dir.parent().unwrap());
    }

    #[test]
    fn bulk_delete_needs_confirmation_and_quota_holds() {
        let w = ws("del");
        for i in 0..25 {
            w.write(&format!("temporary/many/f{i}.txt"), "x").unwrap();
        }
        assert_eq!(w.remove("temporary/many", false), Err(WsError::NeedsConfirmation { files: 25 }));
        assert_eq!(w.remove("temporary/many", true), Ok(25));
        assert!(w.remove("projects", true).is_err());
        let small = Workspace { quota_bytes: 100, ..w.clone() };
        assert!(matches!(small.write("temporary/big.txt", &"x".repeat(500)), Err(WsError::Quota { .. })));
        let _ = fs::remove_dir_all(w.user_dir.parent().unwrap());
    }
}
