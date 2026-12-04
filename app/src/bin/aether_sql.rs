//! aether_sql — SQL runtime used inside the sandbox (the machine may have no sqlite3 CLI).
//!
//!   aether_sql plik.sql [baza.sqlite]
//!
//! Executes the statements of the file against an in-memory database (or the given file inside the
//! sandbox's /work) and prints every result set as `col | col` rows. Errors go to stderr with the
//! statement number; the exit code is 1 on error.
use rusqlite::types::ValueRef;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(file) = args.first() else {
        eprintln!("użycie: aether_sql plik.sql [baza.sqlite]");
        std::process::exit(2);
    };
    let sql = match std::fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{file}: {e}");
            std::process::exit(2);
        }
    };
    let conn = match args.get(1) {
        Some(db) => rusqlite::Connection::open(db),
        None => rusqlite::Connection::open_in_memory(),
    }
    .expect("otwarcie bazy");
    let mut rest = sql.as_str();
    let mut n = 0;
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            break;
        }
        // split at the end of one complete statement
        let mut end = None;
        for (i, ch) in trimmed.char_indices() {
            if ch == ';' && is_complete(&trimmed[..=i]) {
                end = Some(i + 1);
                break;
            }
        }
        let (stmt_sql, next) = match end {
            Some(e) => (&trimmed[..e], &trimmed[e..]),
            None => (trimmed, ""),
        };
        rest = next;
        n += 1;
        let mut stmt = match conn.prepare(stmt_sql) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("błąd w instrukcji {n}: {e}\n  {}", stmt_sql.trim());
                std::process::exit(1);
            }
        };
        let cols: Vec<String> = stmt.column_names().map(|s| s.to_string()).collect();
        let mut rows = match stmt.query([]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("błąd w instrukcji {n}: {e}");
                std::process::exit(1);
            }
        };
        if !cols.is_empty() {
            println!("{}", cols.join(" | "));
        }
        loop {
            match rows.next() {
                Ok(Some(row)) => {
                    let vals: Vec<String> = (0..cols.len()).map(|i| match row.get_ref(i) {
                        Ok(ValueRef::Null) => "NULL".into(),
                        Ok(ValueRef::Integer(v)) => v.to_string(),
                        Ok(ValueRef::Real(v)) => v.to_string(),
                        Ok(ValueRef::Text(t)) => String::from_utf8_lossy(t).into_owned(),
                        Ok(ValueRef::Blob(b)) => format!("<blob {} B>", b.len()),
                        Err(_) => "?".into(),
                    }).collect();
                    println!("{}", vals.join(" | "));
                }
                Ok(None) => break,
                Err(e) => {
                    eprintln!("błąd w instrukcji {n}: {e}");
                    std::process::exit(1);
                }
            }
        }
    }
}

/// SQLite's own completeness check (handles semicolons inside strings, triggers, comments).
fn is_complete(s: &str) -> bool {
    let c = std::ffi::CString::new(s).unwrap_or_default();
    unsafe { rusqlite::ffi::sqlite3_complete(c.as_ptr()) != 0 }
}
