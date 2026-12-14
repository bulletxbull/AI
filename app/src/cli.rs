//! Terminal-side commands of AIM that use the Execution Environment and the Personal Database:
//! /terminal, /projekt, /zadania, /eksport, /kopia. They return text; `aim` only prints it.
use crate::assistant::Assistant;
use crate::exec::terminal::Terminal;
use crate::exec::workspace::Workspace;
use crate::exec::ExecEnv;
use crate::memory::MemoryDb;
use std::path::Path;

pub struct Workbench {
    pub terminal: Terminal,
    /// terminal_sessions row for the command history
    pub term_session: Option<i64>,
}

/// Workspace + sandbox + toolchains for the local user.
pub fn setup_exec(home: &Path, m: &MemoryDb) -> Result<ExecEnv, String> {
    let quota = m.data().quotas().map_err(|e| e.to_string())?;
    let ws = Workspace::open(&home.join("users"), &format!("u{}", m.session.user_id), quota.max_workspace_mb * 1024 * 1024).map_err(|e| e.to_string())?;
    Ok(ExecEnv::new(ws))
}

pub fn workbench(env: &ExecEnv, m: Option<&MemoryDb>) -> Workbench {
    let mut terminal = Terminal::new(env.workspace.clone(), env.sandbox.clone(), env.toolchains.clone());
    if let Some(m) = m {
        if let Ok(q) = m.data().quotas() {
            terminal.limits = q.run_limits();
        }
        if let Ok(Some(p)) = m.data().active_project() {
            terminal.cwd = p.workspace_path;
        }
    }
    Workbench { terminal, term_session: None }
}

/// `/terminal <polecenie>` — runs it for real and records it in the user's terminal history.
pub fn terminal_cmd(a: &Assistant, wb: &mut Workbench, arg: &str) -> String {
    // one-line form of `write`: "/terminal write plik.py linia1\nlinia2"
    let line = match arg.strip_prefix("write ") {
        Some(rest) => {
            let (file, content) = rest.trim().split_once(char::is_whitespace).unwrap_or((rest.trim(), ""));
            format!("write {file}\n{}\n", content.replace("\\n", "\n").replace("\\t", "\t"))
        }
        None => arg.to_string(),
    };
    let out = wb.terminal.exec(&line);
    if let Some(m) = &a.memory {
        if wb.term_session.is_none() {
            wb.term_session = m.data().open_terminal_session(m.project.get()).ok();
        }
        if let Some(sid) = wb.term_session {
            let (stdout, stderr, code, time, status) = match &out.exec {
                Some(e) => (e.stdout.as_str(), e.stderr.as_str(), e.exit_code, Some(e.time_ms as i64), e.status.name()),
                None => (out.text.as_str(), "", None, None, if out.ok { "ok" } else { "error" }),
            };
            let _ = m.data().log_command(sid, arg.lines().next().unwrap_or(""), code, time, stdout, stderr, status);
        }
    }
    out.text
}

/// `/projekt` — lista · nowy <nazwa> [— opis] · <nazwa|id> (przełącz) · archiwizuj <id> · usun <id> --tak · pliki
pub fn project_cmd(a: &mut Assistant, wb: &mut Workbench, arg: &str) -> String {
    let (Some(m), Some(env)) = (&a.memory, &a.exec) else { return "baza osobista lub workspace niedostępne".into() };
    let d = m.data();
    let (sub, rest) = arg.split_once(char::is_whitespace).map(|(s, r)| (s, r.trim())).unwrap_or((arg, ""));
    let list = |ps: &[crate::userdb::store::Project], active: Option<i64>| -> String {
        if ps.is_empty() {
            return "brak projektów — utwórz: /projekt nowy <nazwa>".into();
        }
        ps.iter().map(|p| format!("{} [{}] {}{}{}", if Some(p.id) == active { "▶" } else { " " }, p.id, p.name,
                                  if p.description.is_empty() { String::new() } else { format!(" — {}", p.description) },
                                  if p.status == "archived" { " (archiwum)" } else { "" })).collect::<Vec<_>>().join("\n")
    };
    match sub {
        "" | "lista" | "list" => list(&d.projects(true).unwrap_or_default(), m.project.get()),
        "nowy" | "new" => {
            let (name, desc) = rest.split_once(" — ").or_else(|| rest.split_once(" - ")).unwrap_or((rest, ""));
            match d.create_project(&env.workspace, name, desc) {
                Ok(p) => {
                    let _ = d.set_active_project(p.id);
                    m.project.set(Some(p.id));
                    m.new_conversation();
                    wb.terminal.cwd = p.workspace_path.clone();
                    format!("utworzono projekt [{}] {} — aktywny; terminal w workspace/{}", p.id, p.name, p.workspace_path)
                }
                Err(e) => e.to_string(),
            }
        }
        "archiwizuj" | "archive" => match rest.parse::<i64>().map_err(|_| "podaj id projektu".to_string()).and_then(|id| d.set_project_status(id, "archived").map_err(|e| e.to_string())) {
            Ok(()) => "zarchiwizowano".into(),
            Err(e) => e,
        },
        "usun" | "usuń" | "delete" => {
            let confirmed = rest.contains("--tak");
            let Ok(id) = rest.split_whitespace().next().unwrap_or("").parse::<i64>() else { return "podaj id projektu".into() };
            let Ok(p) = d.project(id) else { return "nie ma takiego projektu".into() };
            if !confirmed {
                return format!("usunięcie projektu „{}” skasuje jego pliki i pamięć projektu. Potwierdź: /projekt usun {id} --tak", p.name);
            }
            match d.delete_project(&env.workspace, id) {
                Ok(n) => {
                    if m.project.get() == Some(id) {
                        m.project.set(None);
                        wb.terminal.cwd.clear();
                    }
                    format!("usunięto projekt „{}” ({n} plików)", p.name)
                }
                Err(e) => e.to_string(),
            }
        }
        "pliki" | "files" => match m.project.get() {
            Some(pid) => match d.sync_project_files(&env.workspace, pid) {
                Ok(f) if f.is_empty() => "(projekt nie ma plików)".into(),
                Ok(f) => f.iter().map(|x| format!("{}  {} B  {}", x.file_path, x.file_size, &x.file_hash[..12])).collect::<Vec<_>>().join("\n"),
                Err(e) => e.to_string(),
            },
            None => "brak aktywnego projektu".into(),
        },
        _ => {
            // switch by id or by name — several matches: ask instead of guessing
            let query = arg.trim();
            let found = match query.parse::<i64>() {
                Ok(id) => d.project(id).map(|p| vec![p]).unwrap_or_default(),
                Err(_) => d.find_projects(query).unwrap_or_default(),
            };
            match found.len() {
                0 => format!("nie znalazłem projektu „{query}”"),
                1 => {
                    let p = &found[0];
                    let _ = d.set_active_project(p.id);
                    m.project.set(Some(p.id));
                    m.new_conversation();
                    wb.terminal.cwd = p.workspace_path.clone();
                    let unfinished = d.tasks(true, 20).unwrap_or_default().into_iter().filter(|t| t.project_id == Some(p.id)).count();
                    format!("aktywny projekt: [{}] {}{}", p.id, p.name, if unfinished > 0 { format!(" · niedokończone zadania: {unfinished} (/zadania)") } else { String::new() })
                }
                _ => format!("pasuje kilka projektów — który?\n{}", list(&found, m.project.get())),
            }
        }
    }
}

/// `/zadania` — niedokończone zadania · `/zadania <id>` szczegóły · `/zadania wznow <id> [--tak]`
pub fn tasks_cmd(a: &Assistant, arg: &str) -> String {
    let Some(m) = &a.memory else { return "baza osobista niedostępna".into() };
    let d = m.data();
    let (sub, rest) = arg.split_once(char::is_whitespace).map(|(s, r)| (s, r.trim())).unwrap_or((arg, ""));
    match sub {
        "" | "lista" => {
            let ts = d.tasks(false, 15).unwrap_or_default();
            if ts.is_empty() {
                return "brak zapisanych zadań".into();
            }
            ts.iter().map(|t| format!("[{}] {:<9} {}{}", t.id, t.status, t.title.chars().take(70).collect::<String>(), if t.needs_confirmation { " (czeka na potwierdzenie)" } else { "" })).collect::<Vec<_>>().join("\n")
        }
        "wznow" | "wznów" | "resume" => {
            let Ok(id) = rest.split_whitespace().next().unwrap_or("").parse::<i64>() else { return "podaj id zadania".into() };
            match d.resume_task(id, rest.contains("--tak")) {
                Ok(t) => format!("wznowiono [{}] {} — ostatni punkt kontrolny:\n{}", t.id, t.title, serde_json::to_string_pretty(&t.checkpoint).unwrap_or_default()),
                Err(e) => e.to_string(),
            }
        }
        id => match id.parse::<i64>().ok().map(|i| d.task(i)) {
            Some(Ok(t)) => {
                let plan: crate::exec::planner::Plan = serde_json::from_value(t.plan.clone()).unwrap_or_default();
                format!("[{}] {} — {}\n{}\npunkt kontrolny: {}", t.id, t.title, t.status, plan.render(), t.checkpoint)
            }
            _ => "nie ma takiego zadania".into(),
        },
    }
}

/// `/eksport` — all of the user's data as JSON in their own directory.
pub fn export_cmd(a: &Assistant) -> String {
    let Some(m) = &a.memory else { return "baza osobista niedostępna".into() };
    let ws = a.exec.as_ref().map(|e| &e.workspace);
    match m.data().export(ws) {
        Ok(v) => {
            let dir = ws.map(|w| w.user_dir.clone()).unwrap_or_else(|| std::env::temp_dir());
            let path = dir.join(format!("eksport-{}.json", crate::userdb::now()));
            match std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap_or_default()) {
                Ok(()) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
                    }
                    format!("zapisano eksport: {} ({} rozmów, {} wpisów pamięci, {} projektów)", path.display(),
                            v["conversations"].as_array().map(|x| x.len()).unwrap_or(0), v["memory"].as_array().map(|x| x.len()).unwrap_or(0),
                            v["projects"].as_array().map(|x| x.len()).unwrap_or(0))
                }
                Err(e) => format!("nie można zapisać eksportu: {e}"),
            }
        }
        Err(e) => e.to_string(),
    }
}

/// `/kopia` — consistent backup of the whole database (owner/admin only).
pub fn backup_cmd(home: &Path, a: &Assistant) -> String {
    let Some(m) = &a.memory else { return "baza osobista niedostępna".into() };
    if !m.session.is_admin() {
        return "kopię całej bazy może zrobić tylko właściciel lub administrator".into();
    }
    let path = home.join("backups").join(format!("aether-{}.sqlite3", crate::userdb::now()));
    match m.db.backup(&path).and_then(|_| m.db.integrity_check()) {
        Ok(()) => format!("kopia zapasowa: {} (integralność bazy: ok)", path.display()),
        Err(e) => format!("kopia nie powiodła się: {e}"),
    }
}
