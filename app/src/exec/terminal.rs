//! Terminal Manager: a real terminal session inside the user's workspace.
//! File commands go through the Workspace Manager (path checks); everything that executes a program
//! goes through the sandbox. Nothing here is simulated: every result is what actually happened.
use super::analyze;
use super::sandbox::{self, ExecResult, ExecSpec, Limits, Sandbox};
use super::toolchain::{Language, Toolchains};
use super::workspace::{normalize_relative, WsError, Workspace};

#[derive(Debug, Clone)]
pub struct HistoryEntry {
    pub command: String,
    pub status: String,
    pub exit_code: Option<i32>,
    pub time_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct TermOutput {
    pub text: String,
    pub exec: Option<ExecResult>,
    /// the command was not executed: it needs the user's confirmation (repeat with `--tak`)
    pub needs_confirmation: bool,
    pub ok: bool,
}

impl TermOutput {
    fn ok(text: impl Into<String>) -> TermOutput {
        TermOutput { text: text.into(), ok: true, ..Default::default() }
    }
    fn err(text: impl Into<String>) -> TermOutput {
        TermOutput { text: text.into(), ok: false, ..Default::default() }
    }
}

pub const HELP: &str = "\
pwd · ls [ścieżka] · cd <katalog> · cat <plik> · write <plik> (treść w kolejnych liniach) · mkdir <katalog>
rm <ścieżka> [--tak] · mv <z> <do> · cp <z> <do> · grep <tekst> [ścieżka]
run <polecenie>      — polecenie powłoki w piaskownicy (bez sieci, z limitami)
compile <plik>       — kompilacja według rozszerzenia (.rs .cpp .c .java .go .ts)
exec <plik>          — kompilacja (jeśli potrzebna) i uruchomienie
test [<plik> <opis zadania>] — testy projektu (cargo test) albo niezależne testy funkcji z pliku
processes · stop <id> · status · tools · history · clear";

pub struct Terminal {
    pub ws: Workspace,
    pub sandbox: Sandbox,
    pub toolchains: Toolchains,
    /// current directory relative to the workspace root
    pub cwd: String,
    pub history: Vec<HistoryEntry>,
    pub limits: Limits,
    /// prefix of process labels (the API uses "u<user id>:" so a user can only stop their own processes)
    pub label_prefix: String,
}

fn split_args(s: &str) -> Vec<String> {
    // whitespace split with "double quotes"
    let mut out = vec![];
    let mut cur = String::new();
    let mut quoted = false;
    for ch in s.chars() {
        match ch {
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

impl Terminal {
    pub fn new(ws: Workspace, mut sandbox: Sandbox, toolchains: Toolchains) -> Terminal {
        toolchains.configure(&mut sandbox);
        Terminal { ws, sandbox, toolchains, cwd: String::new(), history: vec![], limits: Limits::default(), label_prefix: String::new() }
    }

    /// Path relative to the workspace for an argument relative to the current directory.
    fn rel(&self, p: &str) -> Result<String, WsError> {
        let joined = if self.cwd.is_empty() { p.to_string() } else { format!("{}/{}", self.cwd, p) };
        normalize_relative(&joined).map(|n| n.to_string_lossy().into_owned()).ok_or_else(|| WsError::Escape(p.into()))
    }

    fn run_spec(&self, argv: &[&str], limits: Limits, label: &str) -> ExecResult {
        let mut spec = ExecSpec::new(argv, self.ws.root(), limits);
        spec.cwd = self.cwd.clone();
        spec.label = format!("{}{label}", self.label_prefix);
        self.sandbox.run(&spec)
    }

    fn render_exec(r: &ExecResult) -> String {
        let mut s = String::new();
        if !r.stdout.is_empty() {
            s.push_str(r.stdout.trim_end());
            s.push('\n');
        }
        if r.stdout_truncated {
            s.push_str("[stdout obcięte]\n");
        }
        if !r.stderr.is_empty() {
            s.push_str(&format!("[stderr]\n{}\n", r.stderr.trim_end()));
        }
        s.push_str(&format!("[{} · kod {} · {} ms · pamięć {}]", r.status.name(),
            r.exit_code.map(|c| c.to_string()).unwrap_or_else(|| r.signal.map(|s| format!("sygnał {s}")).unwrap_or("–".into())),
            r.time_ms, r.memory_kb.map(|k| format!("{:.1} MB", k as f64 / 1024.0)).unwrap_or("brak pomiaru".into())));
        s
    }

    pub fn exec(&mut self, line: &str) -> TermOutput {
        let (first, body) = line.split_once('\n').unwrap_or((line, ""));
        let first = first.trim();
        let (cmd, rest) = first.split_once(char::is_whitespace).map(|(a, b)| (a, b.trim())).unwrap_or((first, ""));
        let args = split_args(rest);
        let arg = |i: usize| args.get(i).map(String::as_str);
        let out = match cmd {
            "" | "help" | "pomoc" => TermOutput::ok(HELP),
            "pwd" => TermOutput::ok(format!("/{}", self.cwd)),
            "ls" => match self.rel(arg(0).unwrap_or(".")).and_then(|r| self.ws.list(&r)) {
                Ok(entries) if entries.is_empty() => TermOutput::ok("(pusto)"),
                Ok(entries) => TermOutput::ok(entries.iter().map(|e| if e.is_dir { format!("{}/", e.name) } else { format!("{}  ({} B)", e.name, e.bytes) }).collect::<Vec<_>>().join("\n")),
                Err(e) => TermOutput::err(e.to_string()),
            },
            "cd" => {
                let target = arg(0).unwrap_or("");
                match self.rel(target).and_then(|r| self.ws.resolve(&r).map(|p| (r, p))) {
                    Ok((r, p)) if p.is_dir() => {
                        self.cwd = r;
                        TermOutput::ok(format!("/{}", self.cwd))
                    }
                    Ok(_) => TermOutput::err(format!("„{target}” nie jest katalogiem")),
                    Err(e) => TermOutput::err(e.to_string()),
                }
            }
            "cat" => match arg(0).ok_or(WsError::InvalidName("brak pliku".into())).and_then(|p| self.rel(p)).and_then(|r| self.ws.read(&r)) {
                Ok(t) => TermOutput::ok(t),
                Err(e) => TermOutput::err(e.to_string()),
            },
            "write" => match arg(0).ok_or(WsError::InvalidName("brak pliku".into())).and_then(|p| self.rel(p)).and_then(|r| self.ws.write(&r, body).map(|_| r)) {
                Ok(r) => TermOutput::ok(format!("zapisano {r} ({} B)", body.len())),
                Err(e) => TermOutput::err(e.to_string()),
            },
            "mkdir" => match arg(0).ok_or(WsError::InvalidName("brak katalogu".into())).and_then(|p| self.rel(p)).and_then(|r| self.ws.mkdir(&r).map(|_| r)) {
                Ok(r) => TermOutput::ok(format!("utworzono {r}/")),
                Err(e) => TermOutput::err(e.to_string()),
            },
            "rm" => {
                let confirmed = args.iter().any(|a| a == "--tak" || a == "--yes");
                let Some(p) = args.iter().find(|a| !a.starts_with("--")) else { return TermOutput::err("rm: brak ścieżki") };
                match self.rel(p).and_then(|r| self.ws.remove(&r, confirmed)) {
                    Ok(n) => TermOutput::ok(format!("usunięto {n} plik(ów)")),
                    Err(WsError::NeedsConfirmation { files }) => TermOutput { text: format!("„{p}” zawiera {files} plików — to operacja destrukcyjna. Powtórz z --tak, jeśli na pewno."), needs_confirmation: true, ok: false, exec: None },
                    Err(e) => TermOutput::err(e.to_string()),
                }
            }
            "mv" | "cp" => match (arg(0), arg(1)) {
                (Some(a), Some(b)) => match (self.rel(a), self.rel(b)) {
                    (Ok(ra), Ok(rb)) => match if cmd == "mv" { self.ws.rename(&ra, &rb) } else { self.ws.copy(&ra, &rb) } {
                        Ok(()) => TermOutput::ok(format!("{ra} → {rb}")),
                        Err(e) => TermOutput::err(e.to_string()),
                    },
                    (Err(e), _) | (_, Err(e)) => TermOutput::err(e.to_string()),
                },
                _ => TermOutput::err(format!("{cmd}: potrzebne dwie ścieżki")),
            },
            "grep" => match arg(0) {
                Some(needle) => match self.rel(arg(1).unwrap_or(".")).and_then(|r| self.ws.search(&r, needle, 200)) {
                    Ok(v) if v.is_empty() => TermOutput::ok("(brak wyników)"),
                    Ok(v) => TermOutput::ok(v.iter().map(|(p, n, l)| format!("{p}:{n}: {l}")).collect::<Vec<_>>().join("\n")),
                    Err(e) => TermOutput::err(e.to_string()),
                },
                None => TermOutput::err("grep: brak tekstu"),
            },
            "run" => {
                if rest.is_empty() {
                    return TermOutput::err("run: brak polecenia");
                }
                let r = self.run_spec(&["/bin/sh", "-c", rest], self.limits.clone(), rest);
                TermOutput { text: Self::render_exec(&r), ok: r.ok(), exec: Some(r), ..Default::default() }
            }
            "compile" | "exec" => self.compile_or_exec(cmd == "exec", arg(0)),
            "test" => self.test(&args),
            "processes" | "procesy" => {
                let ps = sandbox::processes();
                if ps.is_empty() {
                    TermOutput::ok("(brak uruchomionych procesów)")
                } else {
                    TermOutput::ok(ps.iter().map(|p| format!("[{}] {} — {} s", p.id, p.label, p.started.elapsed().as_secs())).collect::<Vec<_>>().join("\n"))
                }
            }
            "stop" => match arg(0).and_then(|i| i.parse().ok()) {
                Some(id) if sandbox::stop(id) => TermOutput::ok(format!("zatrzymano proces [{id}]")),
                _ => TermOutput::err("stop: nie ma takiego procesu"),
            },
            "status" => TermOutput::ok(format!(
                "workspace: /{} (zajęte {:.1} MB z {:.0} MB)\nizolacja: {}\nlimity: czas {} s, RAM {} MB, procesy {}, plik {} MB, sieć {}",
                self.cwd, self.ws.usage_bytes() as f64 / 1e6, self.ws.quota_bytes as f64 / 1e6, self.sandbox.isolation.describe(),
                self.limits.time_ms / 1000, self.limits.memory_mb, self.limits.tasks, self.limits.file_mb, if self.limits.network { "włączona" } else { "wyłączona" })),
            "tools" | "kompilatory" => TermOutput::ok({
                let mut s: Vec<String> = self.toolchains.report().iter().map(|(n, v)| format!("{n:<12} {v}")).collect();
                let missing: Vec<&str> = super::toolchain::ALL_LANGUAGES.iter().filter(|l| self.toolchains.supports(**l).is_err()).map(|l| l.name()).collect();
                if !missing.is_empty() {
                    s.push(format!("niedostępne języki: {}", missing.join(", ")));
                }
                s.join("\n")
            }),
            "history" | "historia" => TermOutput::ok(self.history.iter().enumerate().map(|(i, h)| format!("{:>3}  {}  [{}]", i + 1, h.command, h.status)).collect::<Vec<_>>().join("\n")),
            "clear" => {
                self.history.clear();
                TermOutput::ok("\x1b[2J\x1b[H")
            }
            other => TermOutput::err(format!("nieznane polecenie terminala „{other}” — wpisz `help`")),
        };
        if !matches!(cmd, "history" | "historia" | "clear" | "") {
            self.history.push(HistoryEntry {
                command: first.to_string(),
                status: out.exec.as_ref().map(|e| e.status.name().to_string()).unwrap_or_else(|| if out.ok { "ok".into() } else { "błąd".into() }),
                exit_code: out.exec.as_ref().and_then(|e| e.exit_code),
                time_ms: out.exec.as_ref().map(|e| e.time_ms).unwrap_or(0),
            });
        }
        out
    }

    fn compile_or_exec(&mut self, run: bool, file: Option<&str>) -> TermOutput {
        let Some(file) = file else { return TermOutput::err("podaj plik") };
        let Some(lang) = Language::from_extension(file) else { return TermOutput::err(format!("nie znam języka pliku „{file}”")) };
        let name = std::path::Path::new(file).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let plan = match self.toolchains.plan(lang, &name) {
            Ok(p) => p,
            Err(e) => return TermOutput::err(e),
        };
        // compile/run in the file's directory
        let dir_rel = match self.rel(file) {
            Ok(r) => std::path::Path::new(&r).parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            Err(e) => return TermOutput::err(e.to_string()),
        };
        let saved = std::mem::replace(&mut self.cwd, dir_rel);
        let mut text = String::new();
        let mut last = None;
        let mut ok = true;
        if let Some(c) = &plan.compile {
            let r = self.run_spec(&c.iter().map(String::as_str).collect::<Vec<_>>(), Limits::for_compiler(), &format!("kompilacja {name}"));
            ok = r.ok();
            text.push_str(&format!("$ {}\n{}", c.iter().map(|a| a.rsplit('/').next().unwrap_or(a)).collect::<Vec<_>>().join(" "), Self::render_exec(&r)));
            if !ok {
                text.push_str(&format!("\n→ {}", analyze::compile_failure(lang, &r).feedback()));
            }
            last = Some(r);
        } else if !run {
            text.push_str(&format!("{} jest interpretowany — nie wymaga kompilacji", lang.name()));
        }
        if run && ok {
            let r = self.run_spec(&plan.run.iter().map(String::as_str).collect::<Vec<_>>(), self.limits.clone(), &format!("uruchomienie {name}"));
            ok = r.ok();
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&Self::render_exec(&r));
            if !ok {
                text.push_str(&format!("\n→ {}", analyze::run_failure(lang, &r).feedback()));
            }
            last = Some(r);
        }
        self.cwd = saved;
        TermOutput { text, ok, exec: last, ..Default::default() }
    }

    fn test(&mut self, args: &[String]) -> TermOutput {
        // project tests
        if args.is_empty() {
            let here = self.ws.resolve(&self.cwd).ok();
            if here.as_ref().is_some_and(|d| d.join("Cargo.toml").is_file()) {
                if self.toolchains.get("cargo").is_none() {
                    return TermOutput::err("brak cargo");
                }
                let r = self.run_spec(&["cargo", "test", "--offline", "--quiet"], Limits::for_compiler(), "cargo test");
                return TermOutput { text: Self::render_exec(&r), ok: r.ok(), exec: Some(r), ..Default::default() };
            }
            return TermOutput::err("test: brak Cargo.toml w bieżącym katalogu; użyj `test <plik> <opis zadania>`");
        }
        let file = &args[0];
        let task = args[1..].join(" ");
        let Some(lang) = Language::from_extension(file) else { return TermOutput::err("nieznany język pliku") };
        let code = match self.rel(file).and_then(|r| self.ws.read(&r)) {
            Ok(c) => c,
            Err(e) => return TermOutput::err(e.to_string()),
        };
        let (_, concept, tests) = super::testrun::tests_for(&task);
        if tests.is_empty() {
            return TermOutput::err("nie mam niezależnych testów dla tego opisu zadania (podaj przykłady, np. „dla 5 → 120”)");
        }
        let dir = match self.ws.scratch("test") {
            Ok(d) => d,
            Err(e) => return TermOutput::err(e.to_string()),
        };
        let runner = super::testrun::TestRunner { sandbox: &self.sandbox, toolchains: &self.toolchains, limits: self.limits.clone() };
        let rep = runner.run(lang, &code, &tests, &dir);
        let mut s = format!("testy{}: {}/{} zaliczonych\n", concept.map(|c| format!(" ({c})")).unwrap_or_default(), rep.passed(), rep.outcomes.len());
        for (t, o) in tests.iter().zip(rep.outcomes.iter()) {
            s.push_str(&format!("{} {} — {}{}\n", if o.passed { "✔" } else { "✘" }, o.name, t.describe(), if o.passed { String::new() } else { format!(": {}", o.detail) }));
        }
        if let Some(e) = &rep.error {
            s.push_str(&format!("→ {}\n", e.feedback()));
        }
        TermOutput { text: s.trim_end().into(), ok: rep.all_passed(), exec: rep.exec, ..Default::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(tag: &str) -> Option<Terminal> {
        let sb = Sandbox::detect();
        if !sb.available() {
            assert!(std::env::var("AETHER_ALLOW_NO_SANDBOX").is_ok(), "piaskownica niedostępna: {}", sb.isolation.describe());
            return None;
        }
        let base = std::env::temp_dir().join(format!("aether-term-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        Some(Terminal::new(Workspace::open(&base, "user_001", 50_000_000).unwrap(), sb, Toolchains::detect()))
    }

    #[test]
    fn session_files_compile_run_and_history() {
        let Some(mut t) = term("s") else { return };
        assert!(t.exec("mkdir projects/demo").ok);
        assert!(t.exec("cd projects/demo").ok);
        assert_eq!(t.exec("pwd").text, "/projects/demo");
        assert!(t.exec("write main.rs\nfn main() { let v: Vec<u32> = (1..=4).collect(); println!(\"{}\", v.iter().product::<u32>()); }").ok);
        let o = t.exec("exec main.rs");
        assert!(o.ok, "{}", o.text);
        assert!(o.text.contains("24"));
        let o = t.exec("run ls; echo błąd >&2; exit 4");
        assert!(!o.ok && o.text.contains("main.rs") && o.text.contains("[stderr]") && o.exec.unwrap().exit_code == Some(4));
        assert!(t.exec("write zly.cpp\nint main() { return x; }").ok);
        let o = t.exec("compile zly.cpp");
        assert!(!o.ok && o.text.contains("błąd kompilacji"), "{}", o.text);
        assert!(!t.exec("cat ../../../../etc/passwd").ok);
        assert!(!t.exec("cd /etc").ok);
        assert!(t.history.len() >= 8);
    }

    #[test]
    fn test_command_and_confirmation() {
        let Some(mut t) = term("t") else { return };
        t.exec("write rev.py\ndef odwroc(s):\n    return s[::-1]\n");
        let o = t.exec("test rev.py funkcja, która odwraca napis");
        assert!(o.ok, "{}", o.text);
        for i in 0..22 {
            t.exec(&format!("write tmpdir/f{i}.txt\nx"));
        }
        let o = t.exec("rm tmpdir");
        assert!(o.needs_confirmation && !o.ok);
        assert!(t.exec("rm tmpdir --tak").ok);
    }
}
