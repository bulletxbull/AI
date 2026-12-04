//! Compiler Manager: detects compilers/runtimes (path + version), prepares the sandbox for them and
//! builds compile / run / test commands per language. Nothing is ever installed automatically.
use super::sandbox::{find_helper, Sandbox};
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    Rust,
    Cpp,
    C,
    JavaScript,
    TypeScript,
    Python,
    Go,
    Java,
    Sql,
}

pub const ALL_LANGUAGES: [Language; 9] = [Language::Rust, Language::Cpp, Language::C, Language::JavaScript,
    Language::TypeScript, Language::Python, Language::Go, Language::Java, Language::Sql];

impl Language {
    pub fn name(&self) -> &'static str {
        match self {
            Language::Rust => "Rust",
            Language::Cpp => "C++",
            Language::C => "C",
            Language::JavaScript => "JavaScript",
            Language::TypeScript => "TypeScript",
            Language::Python => "Python",
            Language::Go => "Go",
            Language::Java => "Java",
            Language::Sql => "SQL",
        }
    }

    /// From a user-facing name ("Python", "pythonie", "c++", "ruście", "js" …).
    pub fn parse(s: &str) -> Option<Language> {
        let l = s.trim().to_lowercase();
        let l = l.trim_end_matches(['.', ',', '!', '?']);
        Some(match l {
            _ if l.starts_with("python") || l == "py" => Language::Python,
            _ if l.starts_with("rust") || l.starts_with("ruś") => Language::Rust,
            "c++" | "cpp" | "cplusplus" => Language::Cpp,
            "c" => Language::C,
            _ if l.starts_with("javascript") || l == "js" || l == "node" => Language::JavaScript,
            _ if l.starts_with("typescript") || l == "ts" => Language::TypeScript,
            "go" | "golang" | "golangu" => Language::Go,
            _ if l.starts_with("jav") && !l.starts_with("javas") => Language::Java,
            "sql" | "sqlite" | "sqlu" => Language::Sql,
            _ => return None,
        })
    }

    /// Language mentioned in a request ("napisz w C++ …").
    pub fn detect_in(text: &str) -> Option<Language> {
        let lower = text.to_lowercase();
        if lower.contains("c++") || lower.contains("cpp") {
            return Some(Language::Cpp);
        }
        lower.split(|c: char| !(c.is_alphanumeric() || c == '+')).find_map(|w| {
            // a bare "c" / "go" only counts after "w" / "in" ("w C", "in Go") to avoid false hits
            Language::parse(w).filter(|l| !matches!(l, Language::C | Language::Go))
        }).or_else(|| {
            let words: Vec<&str> = lower.split_whitespace().collect();
            words.windows(2).find_map(|w| {
                (["w", "in", "języku"].contains(&w[0])).then(|| match w[1].trim_matches(|c: char| !c.is_alphanumeric()) {
                    "c" => Some(Language::C),
                    "go" | "golang" => Some(Language::Go),
                    _ => None,
                }).flatten()
            })
        })
    }

    pub fn source_file(&self) -> &'static str {
        match self {
            Language::Rust => "main.rs",
            Language::Cpp => "main.cpp",
            Language::C => "main.c",
            Language::JavaScript => "main.js",
            Language::TypeScript => "main.ts",
            Language::Python => "main.py",
            Language::Go => "main.go",
            Language::Java => "Main.java",
            Language::Sql => "main.sql",
        }
    }

    pub fn from_extension(path: &str) -> Option<Language> {
        let ext = path.rsplit('.').next()?.to_lowercase();
        Some(match ext.as_str() {
            "rs" => Language::Rust,
            "cpp" | "cc" | "cxx" | "hpp" => Language::Cpp,
            "c" | "h" => Language::C,
            "js" | "mjs" => Language::JavaScript,
            "ts" => Language::TypeScript,
            "py" => Language::Python,
            "go" => Language::Go,
            "java" => Language::Java,
            "sql" => Language::Sql,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: &'static str,
    pub path: PathBuf,
    pub version: String,
}

/// Commands for one source file. `compile` is None for interpreted languages.
#[derive(Debug, Clone, PartialEq)]
pub struct BuildPlan {
    pub language: Language,
    pub source: String,
    pub compile: Option<Vec<String>>,
    pub run: Vec<String>,
    /// syntax-only check (fast feedback before running), if the toolchain has one
    pub check: Option<Vec<String>>,
    pub compiler: String,
}

#[derive(Debug, Clone, Default)]
pub struct Toolchains {
    pub tools: Vec<Tool>,
    /// Rust sysroot when rustc lives outside /usr (rustup): mounted read-only in the sandbox
    pub rust_sysroot: Option<PathBuf>,
    pub sql_runtime: Option<PathBuf>,
}

fn version_of(path: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(path).args(args).output().ok()?;
    let text = if out.stdout.is_empty() { out.stderr } else { out.stdout };
    let s = String::from_utf8_lossy(&text);
    s.lines().find(|l| !l.trim().is_empty()).map(|l| l.trim().chars().take(80).collect())
}

fn which(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(name)).find(|p| p.is_file()))
}

impl Toolchains {
    pub fn detect() -> Toolchains {
        let mut t = Toolchains::default();
        // rustup proxies need ~/.rustup; use the real toolchain binaries from the sysroot instead
        let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().ok()
            .filter(|o| o.status.success()).map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
        let probes: &[(&'static str, &[&str])] = &[
            ("g++", &["--version"]), ("clang++", &["--version"]), ("gcc", &["--version"]), ("clang", &["--version"]),
            ("cmake", &["--version"]), ("ninja", &["--version"]), ("node", &["--version"]), ("tsc", &["--version"]),
            ("deno", &["--version"]), ("python3", &["--version"]), ("go", &["version"]), ("javac", &["-version"]),
            ("java", &["-version"]),
        ];
        for (name, args) in probes {
            if let Some(p) = which(name) {
                if let Some(v) = version_of(&p.to_string_lossy(), args) {
                    t.tools.push(Tool { name, path: p, version: v });
                }
            }
        }
        if let Some(sr) = sysroot.filter(|s| s.join("bin/rustc").is_file()) {
            for name in ["rustc", "cargo", "cargo-clippy"] {
                let p = sr.join("bin").join(name);
                if p.is_file() {
                    let v = version_of(&p.to_string_lossy(), &["--version"]).unwrap_or_default();
                    let name: &'static str = match name { "rustc" => "rustc", "cargo" => "cargo", _ => "clippy" };
                    t.tools.push(Tool { name, path: p, version: v });
                }
            }
            if !sr.starts_with("/usr") {
                t.rust_sysroot = Some(sr);
            }
        }
        t.sql_runtime = find_helper("aether_sql");
        t
    }

    pub fn get(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.name == name)
    }

    fn path(&self, name: &str) -> Option<String> {
        self.get(name).map(|t| t.path.to_string_lossy().into_owned())
    }

    /// Mount what the detected toolchains need into the sandbox.
    pub fn configure(&self, sb: &mut Sandbox) {
        if let Some(sr) = &self.rust_sysroot {
            if !sb.extra_ro.contains(sr) {
                sb.extra_ro.push(sr.clone());
                sb.extra_path.push(sr.join("bin").to_string_lossy().into_owned());
            }
        }
        if let Some(sql) = &self.sql_runtime {
            if !sb.helpers.iter().any(|(_, i)| i == "/.aether-sql") {
                sb.helpers.push((sql.clone(), "/.aether-sql".into()));
            }
        }
    }

    /// Is the language runnable here? Err = what is missing (to tell the user, not to install).
    pub fn supports(&self, lang: Language) -> Result<(), String> {
        self.plan(lang, lang.source_file()).map(|_| ())
    }

    pub fn plan(&self, lang: Language, source: &str) -> Result<BuildPlan, String> {
        let s = source.to_string();
        let stem = source.rsplit_once('.').map(|(a, _)| a).unwrap_or(source).to_string();
        let v = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let bin = format!("./{stem}");
        let miss = |what: &str| Err(format!("brak {what} — nie instaluję niczego bez Twojej zgody"));
        Ok(match lang {
            Language::Rust => {
                let rustc = self.path("rustc").ok_or("brak rustc (zainstaluj Rusta: rustup)")?;
                BuildPlan { language: lang, compiler: "rustc".into(), check: None, run: vec![bin.clone()],
                            compile: Some(vec![rustc, "--edition".into(), "2021".into(), "-C".into(), "opt-level=1".into(), s.clone(), "-o".into(), stem.clone()]), source: s }
            }
            Language::Cpp => {
                let (cc, name) = match self.path("g++") { Some(p) => (p, "g++"), None => match self.path("clang++") { Some(p) => (p, "clang++"), None => return miss("kompilatora C++ (g++ lub clang++)") } };
                BuildPlan { language: lang, compiler: name.into(), check: None, run: vec![bin],
                            compile: Some([vec![cc], v(&["-std=c++20", "-Wall", "-O1"]), vec![s.clone(), "-o".into(), stem]].concat()), source: s }
            }
            Language::C => {
                let (cc, name) = match self.path("gcc") { Some(p) => (p, "gcc"), None => match self.path("clang") { Some(p) => (p, "clang"), None => return miss("kompilatora C (gcc lub clang)") } };
                BuildPlan { language: lang, compiler: name.into(), check: None, run: vec![bin],
                            compile: Some([vec![cc], v(&["-std=c17", "-Wall", "-O1"]), vec![s.clone(), "-o".into(), stem, "-lm".into()]].concat()), source: s }
            }
            Language::JavaScript => {
                let node = self.path("node").ok_or("brak Node.js")?;
                BuildPlan { language: lang, compiler: "node".into(), compile: None, check: Some(vec![node.clone(), "--check".into(), s.clone()]),
                            run: vec![node, s.clone()], source: s }
            }
            Language::TypeScript => {
                if let Some(tsc) = self.path("tsc") {
                    let node = self.path("node").ok_or("brak Node.js (potrzebny do uruchomienia TypeScriptu)")?;
                    BuildPlan { language: lang, compiler: "tsc".into(), check: None, run: vec![node, format!("{stem}.js")],
                                compile: Some(vec![tsc, "--target".into(), "es2020".into(), s.clone()]), source: s }
                } else if let Some(deno) = self.path("deno") {
                    BuildPlan { language: lang, compiler: "deno".into(), compile: None, check: None,
                                run: vec![deno, "run".into(), "--no-prompt".into(), s.clone()], source: s }
                } else {
                    return miss("kompilatora TypeScriptu (tsc) i Deno");
                }
            }
            Language::Python => {
                let py = self.path("python3").ok_or("brak interpretera Pythona (python3)")?;
                BuildPlan { language: lang, compiler: "python3".into(), compile: None,
                            check: Some(vec![py.clone(), "-c".into(), format!("import ast,sys; ast.parse(open('{s}').read(), '{s}')")]),
                            run: vec![py, s.clone()], source: s }
            }
            Language::Go => {
                let go = self.path("go").ok_or("brak Go (go)")?;
                BuildPlan { language: lang, compiler: "go".into(), check: None, run: vec![bin],
                            compile: Some(vec![go, "build".into(), "-o".into(), stem, s.clone()]), source: s }
            }
            Language::Java => {
                let javac = self.path("javac").ok_or("brak kompilatora Javy (javac)")?;
                let java = self.path("java").ok_or("brak Javy (java)")?;
                BuildPlan { language: lang, compiler: "javac".into(), check: None,
                            run: vec![java, "-Xss8m".into(), "-XX:+UseSerialGC".into(), "-cp".into(), ".".into(), stem],
                            compile: Some(vec![javac, "-J-XX:+UseSerialGC".into(), s.clone()]), source: s }
            }
            Language::Sql => {
                if self.sql_runtime.is_none() {
                    return miss("aether_sql (cargo build --release -p aether-app)");
                }
                BuildPlan { language: lang, compiler: "aether_sql (SQLite)".into(), compile: None, check: None,
                            run: vec!["/.aether-sql".into(), s.clone()], source: s }
            }
        })
    }

    /// Human-readable table of what is available.
    pub fn report(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = self.tools.iter().map(|t| (t.name.to_string(), t.version.clone())).collect();
        if self.sql_runtime.is_some() {
            v.push(("aether_sql".into(), format!("SQLite {}", rusqlite::version())));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::super::sandbox::{ExecSpec, ExecStatus, Limits};
    use super::*;

    #[test]
    fn language_names() {
        assert_eq!(Language::detect_in("Napisz program w C++, który liczy"), Some(Language::Cpp));
        assert_eq!(Language::detect_in("napisz funkcję w pythonie"), Some(Language::Python));
        assert_eq!(Language::detect_in("Zrób serwer HTTP w Rust"), Some(Language::Rust));
        assert_eq!(Language::detect_in("program w C, który"), Some(Language::C));
        assert_eq!(Language::detect_in("napisz w Go"), Some(Language::Go));
        assert_eq!(Language::detect_in("co to jest c"), None);
        assert_eq!(Language::detect_in("Napisz kod w JavaScript"), Some(Language::JavaScript));
        assert_eq!(Language::from_extension("src/a.cpp"), Some(Language::Cpp));
    }

    fn env(tag: &str) -> Option<(Sandbox, Toolchains, PathBuf)> {
        let mut sb = Sandbox::detect();
        if !sb.available() {
            assert!(std::env::var("AETHER_ALLOW_NO_SANDBOX").is_ok(), "piaskownica niedostępna: {}", sb.isolation.describe());
            return None;
        }
        let tc = Toolchains::detect();
        tc.configure(&mut sb);
        let d = std::env::temp_dir().join(format!("aether-tc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Some((sb, tc, d))
    }

    fn build_and_run(sb: &Sandbox, tc: &Toolchains, d: &PathBuf, lang: Language, code: &str) -> Option<(bool, String, String)> {
        let plan = match tc.plan(lang, lang.source_file()) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{}: {e} (pominięte)", lang.name());
                return None;
            }
        };
        std::fs::write(d.join(&plan.source), code).unwrap();
        if let Some(c) = &plan.compile {
            let r = sb.run(&ExecSpec::new(&c.iter().map(String::as_str).collect::<Vec<_>>(), d, Limits::for_compiler()));
            if !r.ok() {
                return Some((false, r.stdout, r.stderr));
            }
        }
        let r = sb.run(&ExecSpec::new(&plan.run.iter().map(String::as_str).collect::<Vec<_>>(), d, Limits::for_compiler()));
        Some((r.ok(), r.stdout, r.stderr))
    }

    #[test]
    fn rust_and_cpp_compile_and_run_in_sandbox() {
        let Some((sb, tc, d)) = env("rc") else { return };
        let (ok, out, err) = build_and_run(&sb, &tc, &d, Language::Rust, "fn main() { println!(\"{}\", (1..=10).sum::<u32>()); }").expect("rustc");
        assert!(ok, "{err}");
        assert_eq!(out.trim(), "55");
        let (ok, out, err) = build_and_run(&sb, &tc, &d, Language::Cpp, "#include <iostream>\nint main(){ std::cout << 6*7 << std::endl; }").expect("g++");
        assert!(ok, "{err}");
        assert_eq!(out.trim(), "42");
    }

    #[test]
    fn every_detected_language_runs() {
        let Some((sb, tc, d)) = env("all") else { return };
        let progs = [
            (Language::C, "#include <stdio.h>\nint main(void){ printf(\"%d\\n\", 40+2); return 0; }"),
            (Language::JavaScript, "console.log(40+2);"),
            (Language::Python, "print(40+2)"),
            (Language::Java, "public class Main { public static void main(String[] a){ System.out.println(40+2); } }"),
            (Language::Sql, "CREATE TABLE t(x); INSERT INTO t VALUES (40),(2); SELECT sum(x) AS s FROM t;"),
            (Language::Go, "package main\nimport \"fmt\"\nfunc main(){ fmt.Println(40+2) }"),
            (Language::TypeScript, "const x: number = 40 + 2; console.log(x);"),
        ];
        for (lang, code) in progs {
            if let Some((ok, out, err)) = build_and_run(&sb, &tc, &d, lang, code) {
                assert!(ok, "{}: {err}", lang.name());
                assert_eq!(out.trim().lines().last().unwrap_or(""), "42", "{}", lang.name());
            }
        }
    }

    #[test]
    fn compile_error_and_memory_limit_are_recognised() {
        let Some((sb, tc, d)) = env("err") else { return };
        let (ok, _, err) = build_and_run(&sb, &tc, &d, Language::Cpp, "int main(){ return undefined_name; }").unwrap();
        assert!(!ok && err.contains("undefined_name"));
        // allocates and touches 400 MB with a 100 MB limit
        std::fs::write(d.join("m.cpp"), "#include <cstring>\nint main(){ for(int i=0;i<400;i++){ char*p=new char[1<<20]; std::memset(p,1,1<<20);} return 0; }").unwrap();
        let plan = tc.plan(Language::Cpp, "m.cpp").unwrap();
        assert!(sb.run(&ExecSpec::new(&plan.compile.as_ref().unwrap().iter().map(String::as_str).collect::<Vec<_>>(), &d, Limits::for_compiler())).ok());
        let r = sb.run(&ExecSpec::new(&["./m"], &d, Limits { memory_mb: 100, ..Default::default() }));
        assert_eq!(r.status, ExecStatus::MemoryLimit, "{r:?}");
    }
}
