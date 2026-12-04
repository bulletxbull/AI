//! Output Analyzer / Error Analyzer: turns raw compiler and program output into a structured diagnosis.
//! Distinguishes compile errors, runtime errors, timeouts, memory limits, failed tests, unmet requirements
//! and a missing environment — "it compiled" is never treated as "it is correct".
use super::sandbox::{ExecResult, ExecStatus};
use super::toolchain::Language;
use regex::Regex;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    CompileError,
    RuntimeError,
    Timeout,
    MemoryLimit,
    TestFailure,
    /// runs, but does not do what was asked (e.g. no function to test, wrong output format)
    RequirementMismatch,
    /// compiler/runtime not installed
    EnvironmentMissing,
    SandboxError,
}

impl FailureKind {
    pub fn describe(&self) -> &'static str {
        match self {
            FailureKind::CompileError => "błąd kompilacji",
            FailureKind::RuntimeError => "błąd wykonania",
            FailureKind::Timeout => "przekroczony limit czasu",
            FailureKind::MemoryLimit => "przekroczony limit pamięci",
            FailureKind::TestFailure => "niezaliczone testy (błąd logiczny)",
            FailureKind::RequirementMismatch => "niezgodność z wymaganiami",
            FailureKind::EnvironmentMissing => "brak środowiska",
            FailureKind::SandboxError => "błąd piaskownicy",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Diag {
    pub file: Option<String>,
    pub line: Option<u32>,
    pub col: Option<u32>,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Diagnosis {
    pub kind: FailureKind,
    pub summary: String,
    pub diagnostics: Vec<Diag>,
}

impl Diagnosis {
    pub fn new(kind: FailureKind, summary: impl Into<String>) -> Self {
        Diagnosis { kind, summary: summary.into(), diagnostics: vec![] }
    }

    /// Short text fed back to the code generator for the next attempt.
    pub fn feedback(&self) -> String {
        let mut s = format!("{}: {}", self.kind.describe(), self.summary);
        for d in self.diagnostics.iter().filter(|d| d.severity == "error").take(3) {
            s.push_str(&format!("\n- linia {}: {}", d.line.map(|l| l.to_string()).unwrap_or("?".into()), d.message));
        }
        s
    }
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        #[allow(non_snake_case)]
        fn $name() -> &'static Regex {
            static R: OnceLock<Regex> = OnceLock::new();
            R.get_or_init(|| Regex::new($pat).unwrap())
        }
    };
}

// gcc / clang / go:  file:line:col: error: message
re!(GCC, r"(?m)^([^\s:][^:\n]*):(\d+):(\d+): (fatal error|error|warning): (.*)$");
re!(GO, r"(?m)^(\./)?([^\s:][^:\n]*\.go):(\d+):(\d+): (.*)$");
// rustc: error[E0425]: message \n  --> file:line:col
re!(RUSTC, r"(?m)^(error|warning)(?:\[(E\d+)\])?: (.*)\n\s*--> ([^:\n]+):(\d+):(\d+)");
// javac: File.java:3: error: message
re!(JAVAC, r"(?m)^([^\s:][^:\n]*\.java):(\d+): (error|warning): (.*)$");
// python traceback / syntax errors
re!(PY_FRAME, r#"(?m)^\s*File "([^"]+)", line (\d+)"#);
re!(PY_ERR, r"(?m)^(\w+(?:Error|Exception|Interrupt|Exit)|AssertionError)(?::\s*(.*))?$");
// node: file:line on top, "SyntaxError: msg", stack "at f (file:line:col)"
re!(NODE_LOC, r"(?m)^(/?[^\s:][^:\n]*\.(?:js|ts|mjs)):(\d+)\s*$");
re!(NODE_STACK, r"(?m)at .*?\(?(/?[^\s:()]+\.(?:js|ts|mjs)):(\d+):(\d+)\)?");
re!(JS_ERR, r"(?m)^(\w*Error): (.*)$");
// java runtime
re!(JAVA_EXC, r#"(?m)^Exception in thread "[^"]+" ([\w.$]+)(?::\s*(.*))?$"#);
re!(JAVA_AT, r"(?m)^\s+at [\w.$<>]+\((\w+\.java):(\d+)\)");
// rust panic
re!(RUST_PANIC, r"(?m)panicked at ([^:\n]+):(\d+):(\d+):\n(.*)");
// sql runtime
re!(SQL_ERR, r"(?m)^błąd w instrukcji (\d+): (.*)$");

pub fn parse_compiler(lang: Language, text: &str) -> Vec<Diag> {
    let mut v = vec![];
    match lang {
        Language::Rust => {
            for c in RUSTC().captures_iter(text) {
                let msg = match c.get(2) { Some(code) => format!("[{}] {}", code.as_str(), &c[3]), None => c[3].to_string() };
                v.push(Diag { file: Some(c[4].into()), line: c[5].parse().ok(), col: c[6].parse().ok(), severity: c[1].into(), message: msg });
            }
            // errors without a location (e.g. "error: aborting due to …") are not diagnostics of the code
        }
        Language::Java => {
            for c in JAVAC().captures_iter(text) {
                v.push(Diag { file: Some(c[1].into()), line: c[2].parse().ok(), col: None, severity: c[3].into(), message: c[4].into() });
            }
        }
        Language::Go => {
            for c in GO().captures_iter(text) {
                v.push(Diag { file: Some(c[2].into()), line: c[3].parse().ok(), col: c[4].parse().ok(), severity: "error".into(), message: c[5].into() });
            }
        }
        _ => {
            for c in GCC().captures_iter(text) {
                let sev = if c[4].contains("error") { "error" } else { "warning" };
                v.push(Diag { file: Some(c[1].into()), line: c[2].parse().ok(), col: c[3].parse().ok(), severity: sev.into(), message: c[5].into() });
            }
        }
    }
    v
}

pub fn parse_runtime(lang: Language, stderr: &str) -> Vec<Diag> {
    let mut v = vec![];
    match lang {
        Language::Python => {
            let frame = PY_FRAME().captures_iter(stderr).last();
            if let Some(e) = PY_ERR().captures_iter(stderr).last() {
                v.push(Diag {
                    file: frame.as_ref().map(|f| f[1].to_string()), line: frame.as_ref().and_then(|f| f[2].parse().ok()), col: None,
                    severity: "error".into(), message: format!("{}{}", &e[1], e.get(2).map(|m| format!(": {}", m.as_str())).unwrap_or_default()),
                });
            }
        }
        Language::JavaScript | Language::TypeScript => {
            let loc = NODE_LOC().captures(stderr).map(|c| (c[1].to_string(), c[2].parse().ok()))
                .or_else(|| NODE_STACK().captures(stderr).map(|c| (c[1].to_string(), c[2].parse().ok())));
            if let Some(e) = JS_ERR().captures(stderr) {
                v.push(Diag { file: loc.as_ref().map(|l| l.0.clone()), line: loc.and_then(|l| l.1), col: None,
                              severity: "error".into(), message: format!("{}: {}", &e[1], &e[2]) });
            }
        }
        Language::Java => {
            if let Some(e) = JAVA_EXC().captures(stderr) {
                let at = JAVA_AT().captures(stderr);
                v.push(Diag { file: at.as_ref().map(|a| a[1].to_string()), line: at.as_ref().and_then(|a| a[2].parse().ok()), col: None,
                              severity: "error".into(), message: format!("{}{}", &e[1], e.get(2).map(|m| format!(": {}", m.as_str())).unwrap_or_default()) });
            }
        }
        Language::Rust => {
            if let Some(c) = RUST_PANIC().captures(stderr) {
                v.push(Diag { file: Some(c[1].into()), line: c[2].parse().ok(), col: c[3].parse().ok(), severity: "error".into(),
                              message: format!("panic: {}", c[4].trim()) });
            }
        }
        Language::Sql => {
            if let Some(c) = SQL_ERR().captures(stderr) {
                v.push(Diag { file: None, line: None, col: None, severity: "error".into(), message: format!("instrukcja {}: {}", &c[1], &c[2]) });
            }
        }
        _ => {}
    }
    v
}

fn signal_name(sig: i32) -> String {
    match sig {
        6 => "SIGABRT — przerwanie (np. assert, std::bad_alloc, abort)".into(),
        8 => "SIGFPE — błąd arytmetyczny (np. dzielenie całkowite przez zero)".into(),
        11 => "SIGSEGV — naruszenie ochrony pamięci (np. zły wskaźnik, wyjście poza tablicę)".into(),
        24 => "SIGXCPU — przekroczony limit czasu procesora".into(),
        25 => "SIGXFSZ — przekroczony limit rozmiaru pliku".into(),
        s => format!("sygnał {s}"),
    }
}

/// Diagnose a failed compilation step.
pub fn compile_failure(lang: Language, r: &ExecResult) -> Diagnosis {
    if let Some(d) = environment_failure(r) {
        return d;
    }
    if r.status == ExecStatus::Timeout {
        return Diagnosis::new(FailureKind::Timeout, format!("kompilacja przekroczyła {} ms", r.time_ms));
    }
    if r.status == ExecStatus::MemoryLimit {
        return Diagnosis::new(FailureKind::MemoryLimit, "kompilator przekroczył limit pamięci");
    }
    let text = format!("{}\n{}", r.stderr, r.stdout);
    let diagnostics = parse_compiler(lang, &text);
    let errors: Vec<&Diag> = diagnostics.iter().filter(|d| d.severity == "error").collect();
    let summary = match errors.first() {
        Some(d) => format!("{} błąd(y); pierwszy w linii {}: {}", errors.len(), d.line.map(|l| l.to_string()).unwrap_or("?".into()), d.message),
        None => text.lines().find(|l| !l.trim().is_empty()).unwrap_or("kompilator zakończył się błędem").chars().take(200).collect(),
    };
    Diagnosis { kind: FailureKind::CompileError, summary, diagnostics }
}

/// Diagnose a failed run (not tests: those are judged by the test runner).
pub fn run_failure(lang: Language, r: &ExecResult) -> Diagnosis {
    if let Some(d) = environment_failure(r) {
        return d;
    }
    match r.status {
        ExecStatus::Timeout => return Diagnosis::new(FailureKind::Timeout, format!("program działał dłużej niż limit ({} ms) — możliwa nieskończona pętla albo oczekiwanie na wejście", r.time_ms)),
        ExecStatus::MemoryLimit => return Diagnosis::new(FailureKind::MemoryLimit, "program przekroczył limit pamięci i został zatrzymany"),
        ExecStatus::Stopped => return Diagnosis::new(FailureKind::RuntimeError, "program zatrzymany przez użytkownika"),
        _ => {}
    }
    let diagnostics = parse_runtime(lang, &r.stderr);
    let summary = if let Some(d) = diagnostics.first() {
        format!("{}{}", d.message, d.line.map(|l| format!(" (linia {l})")).unwrap_or_default())
    } else if let Some(sig) = r.signal {
        signal_name(sig)
    } else {
        let last = r.stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").chars().take(200).collect::<String>();
        format!("kod wyjścia {}{}", r.exit_code.map(|c| c.to_string()).unwrap_or("?".into()), if last.is_empty() { String::new() } else { format!(": {last}") })
    };
    Diagnosis { kind: FailureKind::RuntimeError, summary, diagnostics }
}

fn environment_failure(r: &ExecResult) -> Option<Diagnosis> {
    (r.status == ExecStatus::SandboxError).then(|| {
        let missing = r.stderr.contains("nie można uruchomić") || r.stderr.contains("No such file");
        Diagnosis::new(if missing { FailureKind::EnvironmentMissing } else { FailureKind::SandboxError }, r.stderr.lines().next().unwrap_or("").to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compiler_errors() {
        let gcc = "main.cpp: In function 'int main()':\nmain.cpp:3:12: error: 'x' was not declared in this scope\nmain.cpp:5:1: warning: unused";
        let d = parse_compiler(Language::Cpp, gcc);
        assert_eq!((d[0].line, d[0].col, d[0].severity.as_str()), (Some(3), Some(12), "error"));
        let rustc = "error[E0425]: cannot find value `y` in this scope\n --> main.rs:2:13\n  |\n2 |     let a = y;\n";
        let d = parse_compiler(Language::Rust, rustc);
        assert_eq!(d[0].message, "[E0425] cannot find value `y` in this scope");
        assert_eq!(d[0].line, Some(2));
        let javac = "Main.java:4: error: ';' expected\n        int x = 1\n";
        assert_eq!(parse_compiler(Language::Java, javac)[0].line, Some(4));
    }

    #[test]
    fn parses_runtime_errors() {
        let py = "Traceback (most recent call last):\n  File \"main.py\", line 7, in <module>\n    f(0)\n  File \"main.py\", line 3, in f\n    return 1 / x\nZeroDivisionError: division by zero\n";
        let d = parse_runtime(Language::Python, py);
        assert_eq!(d[0].line, Some(3));
        assert_eq!(d[0].message, "ZeroDivisionError: division by zero");
        let node = "/work/main.js:2\n  foo(;\n      ^\n\nSyntaxError: Unexpected token ';'\n    at internalCompileFunction";
        let d = parse_runtime(Language::JavaScript, node);
        assert_eq!((d[0].line, d[0].message.as_str()), (Some(2), "SyntaxError: Unexpected token ';'"));
        let rust = "thread 'main' panicked at main.rs:4:5:\nindex out of bounds: the len is 3 but the index is 7\n";
        assert_eq!(parse_runtime(Language::Rust, rust)[0].line, Some(4));
        let java = "Exception in thread \"main\" java.lang.ArithmeticException: / by zero\n\tat Main.main(Main.java:3)\n";
        assert_eq!(parse_runtime(Language::Java, java)[0].line, Some(3));
    }
}
