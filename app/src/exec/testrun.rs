//! Test Runner: runs code against test cases that are *independent of the code under test*.
//!
//! Sources of test cases (never derived from the implementation being tested):
//!   1. examples the user gave in the request ("dla 5 → 120", "silnia(3) = 6"),
//!   2. a library of prepared cases for common tasks (edge cases, negatives, duplicates, large values).
//! Tests call the function the code defines (harness per language) or feed stdin to a program.
use super::analyze::{self, Diagnosis, FailureKind};
use super::sandbox::{ExecResult, ExecSpec, Limits, Sandbox};
use super::toolchain::{Language, Toolchains};
use regex::Regex;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Value>),
}

impl Value {
    /// Literal parser for user examples: 5, -2.5, true/prawda, "abc", [1, 2, 3].
    pub fn parse(s: &str) -> Option<Value> {
        let s = s.trim().trim_end_matches(['.', ',', ';']);
        if s.is_empty() {
            return None;
        }
        if let Ok(i) = s.parse::<i64>() {
            return Some(Value::Int(i));
        }
        if let Ok(f) = s.replace(',', ".").parse::<f64>() {
            if s.contains(['.', ',']) {
                return Some(Value::Float(f));
            }
        }
        match s.to_lowercase().as_str() {
            "true" | "prawda" | "tak" => return Some(Value::Bool(true)),
            "false" | "fałsz" | "falsz" | "nie" => return Some(Value::Bool(false)),
            _ => {}
        }
        if (s.starts_with('"') && s.ends_with('"') || s.starts_with('\'') && s.ends_with('\'') || s.starts_with('„') && s.ends_with('”')) && s.chars().count() >= 2 {
            let inner: String = { let c: Vec<char> = s.chars().collect(); c[1..c.len() - 1].iter().collect() };
            return Some(Value::Str(inner));
        }
        if s.starts_with('[') && s.ends_with(']') {
            let inner = &s[1..s.len() - 1];
            if inner.trim().is_empty() {
                return Some(Value::List(vec![]));
            }
            return inner.split(',').map(Value::parse).collect::<Option<Vec<_>>>().map(Value::List);
        }
        None
    }

    fn py(&self) -> String {
        match self {
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format!("{f:?}"),
            Value::Bool(b) => if *b { "True".into() } else { "False".into() },
            Value::Str(s) => serde_json::to_string(s).unwrap(),
            Value::List(v) => format!("[{}]", v.iter().map(Value::py).collect::<Vec<_>>().join(", ")),
        }
    }

    fn js(&self) -> String {
        match self {
            Value::Bool(b) => b.to_string(),
            Value::List(v) => format!("[{}]", v.iter().map(Value::js).collect::<Vec<_>>().join(", ")),
            other => other.py(),
        }
    }

    /// Rust argument literal (lists: `vec![…]`, or a slice when `slice` is set).
    fn rust_arg(&self, slice: bool) -> String {
        match self {
            Value::Str(s) => format!("{}.into()", serde_json::to_string(s).unwrap()),
            Value::List(v) => {
                let items = v.iter().map(|x| x.rust_arg(false)).collect::<Vec<_>>().join(", ");
                if slice { format!("&[{items}]") } else { format!("vec![{items}]") }
            }
            Value::Bool(b) => b.to_string(),
            Value::Float(f) => format!("{f:?}"),
            Value::Int(i) => i.to_string(),
        }
    }

    /// Accepted `{:?}` renderings of the expected value in Rust (Option/Result wrappers, int as float).
    fn rust_debug_forms(&self) -> Vec<String> {
        let base: Vec<String> = match self {
            Value::Int(i) => vec![i.to_string(), format!("{i}.0")],
            Value::Float(f) => vec![format!("{f:?}")],
            Value::Bool(b) => vec![b.to_string()],
            Value::Str(s) => vec![format!("{s:?}")],
            Value::List(v) => vec![format!("[{}]", v.iter().map(|x| x.rust_debug_forms()[0].clone()).collect::<Vec<_>>().join(", "))],
        };
        let mut all = base.clone();
        for b in base {
            all.push(format!("Some({b})"));
            all.push(format!("Ok({b})"));
        }
        all
    }

    fn cpp(&self) -> String {
        match self {
            Value::List(v) => format!("{{{}}}", v.iter().map(Value::cpp).collect::<Vec<_>>().join(", ")),
            Value::Bool(b) => b.to_string(),
            other => other.py(),
        }
    }

    /// Java argument (lists as int[] / double[] / String[]).
    fn java(&self) -> String {
        match self {
            Value::Int(i) => if i.abs() > i32::MAX as i64 { format!("{i}L") } else { i.to_string() },
            Value::List(v) => {
                let t = match v.first() { Some(Value::Float(_)) => "double", Some(Value::Str(_)) => "String", Some(Value::Bool(_)) => "boolean", _ => "int" };
                format!("new {t}[]{{{}}}", v.iter().map(Value::java).collect::<Vec<_>>().join(", "))
            }
            Value::Bool(b) => b.to_string(),
            other => other.py(),
        }
    }

    /// How Java's String.valueOf / Arrays.toString print the value.
    fn java_shown(&self) -> Vec<String> {
        match self {
            Value::Int(i) => vec![i.to_string(), format!("{i}.0")],
            Value::Float(f) => vec![format!("{f:?}")],
            Value::Bool(b) => vec![b.to_string()],
            Value::Str(s) => vec![s.clone()],
            Value::List(v) => vec![format!("[{}]", v.iter().map(|x| x.java_shown()[0].clone()).collect::<Vec<_>>().join(", "))],
        }
    }

    pub fn show(&self) -> String {
        self.py().replace("True", "true").replace("False", "false")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TestKind {
    /// call the function the code defines with `args`, expect `expected`
    Call { args: Vec<Value>, expected: Value },
    /// run the program with `input` on stdin, expect stdout tokens `expected`
    Stdin { input: String, expected: String },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Origin {
    User,
    Library(&'static str),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TestCase {
    pub name: String,
    pub kind: TestKind,
    pub origin: Origin,
}

impl TestCase {
    fn call(name: &str, args: Vec<Value>, expected: Value, concept: &'static str) -> TestCase {
        TestCase { name: name.into(), kind: TestKind::Call { args, expected }, origin: Origin::Library(concept) }
    }

    pub fn describe(&self) -> String {
        match &self.kind {
            TestKind::Call { args, expected } => format!("f({}) → {}", args.iter().map(Value::show).collect::<Vec<_>>().join(", "), expected.show()),
            TestKind::Stdin { input, expected } => format!("wejście {:?} → wyjście {:?}", input, expected.replace('\n', " ")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TestOutcome {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct TestReport {
    pub outcomes: Vec<TestOutcome>,
    /// set when the tests could not run at all (harness did not compile, function missing, crash…)
    pub error: Option<Diagnosis>,
    pub exec: Option<ExecResult>,
}

impl TestReport {
    pub fn passed(&self) -> usize {
        self.outcomes.iter().filter(|o| o.passed).count()
    }
    pub fn failed(&self) -> usize {
        self.outcomes.len() - self.passed()
    }
    pub fn all_passed(&self) -> bool {
        self.error.is_none() && !self.outcomes.is_empty() && self.failed() == 0
    }
    /// Diagnosis for the code loop when not everything passed.
    pub fn diagnosis(&self) -> Option<Diagnosis> {
        if let Some(e) = &self.error {
            return Some(e.clone());
        }
        let bad: Vec<&TestOutcome> = self.outcomes.iter().filter(|o| !o.passed).collect();
        (!bad.is_empty()).then(|| Diagnosis::new(FailureKind::TestFailure,
            format!("{} z {} testów niezaliczonych; np. {}: {}", bad.len(), self.outcomes.len(), bad[0].name, bad[0].detail)))
    }
}

// ───────────────────────── test sources ─────────────────────────

/// Task shape the tests expect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    Function,
    Program,
}

/// Prepared, implementation-independent cases for common tasks. Returns (concept, mode, cases).
/// Edge cases with no agreed answer (e.g. maximum of an empty list) are deliberately not tested.
pub fn library_tests(instruction: &str) -> Option<(&'static str, Mode, Vec<TestCase>)> {
    use Value::*;
    let q = instruction.to_lowercase();
    let has = |ws: &[&str]| ws.iter().any(|w| q.contains(w));
    let l = |v: &[i64]| List(v.iter().map(|x| Int(*x)).collect());
    let s = |x: &str| Str(x.into());
    let list_ctx = has(&["list", "tablic", "array", "element", "ciąg"]);
    let t = TestCase::call;
    Some(if has(&["od 1 do 10", "1 do 10", "1 to 10", "1..10"]) && has(&["wypis", "print", "pętl", "loop", "wyświetl"]) {
        ("liczby 1–10", Mode::Program, vec![TestCase { name: "wypisuje 1..10".into(), origin: Origin::Library("liczby 1–10"),
            kind: TestKind::Stdin { input: String::new(), expected: (1..=10).map(|i| i.to_string()).collect::<Vec<_>>().join("\n") } }])
    } else if has(&["silni", "factorial"]) {
        let c = "silnia";
        ("silnia", Mode::Function, vec![t("0! = 1", vec![Int(0)], Int(1), c), t("1! = 1", vec![Int(1)], Int(1), c),
            t("5! = 120", vec![Int(5)], Int(120), c), t("10! = 3628800", vec![Int(10)], Int(3628800), c),
            t("20! (duża wartość)", vec![Int(20)], Int(2432902008176640000), c)])
    } else if has(&["fibonacci"]) {
        let c = "fibonacci";
        ("fibonacci", Mode::Function, vec![t("fib(0)", vec![Int(0)], Int(0), c), t("fib(1)", vec![Int(1)], Int(1), c),
            t("fib(2)", vec![Int(2)], Int(1), c), t("fib(10)", vec![Int(10)], Int(55), c), t("fib(30)", vec![Int(30)], Int(832040), c)])
    } else if has(&["pierwsz", "prime"]) && has(&["liczb", "number", "prime"]) {
        let c = "liczba pierwsza";
        ("liczba pierwsza", Mode::Function, vec![t("2 jest pierwsza", vec![Int(2)], Bool(true), c), t("1 nie jest", vec![Int(1)], Bool(false), c),
            t("0 nie jest", vec![Int(0)], Bool(false), c), t("17 jest", vec![Int(17)], Bool(true), c), t("18 nie jest", vec![Int(18)], Bool(false), c),
            t("25 nie jest (kwadrat)", vec![Int(25)], Bool(false), c), t("7919 jest (duża)", vec![Int(7919)], Bool(true), c)])
    } else if has(&["palindrom"]) {
        let c = "palindrom";
        ("palindrom", Mode::Function, vec![t("kajak", vec![s("kajak")], Bool(true), c), t("abc", vec![s("abc")], Bool(false), c),
            t("jedna litera", vec![s("a")], Bool(true), c), t("abba", vec![s("abba")], Bool(true), c), t("ab", vec![s("ab")], Bool(false), c)])
    } else if has(&["odwr", "reverse"]) && has(&["napis", "tekst", "string", "słow", "łańcuch", "reverse"]) && !list_ctx {
        let c = "odwrócenie napisu";
        ("odwrócenie napisu", Mode::Function, vec![t("abc", vec![s("abc")], s("cba"), c), t("pusty", vec![s("")], s(""), c),
            t("jedna litera", vec![s("a")], s("a"), c), t("palindrom", vec![s("kajak")], s("kajak"), c), t("ze spacją", vec![s("ab cd")], s("dc ba"), c)])
    } else if has(&["nwd", "wspólny dzielnik", "gcd"]) {
        let c = "NWD";
        ("NWD", Mode::Function, vec![t("nwd(12, 18)", vec![Int(12), Int(18)], Int(6), c), t("nwd(7, 13)", vec![Int(7), Int(13)], Int(1), c),
            t("nwd(10, 10)", vec![Int(10), Int(10)], Int(10), c), t("nwd(0, 5)", vec![Int(0), Int(5)], Int(5), c)])
    } else if has(&["sortuj", "posortuj", "sortowan", "sorts", "sort "]) {
        let c = "sortowanie";
        ("sortowanie", Mode::Function, vec![t("[3,1,2]", vec![l(&[3, 1, 2])], l(&[1, 2, 3]), c), t("pusta", vec![l(&[])], l(&[]), c),
            t("jeden element", vec![l(&[5])], l(&[5]), c), t("ujemne i powtórzenia", vec![l(&[0, -3, 5, -3])], l(&[-3, -3, 0, 5]), c)])
    } else if (has(&["największ", "maksim", "max", "largest"])) && list_ctx {
        let c = "maksimum listy";
        ("maksimum listy", Mode::Function, vec![t("kilka elementów", vec![l(&[3, 1, 2])], Int(3), c), t("jeden element", vec![l(&[5])], Int(5), c),
            t("same ujemne", vec![l(&[-4, -2, -9])], Int(-2), c), t("powtórzenia", vec![l(&[7, 7, 1])], Int(7), c),
            t("duże wartości", vec![l(&[1_000_000_000, 999_999_999])], Int(1_000_000_000), c), t("maksimum na końcu", vec![l(&[1, 2, 10])], Int(10), c)])
    } else if (has(&["najmniejsz", "minim", "min", "smallest"])) && list_ctx {
        let c = "minimum listy";
        ("minimum listy", Mode::Function, vec![t("kilka elementów", vec![l(&[3, 1, 2])], Int(1), c), t("jeden element", vec![l(&[5])], Int(5), c),
            t("same ujemne", vec![l(&[-4, -2, -9])], Int(-9), c), t("powtórzenia", vec![l(&[1, 7, 1])], Int(1), c)])
    } else if has(&["sum", "sumuj", "suma", "sumę", "dodaje wszystkie"]) && list_ctx {
        let c = "suma listy";
        ("suma listy", Mode::Function, vec![t("[1,2,3]", vec![l(&[1, 2, 3])], Int(6), c), t("pusta", vec![l(&[])], Int(0), c),
            t("ujemne", vec![l(&[-1, 1, -5])], Int(-5), c), t("jeden element", vec![l(&[42])], Int(42), c)])
    } else if has(&["parzyst", "even"]) {
        let c = "parzystość";
        ("parzystość", Mode::Function, vec![t("4", vec![Int(4)], Bool(true), c), t("7", vec![Int(7)], Bool(false), c),
            t("0", vec![Int(0)], Bool(true), c), t("-2", vec![Int(-2)], Bool(true), c), t("-3", vec![Int(-3)], Bool(false), c)])
    } else if has(&["dodaje dwie", "dodaj dwie", "sumę dwóch", "suma dwóch", "dodawanie dwóch", "add two", "sum of two", "adds two"]) {
        let c = "suma dwóch liczb";
        ("suma dwóch liczb", Mode::Function, vec![t("2 + 3", vec![Int(2), Int(3)], Int(5), c), t("ujemna", vec![Int(-1), Int(1)], Int(0), c),
            t("zera", vec![Int(0), Int(0)], Int(0), c), t("duże", vec![Int(1_000_000), Int(2_345_678)], Int(3_345_678), c), t("obie ujemne", vec![Int(-4), Int(-6)], Int(-10), c)])
    } else {
        return None;
    })
}

/// Examples the user wrote in the request: "silnia(5) = 120", "dla 5 → 120", "dla 2 i 3 wynik 5".
pub fn user_examples(instruction: &str) -> Vec<TestCase> {
    let call = Regex::new(r"\b[A-Za-z_]\w*\(([^()]*)\)\s*(?:==|=|→|->|=>)\s*(\[[^\]]*\]|\x22[^\x22]*\x22|[^\s,;]+)").unwrap();
    let dla = Regex::new(r"(?i)\b(?:dla|for)\s+(\[[^\]]*\]|[^→=\n]+?)\s*(?:→|->|=>|=|zwraca|daje|wynik(?:iem)?|returns)\s*(\[[^\]]*\]|\x22[^\x22]*\x22|[^\s,;]+)").unwrap();
    let mut out = vec![];
    let split_args = |a: &str| -> Option<Vec<Value>> {
        let a = a.trim();
        if a.starts_with('[') {
            return Value::parse(a).map(|v| vec![v]);
        }
        Regex::new(r"\s+(?:i|and)\s+|,\s*").unwrap().split(a).filter(|x| !x.trim().is_empty()).map(Value::parse).collect()
    };
    for c in call.captures_iter(instruction).chain(dla.captures_iter(instruction)) {
        if let (Some(args), Some(exp)) = (split_args(&c[1]), Value::parse(&c[2])) {
            let t = TestCase { name: format!("przykład użytkownika {}", out.len() + 1), kind: TestKind::Call { args, expected: exp }, origin: Origin::User };
            if !out.iter().any(|o: &TestCase| o.kind == t.kind) {
                out.push(t);
            }
        }
    }
    out
}

/// All independent tests for a request: the user's examples first, then the library.
pub fn tests_for(instruction: &str) -> (Mode, Option<&'static str>, Vec<TestCase>) {
    let mut tests = user_examples(instruction);
    let lib = library_tests(instruction);
    let mode = lib.as_ref().map(|l| l.1).unwrap_or(Mode::Function);
    let concept = lib.as_ref().map(|l| l.0);
    if let Some((_, _, cases)) = lib {
        tests.extend(cases);
    }
    (mode, concept, tests)
}

// ───────────────────────── function discovery ─────────────────────────

const HINTS: &[&str] = &["fact", "silni", "fib", "prime", "pierw", "palin", "rev", "odwr", "gcd", "nwd", "sort", "max", "min", "sum", "add", "dodaj", "even", "parz"];

/// Name of the function the tests should call.
pub fn find_function(lang: Language, code: &str) -> Option<String> {
    let pat = match lang {
        Language::Python => r"(?m)^def\s+([A-Za-z_]\w*)\s*\(",
        Language::JavaScript | Language::TypeScript => r"(?m)(?:^|\s)(?:function\s+([A-Za-z_$][\w$]*)\s*\(|(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>))",
        Language::Rust => r"(?m)^\s*(?:pub\s+)?fn\s+([A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(",
        Language::Cpp | Language::C => r"(?m)^[A-Za-z_][\w:<>,\s\*&]*?[\s\*&]([A-Za-z_]\w*)\s*\([^;{)]*\)\s*(?:const\s*)?\{",
        Language::Java => r"(?m)static\s+[\w<>\[\],\s]+?\s([A-Za-z_]\w*)\s*\(",
        _ => return None,
    };
    let re = Regex::new(pat).unwrap();
    let names: Vec<String> = re.captures_iter(code).filter_map(|c| c.get(1).or(c.get(2)).map(|m| m.as_str().to_string()))
        .filter(|n| n != "main" && !n.starts_with("test") && !["if", "while", "for", "switch", "return"].contains(&n.as_str())).collect();
    names.iter().find(|n| HINTS.iter().any(|h| n.to_lowercase().contains(h))).or(names.first()).cloned()
}

// ───────────────────────── running ─────────────────────────

pub struct TestRunner<'a> {
    pub sandbox: &'a Sandbox,
    pub toolchains: &'a Toolchains,
    pub limits: Limits,
}

fn argv(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn whitespace_tokens(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

impl<'a> TestRunner<'a> {
    /// Run `tests` against `code` in `dir` (a fresh task directory). The code file is written there.
    pub fn run(&self, lang: Language, code: &str, tests: &[TestCase], dir: &Path) -> TestReport {
        let program_tests: Vec<&TestCase> = tests.iter().filter(|t| matches!(t.kind, TestKind::Stdin { .. })).collect();
        let call_tests: Vec<&TestCase> = tests.iter().filter(|t| matches!(t.kind, TestKind::Call { .. })).collect();
        let mut report = TestReport { outcomes: vec![], error: None, exec: None };
        if !program_tests.is_empty() {
            self.run_program_tests(lang, code, &program_tests, dir, &mut report);
        }
        if !call_tests.is_empty() && report.error.is_none() {
            self.run_call_tests(lang, code, &call_tests, dir, &mut report);
        }
        report
    }

    fn compile(&self, lang: Language, source: &str, dir: &Path) -> Result<super::toolchain::BuildPlan, Diagnosis> {
        let plan = self.toolchains.plan(lang, source).map_err(|e| Diagnosis::new(FailureKind::EnvironmentMissing, e))?;
        if let Some(c) = &plan.compile {
            let r = self.sandbox.run(&ExecSpec { label: format!("kompilacja {source}"), ..ExecSpec::new(&argv(c), dir, Limits::for_compiler()) });
            if !r.ok() {
                return Err(analyze::compile_failure(lang, &r));
            }
        }
        Ok(plan)
    }

    fn run_program_tests(&self, lang: Language, code: &str, tests: &[&TestCase], dir: &Path, report: &mut TestReport) {
        let src = lang.source_file();
        let _ = std::fs::write(dir.join(src), code);
        let plan = match self.compile(lang, src, dir) {
            Ok(p) => p,
            Err(d) => {
                report.error = Some(d);
                return;
            }
        };
        for t in tests {
            let TestKind::Stdin { input, expected } = &t.kind else { continue };
            let mut spec = ExecSpec::new(&argv(&plan.run), dir, self.limits.clone());
            spec.stdin = Some(input.clone());
            spec.label = format!("test {}", t.name);
            let r = self.sandbox.run(&spec);
            let (passed, detail) = if !r.ok() {
                (false, analyze::run_failure(lang, &r).summary)
            } else if whitespace_tokens(&r.stdout) == whitespace_tokens(expected) {
                (true, "ok".into())
            } else {
                (false, format!("oczekiwano {:?}, otrzymano {:?}", expected.replace('\n', " "), r.stdout.trim().replace('\n', " ").chars().take(120).collect::<String>()))
            };
            report.outcomes.push(TestOutcome { name: t.name.clone(), passed, detail });
            report.exec = Some(r);
        }
    }

    fn run_call_tests(&self, lang: Language, code: &str, tests: &[&TestCase], dir: &Path, report: &mut TestReport) {
        let Some(func) = find_function(lang, code) else {
            report.error = Some(Diagnosis::new(FailureKind::RequirementMismatch, "kod nie definiuje funkcji, którą można przetestować"));
            return;
        };
        let cases: Vec<(&TestCase, &Vec<Value>, &Value)> = tests.iter().filter_map(|t| match &t.kind {
            TestKind::Call { args, expected } => Some((*t, args, expected)),
            _ => None,
        }).collect();
        let result = match lang {
            Language::Python => self.harness_python(code, &func, &cases, dir),
            Language::JavaScript => self.harness_js(code, &func, &cases, dir),
            Language::Rust => self.harness_rust(code, &func, &cases, dir, false)
                .or_else(|d| if d.kind == FailureKind::CompileError && d.summary.contains("E0308") { self.harness_rust(code, &func, &cases, dir, true) } else { Err(d) }),
            Language::Cpp | Language::C => self.harness_c_family(lang, code, &func, &cases, dir),
            Language::Java => self.harness_java(code, &func, &cases, dir),
            other => Err(Diagnosis::new(FailureKind::EnvironmentMissing, format!("testy funkcji w {} nie są jeszcze obsługiwane", other.name()))),
        };
        match result {
            Ok((exec, lines)) => {
                if lines.is_empty() && exec.stderr.contains("AETHER_LOAD_ERROR") {
                    let kind = if exec.stderr.contains("AETHER_LOAD_ERROR SyntaxError") || exec.stderr.contains("AETHER_LOAD_ERROR IndentationError") { FailureKind::CompileError } else { FailureKind::RuntimeError };
                    let mut d = analyze::run_failure(lang, &exec);
                    d.kind = kind;
                    report.error = Some(d);
                    report.exec = Some(exec);
                    return;
                }
                for (i, (t, _, exp)) in cases.iter().enumerate() {
                    let found = lines.iter().find(|(n, _, _)| *n == i);
                    let (passed, detail) = match found {
                        Some((_, true, _)) => (true, "ok".to_string()),
                        Some((_, false, got)) => (false, format!("oczekiwano {}, otrzymano {}", exp.show(), got)),
                        None => (false, if exec.ok() { "test się nie wykonał".into() } else { analyze::run_failure(lang, &exec).summary }),
                    };
                    report.outcomes.push(TestOutcome { name: t.name.clone(), passed, detail });
                }
                report.exec = Some(exec);
            }
            Err(d) => report.error = Some(d),
        }
    }

    /// Run a harness and collect `AETHER_TEST <i> PASS|FAIL <got>` lines.
    fn run_harness(&self, lang: Language, source: &str, dir: &Path) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        let plan = self.compile(lang, source, dir)?;
        let r = self.sandbox.run(&ExecSpec { label: format!("testy {source}"), ..ExecSpec::new(&argv(&plan.run), dir, self.limits.clone()) });
        Ok(parse_harness_output(r))
    }

    fn harness_python(&self, code: &str, func: &str, cases: &[(&TestCase, &Vec<Value>, &Value)], dir: &Path) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        std::fs::write(dir.join("solution.py"), code).map_err(io)?;
        let mut h = String::from("import sys, math\nns = {'__name__': 'solution'}\ntry:\n    exec(compile(open('solution.py').read(), 'solution.py', 'exec'), ns)\nexcept BaseException as e:\n    print('AETHER_LOAD_ERROR', type(e).__name__, e, file=sys.stderr); raise\n");
        h.push_str(&format!("f = ns[{func:?}]\ndef eq(a, b):\n    if isinstance(a, float) or isinstance(b, float):\n        try: return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)\n        except TypeError: return False\n    if isinstance(a, tuple): a = list(a)\n    return a == b\n"));
        for (i, (_, args, exp)) in cases.iter().enumerate() {
            h.push_str(&format!("try:\n    r = f({})\n    print('AETHER_TEST {i}', 'PASS' if eq(r, {}) else 'FAIL ' + repr(r)[:100])\nexcept BaseException as e:\n    print('AETHER_TEST {i} FAIL', type(e).__name__ + ':', str(e)[:100])\n",
                args.iter().map(Value::py).collect::<Vec<_>>().join(", "), exp.py()));
        }
        std::fs::write(dir.join("aether_test.py"), h).map_err(io)?;
        self.run_harness(Language::Python, "aether_test.py", dir)
    }

    fn harness_js(&self, code: &str, func: &str, cases: &[(&TestCase, &Vec<Value>, &Value)], dir: &Path) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        std::fs::write(dir.join("solution.js"), code).map_err(io)?;
        let mut h = format!("const src = require('fs').readFileSync('solution.js', 'utf8');\nconst f = new Function('require', 'module', src + '\\n;return typeof {func} !== \"undefined\" ? {func} : undefined;')(require, {{exports: {{}}}});\n");
        h.push_str("const eq = (a, b) => (typeof a === 'number' && typeof b === 'number') ? Math.abs(a - b) < 1e-9 : JSON.stringify(a) === JSON.stringify(b);\n");
        for (i, (_, args, exp)) in cases.iter().enumerate() {
            h.push_str(&format!("try {{ const r = f({}); console.log('AETHER_TEST {i} ' + (eq(r, {}) ? 'PASS' : 'FAIL ' + String(JSON.stringify(r)).slice(0, 100))); }} catch (e) {{ console.log('AETHER_TEST {i} FAIL ' + String(e).slice(0, 100)); }}\n",
                args.iter().map(Value::js).collect::<Vec<_>>().join(", "), exp.js()));
        }
        std::fs::write(dir.join("aether_test.js"), h).map_err(io)?;
        self.run_harness(Language::JavaScript, "aether_test.js", dir)
    }

    fn harness_rust(&self, code: &str, func: &str, cases: &[(&TestCase, &Vec<Value>, &Value)], dir: &Path, slices: bool) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        // the user's code and the tests in one crate: private functions stay callable; libtest isolates panics
        let mut h = format!("#![allow(dead_code, unused)]\n{code}\n\nfn main() {{\n    let tests: Vec<(usize, Box<dyn Fn() -> String + std::panic::RefUnwindSafe>, Vec<&str>)> = vec![\n");
        for (i, (_, args, exp)) in cases.iter().enumerate() {
            let forms = exp.rust_debug_forms().iter().map(|f| format!("{f:?}")).collect::<Vec<_>>().join(", ");
            h.push_str(&format!("        ({i}, Box::new(|| format!(\"{{:?}}\", {func}({}))), vec![{forms}]),\n",
                args.iter().map(|a| a.rust_arg(slices)).collect::<Vec<_>>().join(", ")));
        }
        h.push_str("    ];\n    std::panic::set_hook(Box::new(|_| {}));\n    for (i, f, ok) in tests {\n        match std::panic::catch_unwind(|| f()) {\n            Ok(got) => println!(\"AETHER_TEST {} {}\", i, if ok.contains(&got.as_str()) { \"PASS\".to_string() } else { format!(\"FAIL {}\", got.chars().take(100).collect::<String>()) }),\n            Err(_) => println!(\"AETHER_TEST {} FAIL panic\", i),\n        }\n    }\n}\n");
        // the user's own `fn main` would clash with the harness: rename it
        let h = Regex::new(r"(?m)^(\s*(?:pub\s+)?)fn\s+main\s*\(").unwrap().replacen(&h, 1, "${1}fn __aether_user_main(").into_owned();
        let h = if h.matches("fn main(").count() == 0 { h.replace("fn __aether_user_main(", "fn main(") } else { h };
        std::fs::write(dir.join("aether_test.rs"), h).map_err(io)?;
        self.run_harness(Language::Rust, "aether_test.rs", dir)
    }

    fn harness_c_family(&self, lang: Language, code: &str, func: &str, cases: &[(&TestCase, &Vec<Value>, &Value)], dir: &Path) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        let (sol, harness) = if lang == Language::Cpp { ("solution.cpp", "aether_test.cpp") } else { ("solution.c", "aether_test.c") };
        std::fs::write(dir.join(sol), code).map_err(io)?;
        let mut h = format!("#define main aether_user_main\n#include \"{sol}\"\n#undef main\n");
        if lang == Language::Cpp {
            h.push_str("#include <iostream>\n#include <cmath>\n#include <type_traits>\ntemplate<class T> bool aeq(const T& a, const T& b) { if constexpr (std::is_floating_point_v<T>) return std::fabs(a - b) < 1e-9; else return a == b; }\n");
            h.push_str("template<class T> void show(const T& r) { if constexpr (requires { std::cout << r; }) std::cout << r; else std::cout << \"(inna wartość)\"; }\nint main() {\n");
            for (i, (_, args, exp)) in cases.iter().enumerate() {
                h.push_str(&format!("  try {{ auto r = {func}({}); decltype(r) e = {}; if (aeq(r, e)) std::cout << \"AETHER_TEST {i} PASS\\n\"; else {{ std::cout << \"AETHER_TEST {i} FAIL \"; show(r); std::cout << \"\\n\"; }} }} catch (...) {{ std::cout << \"AETHER_TEST {i} FAIL wyjątek\\n\"; }}\n",
                    args.iter().map(Value::cpp).collect::<Vec<_>>().join(", "), exp.cpp()));
            }
        } else {
            h.push_str("#include <stdio.h>\n#include <string.h>\n#include <math.h>\n#include <stdbool.h>\nint main(void) {\n");
            for (i, (_, args, exp)) in cases.iter().enumerate() {
                let a: Vec<String> = args.iter().map(|v| match v {
                    Value::List(items) => format!("(long long[]){{{}}}, {}", if items.is_empty() { "0".into() } else { items.iter().map(Value::cpp).collect::<Vec<_>>().join(", ") }, items.len()),
                    Value::Bool(b) => (if *b { "1" } else { "0" }).into(),
                    other => other.cpp(),
                }).collect();
                let check = match exp {
                    Value::Str(s) => format!("strcmp(r, {}) == 0", serde_json::to_string(s).unwrap()),
                    Value::Float(f) => format!("fabs((double)r - {f:?}) < 1e-9"),
                    Value::Bool(b) => format!("(!!r) == {}", if *b { 1 } else { 0 }),
                    other => format!("r == {}", other.cpp()),
                };
                let show = if matches!(exp, Value::Str(_)) { "printf(\"%s\", r)" } else if matches!(exp, Value::Float(_)) { "printf(\"%g\", (double)r)" } else { "printf(\"%lld\", (long long)r)" };
                h.push_str(&format!("  {{ __auto_type r = {func}({}); if ({check}) printf(\"AETHER_TEST {i} PASS\\n\"); else {{ printf(\"AETHER_TEST {i} FAIL \"); {show}; printf(\"\\n\"); }} fflush(stdout); }}\n", a.join(", ")));
            }
        }
        h.push_str("  return 0;\n}\n");
        std::fs::write(dir.join(harness), h).map_err(io)?;
        self.run_harness(lang, harness, dir)
    }

    fn harness_java(&self, code: &str, func: &str, cases: &[(&TestCase, &Vec<Value>, &Value)], dir: &Path) -> Result<(ExecResult, Vec<(usize, bool, String)>), Diagnosis> {
        let class = Regex::new(r"(?m)(?:public\s+)?(?:final\s+)?class\s+([A-Za-z_]\w*)").unwrap().captures(code).map(|c| c[1].to_string())
            .ok_or_else(|| Diagnosis::new(FailureKind::RequirementMismatch, "kod Javy nie definiuje klasy"))?;
        if class == "AetherTest" {
            return Err(Diagnosis::new(FailureKind::RequirementMismatch, "zarezerwowana nazwa klasy"));
        }
        std::fs::write(dir.join(format!("{class}.java")), code).map_err(io)?;
        let mut h = String::from("import java.util.*;\npublic class AetherTest {\n  static String s(Object o) { if (o instanceof int[] a) return Arrays.toString(a); if (o instanceof long[] a) return Arrays.toString(a); if (o instanceof double[] a) return Arrays.toString(a); if (o instanceof Object[] a) return Arrays.toString(a); return String.valueOf(o); }\n  public static void main(String[] args) {\n");
        for (i, (_, a, exp)) in cases.iter().enumerate() {
            let forms = exp.java_shown().iter().map(|f| serde_json::to_string(f).unwrap()).collect::<Vec<_>>().join(", ");
            h.push_str(&format!("    try {{ String r = s({class}.{func}({})); System.out.println(\"AETHER_TEST {i} \" + (Arrays.asList({forms}).contains(r) ? \"PASS\" : \"FAIL \" + r)); }} catch (Throwable e) {{ System.out.println(\"AETHER_TEST {i} FAIL \" + e); }}\n",
                a.iter().map(Value::java).collect::<Vec<_>>().join(", ")));
        }
        h.push_str("  }\n}\n");
        std::fs::write(dir.join("AetherTest.java"), h).map_err(io)?;
        // javac compiles both files (the harness references the user's class)
        let plan = self.toolchains.plan(Language::Java, "AetherTest.java").map_err(|e| Diagnosis::new(FailureKind::EnvironmentMissing, e))?;
        let mut compile = plan.compile.clone().unwrap();
        compile.push(format!("{class}.java"));
        let r = self.sandbox.run(&ExecSpec { label: "kompilacja Java".into(), ..ExecSpec::new(&argv(&compile), dir, Limits::for_compiler()) });
        if !r.ok() {
            return Err(analyze::compile_failure(Language::Java, &r));
        }
        let mut lim = self.limits.clone();
        lim.memory_mb = lim.memory_mb.max(768);
        let r = self.sandbox.run(&ExecSpec { label: "testy Java".into(), ..ExecSpec::new(&argv(&plan.run), dir, lim) });
        Ok(parse_harness_output(r))
    }
}

fn io(e: std::io::Error) -> Diagnosis {
    Diagnosis::new(FailureKind::SandboxError, e.to_string())
}

fn parse_harness_output(r: ExecResult) -> (ExecResult, Vec<(usize, bool, String)>) {
    let mut lines = vec![];
    for l in r.stdout.lines() {
        let Some(rest) = l.strip_prefix("AETHER_TEST ") else { continue };
        let mut it = rest.splitn(3, ' ');
        let (Some(i), Some(verdict)) = (it.next().and_then(|i| i.parse().ok()), it.next()) else { continue };
        lines.push((i, verdict == "PASS", it.next().unwrap_or("").to_string()));
    }
    (r, lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_and_examples() {
        assert_eq!(Value::parse("[1, 2, 3]"), Some(Value::List(vec![Value::Int(1), Value::Int(2), Value::Int(3)])));
        assert_eq!(Value::parse("\"abc\""), Some(Value::Str("abc".into())));
        assert_eq!(Value::parse("prawda"), Some(Value::Bool(true)));
        let ex = user_examples("Napisz funkcję silnia, np. silnia(5) = 120 oraz dla 3 → 6");
        assert_eq!(ex.len(), 2);
        assert_eq!(ex[0].kind, TestKind::Call { args: vec![Value::Int(5)], expected: Value::Int(120) });
        assert_eq!(user_examples("dla 2 i 3 wynik 5")[0].kind, TestKind::Call { args: vec![Value::Int(2), Value::Int(3)], expected: Value::Int(5) });
    }

    #[test]
    fn library_matches_requests() {
        assert_eq!(library_tests("Napisz funkcję w Pythonie, która zwraca największy element listy").unwrap().0, "maksimum listy");
        assert_eq!(library_tests("Napisz funkcję w Pythonie, która odwraca napis").unwrap().0, "odwrócenie napisu");
        assert_eq!(library_tests("Napisz funkcję, która sprawdza, czy liczba jest pierwsza").unwrap().0, "liczba pierwsza");
        assert_eq!(library_tests("Napisz funkcję w Pythonie, która dodaje dwie liczby").unwrap().0, "suma dwóch liczb");
        assert_eq!(library_tests("Napisz pętlę w Pythonie, która wypisuje liczby od 1 do 10").unwrap().1, Mode::Program);
        assert!(library_tests("napisz serwer HTTP").is_none());
    }

    #[test]
    fn finds_the_function_under_test() {
        assert_eq!(find_function(Language::Python, "import x\ndef helper(a):\n  pass\ndef factorial(n):\n  return 1").as_deref(), Some("factorial"));
        assert_eq!(find_function(Language::JavaScript, "const reverse = (s) => s.split('').reverse().join('');").as_deref(), Some("reverse"));
        assert_eq!(find_function(Language::Rust, "fn main() {}\npub fn is_prime(n: u64) -> bool { true }").as_deref(), Some("is_prime"));
        assert_eq!(find_function(Language::Cpp, "#include <vector>\nint max_of(const std::vector<int>& v) {\n return 0; }\nint main() { }").as_deref(), Some("max_of"));
        assert_eq!(find_function(Language::Java, "public class Main { public static int add(int a, int b) { return a + b; } }").as_deref(), Some("add"));
    }

    fn runner_env(tag: &str) -> Option<(Sandbox, Toolchains, std::path::PathBuf)> {
        let mut sb = Sandbox::detect();
        if !sb.available() {
            assert!(std::env::var("AETHER_ALLOW_NO_SANDBOX").is_ok(), "piaskownica niedostępna: {}", sb.isolation.describe());
            return None;
        }
        let tc = Toolchains::detect();
        tc.configure(&mut sb);
        let d = std::env::temp_dir().join(format!("aether-tr-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Some((sb, tc, d))
    }

    /// Correct implementations pass and buggy ones fail — in every language with a toolchain here.
    #[test]
    fn harnesses_tell_correct_from_buggy_code() {
        let Some((sb, tc, d)) = runner_env("h") else { return };
        let tr = TestRunner { sandbox: &sb, toolchains: &tc, limits: Limits::default() };
        let (_, _, tests) = tests_for("funkcja, która zwraca największy element listy");
        let impls: &[(Language, &str, &str)] = &[
            (Language::Python, "def largest(xs):\n    return max(xs)\n", "def largest(xs):\n    return xs[0]\n"),
            (Language::JavaScript, "function largest(xs) { return Math.max(...xs); }", "function largest(xs) { return xs[0]; }"),
            (Language::Rust, "fn largest(xs: &[i64]) -> i64 { *xs.iter().max().unwrap() }\nfn main() {}", "fn largest(xs: Vec<i64>) -> i64 { xs[0] }"),
            (Language::Cpp, "#include <vector>\n#include <algorithm>\nlong long largest(const std::vector<long long>& v) { return *std::max_element(v.begin(), v.end()); }", "#include <vector>\nlong long largest(std::vector<long long> v) { return v[0]; }"),
            (Language::C, "long long largest(long long* a, int n) { long long m = a[0]; for (int i = 1; i < n; i++) if (a[i] > m) m = a[i]; return m; }", "long long largest(long long* a, int n) { return a[0]; }"),
            (Language::Java, "public class Main { public static int largest(int[] a) { int m = a[0]; for (int x : a) m = Math.max(m, x); return m; } }", "public class Main { public static int largest(int[] a) { return a[0]; } }"),
        ];
        for (lang, good, bad) in impls {
            if tc.supports(*lang).is_err() {
                continue;
            }
            let dg = d.join(format!("{}-good", lang.name().replace('+', "p")));
            std::fs::create_dir_all(&dg).unwrap();
            let r = tr.run(*lang, good, &tests, &dg);
            assert!(r.all_passed(), "{} poprawna: {:?} {:?}", lang.name(), r.error, r.outcomes);
            let db = d.join(format!("{}-bad", lang.name().replace('+', "p")));
            std::fs::create_dir_all(&db).unwrap();
            let r = tr.run(*lang, bad, &tests, &db);
            assert!(!r.all_passed() && r.error.is_none(), "{} błędna: {:?} {:?}", lang.name(), r.error, r.outcomes);
            assert!(r.passed() >= 1 && r.failed() >= 1, "{}: część testów przechodzi przypadkiem, część nie", lang.name());
        }
    }

    #[test]
    fn program_tests_and_failure_kinds() {
        let Some((sb, tc, d)) = runner_env("p") else { return };
        let tr = TestRunner { sandbox: &sb, toolchains: &tc, limits: Limits { time_ms: 2000, ..Default::default() } };
        let (mode, _, tests) = tests_for("Napisz pętlę w Pythonie, która wypisuje liczby od 1 do 10");
        assert_eq!(mode, Mode::Program);
        assert!(tr.run(Language::Python, "for i in range(1, 11):\n    print(i)\n", &tests, &d).all_passed());
        assert!(!tr.run(Language::Python, "for i in range(10):\n    print(i)\n", &tests, &d).all_passed());
        let (_, _, ft) = tests_for("funkcja licząca silnię");
        let r = tr.run(Language::Python, "def silnia(n):\n    while True: pass\n", &ft, &d);
        assert!(r.outcomes.iter().all(|o| !o.passed));
        let r = tr.run(Language::Python, "def silnia(n)\n    return 1\n", &ft, &d);
        assert_eq!(r.error.unwrap().kind, FailureKind::CompileError);
        let r = tr.run(Language::Cpp, "int silnia(int n) { return n * undefined; }", &ft, &d);
        assert_eq!(r.error.unwrap().kind, FailureKind::CompileError);
        let r = tr.run(Language::Python, "x = 1\n", &ft, &d);
        assert_eq!(r.error.unwrap().kind, FailureKind::RequirementMismatch);
    }
}
