//! Code Testing Loop:
//!
//!   TASK → ANALYZE → PLAN → GENERATE → CREATE FILES → COMPILE → RUN → TEST → ANALYZE
//!        → success? report : DIAGNOSE → FIX (regenerate with the error) → RETEST   (bounded)
//!
//! Code is "verified" only when independent tests pass. Compiling, or running without a crash,
//! is reported as exactly that. The loop is bounded by attempts and total time.
use super::analyze::{self, Diagnosis, FailureKind};
use super::planner::Plan;
use super::sandbox::{ExecResult, ExecSpec, Limits, Sandbox};
use super::testrun::{self, Mode, TestCase, TestReport, TestRunner};
use super::toolchain::{Language, Toolchains};
use crate::generate::{GenRequest, Generator, Prompt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Where candidate code comes from (the model in AIM; a scripted double in tests).
pub trait CodeSource {
    /// `n` candidate programs for the task; `feedback` + `previous` describe the last failed attempt.
    fn propose(&mut self, instruction: &str, lang: Language, feedback: Option<&str>, previous: Option<&str>, n: usize, deadline: Instant) -> Vec<String>;
}

/// The language model as a code source.
pub struct ModelSource<'a> {
    pub generator: &'a mut dyn Generator,
    pub max_tokens: usize,
}

impl CodeSource for ModelSource<'_> {
    fn propose(&mut self, instruction: &str, lang: Language, feedback: Option<&str>, previous: Option<&str>, n: usize, deadline: Instant) -> Vec<String> {
        let instruction = match feedback {
            Some(f) => format!("{instruction}\n\nPoprzednia wersja nie przeszła sprawdzenia — {f}\nPopraw kod."),
            None => instruction.to_string(),
        };
        let req = GenRequest {
            prompt: Prompt::Code { language: lang.name().to_string(), instruction, base: previous.map(str::to_string) },
            n, regen: n, temperature: 0.7, two_temperatures: true, max_tokens: self.max_tokens, deadline,
        };
        self.generator.generate(&req, &mut |_, _| {}).candidates.into_iter()
            .map(|c| crate::codecheck::extract(&c.text)).filter(|c| !c.trim().is_empty()).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Budget {
    /// generate → test rounds (the first attempt + fixes)
    pub max_attempts: usize,
    pub candidates_per_attempt: usize,
    pub max_total_ms: u64,
    pub run_limits: Limits,
}

impl Budget {
    /// From the effort profile: more effort = more candidates and more fix rounds.
    pub fn from_effort(p: &crate::effort::Profile) -> Budget {
        Budget {
            max_attempts: 1 + p.regen.min(4),
            candidates_per_attempt: p.candidates.max(1),
            max_total_ms: (p.time_budget_ms * 3).max(5_000),
            run_limits: Limits { time_ms: 3_000, memory_mb: 256, ..Default::default() },
        }
    }
}

/// How well the final code is backed by evidence.
#[derive(Debug, Clone, PartialEq)]
pub enum Verification {
    /// every independent test passed
    Verified { tests: usize },
    Partial { passed: usize, total: usize },
    /// no independent tests exist for this task: the program only ran (or compiled)
    RanOnly { ran_ok: bool, note: String },
    Failed(Diagnosis),
    EnvironmentMissing(String),
    NoCode,
}

#[derive(Debug, Clone)]
pub struct Evaluation {
    pub code: String,
    pub tests: Option<TestReport>,
    /// used when there are no tests: compile + plain run
    pub run: Option<ExecResult>,
    pub diagnosis: Option<Diagnosis>,
    pub dir: PathBuf,
}

impl Evaluation {
    fn score(&self) -> (u8, usize, u8) {
        let passed = self.tests.as_ref().map(|t| t.passed()).unwrap_or(0);
        let all = self.tests.as_ref().is_some_and(|t| t.all_passed()) as u8;
        let runs = match &self.diagnosis { None => 2, Some(d) if d.kind != FailureKind::CompileError => 1, _ => 0 };
        (all, passed, runs)
    }
}

#[derive(Debug, Clone)]
pub struct Attempt {
    pub number: usize,
    pub evaluations: Vec<Evaluation>,
    pub best: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CodeOutcome {
    pub language: Language,
    pub plan: Plan,
    pub tests: Vec<TestCase>,
    pub concept: Option<&'static str>,
    pub attempts: Vec<Attempt>,
    pub verification: Verification,
    pub code: Option<String>,
    pub dir: Option<PathBuf>,
    pub elapsed_ms: u64,
}

impl CodeOutcome {
    pub fn best(&self) -> Option<&Evaluation> {
        self.attempts.iter().flat_map(|a| a.best.map(|b| &a.evaluations[b])).max_by_key(|e| e.score())
    }

    /// Short honest status line.
    pub fn status_line(&self) -> String {
        match &self.verification {
            Verification::Verified { tests } => format!("✔ kod przeszedł wszystkie {tests} niezależne testy (kompilacja i uruchomienie w piaskownicy)"),
            Verification::Partial { passed, total } => format!("✘ kod przechodzi {passed} z {total} testów — nie jest poprawny"),
            Verification::RanOnly { ran_ok: true, note } => format!("◐ kod uruchomił się bez błędu, ale nie mam niezależnych testów dla tego zadania ({note})"),
            Verification::RanOnly { ran_ok: false, note } => format!("✘ kod nie działa: {note}"),
            Verification::Failed(d) => format!("✘ {}: {}", d.kind.describe(), d.summary),
            Verification::EnvironmentMissing(m) => format!("✘ nie mogę sprawdzić kodu: {m}"),
            Verification::NoCode => "✘ model nie wygenerował kodu".into(),
        }
    }
}

pub enum CoderEvent<'a> {
    Plan(&'a Plan),
    Candidate { attempt: usize, index: usize, total: usize, summary: String },
}

pub struct Coder<'a> {
    pub sandbox: &'a Sandbox,
    pub toolchains: &'a Toolchains,
    /// parent directory for task directories (inside the user's workspace)
    pub work_root: PathBuf,
}

impl<'a> Coder<'a> {
    pub fn solve(&self, source: &mut dyn CodeSource, instruction: &str, lang: Language, budget: &Budget,
                 on: &mut dyn FnMut(CoderEvent)) -> CodeOutcome {
        let t0 = Instant::now();
        let deadline = t0 + Duration::from_millis(budget.max_total_ms);
        let (mode, concept, tests) = testrun::tests_for(instruction);
        let compiled = self.toolchains.plan(lang, lang.source_file()).map(|p| p.compile.is_some()).unwrap_or(false);
        let mut plan = Plan::for_code(instruction, compiled, tests.len());
        let mut out = CodeOutcome { language: lang, plan: plan.clone(), tests: tests.clone(), concept, attempts: vec![],
                                    verification: Verification::NoCode, code: None, dir: None, elapsed_ms: 0 };
        plan.done("Analiza wymagań", &format!("{}, {}{}", lang.name(), if mode == Mode::Program { "program" } else { "funkcja" },
                                                 concept.map(|c| format!(", zadanie: {c}")).unwrap_or_default()));
        if let Err(missing) = self.toolchains.supports(lang) {
            plan.fail("Generowanie kodu", &missing);
            plan.skip_remaining("brak środowiska");
            out.verification = Verification::EnvironmentMissing(missing);
            out.plan = plan;
            return out;
        }
        if !self.sandbox.available() {
            let m = format!("piaskownica {}", self.sandbox.isolation.describe());
            plan.skip_remaining(&m);
            out.verification = Verification::EnvironmentMissing(m);
            out.plan = plan;
            return out;
        }
        plan.done("Przygotowanie testów", &if tests.is_empty() { "brak — zadanie spoza biblioteki testów i bez przykładów".to_string() } else {
            format!("{} z przykładów użytkownika, {} z biblioteki", tests.iter().filter(|t| t.origin == testrun::Origin::User).count(),
                    tests.iter().filter(|t| t.origin != testrun::Origin::User).count())
        });
        on(CoderEvent::Plan(&plan));
        let runner = TestRunner { sandbox: self.sandbox, toolchains: self.toolchains, limits: budget.run_limits.clone() };
        let (mut feedback, mut previous): (Option<String>, Option<String>) = (None, None);

        for attempt in 1..=budget.max_attempts {
            if Instant::now() >= deadline {
                plan.skip_remaining("limit czasu zadania");
                break;
            }
            let gen_step = if attempt == 1 { "Generowanie kodu".to_string() } else { format!("Generowanie poprawki (próba {attempt})") };
            plan.start(&gen_step);
            let cands = source.propose(instruction, lang, feedback.as_deref(), previous.as_deref(), budget.candidates_per_attempt, deadline);
            let mut uniq: Vec<String> = vec![];
            for c in cands {
                if !uniq.iter().any(|u| u.trim() == c.trim()) {
                    uniq.push(c);
                }
            }
            if uniq.is_empty() {
                plan.fail(&gen_step, "model nie zwrócił kodu");
                break;
            }
            plan.done(&gen_step, &format!("{} wariantów", uniq.len()));
            plan.done("Zapis plików", "");
            let mut evals = vec![];
            for (i, code) in uniq.iter().enumerate() {
                if Instant::now() >= deadline && !evals.is_empty() {
                    break;
                }
                let dir = self.work_root.join(format!("proba{attempt}-wariant{}", i + 1));
                let _ = std::fs::create_dir_all(&dir);
                let ev = self.evaluate(&runner, lang, code, &tests, &dir, &budget.run_limits);
                on(CoderEvent::Candidate { attempt, index: i + 1, total: uniq.len(), summary: summarize(&ev) });
                let perfect = ev.tests.as_ref().is_some_and(|t| t.all_passed());
                evals.push(ev);
                if perfect {
                    break; // a verified candidate: no need to test the rest
                }
            }
            let best = (0..evals.len()).max_by_key(|&i| evals[i].score());
            let b = best.map(|i| evals[i].clone());
            out.attempts.push(Attempt { number: attempt, evaluations: evals, best });
            let Some(b) = b else { break };
            let comp_step = if attempt == 1 { "Kompilacja".to_string() } else { format!("Kompilacja (próba {attempt})") };
            let test_step = if attempt == 1 { "Uruchomienie testów".to_string() } else { format!("Uruchomienie testów (próba {attempt})") };
            match &b.diagnosis {
                Some(d) if d.kind == FailureKind::CompileError => {
                    plan.fail(&comp_step, &d.summary);
                    plan.skip(&test_step, "kod się nie kompiluje");
                }
                _ => {
                    if compiled {
                        plan.done(&comp_step, "ok");
                    }
                    match (&b.tests, &b.diagnosis) {
                        (Some(t), _) if t.all_passed() => plan.done(&test_step, &format!("{}/{} zaliczonych", t.passed(), t.outcomes.len())),
                        (Some(t), Some(d)) if !t.outcomes.is_empty() => plan.fail(&test_step, &format!("{}/{} zaliczonych — {}", t.passed(), t.outcomes.len(), d.summary)),
                        (_, Some(d)) => plan.fail(&test_step, &d.summary),
                        (_, None) => plan.done(&test_step, "uruchomiony bez błędu (bez testów)"),
                    }
                }
            }
            let solved = b.tests.as_ref().is_some_and(|t| t.all_passed()) || (tests.is_empty() && b.diagnosis.is_none());
            if solved {
                break;
            }
            if attempt < budget.max_attempts && Instant::now() < deadline {
                let d = b.diagnosis.clone().unwrap_or_else(|| Diagnosis::new(FailureKind::TestFailure, "testy niezaliczone"));
                plan.replan_after_failure(attempt, &d.summary, compiled);
                feedback = Some(d.feedback());
                previous = Some(b.code.clone());
                on(CoderEvent::Plan(&plan));
            } else {
                plan.skip_remaining("wyczerpany limit prób");
            }
        }

        plan.start("Analiza wyników");
        let best = out.best().cloned();
        out.verification = match &best {
            None => Verification::NoCode,
            Some(e) => match (&e.tests, &e.diagnosis) {
                (Some(t), _) if t.all_passed() => Verification::Verified { tests: t.outcomes.len() },
                (Some(t), Some(d)) if t.passed() > 0 && d.kind == FailureKind::TestFailure => Verification::Partial { passed: t.passed(), total: t.outcomes.len() },
                (Some(_), Some(d)) => Verification::Failed(d.clone()),
                (None, None) => Verification::RanOnly { ran_ok: true, note: e.run.as_ref().map(|r| format!("kod wyjścia {}", r.exit_code.unwrap_or(0))).unwrap_or_default() },
                (None, Some(d)) => if d.kind == FailureKind::CompileError { Verification::Failed(d.clone()) } else { Verification::RanOnly { ran_ok: false, note: format!("{}: {}", d.kind.describe(), d.summary) } },
                (Some(_), None) => Verification::Failed(Diagnosis::new(FailureKind::TestFailure, "testy nie dały wyniku")),
            },
        };
        plan.done("Analiza wyników", &out.status_line());
        plan.done("Raport", "");
        out.code = best.as_ref().map(|e| e.code.clone());
        out.dir = best.as_ref().map(|e| e.dir.clone());
        out.plan = plan;
        out.elapsed_ms = t0.elapsed().as_millis() as u64;
        out
    }

    fn evaluate(&self, runner: &TestRunner, lang: Language, code: &str, tests: &[TestCase], dir: &Path, limits: &Limits) -> Evaluation {
        if !tests.is_empty() {
            let r = runner.run(lang, code, tests, dir);
            let d = r.diagnosis();
            return Evaluation { code: code.into(), tests: Some(r), run: None, diagnosis: d, dir: dir.into() };
        }
        // no independent tests: compile and run once (with empty input) — evidence of running, not of correctness
        let mut ev = Evaluation { code: code.into(), tests: None, run: None, diagnosis: None, dir: dir.into() };
        let plan = match self.toolchains.plan(lang, lang.source_file()) {
            Ok(p) => p,
            Err(e) => {
                ev.diagnosis = Some(Diagnosis::new(FailureKind::EnvironmentMissing, e));
                return ev;
            }
        };
        let _ = std::fs::write(dir.join(&plan.source), code);
        fn argv(v: &[String]) -> Vec<&str> { v.iter().map(String::as_str).collect() }
        if let Some(check) = plan.check.as_ref().or(plan.compile.as_ref()) {
            let r = self.sandbox.run(&ExecSpec::new(&argv(check), dir, Limits::for_compiler()));
            if !r.ok() {
                let mut d = analyze::compile_failure(lang, &r);
                if plan.compile.is_none() && d.diagnostics.is_empty() {
                    d = analyze::run_failure(lang, &r);
                    d.kind = FailureKind::CompileError;
                }
                ev.diagnosis = Some(d);
                return ev;
            }
        }
        let r = self.sandbox.run(&ExecSpec { stdin: Some(String::new()), ..ExecSpec::new(&argv(&plan.run), dir, limits.clone()) });
        if !r.ok() {
            ev.diagnosis = Some(analyze::run_failure(lang, &r));
        }
        ev.run = Some(r);
        ev
    }
}

fn summarize(e: &Evaluation) -> String {
    match (&e.tests, &e.diagnosis) {
        (Some(t), _) if t.all_passed() => format!("testy {}/{} ✔", t.passed(), t.outcomes.len()),
        (Some(t), Some(d)) if !t.outcomes.is_empty() => format!("testy {}/{} — {}", t.passed(), t.outcomes.len(), d.kind.describe()),
        (_, Some(d)) => format!("{}: {}", d.kind.describe(), d.summary.chars().take(80).collect::<String>()),
        (_, None) => "uruchomiony bez błędu".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scripted source: returns the given programs attempt by attempt, recording the feedback it got.
    struct Scripted {
        rounds: Vec<Vec<String>>,
        feedback_seen: Vec<Option<String>>,
    }

    impl CodeSource for Scripted {
        fn propose(&mut self, _: &str, _: Language, feedback: Option<&str>, _: Option<&str>, _: usize, _: Instant) -> Vec<String> {
            self.feedback_seen.push(feedback.map(str::to_string));
            if self.rounds.is_empty() { vec![] } else { self.rounds.remove(0) }
        }
    }

    fn env(tag: &str) -> Option<(Sandbox, Toolchains, PathBuf)> {
        let mut sb = Sandbox::detect();
        if !sb.available() {
            assert!(std::env::var("AETHER_ALLOW_NO_SANDBOX").is_ok(), "piaskownica niedostępna: {}", sb.isolation.describe());
            return None;
        }
        let tc = Toolchains::detect();
        tc.configure(&mut sb);
        let d = std::env::temp_dir().join(format!("aether-coder-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Some((sb, tc, d))
    }

    fn budget() -> Budget {
        Budget { max_attempts: 3, candidates_per_attempt: 2, max_total_ms: 60_000, run_limits: Limits { time_ms: 3000, ..Default::default() } }
    }

    /// The spec's integration scenario: write → compile → test → detect error → fix → retest → report.
    #[test]
    fn loop_detects_error_fixes_and_retests_cpp() {
        let Some((sb, tc, d)) = env("cpp") else { return };
        let coder = Coder { sandbox: &sb, toolchains: &tc, work_root: d.clone() };
        let mut src = Scripted { feedback_seen: vec![], rounds: vec![
            vec!["bool is_prime(int n) { for (int i = 2; i < n; i++) if (n % i == 0) return false; return true }".into()], // compile error
            vec!["bool is_prime(int n) { for (int i = 2; i < n; i++) if (n % i == 0) return false; return true; }".into()],  // 0 and 1 wrong
            vec!["bool is_prime(int n) { if (n < 2) return false; for (int i = 2; (long long)i * i <= n; i++) if (n % i == 0) return false; return true; }".into()],
        ]};
        let out = coder.solve(&mut src, "Napisz program w C++, który sprawdza, czy liczba jest pierwsza", Language::Cpp, &budget(), &mut |_| {});
        assert_eq!(out.verification, Verification::Verified { tests: 7 }, "{}", out.plan.render());
        assert_eq!(out.attempts.len(), 3);
        // the fixer saw the compile error, then the failing tests
        assert!(src.feedback_seen[1].as_deref().unwrap().contains("błąd kompilacji"));
        assert!(src.feedback_seen[2].as_deref().unwrap().contains("niezaliczone testy"));
        assert!(out.plan.render().contains("Diagnoza (próba 1)"));
        assert!(out.dir.unwrap().join("aether_test.cpp").is_file(), "pliki zadania zostają w workspace");
    }

    #[test]
    fn loop_stops_after_the_attempt_limit_and_reports_what_failed() {
        let Some((sb, tc, d)) = env("limit") else { return };
        let coder = Coder { sandbox: &sb, toolchains: &tc, work_root: d };
        let bad = "def silnia(n):\n    return n\n".to_string();
        let mut src = Scripted { feedback_seen: vec![], rounds: vec![vec![bad.clone()], vec![bad.clone()], vec![bad.clone()], vec![bad]] };
        let out = coder.solve(&mut src, "Napisz funkcję w Pythonie, która liczy silnię", Language::Python, &budget(), &mut |_| {});
        assert_eq!(out.attempts.len(), 3, "limit prób");
        assert!(matches!(out.verification, Verification::Partial { passed: 1, total: 5 }), "{:?}", out.verification);
        assert!(out.status_line().contains("nie jest poprawny"));
    }

    #[test]
    fn without_tests_running_is_not_called_verified() {
        let Some((sb, tc, d)) = env("notests") else { return };
        let coder = Coder { sandbox: &sb, toolchains: &tc, work_root: d };
        let mut src = Scripted { feedback_seen: vec![], rounds: vec![vec!["fn main() { println!(\"serwer\"); }".into()]] };
        let out = coder.solve(&mut src, "Zrób mi prosty serwer HTTP w Rust", Language::Rust, &budget(), &mut |_| {});
        assert!(matches!(out.verification, Verification::RanOnly { ran_ok: true, .. }), "{:?}", out.verification);
        assert!(out.status_line().contains("nie mam niezależnych testów"));
    }
}
