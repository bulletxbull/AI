//! Regression tests from the "COMPLETE REASONING, CONTEXT & RETRIEVAL REPAIR" spec (tests 1–10).
//! The language model is replaced by a scripted double that sees the real prompt, so every internal
//! decision (intent, gate, context resolution, prompt, ranking, duplicates, confidence) is checked exactly.

use aether::assistant::{Assistant, Event, Response, Route};
use aether::confidence::Level as Conf;
use aether::effort::Level;
use aether::generate::{collect, Candidate, GenReport, GenRequest, Generator, Prompt};
use aether::knowledge::Knowledge;
use std::cell::RefCell;
use std::rc::Rc;

type Script = Box<dyn FnMut(&Prompt) -> Vec<String>>;

struct Scripted {
    script: Script,
    prompts: Rc<RefCell<Vec<Prompt>>>,
}

impl Generator for Scripted {
    fn generate(&mut self, req: &GenRequest, on_token: &mut dyn FnMut(usize, &str)) -> GenReport {
        self.prompts.borrow_mut().push(req.prompt.clone());
        let texts = (self.script)(&req.prompt);
        collect(req, |i, t, cb| {
            let s = texts.get(i % texts.len().max(1))?.clone();
            cb(i, &s);
            Some(Candidate { text: s, tokens: 10, mean_logprob: -0.3, temperature: t })
        }, on_token)
    }
    fn description(&self) -> String {
        "atrapa".into()
    }
}

fn assistant(script: Script, effort: Level) -> (Assistant, Rc<RefCell<Vec<Prompt>>>) {
    let prompts = Rc::new(RefCell::new(vec![]));
    let gen = Scripted { script, prompts: prompts.clone() };
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap());
    let knowledge = Knowledge::open(&home.join(".aether/data/knowledge.sqlite3")).ok();
    (Assistant::new(Some(Box::new(gen)), knowledge, None, effort), prompts)
}

fn say(a: &mut Assistant, m: &str) -> Response {
    a.respond(m, &mut |_e: Event| {})
}

const CODE: &str = "name = input(\"Jak masz na imię? \")\nprint(f\"Cześć, {name}!\")";

fn chat_or_code(p: &Prompt) -> Vec<String> {
    match p {
        Prompt::Code { base: None, .. } => vec![CODE.into()],
        Prompt::Code { base: Some(b), .. } => vec![format!("{b}\n\ndef podziel(a, b):\n    return a / b")],
        Prompt::Chat { .. } | Prompt::Continue { .. } => vec!["Cześć! W czym mogę pomóc?".into()],
    }
}

#[test]
fn t1_greeting() {
    let (mut a, _) = assistant(Box::new(chat_or_code), Level::High);
    let r = say(&mut a, "Hej");
    assert_eq!(r.trace.intents[0].0, "GREETING");
    assert!(!r.trace.gate.as_ref().unwrap().retrieve);
    assert!(r.sources.is_empty());
    assert_eq!(r.text, "Cześć! W czym mogę pomóc?");
    assert_eq!(r.trace.requested, 1); // no pile of variants for a greeting
}

#[test]
fn t2_small_talk() {
    let (mut a, _) = assistant(Box::new(|_: &Prompt| vec!["U mnie w porządku, dzięki!".into()]), Level::High);
    let r = say(&mut a, "Jak się masz?");
    assert_eq!(r.trace.intents[0].0, "SMALL_TALK");
    assert!(!r.trace.gate.as_ref().unwrap().retrieve && r.sources.is_empty());
}

#[test]
fn t3_continuation_keeps_python_and_produces_code() {
    let (mut a, prompts) = assistant(Box::new(|p: &Prompt| match p {
        Prompt::Code { .. } => vec![CODE.into()],
        Prompt::Chat { .. } | Prompt::Continue { .. } => vec!["Mogę spróbować.".into()],
    }), Level::High);
    say(&mut a, "Napisz krótki kod w Pythonie");
    let r = say(&mut a, "Ale i tak spróbuj");
    assert!(r.trace.intents.iter().any(|(i, _)| i == "FOLLOW_UP"));
    assert_eq!(r.trace.resolution, "Continuation");
    match prompts.borrow().last().unwrap() {
        Prompt::Code { language, instruction, .. } => {
            assert_eq!(language, "Python");
            assert_eq!(instruction, "Napisz krótki kod w Pythonie");
        }
        p => panic!("expected a code prompt, got {p:?}"),
    }
    assert!(r.text.contains("print("));
    assert!(r.code.as_ref().unwrap().syntax_ok);
    assert!(!r.trace.gate.as_ref().unwrap().retrieve);
}

#[test]
fn t4_topic_change() {
    let (mut a, prompts) = assistant(Box::new(chat_or_code), Level::High);
    say(&mut a, "Napisz program w C++");
    let r = say(&mut a, "A teraz wyjaśnij, czym jest GPU");
    assert_eq!(r.trace.resolution, "NewTopic");
    assert_eq!(r.trace.intents[0].0, "FACTUAL_QUERY");
    assert!(matches!(prompts.borrow().last().unwrap(), Prompt::Chat { .. }), "must not continue the C++ task");
    assert!(a.state.current_task.is_none());
}

#[test]
fn t5_logic() {
    let (mut a, prompts) = assistant(Box::new(chat_or_code), Level::High);
    let r = say(&mut a, "Adam jest starszy od Bartka. Bartek jest starszy od Cezarego. Cezary jest starszy od Daniela. Kto jest najmłodszy?");
    assert_eq!(r.route, Route::LogicSolver);
    assert!(r.text.starts_with("Najmłodszy jest Daniel."));
    assert_eq!(r.confidence.level, Conf::High);
    assert!(prompts.borrow().is_empty(), "the model is not asked to guess");
}

#[test]
fn t6_math() {
    let (mut a, _) = assistant(Box::new(chat_or_code), Level::High);
    let r = say(&mut a, "5323 × 3242");
    assert_eq!((r.route, r.text.as_str()), (Route::Calculator, "5323 × 3242 = 17257166"));
    assert!(r.trace.steps.iter().any(|s| s.contains("17257166 ÷ 3242 = 5323")));
}

#[test]
fn t7_no_needless_retrieval() {
    let (mut a, _) = assistant(Box::new(|_: &Prompt| vec!["Dzięki! Wciąż się uczę.".into()]), Level::High);
    let r = say(&mut a, "Ooo widzę, że dużo już rozumiesz");
    assert_eq!(r.trace.intents[0].0, "SMALL_TALK");
    assert!(!r.trace.gate.as_ref().unwrap().retrieve);
    assert!(r.sources.is_empty());
}

#[test]
fn t8_modification_keeps_previous_code() {
    let (mut a, prompts) = assistant(Box::new(chat_or_code), Level::High);
    say(&mut a, "Zrób mi kalkulator w Pythonie");
    let r = say(&mut a, "Dodaj obsługę dzielenia");
    assert_eq!(r.trace.resolution, "Modification");
    match prompts.borrow().last().unwrap() {
        Prompt::Code { base: Some(b), instruction, .. } => {
            assert_eq!(b, CODE);
            assert!(instruction.contains("kalkulator") && instruction.contains("dzielenia"));
        }
        p => panic!("expected a code prompt with the previous code, got {p:?}"),
    }
    assert!(r.text.contains("def podziel"));
}

#[test]
fn t9_off_task_answer_is_rejected_and_not_confident() {
    let (mut a, _) = assistant(Box::new(|_: &Prompt| vec!["W porządku. Daj znać, jeśli będziesz czegoś potrzebować.".into()]), Level::High);
    let r = say(&mut a, "Napisz kod w Pythonie");
    assert!(r.unfulfilled);
    assert!(r.trace.ranking[0].rejected.is_some());
    assert_ne!(r.confidence.level, Conf::High);
    assert_ne!(r.confidence.level, Conf::Medium);
    assert!(r.text.starts_with("Nie udało mi się napisać poprawnego kodu"));
}

#[test]
fn t10_duplicates_are_not_independent_answers() {
    let (mut a, _) = assistant(Box::new(|_: &Prompt| vec!["Kraków leży w południowej Polsce nad Wisłą.".into()]), Level::Ultra);
    let r = say(&mut a, "Gdzie leży Kraków?");
    assert!(r.trace.requested >= 6);
    assert_eq!(r.trace.unique, 1);
    assert!(r.trace.duplicates >= 1);
    assert!(r.trace.generated <= r.trace.requested + Level::Ultra.profile().regen);
}

#[test]
fn context_test_from_previous_spec() {
    let (mut a, _) = assistant(Box::new(chat_or_code), Level::High);
    say(&mut a, "Mój projekt nazywa się AETHER.");
    say(&mut a, "Jest napisany głównie w Rust.");
    let r = say(&mut a, "W jakim języku jest mój projekt?");
    assert_eq!(r.route, Route::ContextFacts);
    assert!(r.text.contains("Rust"));
}

#[test]
fn statement_is_memorised_not_answered() {
    let (mut a, _) = assistant(Box::new(chat_or_code), Level::High);
    let r = say(&mut a, "Mój projekt nazywa się AETHER.");
    assert_eq!(r.route, Route::Memorised);
    assert!(r.text.starts_with("Zapamiętałem"));
}

#[test]
fn invented_date_loses_to_source_quote_and_is_never_confident() {
    // the model invents a birth date; the Knowledge Engine's quotation must win and the invention be flagged
    let (mut a, _) = assistant(Box::new(|_: &Prompt| vec!["Mikołaj Kopernik (ur. 21 lipca 1933 w Warszawie) – polski astronom.".into()]), Level::High);
    let r = say(&mut a, "Kim był Mikołaj Kopernik?");
    if r.sources.is_empty() {
        return; // knowledge index not present on this machine
    }
    assert!(r.quoted_source.is_some(), "{}", r.text);
    assert!(r.text.contains("1473"), "{}", r.text);
    let ranked_model = r.trace.ranking.iter().find(|x| x.preview.contains("1933")).unwrap();
    assert!(ranked_model.total < r.trace.ranking[0].total);
}
