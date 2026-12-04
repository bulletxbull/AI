//! Context engine: the state of the conversation.
//!
//! * facts the user states ("Mój projekt nazywa się AETHER.", "Jest napisany głównie w Rust.") are extracted
//!   into (subject, attribute, value) triples; a sentence without a subject refers to the current topic,
//! * questions about those facts ("W jakim języku jest mój projekt?") are answered from them — no model,
//!   no retrieval,
//! * contradictions with earlier statements are detected and reported, the newer statement wins,
//! * the last explainable result (a reasoning solution or a calculation) is kept for "A dlaczego?",
//! * `select_context` picks only what is relevant for the model instead of the whole history.

use crate::intent::{Classification, ContextHint, Intent, TaskKind};
use crate::logic::Solution;
use regex::Regex;
use std::sync::LazyLock;

#[derive(Clone, Debug, PartialEq)]
pub struct Fact {
    pub subject: String,   // "mój projekt", "ja"
    pub attribute: String, // "nazwa", "język", "imię", …
    pub value: String,
    pub qualifier: String, // "głównie", "w całości", …
    pub turn: usize,
}

#[derive(Clone, Debug)]
pub enum FactChange {
    Added(Fact),
    /// the user said something different before: (old value, new fact)
    Replaced(String, Fact),
}

/// Why a previous answer is what it is — kept for follow-ups like "A dlaczego?".
#[derive(Clone, Debug)]
pub enum Explainable {
    Reasoning(Solution),
    Calculation { expression: String, value: String },
    Fact(Fact),
}

#[derive(Clone, Debug)]
pub struct Turn {
    pub user: String,
    pub answer: String,
    pub intent: Intent,
    pub explanation: Option<Explainable>,
}

/// What the user is currently asking AETHER to do (kept across messages).
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    pub kind: TaskKind,
    /// the full, resolved instruction ("Zrób mi kalkulator w Pythonie — dodaj obsługę dzielenia")
    pub instruction: String,
    pub language: Option<String>,
    pub constraints: Vec<String>,
    /// the last code / text produced for this task
    pub artifact: Option<String>,
    pub fulfilled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// an independent message
    Standalone,
    /// "ale i tak spróbuj": do the current task (again)
    Continuation,
    /// "dodaj obsługę dzielenia": change the current task's result
    Modification,
    /// "a kiedy powstał?": a question about the current topic
    TopicFollowUp,
    /// "a teraz…": the user moved on
    NewTopic,
}

/// The message as the generator should understand it.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub kind: Resolution,
    pub instruction: String,
    pub task: Option<Task>,
    pub referenced_turn: Option<usize>,
    /// the topic a follow-up refers to (used to build the retrieval query)
    pub topic: Option<String>,
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ConversationState {
    pub turns: Vec<Turn>,
    pub facts: Vec<Fact>,
    pub current_task: Option<Task>,
    /// what the conversation is about now (an article title, "kod: kalkulator w Pythonie", …)
    pub active_topic: Option<String>,
    pub last_user_instruction: Option<String>,
    pub last_assistant_response: Option<String>,
    /// a request that was not fulfilled yet (e.g. the model produced no valid code)
    pub unresolved_request: Option<String>,
    pub relevant_entities: Vec<String>,
    pub summary: String,
    /// the entity the conversation is about (e.g. "mój projekt"), used for sentences without a subject
    pub topic: Option<String>,
    /// aliases: "aether" → "mój projekt"
    pub aliases: Vec<(String, String)>,
    pub open_questions: Vec<String>,
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

const POSS: &str = r"(?:mój|moja|moje|mojego|mojej|moim)";
re!(NAME_IS, &format!(r"(?i)^(?:(?P<poss>{POSS})\s+)?(?P<subj>[\p{{L}} ]+?)\s+nazywa się\s+(?P<val>.+)$"));
re!(MY_NAME, r"(?i)^(?:nazywam się|mam na imię|jestem)\s+(?P<val>\p{Lu}[\p{L}-]*)$");
re!(WRITTEN_IN, r"(?i)^(?:(?P<subj>[\p{L} ]+?)\s+)?(?:jest|są|został\w*|będzie)\s+napisan\w*\s+(?P<q>(?:głównie|w całości|częściowo|wyłącznie|tylko)\s+)?w\s+(?P<val>[\p{L}+#.]+)");
re!(I_USE, r"(?i)^(?:piszę|programuję|koduję)\s+(?:głównie\s+)?w\s+(?P<val>[\p{L}+#.]+)|^używam\s+(?P<val2>[\p{L}+#.]+)");
re!(I_LIVE, r"(?i)^mieszkam\s+w\s+(?P<val>.+)$");
re!(I_LIKE, r"(?i)^lubię\s+(?P<val>.+)$");
re!(MY_X_IS, &format!(r"(?i)^(?P<poss>{POSS})\s+(?P<attr>[\p{{L}} ]+?)\s+(?:to|jest)\s+(?P<val>.+)$"));

static MODIFY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(dodaj|zmień|usuń|popraw|przerób|rozbuduj|uprość|przepisz|zamień|użyj|niech)\b").unwrap());

/// Programming language named in a message ("w Pythonie", "do pythona", "C++").
pub fn detect_language(message: &str) -> Option<String> {
    let m = message.to_lowercase();
    let table = [("python", "Python"), ("rust", "Rust"), ("ruście", "Rust"), ("c++", "C++"), ("cpp", "C++"),
                 ("javascript", "JavaScript"), ("javascripcie", "JavaScript"), ("typescript", "TypeScript"),
                 ("typescripcie", "TypeScript"), ("java ", "Java"), ("javie", "Java"), ("golang", "Go"), (" go ", "Go"),
                 ("bash", "Bash"), ("sql", "SQL"), ("kotlin", "Kotlin"), ("php", "PHP"), ("c#", "C#"), ("swift", "Swift"),
                 ("ruby", "Ruby"), ("zig", "Zig"), ("haskell", "Haskell"), ("scal", "Scala")];
    let padded = format!(" {m} ");
    if let Some((_, v)) = table.iter().find(|(k, _)| padded.contains(k)) {
        return Some(v.to_string());
    }
    // plain C: the word "c" on its own ("w C", "w języku C", "do C")
    m.split(|ch: char| !(ch.is_alphanumeric() || ch == '+' || ch == '#')).any(|w| w == "c").then(|| "C".to_string())
}

/// Polish locative → nominative for common programming languages ("w Ruście" → Rust).
fn language_nominative(s: &str) -> String {
    let w = s.trim_end_matches(['.', ',', '!']);
    let map = [("ruście", "Rust"), ("rust", "Rust"), ("pythonie", "Python"), ("python", "Python"), ("javie", "Java"),
               ("java", "Java"), ("javascripcie", "JavaScript"), ("javascript", "JavaScript"), ("typescripcie", "TypeScript"),
               ("c++", "C++"), ("c#", "C#"), ("go", "Go"), ("kotlinie", "Kotlin"), ("swifcie", "Swift"), ("php", "PHP"),
               ("ruby", "Ruby"), ("haskellu", "Haskell"), ("c", "C"), ("zigu", "Zig"), ("lua", "Lua"), ("dart", "Dart")];
    map.iter().find(|(k, _)| w.to_lowercase() == *k).map(|(_, v)| v.to_string()).unwrap_or_else(|| w.to_string())
}

fn clean(s: &str) -> String {
    s.trim().trim_end_matches(['.', '!', '?', ',']).trim().to_string()
}

fn subject_key(poss: Option<&str>, subj: &str) -> String {
    let s = clean(subj).to_lowercase();
    // "moja aplikacja" / "mojego projektu" → normalised to the nominative masculine possessive form used as key
    match poss {
        Some(_) => format!("mój {s}"),
        None => s,
    }
}

impl ConversationState {
    pub fn new() -> Self {
        Self::default()
    }

    fn resolve_subject(&self, subj: Option<&str>) -> Option<String> {
        match subj.map(|s| clean(s).to_lowercase()) {
            None => self.topic.clone(),
            Some(s) if s.is_empty() || ["on", "ona", "ono", "to", "ten projekt", "ta aplikacja"].contains(&s.as_str()) => self.topic.clone(),
            Some(s) => Some(self.canonical(&s)),
        }
    }

    fn canonical(&self, s: &str) -> String {
        let s = s.to_lowercase();
        self.aliases.iter().find(|(a, _)| *a == s).map(|(_, c)| c.clone()).unwrap_or(s)
    }

    fn set(&mut self, subject: String, attribute: &str, value: String, qualifier: String) -> FactChange {
        let fact = Fact { subject: subject.clone(), attribute: attribute.into(), value, qualifier, turn: self.turns.len() };
        if let Some(old) = self.facts.iter_mut().find(|f| f.subject == subject && f.attribute == attribute) {
            let prev = old.value.clone();
            *old = fact.clone();
            if prev.to_lowercase() != fact.value.to_lowercase() {
                return FactChange::Replaced(prev, fact);
            }
            return FactChange::Added(fact);
        }
        self.facts.push(fact.clone());
        FactChange::Added(fact)
    }

    /// Extract facts from a user statement (one sentence at a time).
    pub fn observe_user(&mut self, text: &str) -> Vec<FactChange> {
        let mut changes = Vec::new();
        for sentence in text.split(['.', '!', ';', '\n']).map(str::trim).filter(|s| !s.is_empty() && !s.ends_with('?')) {
            if let Some(c) = MY_NAME.captures(sentence) {
                changes.push(self.set("ja".into(), "imię", clean(&c["val"]), String::new()));
            } else if let Some(c) = NAME_IS.captures(sentence) {
                let subj = subject_key(c.name("poss").map(|m| m.as_str()), &c["subj"]);
                let val = clean(&c["val"]);
                self.aliases.retain(|(a, _)| *a != val.to_lowercase());
                self.aliases.push((val.to_lowercase(), subj.clone()));
                self.topic = Some(subj.clone());
                changes.push(self.set(subj, "nazwa", val, String::new()));
            } else if let Some(c) = WRITTEN_IN.captures(sentence) {
                if let Some(subj) = self.resolve_subject(c.name("subj").map(|m| m.as_str())) {
                    let q = c.name("q").map(|m| clean(m.as_str())).unwrap_or_default();
                    self.topic = Some(subj.clone());
                    changes.push(self.set(subj, "język", language_nominative(&c["val"]), q));
                }
            } else if let Some(c) = I_USE.captures(sentence) {
                let val = c.name("val").or(c.name("val2")).map(|m| m.as_str()).unwrap_or_default();
                changes.push(self.set("ja".into(), "język", language_nominative(val), String::new()));
            } else if let Some(c) = I_LIVE.captures(sentence) {
                changes.push(self.set("ja".into(), "miejsce", clean(&c["val"]), String::new()));
            } else if let Some(c) = I_LIKE.captures(sentence) {
                changes.push(self.set("ja".into(), "lubi", clean(&c["val"]), String::new()));
            } else if let Some(c) = MY_X_IS.captures(sentence) {
                changes.push(self.set("ja".into(), &clean(&c["attr"]).to_lowercase(), clean(&c["val"]), String::new()));
            }
        }
        changes
    }

    /// Answer a question from stated facts, if it is about them. Returns (answer, fact used).
    pub fn answer_from_facts(&self, question: &str) -> Option<(String, Fact)> {
        let q = question.to_lowercase();
        let find = |subject: &str, attr: &str| self.facts.iter().find(|f| f.subject == subject && f.attribute == attr).cloned();
        // which subject does the question ask about?
        let subject = if q.contains("mój ") || q.contains("moja ") || q.contains("moje ") || q.contains("mojego ") {
            let after = q.split(['?', '.']).next().unwrap_or("");
            self.facts.iter().map(|f| f.subject.clone()).find(|s| s != "ja" && after.contains(s.trim_start_matches("mój ").split(' ').next().unwrap_or("#").get(..4).unwrap_or("#")))
                .or_else(|| self.topic.clone())
        } else {
            self.aliases.iter().find(|(a, _)| q.contains(a.as_str())).map(|(_, c)| c.clone())
        };
        let lang = q.contains("język") || q.contains("w czym jest napisan") || q.contains("napisany");
        let name = q.contains("nazywa") || q.contains("nazwa");
        if let Some(subj) = subject.or_else(|| if lang || name { self.topic.clone() } else { None }) {
            if lang {
                if let Some(f) = find(&subj, "język") {
                    let who = if subj.starts_with("mój ") { format!("Twój {}", &subj[5..]) } else { subj.clone() };
                    let alias = find(&subj, "nazwa").map(|n| format!(" ({})", n.value)).unwrap_or_default();
                    let q = if f.qualifier.is_empty() { String::new() } else { format!("{} ", f.qualifier) };
                    return Some((format!("{who}{alias} jest napisany {q}w {}.", f.value), f));
                }
            }
            if name {
                if let Some(f) = find(&subj, "nazwa") {
                    let who = if subj.starts_with("mój ") { format!("Twój {}", &subj[5..]) } else { subj.clone() };
                    return Some((format!("{who} nazywa się {}.", f.value), f));
                }
            }
        }
        if q.contains("jak mam na imię") || q.contains("jak się nazywam") || q.contains("kim jestem") {
            return find("ja", "imię").map(|f| (format!("Masz na imię {}.", f.value), f));
        }
        if q.contains("gdzie mieszkam") {
            return find("ja", "miejsce").map(|f| (format!("Mieszkasz w {}.", f.value), f));
        }
        if q.contains("co lubię") {
            return find("ja", "lubi").map(|f| (format!("Lubisz {}.", f.value), f));
        }
        if let Some(rest) = q.strip_prefix("jaki jest mój ").or(q.strip_prefix("jaka jest moja ")).or(q.strip_prefix("jakie jest moje ")) {
            let attr = clean(rest);
            return find("ja", &attr).map(|f| (format!("Twój {attr} to {}.", f.value), f));
        }
        None
    }

    pub fn record(&mut self, user: &str, answer: &str, intent: Intent, explanation: Option<Explainable>) {
        self.turns.push(Turn { user: user.into(), answer: answer.into(), intent, explanation });
        self.last_assistant_response = Some(answer.into());
    }

    /// What the intent classifier needs to know about the conversation.
    pub fn hint(&self) -> ContextHint {
        ContextHint {
            has_previous: !self.turns.is_empty(),
            previous_explainable: self.last_explainable().is_some(),
            current_task: self.current_task.as_ref().map(|t| t.kind),
        }
    }

    /// Context resolution: is this a continuation, a modification, a follow-up about the topic, or something
    /// new? Rebuilds the full instruction for the generator. Never adds information the user did not give.
    pub fn resolve(&mut self, message: &str, cls: &Classification) -> Resolved {
        let last = self.turns.len().checked_sub(1);
        let mut notes = vec![];
        if cls.topic_switch {
            notes.push("zmiana tematu — poprzednie zadanie zamknięte".into());
            self.current_task = None;
            self.active_topic = None;
        }
        let lang = detect_language(message);
        match cls.primary {
            Intent::CodeGeneration if cls.continuation && self.current_task.as_ref().is_some_and(|t| t.kind == TaskKind::Code) => {
                let task = self.current_task.as_mut().unwrap();
                let modify = MODIFY.is_match(&message.to_lowercase());
                if modify {
                    task.constraints.push(clean(message));
                    task.instruction = format!("{} — {}", task.instruction.split(" — ").next().unwrap_or(&task.instruction), task.constraints.join("; "));
                    notes.push(format!("modyfikacja bieżącego kodu: {}", clean(message)));
                } else {
                    notes.push(format!("kontynuacja polecenia: „{}”", task.instruction));
                }
                if let Some(l) = lang {
                    task.language = Some(l);
                }
                let task = task.clone();
                Resolved { kind: if modify { Resolution::Modification } else { Resolution::Continuation },
                           instruction: task.instruction.clone(), task: Some(task), referenced_turn: last, topic: None, notes }
            }
            Intent::CodeGeneration => {
                let task = Task { kind: TaskKind::Code, instruction: clean(message), language: lang, constraints: vec![],
                                  artifact: None, fulfilled: false };
                self.current_task = Some(task.clone());
                self.active_topic = Some(format!("kod: {}", clean(message)));
                Resolved { kind: if cls.topic_switch { Resolution::NewTopic } else { Resolution::Standalone },
                           instruction: clean(message), task: Some(task), referenced_turn: None, topic: None, notes }
            }
            Intent::CodeExplanation => {
                notes.push("pytanie o wcześniejszy kod".into());
                Resolved { kind: Resolution::Continuation, instruction: clean(message), task: self.current_task.clone(),
                           referenced_turn: last, topic: self.active_topic.clone(), notes }
            }
            Intent::CreativeTask => {
                let task = Task { kind: TaskKind::Creative, instruction: clean(message), language: None, constraints: vec![],
                                  artifact: None, fulfilled: false };
                self.current_task = Some(task.clone());
                Resolved { kind: Resolution::Standalone, instruction: clean(message), task: Some(task), referenced_turn: None, topic: None, notes }
            }
            _ if cls.has(Intent::FollowUp) && !cls.topic_switch && self.active_topic.is_some() && cls.continuation == false
                && !matches!(cls.primary, Intent::Greeting | Intent::SmallTalk) => {
                let topic = self.active_topic.clone();
                notes.push(format!("dopytanie o bieżący temat: {}", topic.clone().unwrap_or_default()));
                Resolved { kind: Resolution::TopicFollowUp, instruction: clean(message), task: self.current_task.clone(),
                           referenced_turn: last, topic, notes }
            }
            _ if cls.continuation && self.current_task.is_some() => {
                let task = self.current_task.clone().unwrap();
                notes.push(format!("kontynuacja polecenia: „{}”", task.instruction));
                Resolved { kind: Resolution::Continuation, instruction: task.instruction.clone(), task: Some(task), referenced_turn: last, topic: None, notes }
            }
            _ => Resolved { kind: if cls.topic_switch { Resolution::NewTopic } else { Resolution::Standalone },
                            instruction: clean(message), task: None, referenced_turn: None, topic: None, notes },
        }
    }

    /// Update the state after an answer.
    pub fn finish(&mut self, user: &str, answer: &str, cls: &Classification, resolved: &Resolved,
                  explanation: Option<Explainable>, artifact: Option<String>, fulfilled: bool, topic: Option<String>) {
        self.record(user, answer, cls.primary, explanation);
        if matches!(cls.primary, Intent::CodeGeneration | Intent::CreativeTask | Intent::Instruction | Intent::FactualQuery | Intent::Research) {
            self.last_user_instruction = Some(resolved.instruction.clone());
        }
        if let Some(task) = self.current_task.as_mut() {
            if resolved.task.as_ref().is_some_and(|t| t.kind == task.kind) {
                if artifact.is_some() {
                    task.artifact = artifact;
                }
                task.fulfilled = fulfilled;
            }
        }
        self.unresolved_request = if fulfilled { None } else if resolved.task.is_some() { Some(resolved.instruction.clone()) } else { self.unresolved_request.take() };
        if let Some(t) = topic {
            if !self.relevant_entities.contains(&t) {
                self.relevant_entities.push(t.clone());
            }
            self.active_topic = Some(t);
        } else if matches!(cls.primary, Intent::FactualQuery) {
            self.active_topic = None;
        }
        self.summary = match (&self.active_topic, &self.current_task) {
            (Some(t), Some(task)) => format!("temat: {t}; zadanie: {}", task.instruction),
            (Some(t), None) => format!("temat: {t}"),
            (None, Some(task)) => format!("zadanie: {}", task.instruction),
            (None, None) => String::new(),
        };
    }

    /// The most recent answer that can be explained (for "A dlaczego?").
    pub fn last_explainable(&self) -> Option<&Turn> {
        self.turns.iter().rev().take(3).find(|t| t.explanation.is_some())
    }

    pub fn has_previous(&self) -> bool {
        !self.turns.is_empty()
    }

    /// Only what matters for the current message: facts whose words appear in it (or about the topic),
    /// and the last `max_turns` exchanges.
    pub fn select_context(&self, message: &str, max_turns: usize) -> (Vec<Fact>, Vec<&Turn>) {
        let m = message.to_lowercase();
        let facts = self.facts.iter().filter(|f| {
            Some(&f.subject) == self.topic.as_ref() || m.contains(&f.value.to_lowercase())
                || f.subject.split(' ').any(|w| w.len() > 3 && m.contains(w))
        }).cloned().collect();
        let turns = self.turns.iter().rev().take(max_turns).rev().collect();
        (facts, turns)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn languages_including_plain_c() {
        assert_eq!(detect_language("napisz funkcję w C, która odwraca napis").as_deref(), Some("C"));
        assert_eq!(detect_language("Napisz to w C++").as_deref(), Some("C++"));
        assert_eq!(detect_language("przykład w C#").as_deref(), Some("C#"));
        assert_eq!(detect_language("funkcja w Pythonie").as_deref(), Some("Python"));
        assert_eq!(detect_language("co to jest pies"), None);
    }

    use super::*;

    #[test]
    fn spec_test_3_context() {
        let mut c = ConversationState::new();
        c.observe_user("Mój projekt nazywa się AETHER.");
        c.record("Mój projekt nazywa się AETHER.", "Zapamiętałem.", Intent::Statement, None);
        let ch = c.observe_user("Jest napisany głównie w Rust.");
        assert!(matches!(&ch[0], FactChange::Added(f) if f.subject == "mój projekt" && f.value == "Rust"));
        let (answer, fact) = c.answer_from_facts("W jakim języku jest mój projekt?").unwrap();
        assert_eq!(answer, "Twój projekt (AETHER) jest napisany głównie w Rust.");
        assert_eq!(fact.attribute, "język");
        // the alias works too
        assert!(c.answer_from_facts("W jakim języku jest napisany AETHER?").unwrap().0.contains("Rust"));
        assert_eq!(c.answer_from_facts("Jak nazywa się mój projekt?").unwrap().0, "Twój projekt nazywa się AETHER.");
    }

    #[test]
    fn inflection_and_contradiction() {
        let mut c = ConversationState::new();
        c.observe_user("Moja aplikacja nazywa się Notatnik. Jest napisana w Pythonie.");
        assert_eq!(c.facts.iter().find(|f| f.attribute == "język").unwrap().value, "Python");
        let ch = c.observe_user("Jest napisana w Ruście.");
        assert!(matches!(&ch[0], FactChange::Replaced(old, new) if old == "Python" && new.value == "Rust"));
    }

    #[test]
    fn personal_facts() {
        let mut c = ConversationState::new();
        c.observe_user("Mam na imię Ola. Mieszkam w Krakowie. Mój ulubiony kolor to niebieski.");
        assert_eq!(c.answer_from_facts("Jak mam na imię?").unwrap().0, "Masz na imię Ola.");
        assert_eq!(c.answer_from_facts("Gdzie mieszkam?").unwrap().0, "Mieszkasz w Krakowie.");
        assert_eq!(c.answer_from_facts("Jaki jest mój ulubiony kolor?").unwrap().0, "Twój ulubiony kolor to niebieski.");
        assert!(c.answer_from_facts("Kim był Kopernik?").is_none());
    }

    #[test]
    fn task_resolution() {
        use crate::intent::classify;
        let mut c = ConversationState::new();
        let say = |c: &mut ConversationState, m: &str| {
            let cls = classify(m, &c.hint());
            let r = c.resolve(m, &cls);
            c.finish(m, "…", &cls, &r, None, None, false, None);
            r
        };
        let r = say(&mut c, "Napisz krótki kod w Pythonie");
        assert_eq!(r.task.as_ref().unwrap().language.as_deref(), Some("Python"));
        let r = say(&mut c, "Ale i tak spróbuj");
        assert_eq!(r.kind, Resolution::Continuation);
        assert_eq!(r.instruction, "Napisz krótki kod w Pythonie");
        let mut c = ConversationState::new();
        say(&mut c, "Zrób mi kalkulator w Pythonie");
        c.current_task.as_mut().unwrap().artifact = Some("print(1+2)".into());
        let r = say(&mut c, "Dodaj obsługę dzielenia");
        assert_eq!(r.kind, Resolution::Modification);
        assert_eq!(r.instruction, "Zrób mi kalkulator w Pythonie — Dodaj obsługę dzielenia");
        assert_eq!(r.task.unwrap().artifact.as_deref(), Some("print(1+2)"));
        let r = say(&mut c, "A teraz wyjaśnij, czym jest GPU");
        assert_eq!(r.kind, Resolution::NewTopic);
        assert!(c.current_task.is_none());
    }

    #[test]
    fn questions_are_not_statements() {
        let mut c = ConversationState::new();
        assert!(c.observe_user("Czy mój projekt nazywa się AETHER?").is_empty());
    }
}
