//! Candidate ranker: every candidate is scored on seven criteria, weighted by the kind of task.
//!
//!   relevance · instruction compliance · context consistency · correctness · completeness · grounding · clarity
//!
//! A fluent answer that does not do what was asked (a polite filler instead of code, "I don't know" when the
//! article was found) is rejected, whatever the model's own token probabilities say. The model's confidence
//! is only a small tie-breaker.

use crate::codecheck::{self, CodeReport};
use crate::generate::Candidate;
use crate::intent::Intent;
use crate::knowledge::{key_terms, stem};
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskType {
    Code,
    Factual,
    SmallTalk,
    Open,
}

impl TaskType {
    pub fn of(intent: Intent) -> TaskType {
        match intent {
            Intent::CodeGeneration | Intent::CodeExplanation => TaskType::Code,
            Intent::FactualQuery | Intent::Research | Intent::Comparison => TaskType::Factual,
            Intent::Greeting | Intent::SmallTalk | Intent::Clarification => TaskType::SmallTalk,
            _ => TaskType::Open,
        }
    }

    /// weights: relevance, compliance, context, correctness, completeness, grounding, clarity
    fn weights(self) -> [f32; 7] {
        match self {
            TaskType::Code => [0.10, 0.35, 0.05, 0.25, 0.15, 0.0, 0.10],
            TaskType::Factual => [0.20, 0.15, 0.05, 0.25, 0.05, 0.20, 0.10],
            TaskType::SmallTalk => [0.30, 0.20, 0.20, 0.0, 0.0, 0.0, 0.30],
            TaskType::Open => [0.25, 0.30, 0.10, 0.0, 0.15, 0.0, 0.20],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RankContext {
    pub instruction: String,
    /// the subject of the question / topic of a follow-up
    pub subject: String,
    pub language: Option<String>,
    pub facts: Vec<(String, String)>,
    /// one of the facts is an article about exactly the subject
    pub exact_fact: bool,
    pub follow_up_topic: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Criteria {
    pub relevance: f32,
    pub compliance: f32,
    pub context: f32,
    pub correctness: f32,
    pub completeness: f32,
    pub grounding: f32,
    pub clarity: f32,
}

#[derive(Clone, Debug)]
pub struct Scored {
    pub index: usize,
    pub criteria: Criteria,
    pub total: f32,
    pub rejected: Option<String>,
    pub code: Option<CodeReport>,
    /// share of sentences supported by one fact (lexical check, not proof)
    pub support: Option<f32>,
    /// numbers (years, dates, amounts) in the answer that appear in no source — a strong sign of invention
    pub unsupported_numbers: Vec<String>,
}

/// Numbers of two or more digits in `text` that do not occur in any fact.
pub fn unsupported_numbers(text: &str, facts: &[(String, String)]) -> Vec<String> {
    let nums = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_ascii_digit()).filter(|n| n.len() >= 2).map(str::to_string).collect()
    };
    let known: HashSet<String> = facts.iter().flat_map(|(t, x)| nums(&format!("{t} {x}"))).collect();
    let mut out: Vec<String> = nums(text).into_iter().filter(|n| !known.contains(n)).collect();
    out.dedup();
    out
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
re!(REFUSAL, r"(?i)(jestem za mały|nie potrafię|nie umiem|nie mogę tego zrobić|nie jestem w stanie|nie nauczyłem się)");
re!(FILLER, r"(?i)^(w porządku|jasne|dobrze|cześć|dzień dobry|ok)?[.!,]?\s*(daj znać,? jeśli|w czym mogę (ci )?pomóc|zadaj pytanie|jestem tu,? gdybyś|o czym (chcesz )?porozmawia)");
re!(DONT_KNOW, r"(?i)(nie wiem|nie znam odpowiedzi|nie mam wiarygodnych|dotyczą czegoś innego|nie ma informacji|nie odpowiem pewnie|nic w nim nie ma|nie ma nic o|jest tylko hasło|źródło, które mam|znalazłem tylko informacje)");
re!(ENCYCLOPEDIC, r"( – |położon|województw|\((ang|niem|łac)\.|\bur\.|\bgmin)");

/// Programming concepts in a (Polish or English) request and the identifiers that express them in code.
const CONCEPTS: &[(&[&str], &[&str])] = &[
    (&["dodaj", "suma", "sumę", "sum", "add"], &["sum", "add", "+"]),
    (&["odejm", "różnic", "subtract"], &["sub", "-"]),
    (&["mnoż", "iloczyn", "multipl"], &["mul", "*", "prod"]),
    (&["dziel", "divide"], &["div", "/"]),
    (&["największ", "maksym", "max", "largest"], &["max", "largest", ">"]),
    (&["najmniejsz", "minim", "min", "smallest"], &["min", "smallest", "<"]),
    (&["odwr", "revers"], &["reverse", "[::-1]", "rev"]),
    (&["napis", "tekst", "string", "słow"], &["str", "string", "text", "word"]),
    (&["pierwsz", "prime"], &["prime", "%"]),
    (&["silni", "factorial"], &["factorial", "fact", "*"]),
    (&["plik", "file"], &["file", "open", "read", "path"]),
    (&["lini", "line"], &["line", "readlines", "split"]),
    (&["list", "tablic"], &["list", "[", "append"]),
    (&["kalkulator", "calculator", "oblicz"], &["calc", "+", "-", "*", "/", "input", "operator"]),
    (&["pętl", "loop", "wypisz", "wypisuje"], &["for ", "while ", "print", "range"]),
    (&["liczb", "number"], &["int", "num", "range", "float"]),
    (&["sortuj", "posortuj", "sort"], &["sort"]),
    (&["imię", "przywit", "hello", "greet"], &["input", "print", "hello", "name"]),
];

/// (concepts in the request, concepts expressed in the code)
pub fn code_relevance(instruction: &str, code: &str) -> (usize, usize) {
    let q = instruction.to_lowercase();
    let c = code.to_lowercase();
    let asked: Vec<&(&[&str], &[&str])> = CONCEPTS.iter().filter(|(ws, _)| ws.iter().any(|w| q.contains(w))).collect();
    let matched = asked.iter().filter(|(_, ids)| ids.iter().any(|i| c.contains(i))).count();
    (asked.len(), matched)
}

pub fn content_stems(text: &str) -> HashSet<String> {
    key_terms(text, 1000).into_iter().filter(|w| w.chars().count() > 3).map(|w| stem(&w)).collect()
}

fn proper_nouns(sentence: &str) -> HashSet<String> {
    let words: Vec<&str> = sentence.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let mut out: HashSet<String> = words.iter().skip(1).filter(|w| w.chars().next().is_some_and(char::is_uppercase) && w.chars().count() > 2)
        .map(|w| stem(w)).collect();
    if let Some(first) = words.first() {
        if first.chars().next().is_some_and(char::is_uppercase) && first.chars().count() > 3
            && !crate::knowledge::STOPWORDS.contains(first.to_lowercase().as_str()) {
            out.insert(stem(first));
        }
    }
    out
}

/// A sentence is source-based if one fact holds ≥ 60 % of its content words and every name in it.
pub fn supported_by(sentence: &str, facts: &[HashSet<String>]) -> bool {
    let w = content_stems(sentence);
    if w.len() < 2 {
        return false;
    }
    let names = proper_nouns(sentence);
    facts.iter().any(|f| w.intersection(f).count() as f32 / w.len() as f32 >= 0.6 && names.is_subset(f))
}

pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        cur.push(*c);
        let end = matches!(c, '.' | '!' | '?' | '\n') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if end {
            let last = cur.split_whitespace().last().unwrap_or("").to_lowercase();
            let last = last.trim_start_matches(['(', '„', '"', '[']);
            let abbrev = ["ur.", "zm.", "m.in.", "r.", "tzw.", "np.", "św.", "ok.", "ang.", "łac.", "niem.", "gr.", "fr.", "ros.", "wł.", "dr.", "prof."].contains(&last);
            if !abbrev || *c == '\n' {
                if cur.trim().chars().count() > 15 {
                    out.push(cur.trim().to_string());
                }
                cur.clear();
            }
        }
    }
    if cur.trim().chars().count() > 15 {
        out.push(cur.trim().to_string());
    }
    out
}

fn clarity(text: &str, prose_expected: bool) -> f32 {
    let toks: Vec<&str> = text.split_whitespace().collect();
    let mut c: f32 = 1.0;
    if toks.len() >= 6 {
        let grams: Vec<_> = toks.windows(3).collect();
        let uniq: HashSet<_> = grams.iter().collect();
        c -= 1.0 - uniq.len() as f32 / grams.len() as f32; // loops
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.windows(6).any(|w| w.iter().all(|c| *c == w[0] && !c.is_whitespace())) {
        c -= 0.4;
    }
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    if !letters.is_empty() {
        let foreign = letters.iter().filter(|c| (**c as u32) >= 0x250).count() as f32 / letters.len() as f32;
        c -= foreign;
    }
    if prose_expected {
        // fragments: dangling ":" at the end, closing quote without an opening one, no letters at all
        let t = text.trim_end_matches(['.', ' ']);
        let (open, close) = (text.matches('„').count(), text.matches('”').count());
        if t.ends_with(':') || t.ends_with(":”") || close > open || !text.chars().any(char::is_alphabetic) {
            c -= 0.5;
        }
        let sym = text.chars().filter(|c| "(){}[]_=<>\\|#$@*/;\"'`".contains(*c)).count() as f32 / text.chars().count().max(1) as f32;
        if sym > 0.08 {
            c -= (sym / 0.2).min(1.0) * 0.6;
        }
    }
    c.clamp(0.0, 1.0)
}

pub fn score(task: TaskType, index: usize, cand: &Candidate, ctx: &RankContext) -> Scored {
    let text = cand.text.trim();
    let lower = text.to_lowercase();
    let mut k = Criteria::default();
    let mut rejected = None;
    let mut code = None;
    let mut support = None;
    let mut bad_numbers = vec![];
    let fact_sets: Vec<HashSet<String>> = ctx.facts.iter().map(|(t, x)| content_stems(&format!("{t} {x}"))).collect();
    let subject = content_stems(&ctx.subject);
    let words = text.split_whitespace().count();

    match task {
        TaskType::Code => {
            let lang = ctx.language.clone().unwrap_or_else(|| "Python".into());
            let r = codecheck::check(text, &lang);
            let is_code = r.code_likeness >= 0.5 && r.lines >= 1;
            let (concepts, matched) = code_relevance(&ctx.instruction, &r.code);
            // code that a real parser rejects does not fulfil the request
            k.compliance = if REFUSAL.is_match(text) || FILLER.is_match(text) { 0.0 } else if is_code { if r.syntax_ok || !r.checked { 1.0 } else { 0.25 } } else { 0.1 };
            k.correctness = if r.syntax_ok { 0.7 } else if !r.checked && is_code { 0.4 } else { 0.1 }; // never 1.0: not executed
            k.completeness = (r.lines as f32 / 3.0).min(1.0);
            // does the code relate to what was asked? (concept dictionary PL→EN; tests only when asked for)
            let asked_tests = ctx.instruction.to_lowercase().contains("test");
            let is_test = r.code.trim_start().starts_with("def test") || r.code.contains("self.assert") || r.code.contains("assertEqual");
            k.relevance = if !is_code { 0.2 } else if concepts == 0 { 0.7 } else { 0.3 + 0.7 * matched as f32 / concepts as f32 };
            if is_test && !asked_tests {
                k.relevance *= 0.5;
            }
            k.context = 0.8;
            k.clarity = clarity(text, false);
            code = Some(r);
        }
        TaskType::Factual => {
            let dont_know = DONT_KNOW.is_match(&lower);
            let mentions = subject.is_empty() || content_stems(text).intersection(&subject).count() > 0;
            k.relevance = if mentions { 1.0 } else if dont_know { 0.5 } else { 0.2 };
            k.compliance = if dont_know && ctx.exact_fact { 0.1 } else if FILLER.is_match(text) || REFUSAL.is_match(text) { 0.05 } else { 0.9 };
            let sents = sentences(text);
            let s = if sents.is_empty() { 0.0 } else { sents.iter().filter(|x| supported_by(x, &fact_sets)).count() as f32 / sents.len() as f32 };
            if !fact_sets.is_empty() {
                support = Some(s);
            }
            k.correctness = if fact_sets.is_empty() { if dont_know { 0.6 } else { 0.3 } } else { s };
            if !ctx.facts.is_empty() {
                bad_numbers = unsupported_numbers(text, &ctx.facts);
                if !bad_numbers.is_empty() {
                    k.correctness *= 0.2; // invented dates are worse than vagueness
                }
            }
            let cs = content_stems(text);
            k.grounding = fact_sets.iter().map(|f| if cs.is_empty() { 0.0 } else { cs.intersection(f).count() as f32 / cs.len() as f32 }).fold(0.0, f32::max);
            k.completeness = (words as f32 / 8.0).min(1.0);
            k.context = match &ctx.follow_up_topic {
                Some(t) => if content_stems(text).intersection(&content_stems(t)).count() > 0 { 1.0 } else { 0.3 },
                None => 0.8,
            };
            k.clarity = clarity(text, true);
        }
        TaskType::SmallTalk => {
            let off = ENCYCLOPEDIC.is_match(text) || DONT_KNOW.is_match(&lower) || lower.contains("źród");
            k.relevance = if off { 0.1 } else { 1.0 };
            k.compliance = if words == 0 { 0.0 } else if words > 45 { 0.4 } else { 1.0 };
            k.context = if off { 0.2 } else { 0.9 };
            k.clarity = clarity(text, true);
        }
        TaskType::Open => {
            let inst = content_stems(&ctx.instruction);
            let cs = content_stems(text);
            let overlap = if inst.is_empty() { 0.5 } else { (cs.intersection(&inst).count() as f32 / inst.len() as f32 * 2.0).min(1.0) };
            k.relevance = 0.4 + 0.6 * overlap;
            k.compliance = if REFUSAL.is_match(text) || FILLER.is_match(text) { 0.05 } else { 0.9 };
            k.completeness = (words as f32 / 12.0).min(1.0);
            k.context = 0.8;
            k.clarity = clarity(text, true);
        }
    }
    let w = task.weights();
    let v = [k.relevance, k.compliance, k.context, k.correctness, k.completeness, k.grounding, k.clarity];
    let mut total: f32 = w.iter().zip(v).map(|(a, b)| a * b).sum();
    total += 0.05 * cand.mean_logprob.exp(); // the model's own confidence: tie-breaker only
    if text.is_empty() {
        rejected = Some("pusta odpowiedź".into());
    } else if task != TaskType::SmallTalk && k.compliance < 0.3 {
        rejected = Some(if task == TaskType::Code { "nie zawiera kodu — nie wykonuje polecenia" } else { "nie wykonuje polecenia" }.into());
    } else if task == TaskType::SmallTalk && k.relevance < 0.3 {
        rejected = Some("nie pasuje do rozmowy (fragment encyklopedii / „nie wiem”)".into());
    }
    if rejected.is_some() {
        total -= 1.0;
    }
    Scored { index, criteria: k, total, rejected, code, support, unsupported_numbers: bad_numbers }
}

/// Score all candidates; best first.
pub fn rank(task: TaskType, cands: &[Candidate], ctx: &RankContext) -> Vec<Scored> {
    let mut s: Vec<Scored> = cands.iter().enumerate().map(|(i, c)| score(task, i, c, ctx)).collect();
    s.sort_by(|a, b| b.total.total_cmp(&a.total));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(t: &str, lp: f32) -> Candidate {
        Candidate { text: t.into(), tokens: 10, mean_logprob: lp, temperature: 0.8 }
    }

    #[test]
    fn code_task_rejects_polite_filler_even_if_confident() {
        let ctx = RankContext { instruction: "Napisz kod w Pythonie".into(), language: Some("Python".into()), ..Default::default() };
        let r = rank(TaskType::Code, &[c("W porządku. Daj znać, jeśli będziesz czegoś potrzebować.", -0.05),
                                       c("name = input(\"Jak masz na imię? \")\nprint(f\"Cześć, {name}!\")", -1.5)], &ctx);
        assert_eq!(r[0].index, 1);
        assert!(r[1].rejected.is_some());
        assert!(r[1].criteria.compliance < 0.3);
    }

    #[test]
    fn factual_prefers_supported_and_rejects_dont_know_when_article_found() {
        let ctx = RankContext { subject: "Kraków".into(), exact_fact: true,
                                facts: vec![("Kraków".into(), "Kraków – miasto w południowej Polsce nad Wisłą.".into())], ..Default::default() };
        let r = rank(TaskType::Factual, &[c("Nie wiem tego na pewno.", -0.1), c("To polski klub z siedzibą w Warszawie.", -0.4),
                                          c("Kraków leży w południowej Polsce nad Wisłą.", -1.2)], &ctx);
        assert_eq!(r[0].index, 2);
        assert_eq!(r[0].support, Some(1.0));
        assert!(r.iter().find(|s| s.index == 0).unwrap().rejected.is_some());
    }

    #[test]
    fn invented_numbers_lose() {
        let ctx = RankContext { subject: "Mikołaj Kopernik".into(), exact_fact: true,
            facts: vec![("Mikołaj Kopernik".into(), "Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom.".into())], ..Default::default() };
        let r = rank(TaskType::Factual, &[c("Mikołaj Kopernik (ur. 21 lipca 1933 w Warszawie) – polski astronom.", -0.2),
                                          c("Mikołaj Kopernik (ur. 19 lutego 1473 w Toruniu) – polski astronom.", -0.9)], &ctx);
        assert_eq!(r[0].index, 1);
        assert_eq!(r[1].unsupported_numbers, vec!["21", "1933"]);
    }

    #[test]
    fn code_relevance_prefers_code_that_does_what_was_asked() {
        let ctx = RankContext { instruction: "Napisz funkcję w Pythonie, która odwraca napis".into(), language: Some("Python".into()), ..Default::default() };
        let r = rank(TaskType::Code, &[c("def test_i18n(self):\n    output = self.render('x')\n    self.assertEqual(output, 'x')", -0.2),
                                       c("def reverse_string(s):\n    return s[::-1]", -1.0)], &ctx);
        assert_eq!(r[0].index, 1);
    }

    #[test]
    fn fragments_and_broken_code_are_weak() {
        let r = rank(TaskType::SmallTalk, &[c("Poprawna odpowiedź to:”.", -0.2)], &RankContext::default());
        assert!(r[0].criteria.clarity < 0.6);
        let ctx = RankContext { language: Some("Python".into()), ..Default::default() };
        let r = rank(TaskType::Code, &[c("Prawidłowa odpowiedź to (2,3).", -0.2)], &ctx);
        assert!(r[0].rejected.is_some(), "text that fails the parser is not code");
    }

    #[test]
    fn small_talk_rejects_encyclopedia() {
        let r = rank(TaskType::SmallTalk, &[c("W. Morawski – wieś w Polsce położona w województwie.", -0.2), c("Dzięki! Miło mi.", -1.0)], &RankContext::default());
        assert_eq!(r[0].index, 1);
    }
}
