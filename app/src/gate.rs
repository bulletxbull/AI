//! Retrieval gate and query understanding.
//!
//! Searching the knowledge index is a deliberate decision, made before any search, with a reason:
//! conversation, code, maths, logic, creative writing and questions answered by the conversation itself
//! never trigger it; factual questions (and follow-ups about a factual topic) do; unclear messages do not
//! (no aggressive search). The query is the *subject* of the question ("Kim był Mikołaj Kopernik?" →
//! "Mikołaj Kopernik"), not a bag of every word in the message.

use crate::context::{Resolution, Resolved};
use crate::intent::{Classification, Intent};
use crate::knowledge::key_terms;
use regex::Regex;
use std::sync::LazyLock;

#[derive(Clone, Debug, PartialEq)]
pub struct GateDecision {
    pub retrieve: bool,
    pub reason: String,
    /// the subject of the question in the user's words ("Mikołaj Kopernik")
    pub subject: String,
    /// content words for the search engine
    pub terms: Vec<String>,
    /// the question needs current information from the internet, which is not available offline
    pub needs_internet: bool,
}

static SUBJECT: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?i)^(?:a\s+)?(?:wyjaśnij,?\s+|powiedz(?: mi)?,?\s+|opowiedz(?: mi)?\s+)?(?:kim\s+(?:był|była|byli|jest|są)|kto\s+(?:to\s+był|to\s+jest|to|był|była|napisał|wynalazł|odkrył|założył|zbudował|namalował|skomponował)|co\s+to\s+(?:jest|są|był|była)|czym\s+(?:jest|są|był|była)|gdzie\s+(?:leży|jest|znajduje się|leżą)|kiedy\s+(?:był|była|było|powstał|powstała|powstało|zaczęła się|zaczął się|zaczęło się|skończyła się|odbyła się|odbył się|urodził się|zmarł|zmarła)|o|co wiesz o|jak działa|jaka jest stolica)\s+(?P<subj>.+?)\s*\??$"
).unwrap());

static TAIL_VERB: LazyLock<Regex> = LazyLock::new(|| Regex::new(
    r"(?i)^(?P<subj>.+?)\s+(?:zaczęła się|zaczął się|zaczęło się|powstał|powstała|powstało|leży|się zaczęła|był|była|jest)\s*\??$"
).unwrap());

/// The subject of a factual question, in the user's words.
pub fn subject_of(question: &str) -> String {
    let q = question.trim().trim_end_matches(['?', '.', '!']).trim();
    let lower = q.to_lowercase();
    let skip = ["a teraz ", "teraz ", "a tak w ogóle ", "zmieńmy temat ", "a "].iter()
        .find(|p| lower.starts_with(*p)).map(|p| p.chars().count()).unwrap_or(0);
    let q: String = q.chars().skip(skip).collect();
    let q = q.trim_start_matches([',', ' ']);
    if let Some(c) = SUBJECT.captures(q) {
        let s = c["subj"].trim().to_string();
        // "kiedy zaczęła się II wojna światowa" is captured directly; "kiedy II wojna światowa się zaczęła"
        return TAIL_VERB.captures(&s).map(|t| t["subj"].to_string()).unwrap_or(s);
    }
    if let Some(c) = TAIL_VERB.captures(q) {
        return c["subj"].to_string();
    }
    q.to_string()
}

pub fn decide(cls: &Classification, resolved: &Resolved, answered_by_context: bool, budget: usize) -> GateDecision {
    let off = |reason: &str| GateDecision { retrieve: false, reason: reason.into(), subject: String::new(), terms: vec![], needs_internet: false };
    if budget == 0 {
        return off("effort LOW: bez wyszukiwania");
    }
    if answered_by_context {
        return off("odpowiedź wynika z rozmowy — wyszukiwanie zbędne");
    }
    match cls.primary {
        Intent::Greeting | Intent::SmallTalk | Intent::Clarification | Intent::Command | Intent::Statement => {
            return off("zwykła rozmowa — wyszukiwanie zbędne");
        }
        Intent::CodeGeneration | Intent::CodeExplanation => return off("kod — wiedza encyklopedyczna nie pomoże"),
        Intent::MathematicalReasoning => return off("matematyka — kalkulator, nie wyszukiwarka"),
        Intent::LogicalReasoning => return off("logika — wszystkie dane są w pytaniu"),
        Intent::CreativeTask | Intent::Opinion => return off("tekst twórczy / opinia — bez wyszukiwania"),
        _ => {}
    }
    if cls.has(Intent::Research) {
        return GateDecision { retrieve: false, needs_internet: true, subject: subject_of(&resolved.instruction), terms: vec![],
                              reason: "potrzebne aktualne dane z internetu — moduł Research nie jest dostępny (praca offline)".into() };
    }
    let factual = cls.has(Intent::FactualQuery) || cls.has(Intent::Comparison)
        || (resolved.kind == Resolution::TopicFollowUp && resolved.topic.as_ref().is_some_and(|t| !t.starts_with("kod:")));
    if !factual {
        return off("nie rozpoznano pytania o fakt — bez wyszukiwania (zasada: niepewność ≠ agresywne szukanie)");
    }
    // query understanding: the subject of the question, plus the topic for follow-ups ("a kiedy powstał?")
    let mut subject = subject_of(&resolved.instruction);
    if resolved.kind == Resolution::TopicFollowUp {
        if let Some(t) = &resolved.topic {
            let own = key_terms(&subject, 6);
            subject = if own.is_empty() || own.len() <= 1 { t.clone() } else { format!("{t} {subject}") };
        }
    }
    let terms = key_terms(&subject, 8);
    if terms.is_empty() {
        return off("pytanie bez tematu do wyszukania");
    }
    GateDecision { retrieve: true, reason: format!("pytanie o fakt — temat: „{subject}”"), subject, terms, needs_internet: false }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ConversationState;
    use crate::intent::classify;

    fn gate(turns: &[&str]) -> GateDecision {
        let mut st = ConversationState::new();
        let mut d = None;
        for (i, m) in turns.iter().enumerate() {
            let cls = classify(m, &st.hint());
            let r = st.resolve(m, &cls);
            d = Some(decide(&cls, &r, false, 3));
            let topic = if i == 0 && cls.primary == Intent::FactualQuery { Some(subject_of(m)) } else { None };
            st.finish(m, "…", &cls, &r, None, None, true, topic);
        }
        d.unwrap()
    }

    #[test]
    fn subjects() {
        assert_eq!(subject_of("Kim był Mikołaj Kopernik?"), "Mikołaj Kopernik");
        assert_eq!(subject_of("kiedy zaczęła się II wojna światowa"), "II wojna światowa");
        assert_eq!(subject_of("Gdzie leży Kraków?"), "Kraków");
        assert_eq!(subject_of("A teraz wyjaśnij, czym jest GPU"), "GPU");
        assert_eq!(subject_of("Kto napisał Pana Tadeusza?"), "Pana Tadeusza");
    }

    #[test]
    fn spec_table() {
        for m in ["Hej", "Jak się masz?", "Napisz kod w Pythonie", "5323 × 3242", "Ooo widzę, że dużo już rozumiesz", "pomocy"] {
            assert!(!gate(&[m]).retrieve, "{m}");
        }
        let d = gate(&["Kim był Mikołaj Kopernik?"]);
        assert!(d.retrieve);
        assert_eq!(d.terms, vec!["mikołaj", "kopernik"]);
        let d = gate(&["Jaka jest najnowsza wersja Rust?"]);
        assert!(!d.retrieve && d.needs_internet);
    }

    #[test]
    fn follow_up_uses_topic_not_history_words() {
        let d = gate(&["Kim był Mikołaj Kopernik?", "a kiedy umarł?"]);
        assert!(d.retrieve);
        assert!(d.terms.contains(&"kopernik".to_string()), "{:?}", d.terms);
        // a code continuation never searches, whatever came before
        assert!(!gate(&["ooo widzę że rozumiesz dużo już", "Napisz krótki kod w Pythonie", "Ale i tak spróbuj"]).retrieve);
    }
}
