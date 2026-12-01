//! Confidence engine: how much the answer can be trusted, from the *evidence*, not from the ranker's score
//! or the model's token probabilities (a fluent wrong sentence has high token probability).
//!
//!   HIGH    — produced or checked by an exact tool (calculator, logic solver with independent check), or
//!             stated by the user in this conversation
//!   MEDIUM  — plausible and partly checked (sentences supported by an exact source, valid code syntax,
//!             a fitting reply in conversation), but not proven
//!   LOW     — unchecked, weakly supported or not quite on task
//!   UNKNOWN — the data needed to answer are missing (nothing found, internet required)

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Unknown,
    Low,
    Medium,
    High,
}

impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Level::High => "HIGH",
            Level::Medium => "MEDIUM",
            Level::Low => "LOW",
            Level::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Confidence {
    pub level: Level,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Evidence {
    /// exact tool result (calculator, solver) and whether it was independently verified
    pub tool_verified: Option<bool>,
    pub from_user_facts: bool,
    pub needs_internet: bool,
    /// facts were needed (retrieval decided ON) — and how many were found
    pub needed_facts: bool,
    pub facts_found: usize,
    pub exact_source: bool,
    /// share of sentences supported by a fact (lexical)
    pub support: Option<f32>,
    pub compliance: f32,
    pub clarity: f32,
    pub code_syntax_ok: Option<bool>,
    pub small_talk: bool,
    pub contradiction: bool,
    pub rejected_all: bool,
    /// the answer contains numbers that occur in no source
    pub unsupported_numbers: bool,
    /// how well the answer relates to the request (ranker's relevance criterion)
    pub relevance: f32,
    /// the answer is a verbatim quotation from a source
    pub quoted: bool,
}

pub fn assess(e: &Evidence) -> Confidence {
    let mut r = vec![];
    let level = if let Some(verified) = e.tool_verified {
        r.push(if verified { "wynik narzędzia, sprawdzony niezależną metodą".into() } else { "wynik narzędzia (bez drugiego sprawdzenia)".into() });
        if verified { Level::High } else { Level::Medium }
    } else if e.from_user_facts {
        r.push("na podstawie tego, co powiedziałeś w rozmowie".into());
        Level::High
    } else if e.needs_internet {
        r.push("potrzebne aktualne dane z internetu, których nie mam".into());
        Level::Unknown
    } else if e.rejected_all {
        r.push("żaden wariant nie spełnił polecenia — pokazuję najlepszą próbę".into());
        Level::Low
    } else if e.needed_facts && e.facts_found == 0 {
        r.push("nie znalazłem źródeł na ten temat".into());
        Level::Unknown
    } else if let Some(ok) = e.code_syntax_ok {
        if ok && e.compliance >= 0.5 && e.relevance >= 0.8 {
            r.push("składnia poprawna (parser), kod zawiera pojęcia z polecenia; nie był uruchamiany".into());
            Level::Medium
        } else if ok && e.compliance >= 0.5 {
            r.push("składnia poprawna, ale kod słabo pasuje do polecenia i nie był uruchamiany".into());
            Level::Low
        } else {
            r.push(if ok { "kod niepełny".into() } else { "błędy składni w kodzie".into() });
            Level::Low
        }
    } else if e.needed_facts && e.unsupported_numbers {
        r.push("odpowiedź zawiera liczby, których nie ma w źródłach — prawdopodobnie zmyślone".into());
        Level::Low
    } else if e.needed_facts && e.quoted {
        r.push("cytat ze źródła (Wikipedia); dopasowanie zdania do pytania jest heurystyczne".into());
        if e.exact_source { Level::Medium } else { Level::Low }
    } else if e.needed_facts {
        let s = e.support.unwrap_or(0.0);
        r.push(format!("{:.0}% zdań ma oparcie w jednym ze źródeł (sprawdzenie słów i nazw, nie dowód)", s * 100.0));
        if e.exact_source && s >= 0.6 && e.compliance >= 0.5 { Level::Medium } else { Level::Low }
    } else if e.small_talk {
        if e.compliance >= 0.5 && e.clarity >= 0.6 {
            r.push("odpowiedź pasuje do rozmowy (bez faktów do sprawdzenia)".into());
            Level::Medium
        } else {
            r.push("odpowiedź słabo pasuje do rozmowy".into());
            Level::Low
        }
    } else {
        r.push("odpowiedź modelu bez niezależnego sprawdzenia".into());
        if e.compliance >= 0.5 && e.clarity >= 0.6 { Level::Low } else { Level::Unknown }
    };
    let level = if e.contradiction && level > Level::Low {
        r.push("wykryto sprzeczność z wcześniejszymi informacjami".into());
        Level::Low
    } else {
        level
    };
    Confidence { level, reasons: r }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_follow_evidence() {
        assert_eq!(assess(&Evidence { tool_verified: Some(true), ..Default::default() }).level, Level::High);
        assert_eq!(assess(&Evidence { from_user_facts: true, ..Default::default() }).level, Level::High);
        assert_eq!(assess(&Evidence { needs_internet: true, ..Default::default() }).level, Level::Unknown);
        assert_eq!(assess(&Evidence { needed_facts: true, facts_found: 0, ..Default::default() }).level, Level::Unknown);
        let good = Evidence { needed_facts: true, facts_found: 3, exact_source: true, support: Some(1.0), compliance: 0.9, clarity: 1.0, ..Default::default() };
        assert_eq!(assess(&good).level, Level::Medium); // never HIGH from a lexical check
        assert_eq!(assess(&Evidence { code_syntax_ok: Some(true), compliance: 1.0, relevance: 1.0, ..Default::default() }).level, Level::Medium);
        // valid syntax alone is not enough: code unrelated to the request stays LOW
        assert_eq!(assess(&Evidence { code_syntax_ok: Some(true), compliance: 1.0, relevance: 0.4, ..Default::default() }).level, Level::Low);
    }

    #[test]
    fn off_task_answer_is_never_high() {
        // the case from the logs: a confident filler instead of code
        let e = Evidence { rejected_all: true, compliance: 0.0, clarity: 1.0, ..Default::default() };
        assert_eq!(assess(&e).level, Level::Low);
    }
}
