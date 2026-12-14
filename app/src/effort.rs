//! EFFORT: how much work the assistant may spend on one message. Exactly six levels:
//! LOW, MEDIUM, HIGH, VERY HIGH, MAX, ULTRA (there is no "maximum").
//!
//! A level sets the *budget*; the difficulty estimator decides how much of it a message actually needs —
//! a greeting gets one candidate even at ULTRA. The estimator never changes the level itself.
//!
//! Budgets come from measurements on this machine (benchmarks/etap1-silnik.md): one model candidate of
//! ~60 tokens costs ≈ 130 ms with the int8 engine plus ≈ 30–180 ms of prompt processing, a retrieval
//! query 5–70 ms. Time limits are hard: generation stops when the deadline passes.

use crate::intent::{Classification, Intent};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    Low,
    Medium,
    High,
    VeryHigh,
    Max,
    Ultra,
}

pub const ALL: [Level; 6] = [Level::Low, Level::Medium, Level::High, Level::VeryHigh, Level::Max, Level::Ultra];

impl Level {
    pub fn name(self) -> &'static str {
        match self {
            Level::Low => "low",
            Level::Medium => "medium",
            Level::High => "high",
            Level::VeryHigh => "very-high",
            Level::Max => "max",
            Level::Ultra => "ultra",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Level::Low => "LOW",
            Level::Medium => "MEDIUM",
            Level::High => "HIGH",
            Level::VeryHigh => "VERY HIGH",
            Level::Max => "MAX",
            Level::Ultra => "ULTRA",
        }
    }

    /// Accepts the names and labels above ("very high", "VERY-HIGH", "very_high"). No "maximum".
    pub fn parse(s: &str) -> Option<Level> {
        let k = s.trim().to_lowercase().replace([' ', '_'], "-");
        ALL.iter().copied().find(|l| l.name() == k)
    }

    pub fn profile(self) -> Profile {
        // candidates: model variants to compare · regen: extra attempts when variants duplicate
        // facts: retrieval budget · verify: verification passes over the chosen answer
        // tokens: max new tokens · time_ms: hard deadline for the whole answer
        let (candidates, regen, facts, verify, tokens, time_ms, description) = match self {
            Level::Low => (1, 0, 0, 0, 100, 1_500, "jedna próba, bez wyszukiwania, minimalna kontrola"),
            Level::Medium => (1, 1, 3, 1, 150, 3_000, "kontekst i fakty, kontrola zgodności z pytaniem"),
            Level::High => (4, 2, 3, 1, 150, 5_000, "kilka wariantów, ocena według kryteriów, weryfikacja"),
            Level::VeryHigh => (6, 3, 4, 2, 180, 8_000, "więcej wariantów i faktów, podwójna weryfikacja"),
            Level::Max => (8, 4, 5, 2, 200, 12_000, "dwie temperatury, weryfikacja zdań w źródłach, ponowna próba"),
            Level::Ultra => (12, 6, 5, 3, 220, 20_000, "rozszerzone wyszukiwanie, najwięcej prób i weryfikacji"),
        };
        Profile { level: self, candidates, regen, facts, verify, max_new_tokens: tokens, time_budget_ms: time_ms,
                  expand_search: self == Level::Ultra, two_temperatures: self >= Level::Max, description }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub level: Level,
    pub candidates: usize,
    pub regen: usize,
    pub facts: usize,
    pub verify: usize,
    pub max_new_tokens: usize,
    pub time_budget_ms: u64,
    pub expand_search: bool,
    pub two_temperatures: bool,
    pub description: &'static str,
}

/// Difficulty in [0, 1] with the reasons, from the message and its classification.
pub fn difficulty(cls: &Classification, text: &str) -> (f32, Vec<String>) {
    let mut d: f32 = 0.0;
    let mut why = vec![];
    let words = text.split_whitespace().count();
    match cls.primary {
        Intent::Greeting | Intent::SmallTalk | Intent::Command | Intent::Statement => {
            why.push("rozmowa / polecenie systemowe — wystarczy jedna próba".into());
            return (0.0, why);
        }
        Intent::CodeGeneration | Intent::CodeExplanation => {
            d += 0.6;
            why.push("kod: warto porównać kilka prób i sprawdzić składnię".into());
        }
        Intent::FactualQuery | Intent::Research | Intent::Comparison => {
            d += 0.5;
            why.push("fakty: warianty porównywane ze źródłami".into());
        }
        Intent::CreativeTask | Intent::Opinion | Intent::Instruction => {
            d += 0.4;
            why.push("tekst otwarty: kilka wariantów pomaga".into());
        }
        _ => d += 0.3,
    }
    if words > 25 {
        d += 0.2;
        why.push(format!("długa wiadomość ({words} słów)"));
    }
    if cls.has(Intent::FollowUp) {
        d += 0.1;
        why.push("zależy od kontekstu".into());
    }
    (d.min(1.0), why)
}

/// How many model candidates to generate: the level's budget scaled by difficulty, at least one.
pub fn candidates_for(profile: &Profile, difficulty: f32) -> usize {
    1 + ((profile.candidates.saturating_sub(1)) as f32 * difficulty).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intent::{classify, ContextHint};

    #[test]
    fn exactly_six_levels_no_maximum() {
        assert_eq!(ALL.len(), 6);
        assert_eq!(Level::parse("very high"), Some(Level::VeryHigh));
        assert_eq!(Level::parse("ULTRA"), Some(Level::Ultra));
        assert_eq!(Level::parse("max"), Some(Level::Max));
        assert_eq!(Level::parse("maximum"), None);
    }

    #[test]
    fn budgets_grow_with_level() {
        let p: Vec<Profile> = ALL.iter().map(|l| l.profile()).collect();
        for w in p.windows(2) {
            assert!(w[1].candidates >= w[0].candidates && w[1].time_budget_ms > w[0].time_budget_ms);
        }
        assert_eq!(p[0].facts, 0); // LOW does not search
    }

    #[test]
    fn greeting_uses_one_candidate_even_at_ultra() {
        let c = classify("hej", &ContextHint::default());
        let (d, _) = difficulty(&c, "hej");
        assert_eq!(candidates_for(&Level::Ultra.profile(), d), 1);
        let c = classify("Napisz kod w Pythonie, który liczy silnię", &ContextHint::default());
        let (d, _) = difficulty(&c, "Napisz kod w Pythonie, który liczy silnię");
        assert!(candidates_for(&Level::Ultra.profile(), d) >= 6);
    }
}

/// FASTMODE: the same level, but one candidate, no regeneration, no verification passes and no second
/// search — the answer comes faster and the trace says reasoning was limited.
pub fn fastmode(p: Profile) -> Profile {
    Profile { candidates: 1, regen: 0, verify: 0, expand_search: false, two_temperatures: false,
              facts: p.facts.min(2), time_budget_ms: p.time_budget_ms.min(3000), ..p }
}
