//! Knowledge engine: full-text search over the Wikipedia index (SQLite FTS5, built by the corpus pipeline).
//!
//! Search is meaning-aware where it can be without a semantic model:
//! * only content words are used (stopwords, question words and generic verbs are dropped),
//! * Polish inflection is handled by prefix stems ("Krakowie" → krakow*, "Wisła" → wisł*),
//! * an article whose whole title is made of the asked concepts ("II wojna światowa") wins, and its next
//!   fragments are used instead of unrelated articles,
//! * fragments that match only one of several query words are discarded.
//! Whether to search at all is decided elsewhere (gate.rs).

use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

pub static STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    "a aby ale albo ani bardzo bez by być był była było były będzie co czy czyli dla do gdy gdzie go i ich ile im \
     inne jak jaka jaki jakie jako je jego jej jest jestem jeszcze jeśli już ją kiedy kto która które którego której \
     który których ma mają mi mnie mu na nad nam nas nie nim niż no o od oraz po pod przed przez przy się sobie są ta \
     tak tam te tego tej ten też to tu tylko tym u w we więc z za ze że żeby lub czym czego jakim kim kogo komu ty ja \
     my wy on ona ono oni one mój twój nasz wasz swój the of and to in is was for on with as by at an be this that \
     from it or are which what who how why when where powiedz napisz opisz wiesz wiem wiedzieć możesz można mogę \
     chcę chcesz proszę opowiedz wyjaśnij wytłumacz podaj dlaczego czemu kiedy ile jakie jakiej jakich którzy coś \
     ktoś trochę dużo mało bardziej najbardziej temat ciebie cię tobie tobą mną nią niej nich nimi moja moje twoja \
     twoje działa działają robi robią oznacza znaczy nazywa wygląda powstał powstała powstało leży leżą znajduje \
     mieści odbyła odbył odbyło został została zostało zostały miał miała miało mam masz mamy teraz czym"
        .split_whitespace().collect()
});

static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\w+").unwrap());
static ROMAN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(II|III|IV|VI|VII|VIII|IX|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX|XXI)$").unwrap());

/// Lowercase and strip diacritics like SQLite's unicode61 tokenizer: ą→a, ó→o, ś→s, but ł stays ł.
pub fn fold(s: &str) -> String {
    s.to_lowercase().nfkd().filter(|c| !unicode_normalization::char::is_combining_mark(*c)).collect()
}

/// Content words of a text (lowercase), in order, without duplicates; Roman numerals are kept.
pub fn key_terms(text: &str, max: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for m in WORD.find_iter(text) {
        let raw = m.as_str();
        let w = raw.to_lowercase();
        let keep = ROMAN.is_match(raw)
            || (w.chars().count() >= 3 && !STOPWORDS.contains(w.as_str()) && !(w.chars().all(|c| c.is_ascii_digit()) && w.len() < 3));
        if keep && !out.contains(&w) {
            out.push(w);
        }
        if out.len() >= max {
            break;
        }
    }
    out
}

/// Prefix stem: wisła → wisł, kraków → krako, krakowie → krakow, pana → pan.
pub fn stem(word: &str) -> String {
    let w = fold(word);
    let n = w.chars().count();
    let take = if n >= 5 { (if n <= 6 { n - 1 } else { 6 }).clamp(4, 6) } else if n == 4 { 3 } else { n };
    w.chars().take(take).collect()
}

/// Is a (nominative) title word a form of the query word? Kraków ~ Krakowie, Wisła ~ Wisły, Tatry ~ Tatr,
/// but not Krakowiak ~ Krakowie and not Krakon ~ Kraków.
pub fn same_lemma(title_word: &str, query_word: &str) -> bool {
    let (w, u): (Vec<char>, Vec<char>) = (title_word.chars().collect(), query_word.chars().collect());
    if w == u {
        return true;
    }
    let cp = w.iter().zip(&u).take_while(|(a, b)| a == b).count();
    if cp < 3 {
        return false;
    }
    let vowel = |c: &char| "aeiouy".contains(*c);
    if w.len() > u.len() {
        return w.len() - u.len() == 1 && cp == u.len() && vowel(w.last().unwrap());
    }
    cp + 2 >= w.len() && w[cp..].iter().all(vowel)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub title: String,
    pub text: String,
    pub url: String,
    pub license: String,
    /// the article is about exactly what was asked (title made of the query's concepts)
    pub exact: bool,
}

pub struct Knowledge {
    db: Connection,
}

impl Knowledge {
    pub fn open(path: &Path) -> rusqlite::Result<Knowledge> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
        Ok(Knowledge { db })
    }

    fn rows(&self, sql: &str, args: &[&dyn rusqlite::ToSql]) -> Vec<(String, String, String, String, f64)> {
        let Ok(mut st) = self.db.prepare_cached(sql) else { return vec![] };
        st.query_map(args, |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get::<_, f64>(4).unwrap_or(0.0))))
            .map(|it| it.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    /// Search for `terms` (content words chosen by query understanding), at most `k` fragments.
    pub fn search(&self, terms: &[String], k: usize) -> Vec<Hit> {
        if terms.is_empty() || k == 0 {
            return vec![];
        }
        let parts: Vec<String> = terms.iter().map(|w| {
            if w.chars().count() >= 4 && !ROMAN.is_match(&w.to_uppercase()) { format!("\"{}\"*", stem(w)) } else { format!("\"{}\"", fold(w)) }
        }).collect();
        let qwords: Vec<String> = terms.iter().map(|w| fold(w)).collect();

        // 1. exact article: its lead and following fragments
        let mut hits = self.title_leads(&parts, &qwords, terms);
        if !hits.is_empty() {
            let title = hits[0].title.clone();
            let more = self.rows("SELECT title, text, url, license, 0 FROM chunks WHERE title = ?1 ORDER BY rowid LIMIT ?2",
                                 &[&title, &((k + 1) as i64)]);
            for (t, x, u, l, _) in more {
                if hits.len() >= k {
                    break;
                }
                if !hits.iter().any(|h| h.text == x) {
                    hits.push(Hit { title: t, text: x, url: u, license: l, exact: true });
                }
            }
            hits.truncate(k);
            return hits;
        }
        // 2. BM25: all terms first, any term as a fallback, filtered by coverage
        let mut rows = vec![];
        for joiner in [" AND ", " OR "] {
            rows = self.rows("SELECT title, text, url, license, bm25(chunks, 3.0, 1.0) FROM chunks WHERE chunks MATCH ?1 ORDER BY 5 LIMIT ?2",
                             &[&parts.join(joiner), &((4 * k) as i64)]);
            if !rows.is_empty() || parts.len() == 1 {
                break;
            }
        }
        let stems: Vec<String> = terms.iter().map(|w| if w.chars().count() >= 4 { stem(w) } else { fold(w) }).collect();
        let min_cov = if stems.len() <= 2 { 1.0 } else { 0.6 };
        let mut per_title: Vec<(String, usize)> = vec![];
        for (t, x, u, l, _) in rows {
            let words: HashSet<String> = WORD.find_iter(&format!("{t} {x}")).map(|m| fold(m.as_str())).collect();
            let cov = stems.iter().filter(|s| words.iter().any(|w| w.starts_with(s.as_str()))).count() as f64 / stems.len() as f64;
            let n = per_title.iter().find(|(pt, _)| *pt == t).map(|(_, n)| *n).unwrap_or(0);
            if cov < min_cov || n >= 2 || hits.iter().any(|h| h.text == x) {
                continue;
            }
            per_title.retain(|(pt, _)| *pt != t);
            per_title.push((t.clone(), n + 1));
            hits.push(Hit { title: t, text: x, url: u, license: l, exact: false });
            if hits.len() >= k {
                break;
            }
        }
        hits
    }

    fn title_leads(&self, parts: &[String], qwords: &[String], raw_terms: &[String]) -> Vec<Hit> {
        let q = format!("title : ({})", parts.iter().map(|p| format!("^{p}")).collect::<Vec<_>>().join(" OR "));
        let rows = self.rows("SELECT title, CAST(min(rowid) AS TEXT), '', '', 0 FROM chunks WHERE chunks MATCH ?1 GROUP BY title LIMIT 500", &[&q]);
        let low: Vec<String> = raw_terms.iter().map(|w| w.to_lowercase()).collect();
        let mut scored: Vec<(usize, usize, String, i64)> = vec![];
        for (title, rowid, ..) in rows {
            let rowid: i64 = rowid.parse().unwrap_or(0);
            let raw: Vec<&str> = WORD.find_iter(&title).map(|m| m.as_str()).collect();
            let words: Vec<String> = raw.iter().filter(|w| ROMAN.is_match(w) || (w.chars().count() >= 3 && !STOPWORDS.contains(w.to_lowercase().as_str())))
                .map(|w| fold(w)).collect();
            let covered = !words.is_empty() && words.iter().all(|w| qwords.iter().any(|q| same_lemma(w, q)));
            if !covered {
                continue;
            }
            let tl: Vec<String> = raw.iter().map(|w| w.to_lowercase()).collect();
            let equal = tl.iter().filter(|w| low.contains(w)).count();
            scored.push((words.len(), equal, title, rowid));
        }
        let Some(best) = scored.iter().map(|s| (s.0, s.1)).max() else { return vec![] };
        let mut chosen: Vec<&(usize, usize, String, i64)> = scored.iter().filter(|s| (s.0, s.1) == best).collect();
        chosen.sort_by_key(|s| s.3);
        chosen.into_iter().take(2).filter_map(|(_, _, _, rowid)| {
            self.rows("SELECT title, text, url, license, 0 FROM chunks WHERE rowid = ?1", &[rowid]).into_iter().next()
                .map(|(t, x, u, l, _)| Hit { title: t, text: x, url: u, license: l, exact: true })
        }).collect()
    }
}

/// Knowledge Engine as an answering tool: the source sentence that best answers the question
/// ("kiedy umarł?" → the sentence with "zm. … 1543"). Returned verbatim (cleaned of markup leftovers),
/// so it is a quotation, not model text.
pub fn extract_answer(question: &str, hits: &[Hit]) -> Option<(String, usize)> {
    let q = question.to_lowercase();
    // cue words of the question → stems a good answer sentence contains
    let cues: &[(&[&str], &[&str])] = &[
        (&["umarł", "zmarł", "śmier", "zginął", "zginęła"], &["zm.", "zmarł", "zmarła", "śmier", "zginął", "zginęła"]),
        (&["urodził", "urodziła", "urodzin"], &["ur.", "urodził", "urodziła"]),
        (&["gdzie leży", "gdzie jest", "gdzie znajduje", "położ"], &["położon", "leży", "znajduje się", "nad "]),
        (&["kiedy", "w którym roku", "którego roku"], &["19", "18", "17", "16", "15", "14", "20"]),
        (&["kto napisał", "autor"], &["autor", "napisał", "napisana"]),
        (&["stolic"], &["stolic"]),
    ];
    let wanted: Vec<&str> = cues.iter().filter(|(q_cues, _)| q_cues.iter().any(|c| q.contains(c))).flat_map(|(_, a)| a.iter().copied()).collect();
    let definition = ["kim był", "kim jest", "kim była", "kto to", "co to jest", "czym jest", "czym był", "opowiedz", "co wiesz o"]
        .iter().any(|c| q.contains(c));
    let q_stems: HashSet<String> = key_terms(question, 12).iter().filter(|w| w.chars().count() > 3).map(|w| stem(w)).collect();
    let clean = |s: &str| -> String {
        let s = s.replace(" , ,", "").replace(", ,", ",").replace("( – ", "(").replace("()", "");
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let mut best: Option<(f32, String, usize)> = None;
    for (hi, h) in hits.iter().enumerate().take(3) {
        for (si, sent) in crate::rank::sentences(&h.text).into_iter().enumerate().take(12) {
            let low = sent.to_lowercase();
            if sent.chars().count() < 25 || sent.chars().count() > 700 {
                continue;
            }
            let cue = wanted.iter().filter(|w| low.contains(*w)).count() as f32;
            let ws: HashSet<String> = key_terms(&sent, 100).iter().filter(|w| w.chars().count() > 3).map(|w| stem(w)).collect();
            let overlap = q_stems.intersection(&ws).count() as f32;
            // "kim był / czym jest" asks for the definition, which is the article's first sentence
            let lead = if h.exact && hi == 0 && si == 0 { if definition { 3.0 } else { 1.0 } } else { 0.0 };
            let score = cue * 2.0 + overlap + lead - hi as f32 * 0.5;
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, sent, hi));
            }
        }
    }
    let (score, sent, hi) = best?;
    if score < 1.0 {
        return None;
    }
    let mut text = clean(&sent);
    let title = &hits[hi].title;
    let name = title.split(" (").next().unwrap_or(title);
    if text.starts_with([',', ';', '(', ' ']) {
        // the index stores the lead without the title ("Mikołaj Kopernik , , (ur. …" → ", , (ur. …"): restore it
        text = format!("{name} {}", text.trim_start_matches([',', ';', ' ']));
    } else if !text.to_lowercase().contains(&name.to_lowercase()) {
        text = format!("{name}: {text}");
    }
    Some((text, hi))
}

#[cfg(test)]
mod tests {
    #[test]
    fn extracts_the_sentence_that_answers() {
        let hits = vec![super::Hit { title: "Mikołaj Kopernik".into(), url: String::new(), license: String::new(), exact: true,
            text: "Mikołaj Kopernik , , (ur. 19 lutego 1473 w Toruniu, zm. w maju 1543 we Fromborku) – polski astronom. Był kanonikiem warmińskim od 1497 roku.".into() }];
        let (a, i) = super::extract_answer("a kiedy umarł?", &hits).unwrap();
        assert_eq!(i, 0);
        assert!(a.contains("zm. w maju 1543") && !a.contains(", ,"), "{a}");
        let (a, _) = super::extract_answer("Kim był Mikołaj Kopernik?", &hits).unwrap();
        assert!(a.starts_with("Mikołaj Kopernik (ur. 19 lutego 1473"), "{a}");
    }

    use super::*;

    #[test]
    fn folding_and_stems() {
        assert_eq!(fold("Zażółć Wisłą"), "zazołc wisła");
        assert_eq!(stem("Wisła"), "wisł");
        assert_eq!(stem("Kraków"), "krako");
        assert_eq!(stem("Krakowie"), "krakow");
        assert_eq!(stem("pana"), "pan");
        assert_eq!(key_terms("kiedy zaczęła się II wojna światowa", 10), vec!["zaczęła", "ii", "wojna", "światowa"]);
        assert!(key_terms("ooo widzę że rozumiesz dużo już", 10).contains(&"widzę".to_string())); // gate decides, not this
    }

    #[test]
    fn lemma_rules() {
        for (w, u, e) in [("krakow", "krakowie", true), ("wisła", "wisły", true), ("tatry", "tatr", true), ("pan", "pana", true),
                          ("ii", "ii", true), ("krakowiak", "krakowie", false), ("krakon", "krakow", false), ("myslin", "mysli", false)] {
            assert_eq!(same_lemma(w, u), e, "{w} ~ {u}");
        }
    }

    #[test]
    fn searches_the_real_index_when_present() {
        let path = std::path::PathBuf::from(std::env::var("HOME").unwrap()).join(".aether/data/knowledge.sqlite3");
        let Ok(k) = Knowledge::open(&path) else { return };
        let t = |q: &str| k.search(&key_terms(q, 12), 3).first().map(|h| h.title.clone()).unwrap_or_default();
        assert_eq!(t("Kim był Mikołaj Kopernik?"), "Mikołaj Kopernik");
        assert_eq!(t("kiedy zaczęła się II wojna światowa"), "II wojna światowa");
        assert_eq!(t("Gdzie leży Kraków?"), "Kraków");
        assert_eq!(t("wojna światowa"), "Wojna światowa");
    }
}
