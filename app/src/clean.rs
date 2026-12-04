//! Corpus cleaning for pre-training: junk filters, exact and near-duplicate removal, repeated paragraphs.
//!
//! Used by `aether_data clean`. Every decision is a pure function of the text, so it is unit-tested here.
//!
//! * **Normalisation:** Unicode NFC, control characters removed, trailing spaces trimmed, at most two
//!   empty lines in a row.
//! * **Junk (prose):** too short; too few letters; leftover wiki markup; mostly digits/symbols; not Polish
//!   (too few Polish function words); repeated lines; one word n-gram repeated over and over; spam phrases.
//! * **Junk (code):** generated / minified files, data blobs (mostly numbers), files that are only a license
//!   header, almost no letters.
//! * **Exact duplicates:** hash of the text after lower-casing and collapsing whitespace.
//! * **Near duplicates:** MinHash over word 5-shingles (128 hashes), LSH 16 bands × 8 rows, confirmed when the
//!   estimated Jaccard similarity is ≥ 0.8. The first document (in source priority order) is kept.
//! * **Repeated paragraphs** (prose only): a paragraph of ≥ 60 characters that already appeared in a kept
//!   document is dropped (boilerplate, copied quotes, duplicated sections).

use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

pub const NUM_HASHES: usize = 128;
pub const BANDS: usize = 16;
pub const ROWS: usize = NUM_HASHES / BANDS;
pub const NEAR_DUP_JACCARD: f32 = 0.8;
pub const SHINGLE: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Prose,
    Code,
}

/// Why a document was dropped (the order is the order the checks run in).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reject {
    TooShort,
    FewLetters,
    Markup,
    Digits,
    NotPolish,
    RepeatedLines,
    RepeatedNgrams,
    Spam,
    Generated,
    Minified,
    DataBlob,
    LicenseOnly,
    ExactDuplicate,
    NearDuplicate,
    EmptyAfterParagraphDedup,
}

impl Reject {
    pub fn label(self) -> &'static str {
        match self {
            Reject::TooShort => "za krótki",
            Reject::FewLetters => "mało liter",
            Reject::Markup => "resztki znaczników",
            Reject::Digits => "głównie cyfry/symbole",
            Reject::NotPolish => "nie po polsku",
            Reject::RepeatedLines => "powtarzane linie",
            Reject::RepeatedNgrams => "powtarzane frazy",
            Reject::Spam => "spam/szablon",
            Reject::Generated => "kod generowany",
            Reject::Minified => "kod zminifikowany",
            Reject::DataBlob => "dane zamiast kodu",
            Reject::LicenseOnly => "sama licencja",
            Reject::ExactDuplicate => "duplikat dokładny",
            Reject::NearDuplicate => "duplikat prawie identyczny",
            Reject::EmptyAfterParagraphDedup => "pusty po usunięciu powtórzonych akapitów",
        }
    }
}

/// NFC, no control characters (except \n and \t), no trailing spaces, at most two empty lines in a row.
pub fn normalize(text: &str) -> String {
    let nfc: String = text.nfc().filter(|c| !c.is_control() || *c == '\n' || *c == '\t')
        .map(|c| if c == '\u{a0}' { ' ' } else { c }).collect();
    let mut out = String::with_capacity(nfc.len());
    let mut empty = 0;
    for line in nfc.split('\n') {
        let line = line.trim_end();
        if line.is_empty() {
            empty += 1;
            if empty > 2 {
                continue;
            }
        } else {
            empty = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

const POLISH_FUNCTION_WORDS: &[&str] = &["i", "w", "na", "z", "się", "nie", "do", "to", "że", "jest", "o", "a", "jak",
    "po", "ze", "od", "za", "przez", "oraz", "jego", "jej", "ich", "był", "była", "było", "są", "który", "która", "które",
    "dla", "przy", "tak", "ale", "co", "lub", "też", "także", "pod", "tym", "go", "mu", "mnie", "ja", "ty", "on", "ona"];

const SPAM: &[&str] = &["lorem ipsum", "kliknij tutaj", "zapisz się do newslettera", "wszelkie prawa zastrzeżone",
    "javascript is disabled", "enable javascript", "cookie policy", "polityka cookies"];

fn words(text: &str) -> Vec<&str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-').filter(|w| !w.is_empty()).collect()
}

/// Fraction of characters covered by the most frequent word n-gram (Gopher-style repetition check).
fn top_ngram_fraction(ws: &[&str], n: usize) -> f32 {
    if ws.len() < n * 4 {
        return 0.0;
    }
    let mut counts: HashMap<Vec<&str>, usize> = HashMap::new();
    for w in ws.windows(n) {
        *counts.entry(w.to_vec()).or_default() += 1;
    }
    let total: usize = ws.iter().map(|w| w.chars().count()).sum();
    counts.iter().filter(|(_, c)| **c > 1).map(|(g, c)| g.iter().map(|w| w.chars().count()).sum::<usize>() * c).max()
        .map(|m| m as f32 / total.max(1) as f32).unwrap_or(0.0)
}

/// Share of characters in lines that occur more than once (ignoring empty and very short lines).
fn duplicate_line_fraction(text: &str) -> f32 {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| l.chars().count() >= 20).collect();
    for l in &lines {
        *counts.entry(l).or_default() += 1;
    }
    let total: usize = lines.iter().map(|l| l.len()).sum();
    let dup: usize = lines.iter().filter(|l| counts[*l] > 1).map(|l| l.len()).sum();
    if total == 0 { 0.0 } else { dup as f32 / total as f32 }
}

/// How strict the prose checks are. Curated literature (Wolne Lektury) keeps refrains and short poems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProseRules {
    pub min_words: usize,
    /// repetition checks (repeated lines / n-grams) — off for curated literature, where refrains are normal
    pub repetition: bool,
}

impl ProseRules {
    pub fn standard(min_words: usize) -> Self {
        ProseRules { min_words, repetition: true }
    }
    pub fn literature() -> Self {
        ProseRules { min_words: 10, repetition: false }
    }
}

/// Markup remnants that a wikitext cleaner left behind: such paragraphs are removed, the rest of the text stays.
fn is_markup_paragraph(p: &str) -> bool {
    p.contains("{{") || p.contains("}}") || p.contains("[[") || p.contains("]]") || p.contains("{|") || p.contains("|}")
        || p.contains("&lt;") || p.contains("</") || p.contains("<ref") || p.contains("<br") || p.contains("<div")
        || p.trim_start().starts_with('|') || p.trim_start().starts_with('!')
}

/// Decode the HTML entities that survive dumps and drop paragraphs that are markup remnants.
/// Returns the repaired text and how many paragraphs were dropped.
pub fn repair_prose(text: &str) -> (String, usize) {
    let t = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&quot;", "\"").replace("&ndash;", "–")
        .replace("&mdash;", "—").replace("&#39;", "'");
    let mut dropped = 0;
    let kept: Vec<&str> = t.split("\n\n").filter(|p| {
        let bad = is_markup_paragraph(p);
        dropped += bad as usize;
        !bad
    }).collect();
    // empty brackets left by removed templates: "(wym. [];" → "(wym.;"  "( „x”)" stays
    let out = kept.join("\n\n").replace(" []", "").replace("[]", "").replace("()", "").replace("( )", "");
    (out, dropped)
}

const POLISH_DIACRITICS: &str = "ąćęłńóśźżĄĆĘŁŃÓŚŹŻ";
/// diacritics of languages that share the Latin alphabet with Polish but are not Polish
const FOREIGN_DIACRITICS: &str = "äöüßÄÖÜšžčřůěėįųūŠŽČŘŮĚĖĮŲŪéèêëàâçîïôûùÿñõãåøæÉÈÊÀÂÇÎÔÛÑÕÅØÆ";

pub fn check_prose(text: &str, rules: ProseRules) -> Result<(), Reject> {
    let ws = words(text);
    if ws.len() < rules.min_words {
        return Err(Reject::TooShort);
    }
    let non_space = text.chars().filter(|c| !c.is_whitespace()).count().max(1) as f32;
    let letters = text.chars().filter(|c| c.is_alphabetic()).count() as f32;
    // lists of rulers / seasons have many dates: only text that is mostly not words is junk
    if letters / non_space < 0.5 {
        return Err(if text.chars().filter(|c| c.is_ascii_digit()).count() as f32 / non_space > 0.3 { Reject::Digits } else { Reject::FewLetters });
    }
    let markup = text.chars().filter(|c| matches!(c, '{' | '}' | '[' | ']' | '|' | '<' | '>' | '=')).count() as f32;
    if markup / non_space > 0.03 || text.contains("{{") || text.contains("[[") {
        return Err(Reject::Markup);
    }
    let lower: Vec<String> = ws.iter().take(3000).map(|w| w.to_lowercase()).collect();
    let fw = lower.iter().filter(|w| POLISH_FUNCTION_WORDS.contains(&w.as_str())).count() as f32 / lower.len() as f32;
    let polish = text.chars().filter(|c| POLISH_DIACRITICS.contains(*c)).count() as f32 / letters.max(1.0);
    let foreign = text.chars().filter(|c| FOREIGN_DIACRITICS.contains(*c)).count() as f32 / letters.max(1.0);
    // Polish diacritics are the strong signal; encyclopedic Polish and lists have few function words, so text is
    // rejected only when both signals are weak, or when another language's diacritics dominate (Lithuanian, German…)
    if (polish < 0.008 && fw < 0.08) || polish < 0.002 || foreign > polish {
        return Err(Reject::NotPolish);
    }
    if rules.repetition {
        if duplicate_line_fraction(text) > 0.3 {
            return Err(Reject::RepeatedLines);
        }
        if top_ngram_fraction(&ws[..ws.len().min(20_000)], 2) > 0.3 || top_ngram_fraction(&ws[..ws.len().min(20_000)], 4) > 0.25 {
            return Err(Reject::RepeatedNgrams);
        }
    }
    // articles *about* lorem ipsum or cookies are fine: template junk carries several such phrases at once
    let head: String = text.chars().take(5000).collect::<String>().to_lowercase();
    if SPAM.iter().filter(|s| head.contains(*s)).count() >= 2 {
        return Err(Reject::Spam);
    }
    Ok(())
}

pub fn check_code(text: &str) -> Result<(), Reject> {
    let body = text.split_once("\n\n").map(|(_, b)| b).unwrap_or(text); // first line is the path
    let lines: Vec<&str> = body.lines().collect();
    let code_lines: Vec<&str> = lines.iter().copied().filter(|l| !l.trim().is_empty()).collect();
    if code_lines.len() < 5 {
        return Err(Reject::TooShort);
    }
    let head = body.chars().take(1500).collect::<String>().to_lowercase();
    if ["do not edit", "auto-generated", "autogenerated", "generated by", "@generated", "code generated"].iter().any(|m| head.contains(m)) {
        return Err(Reject::Generated);
    }
    let max_line = lines.iter().map(|l| l.len()).max().unwrap_or(0);
    let mean_line = body.len() as f32 / lines.len().max(1) as f32;
    if max_line > 1000 || mean_line > 100.0 {
        return Err(Reject::Minified);
    }
    let non_space = body.chars().filter(|c| !c.is_whitespace()).count().max(1) as f32;
    let letters = body.chars().filter(|c| c.is_alphabetic()).count() as f32;
    let digits = body.chars().filter(|c| c.is_ascii_digit()).count() as f32;
    if digits / non_space > 0.4 {
        return Err(Reject::DataBlob);
    }
    if letters / non_space < 0.3 {
        return Err(Reject::FewLetters);
    }
    let comment = |l: &&&str| { let t = l.trim_start(); t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") || t.starts_with('*') || t.starts_with("--") };
    let comment_share = code_lines.iter().filter(comment).count() as f32 / code_lines.len() as f32;
    if comment_share > 0.9 && (head.contains("license") || head.contains("copyright")) {
        return Err(Reject::LicenseOnly);
    }
    if duplicate_line_fraction(body) > 0.6 {
        return Err(Reject::RepeatedLines);
    }
    Ok(())
}

/// 64-bit FNV-1a of already-normalised bytes, finished with a mixer.
fn hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    mix(h)
}

#[inline]
fn mix(mut x: u64) -> u64 {
    // splitmix64 finaliser
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Key for exact duplicates: lower-case, whitespace collapsed.
pub fn exact_key(text: &str) -> u64 {
    let s: String = text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    hash64(s.as_bytes())
}

pub fn paragraph_key(p: &str) -> u64 {
    exact_key(p)
}

const MAX_SHINGLE_WORDS: usize = 20_000;

/// MinHash signature over lower-cased word 5-shingles (first 20 000 words; long books are compared by their start).
pub fn minhash(text: &str) -> Option<[u32; NUM_HASHES]> {
    let lower = text.to_lowercase();
    let ws: Vec<&str> = words(&lower).into_iter().take(MAX_SHINGLE_WORDS).collect();
    if ws.len() < SHINGLE {
        return None;
    }
    let mut sig = [u32::MAX; NUM_HASHES];
    let mut seen = std::collections::HashSet::new();
    for w in ws.windows(SHINGLE) {
        let h = hash64(w.join(" ").as_bytes());
        if !seen.insert(h) {
            continue;
        }
        for (i, s) in sig.iter_mut().enumerate() {
            let v = (mix(h ^ (0x9e3779b97f4a7c15u64.wrapping_mul(i as u64 + 1))) >> 32) as u32;
            if v < *s {
                *s = v;
            }
        }
    }
    Some(sig)
}

pub fn jaccard_estimate(a: &[u32; NUM_HASHES], b: &[u32; NUM_HASHES]) -> f32 {
    a.iter().zip(b).filter(|(x, y)| x == y).count() as f32 / NUM_HASHES as f32
}

pub fn band_keys(sig: &[u32; NUM_HASHES]) -> [u64; BANDS] {
    let mut out = [0u64; BANDS];
    for (b, o) in out.iter_mut().enumerate() {
        let mut bytes = Vec::with_capacity(ROWS * 4 + 1);
        bytes.push(b as u8);
        for v in &sig[b * ROWS..(b + 1) * ROWS] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        *o = hash64(&bytes);
    }
    out
}

/// Near-duplicate index: LSH buckets → ids of kept documents, plus their signatures for confirmation.
/// (One kept document per bucket is enough: a later near-duplicate shares a band with it with high probability.)
#[derive(Default)]
pub struct NearDupIndex {
    buckets: Vec<HashMap<u64, u32>>,
    sigs: Vec<[u32; NUM_HASHES]>,
}

impl NearDupIndex {
    pub fn new() -> Self {
        NearDupIndex { buckets: (0..BANDS).map(|_| HashMap::new()).collect(), sigs: vec![] }
    }

    /// Whether a similar document was already kept; if not, remember this one.
    pub fn check_insert(&mut self, sig: &[u32; NUM_HASHES]) -> bool {
        let keys = band_keys(sig);
        for (b, k) in keys.iter().enumerate() {
            if let Some(&id) = self.buckets[b].get(k) {
                if jaccard_estimate(&self.sigs[id as usize], sig) >= NEAR_DUP_JACCARD {
                    return true;
                }
            }
        }
        let id = self.sigs.len() as u32;
        self.sigs.push(*sig);
        for (b, k) in keys.iter().enumerate() {
            self.buckets[b].entry(*k).or_insert(id);
        }
        false
    }
}

/// Drop paragraphs (≥ 60 characters) that were already seen in a kept document. Returns the text without them.
pub fn drop_seen_paragraphs(text: &str, seen: &mut std::collections::HashSet<u64>) -> (String, usize) {
    let mut kept = vec![];
    let mut dropped = 0;
    for (i, p) in text.split("\n\n").enumerate() {
        let t = p.trim();
        if i > 0 && t.chars().count() >= 60 && !seen.insert(paragraph_key(t)) {
            dropped += 1;
            continue;
        }
        kept.push(p);
    }
    (kept.join("\n\n"), dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PL: &str = "Kraków jest jednym z najstarszych miast w Polsce. Przez wieki był stolicą kraju i siedzibą królów. \
        Na Wawelu znajduje się zamek oraz katedra, w której koronowano władców. Miasto leży nad Wisłą i słynie z rynku, \
        który należy do największych w Europie. Co roku przyjeżdżają tu miliony turystów, a uczelnie przyciągają studentów \
        z całego kraju. Stare Miasto zostało wpisane na listę światowego dziedzictwa UNESCO.";

    #[test]
    fn good_polish_prose_passes() {
        assert_eq!(check_prose(PL, ProseRules::standard(40)), Ok(()));
    }

    #[test]
    fn junk_is_rejected() {
        assert_eq!(check_prose("Krótki tekst.", ProseRules::standard(40)), Err(Reject::TooShort));
        let en = "The quick brown fox jumps over the lazy dog and then it runs into the forest where many other animals live \
                  in peace with each other for a very long time until winter comes and they all have to hide from the cold.";
        assert_eq!(check_prose(en, ProseRules::standard(20)), Err(Reject::NotPolish));
        let nums = (0..200).map(|i| format!("{i} {}", i * 7)).collect::<Vec<_>>().join(" ") + " w na i";
        assert_eq!(check_prose(&nums, ProseRules::standard(20)), Err(Reject::Digits));
        let markup = format!("{PL} {{{{Infobox miasto | nazwa = Kraków | herb = plik.svg}}}}");
        assert_eq!(check_prose(&markup, ProseRules::standard(40)), Err(Reject::Markup));
        let rep = "Kup teraz tani telefon w najlepszej cenie w Polsce i się ciesz.\n".repeat(30);
        assert_eq!(check_prose(&rep, ProseRules::standard(40)), Err(Reject::RepeatedLines));
    }

    #[test]
    fn poetry_with_short_lines_passes() {
        let poem = "Litwo! Ojczyzno moja! ty jesteś jak zdrowie.\nIle cię trzeba cenić, ten tylko się dowie,\n\
                    Kto cię stracił. Dziś piękność twą w całej ozdobie\nWidzę i opisuję, bo tęsknię po tobie.\n\
                    Panno Święta, co jasnej bronisz Częstochowy\nI w Ostrej świecisz Bramie! Ty, co gród zamkowy\n\
                    Nowogródzki ochraniasz z jego wiernym ludem!\nJak mnie dziecko do zdrowia powróciłaś cudem";
        assert_eq!(check_prose(poem, ProseRules::literature()), Ok(()));
    }

    #[test]
    fn lists_with_dates_and_refrains() {
        let rulers = "Henryk I\n\nHenryk I Ptasznik (876–936) – książę Saksonii 912–936 i król Niemiec 919–936\n\
            Henryk I (919/921–955) – książę Bawarii 947–955\nHenryk I Mocny (zm. 1018) – margrabia Austrii 994–1018\n\
            Henryk I Brodaty (ok. 1165–1238) – książę śląski 1201–1238, krakowski 1232–1238\n\
            Henryk I (1008–1060) – król Francji 1031–1060\nHenryk I Beauclerc (1068–1135) – król Anglii 1100–1135";
        assert_eq!(check_prose(rulers, ProseRules::standard(30)), Ok(()));
        let refrain = "Panieneczka mała\nRano dzisiaj wstała:\n  Śmigus! śmigus!\n  Dyngus! dyngus!\nBo się wody bała.\n\n".repeat(4);
        assert_eq!(check_prose(&refrain, ProseRules::literature()), Ok(()));
        let lt = "Kęstutis\n\nKalnai kelmuoti, pakalnės nuplikę! Kas jūsų grožei senobinei tikę? Kur toj puikybė jūsų pasidėjo? \
            Kur ramus jūsų ūžimas nuo vėjo, Kai balto miško lapeliai šlamėjo Ir tiems giesmelę čiulbančius paukštelius.";
        assert_eq!(check_prose(lt, ProseRules::literature()), Err(Reject::NotPolish));
    }

    #[test]
    fn markup_paragraphs_are_cut_not_the_article() {
        let t = format!("{PL}\n\n[[Plik:Kraków.jpg|250px|thumb|Rynek]]\n\n{{{{Przypisy}}}}\n\nAlfred (wym. []; ur. 1899) &amp; spółka.");
        let (r, n) = repair_prose(&t);
        assert_eq!(n, 2);
        assert!(r.contains("(wym.; ur. 1899) & spółka") && !r.contains("[[") && !r.contains("{{"), "{r}");
        assert_eq!(check_prose(&r, ProseRules::standard(40)), Ok(()));
    }

    #[test]
    fn code_checks() {
        let good = "repo/a.py\n\ndef add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n";
        assert_eq!(check_code(good), Ok(()));
        let gen = "repo/a_pb2.py\n\n# Generated by the protocol buffer compiler.  DO NOT EDIT!\nimport x\nimport y\nimport z\na = 1\nb = 2\n";
        assert_eq!(check_code(gen), Err(Reject::Generated));
        let data = format!("repo/d.py\n\nDATA = [\n{}\n]\n", (0..400).map(|i| format!("    {i}, {}, {},", i * 3, i * 9)).collect::<Vec<_>>().join("\n"));
        assert_eq!(check_code(&data), Err(Reject::DataBlob));
        let lic = "repo/x.c\n\n/*\n * Copyright (c) 2020 Someone\n * Licensed under the MIT License.\n * Permission is hereby granted...\n * THE SOFTWARE IS PROVIDED AS IS\n */\n";
        assert_eq!(check_code(lic), Err(Reject::LicenseOnly));
    }

    #[test]
    fn normalisation() {
        assert_eq!(normalize("a  \n\n\n\n\nb\u{0007}\u{a0}c"), "a\n\n\nb c");
        assert_eq!(normalize("e\u{301}"), "é");
    }

    #[test]
    fn exact_and_near_duplicates() {
        assert_eq!(exact_key("Ala  ma\nKota"), exact_key("ala ma kota"));
        let a = minhash(PL).unwrap();
        let b = minhash(&PL.replace("miliony", "tysiące")).unwrap();
        let c = minhash("Zupełnie inny tekst o wielorybach, które pływają w oceanie i śpiewają swoje pieśni nocą przez długie godziny bez przerwy.").unwrap();
        assert!(jaccard_estimate(&a, &b) > 0.8, "{}", jaccard_estimate(&a, &b));
        assert!(jaccard_estimate(&a, &c) < 0.2);
        let mut idx = NearDupIndex::new();
        assert!(!idx.check_insert(&a));
        assert!(idx.check_insert(&b));
        assert!(!idx.check_insert(&c));
    }

    #[test]
    fn repeated_paragraphs_dropped() {
        let mut seen = std::collections::HashSet::new();
        let p = "To jest długi akapit, który powtarza się w wielu dokumentach jako szablon stopki strony.";
        let (t1, d1) = drop_seen_paragraphs(&format!("Tytuł\n\n{p}\n\nTreść pierwsza, dość długa, żeby się liczyła jako akapit."), &mut seen);
        let (t2, d2) = drop_seen_paragraphs(&format!("Tytuł\n\n{p}\n\nTreść druga, inna niż pierwsza, też wystarczająco długa."), &mut seen);
        assert_eq!((d1, d2), (0, 1));
        assert!(t1.contains(p) && !t2.contains(p) && t2.starts_with("Tytuł"));
    }
}
