//! Relational reasoning: "Adam jest starszy od Bartka, Bartek jest starszy od Cezarego… Kto jest najmłodszy?"
//!
//! The model cannot chain relations; this module does, explicitly:
//!   1. extract comparisons ("X jest <stopień wyższy> od/niż Y") and normalise Polish name inflection,
//!   2. build a directed graph per attribute (edge a → b means a > b),
//!   3. answer the query (extreme, comparison, yes/no, order) by graph search,
//!   4. verify the answer with an independent method (counting via the transitive closure),
//!   5. report contradictions (cycles) and missing information instead of guessing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Attr {
    Age,
    Height,
    Size,
    Speed,
    Weight,
    Length,
    Wealth,
    Strength,
}

/// (word stem, attribute, true = "more of the attribute"). Stems cover all genders and cases.
const COMPARATIVES: &[(&str, Attr, bool)] = &[
    ("starsz", Attr::Age, true), ("młodsz", Attr::Age, false),
    ("wyższ", Attr::Height, true), ("niższ", Attr::Height, false),
    ("większ", Attr::Size, true), ("mniejsz", Attr::Size, false),
    ("szybsz", Attr::Speed, true), ("wolniejsz", Attr::Speed, false),
    ("cięższ", Attr::Weight, true), ("lżejsz", Attr::Weight, false),
    ("dłuższ", Attr::Length, true), ("krótsz", Attr::Length, false),
    ("bogatsz", Attr::Wealth, true), ("biedniejsz", Attr::Wealth, false),
    ("silniejsz", Attr::Strength, true), ("słabsz", Attr::Strength, false),
];

const VERBS: &[&str] = &["jest", "był", "była", "było", "są", "byli", "będzie"];

/// Words describing each attribute: (comparative more, comparative less, superlative more, superlative less)
/// in masculine and feminine forms.
fn words(attr: Attr, feminine: bool) -> (&'static str, &'static str, &'static str, &'static str) {
    match (attr, feminine) {
        (Attr::Age, false) => ("starszy", "młodszy", "najstarszy", "najmłodszy"),
        (Attr::Age, true) => ("starsza", "młodsza", "najstarsza", "najmłodsza"),
        (Attr::Height, false) => ("wyższy", "niższy", "najwyższy", "najniższy"),
        (Attr::Height, true) => ("wyższa", "niższa", "najwyższa", "najniższa"),
        (Attr::Size, false) => ("większy", "mniejszy", "największy", "najmniejszy"),
        (Attr::Size, true) => ("większa", "mniejsza", "największa", "najmniejsza"),
        (Attr::Speed, false) => ("szybszy", "wolniejszy", "najszybszy", "najwolniejszy"),
        (Attr::Speed, true) => ("szybsza", "wolniejsza", "najszybsza", "najwolniejsza"),
        (Attr::Weight, false) => ("cięższy", "lżejszy", "najcięższy", "najlżejszy"),
        (Attr::Weight, true) => ("cięższa", "lżejsza", "najcięższa", "najlżejsza"),
        (Attr::Length, false) => ("dłuższy", "krótszy", "najdłuższy", "najkrótszy"),
        (Attr::Length, true) => ("dłuższa", "krótsza", "najdłuższa", "najkrótsza"),
        (Attr::Wealth, false) => ("bogatszy", "biedniejszy", "najbogatszy", "najbiedniejszy"),
        (Attr::Wealth, true) => ("bogatsza", "biedniejsza", "najbogatsza", "najbiedniejsza"),
        (Attr::Strength, false) => ("silniejszy", "słabszy", "najsilniejszy", "najsłabszy"),
        (Attr::Strength, true) => ("silniejsza", "słabsza", "najsilniejsza", "najsłabsza"),
    }
}

fn comparative(word: &str) -> Option<(Attr, bool)> {
    let w = word.to_lowercase();
    if w.starts_with("naj") {
        return None;
    }
    COMPARATIVES.iter().find(|(stem, _, _)| w.starts_with(stem)).map(|&(_, a, g)| (a, g))
}

fn superlative(word: &str) -> Option<(Attr, bool)> {
    let w = word.to_lowercase();
    let rest = w.strip_prefix("naj")?;
    COMPARATIVES.iter().find(|(stem, _, _)| rest.starts_with(stem)).map(|&(_, a, g)| (a, g))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Relation {
    pub greater: String,
    pub lesser: String,
    pub attr: Attr,
    pub clause: String,
}

#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub relations: Vec<Relation>,
}

impl Problem {
    pub fn people(&self) -> BTreeSet<String> {
        self.relations.iter().flat_map(|r| [r.greater.clone(), r.lesser.clone()]).collect()
    }
}

fn tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '-').filter(|w| !w.is_empty()).map(str::to_string).collect()
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + &c.as_str().to_lowercase()).unwrap_or_default()
}

/// Possible genitive forms of a Polish first name in nominative (lowercase).
fn genitives(nom: &str) -> Vec<String> {
    let n = nom.to_lowercase();
    let mut out = vec![n.clone()];
    let cut = |k: usize| n.chars().take(n.chars().count().saturating_sub(k)).collect::<String>();
    if n.ends_with("ek") {
        out.push(format!("{}ka", cut(2))); // Bartek → Bartka
    }
    if n.ends_with('y') || n.ends_with('i') {
        out.push(format!("{}ego", if n.ends_with('y') { cut(1) } else { n.clone() })); // Cezary → Cezarego
    }
    if n.ends_with("ia") {
        out.push(cut(1)); // Ania → Ani
    } else if n.ends_with('a') {
        out.push(format!("{}y", cut(1))); // Ewa → Ewy
        out.push(format!("{}i", cut(1))); // Ola → Oli
    }
    if n.ends_with('o') {
        out.push(format!("{}a", cut(1)));
    }
    if n.chars().last().is_some_and(|c| !"aeiouyąę".contains(c)) {
        out.push(format!("{n}a")); // Adam → Adama, Daniel → Daniela
    }
    out
}

/// Best guess of the nominative for an inflected form nobody used in nominative ("od Daniela" → Daniel).
fn nominative_guess(form: &str) -> String {
    let f = form.to_lowercase();
    let cut = |k: usize| f.chars().take(f.chars().count().saturating_sub(k)).collect::<String>();
    let n = if let Some(stem) = f.strip_suffix("ego") {
        if stem.ends_with('i') { stem.to_string() } else { format!("{stem}y") }
    } else if f.ends_with("ka") && f.chars().rev().nth(2).is_some_and(|c| !"aeiouyąę".contains(c)) {
        format!("{}ek", cut(2))
    } else if f.ends_with("li") {
        format!("{}a", cut(1))
    } else if f.ends_with('i') {
        format!("{f}a")
    } else if f.ends_with('y') {
        format!("{}a", cut(1))
    } else if f.ends_with('a') {
        cut(1)
    } else {
        f.clone()
    };
    capitalize(&n)
}

/// Extract comparisons from text. Clauses are split at punctuation and conjunctions.
pub fn parse(text: &str) -> Problem {
    let mut raw: Vec<(String, String, Attr, bool, String)> = Vec::new(); // (subject, object form, attr, greater, clause)
    let normalized = format!(" {} ", text.replace(['.', ',', ';', '!', '?', '\n'], " | "));
    let normalized = [" a ", " i ", " oraz ", " natomiast ", " ale ", " zaś "]
        .iter()
        .fold(normalized, |acc, c| acc.replace(c, " | "));
    for clause in normalized.split('|') {
        let toks = tokens(clause);
        for (c, w) in toks.iter().enumerate() {
            let Some((attr, more)) = comparative(w) else { continue };
            // subject: word before the verb ("Adam jest starszy") or right before the comparative
            let subj_idx = if c >= 2 && VERBS.contains(&toks[c - 1].to_lowercase().as_str()) { c - 2 } else if c >= 1 { c - 1 } else { continue };
            let subj = &toks[subj_idx];
            if VERBS.contains(&subj.to_lowercase().as_str()) {
                continue;
            }
            // object: after "od"/"niż"
            let Some(obj_idx) = (c + 1..toks.len().min(c + 3)).find(|&k| matches!(toks[k].to_lowercase().as_str(), "od" | "niż")).map(|k| k + 1) else { continue };
            let Some(obj) = toks.get(obj_idx) else { continue };
            raw.push((subj.clone(), obj.clone(), attr, more, clause.trim().to_string()));
        }
    }
    // canonical names: subjects are nominative; objects are matched to them or guessed
    let subjects: Vec<String> = raw.iter().map(|r| capitalize(&r.0)).collect();
    let canon = |form: &str, nominative: bool| -> String {
        if nominative {
            return capitalize(form);
        }
        let f = form.to_lowercase();
        subjects.iter().find(|s| genitives(s).contains(&f)).cloned().unwrap_or_else(|| nominative_guess(form))
    };
    let mut relations = Vec::new();
    for (subj, obj, attr, more, clause) in raw {
        let after_niz = clause.to_lowercase().contains(" niż ") || clause.to_lowercase().starts_with("niż ");
        let a = canon(&subj, true);
        let b = canon(&obj, after_niz);
        let (greater, lesser) = if more { (a, b) } else { (b, a) };
        relations.push(Relation { greater, lesser, attr, clause });
    }
    Problem { relations }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Query {
    /// "Kto jest najmłodszy?" — most = false means the least of the attribute
    Extreme { attr: Attr, most: bool },
    /// "Czy Adam jest starszy od Daniela?"
    YesNo { a: String, b: String, attr: Attr, more: bool },
    /// "Kto jest starszy: Adam czy Cezary?"
    Which { a: String, b: String, attr: Attr, more: bool },
    /// "Ustaw od najstarszego"
    Order { attr: Attr, most_first: bool },
}

fn match_person(word: &str, people: &BTreeSet<String>) -> Option<String> {
    let w = word.to_lowercase();
    people.iter().find(|p| genitives(p).contains(&w)).cloned()
}

pub fn parse_query(text: &str, problem: &Problem) -> Option<Query> {
    let people = problem.people();
    let toks = tokens(text);
    let lower = text.to_lowercase();
    if lower.contains("kolejnoś") || lower.contains("ustaw") || lower.contains("uporządkuj") || lower.contains("posortuj") {
        let attr = problem.relations.first()?.attr;
        let most_first = !(lower.contains("od najmłodsz") || lower.contains("od najniższ") || lower.contains("od najmniejsz")
            || lower.contains("od najwolniejsz") || lower.contains("od najlżejsz") || lower.contains("od najkrótsz")
            || lower.contains("od najbiedniejsz") || lower.contains("od najsłabsz"));
        return Some(Query::Order { attr, most_first });
    }
    for w in &toks {
        if let Some((attr, most)) = superlative(w) {
            return Some(Query::Extreme { attr, most });
        }
    }
    let mentioned: Vec<String> = toks.iter().filter_map(|w| match_person(w, &people)).collect();
    if let Some((attr, more)) = toks.iter().find_map(|w| comparative(w)) {
        // the question's own comparison: "Czy Adam jest starszy od Daniela?" / "Kto jest starszy: A czy B?"
        let question_relations = parse(text).relations;
        if mentioned.len() >= 2 && lower.trim_start().starts_with("czy") {
            return Some(Query::YesNo { a: mentioned[0].clone(), b: mentioned[1].clone(), attr, more });
        }
        if mentioned.len() >= 2 && question_relations.is_empty() {
            return Some(Query::Which { a: mentioned[0].clone(), b: mentioned[1].clone(), attr, more });
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub answer: String,
    pub steps: Vec<String>,
    /// both independent methods agree and the data determine the answer
    pub verified: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LogicError {
    /// the statements contradict each other (a cycle, e.g. A > B > A)
    Contradiction(Vec<String>),
    /// the data do not determine the answer; candidates listed
    Underdetermined(Vec<String>),
    /// nothing about this attribute / person was stated
    NoData,
}

struct Graph {
    edges: BTreeMap<String, BTreeSet<String>>, // a → {b : a > b}
}

impl Graph {
    fn new(problem: &Problem, attr: Attr) -> Graph {
        let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for r in problem.relations.iter().filter(|r| r.attr == attr) {
            edges.entry(r.greater.clone()).or_default().insert(r.lesser.clone());
            edges.entry(r.lesser.clone()).or_default();
        }
        Graph { edges }
    }

    /// Everyone below `a` (transitive closure from a).
    fn below(&self, a: &str) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut q: VecDeque<&str> = VecDeque::from([a]);
        while let Some(x) = q.pop_front() {
            for y in self.edges.get(x).into_iter().flatten() {
                if seen.insert(y.clone()) {
                    q.push_back(y);
                }
            }
        }
        seen
    }

    fn cycle(&self) -> Option<Vec<String>> {
        for start in self.edges.keys() {
            if self.below(start).contains(start) {
                // reconstruct one cycle for the explanation
                let mut path = vec![start.clone()];
                let mut cur = start.clone();
                for _ in 0..self.edges.len() {
                    let next = self.edges[&cur].iter().find(|n| *n == start || self.below(n).contains(start))?;
                    path.push(next.clone());
                    if next == start {
                        return Some(path);
                    }
                    cur = next.clone();
                }
            }
        }
        None
    }

    /// Longest chain from any top element down to `target` (for a readable explanation).
    fn chain_to(&self, target: &str) -> Vec<String> {
        let mut best: Vec<String> = vec![target.to_string()];
        fn dfs(g: &Graph, node: &str, target: &str, path: &mut Vec<String>, best: &mut Vec<String>) {
            if node == target {
                if path.len() > best.len() {
                    *best = path.clone();
                }
                return;
            }
            for n in g.edges.get(node).into_iter().flatten() {
                if n == target || g.below(n).contains(target) {
                    path.push(n.clone());
                    dfs(g, n, target, path, best);
                    path.pop();
                }
            }
        }
        for top in self.edges.keys() {
            let mut path = vec![top.clone()];
            dfs(self, top, target, &mut path, &mut best);
        }
        best
    }
}

fn feminine(name: &str) -> bool {
    name.to_lowercase().ends_with('a') && !["kuba", "barnaba", "bonawentura"].contains(&name.to_lowercase().as_str())
}

pub fn solve(problem: &Problem, query: &Query) -> Result<Solution, LogicError> {
    let attr = match query {
        Query::Extreme { attr, .. } | Query::YesNo { attr, .. } | Query::Which { attr, .. } | Query::Order { attr, .. } => *attr,
    };
    let g = Graph::new(problem, attr);
    if g.edges.is_empty() {
        return Err(LogicError::NoData);
    }
    let mut steps = vec![];
    let rels: Vec<String> = problem.relations.iter().filter(|r| r.attr == attr)
        .map(|r| format!("{} > {}", r.greater, r.lesser)).collect();
    steps.push(format!("relacje ({}): {}", words(attr, false).0, rels.join(", ")));
    if let Some(cycle) = g.cycle() {
        return Err(LogicError::Contradiction(cycle));
    }
    let n = g.edges.len();
    match query {
        Query::Extreme { most, .. } => {
            // method 1: graph — the least has nobody below it, the most has nobody above it
            let candidates: Vec<String> = if *most {
                g.edges.keys().filter(|p| !g.edges.values().any(|s| s.contains(*p))).cloned().collect()
            } else {
                g.edges.iter().filter(|(_, s)| s.is_empty()).map(|(p, _)| p.clone()).collect()
            };
            if candidates.len() != 1 {
                return Err(LogicError::Underdetermined(candidates));
            }
            let who = candidates[0].clone();
            // method 2 (independent): count via transitive closure — everyone else must be above / below
            let others: Vec<&String> = g.edges.keys().filter(|p| **p != who).collect();
            let confirmed = others.iter().filter(|o| if *most { g.below(&who).contains(**o) } else { g.below(o).contains(&who) }).count();
            let verified = confirmed == others.len();
            let fem = feminine(&who);
            let (cmp_more, cmp_less, sup_more, sup_less) = words(attr, fem);
            let chain = if *most {
                let mut c = vec![who.clone()];
                let mut cur = who.clone();
                while let Some(next) = g.edges[&cur].iter().max_by_key(|x| g.below(x).len()) {
                    c.push(next.clone());
                    cur = next.clone();
                }
                c
            } else {
                g.chain_to(&who)
            };
            steps.push(format!("łączę relacje w łańcuch: {}", chain.join(" > ")));
            let sup = if *most { sup_more } else { sup_less };
            steps.push(format!("nikt nie jest {} niż {who}", if *most { words(attr, false).0 } else { words(attr, false).1 }));
            steps.push(format!("sprawdzenie innym sposobem (domknięcie relacji): {} z {} pozostałych osób jest {} {who} — {}",
                               confirmed, others.len(), if *most { "poniżej" } else { "powyżej" },
                               if verified { "zgadza się" } else { "NIE zgadza się" }));
            let because = if chain.len() >= 2 {
                if *most {
                    format!("{who} jest {cmp_more} niż {}, a w łańcuchu {} stoi na samej górze.", chain[1], chain.join(" > "))
                } else {
                    format!("{who} jest {cmp_less} niż {}, a w łańcuchu {} stoi na samym końcu.",
                            chain[chain.len() - 2], chain.join(" > "))
                }
            } else {
                String::new()
            };
            Ok(Solution { answer: format!("{} jest {who}. {because}", capitalize(sup)).trim().to_string(), steps, verified })
        }
        Query::YesNo { a, b, more, .. } | Query::Which { a, b, more, .. } => {
            let (a_above_b, b_above_a) = (g.below(a).contains(b), g.below(b).contains(a));
            if !a_above_b && !b_above_a {
                return Err(LogicError::Underdetermined(vec![a.clone(), b.clone()]));
            }
            let chain = if a_above_b { g.chain_between(a, b) } else { g.chain_between(b, a) };
            steps.push(format!("łańcuch: {}", chain.join(" > ")));
            let (cmp_more, cmp_less, _, _) = words(attr, feminine(a));
            let winner = if (*more && a_above_b) || (!*more && b_above_a) { a } else { b };
            let answer = match query {
                Query::YesNo { .. } => {
                    let yes = if *more { a_above_b } else { b_above_a };
                    format!("{}. {a} jest {} niż {b} ({}).", if yes { "Tak" } else { "Nie" },
                            if a_above_b { cmp_more } else { cmp_less }, chain.join(" > "))
                }
                _ => format!("{} jest {} ({}).", winner, words(attr, feminine(winner)).if_more(*more), chain.join(" > ")),
            };
            Ok(Solution { answer, steps, verified: true })
        }
        Query::Order { most_first, .. } => {
            // a total order exists only if every pair is comparable
            let mut order: Vec<String> = g.edges.keys().cloned().collect();
            order.sort_by_key(|p| std::cmp::Reverse(g.below(p).len()));
            let total = order.windows(2).all(|w| g.below(&w[0]).contains(&w[1]));
            if !total {
                return Err(LogicError::Underdetermined(order));
            }
            if !most_first {
                order.reverse();
            }
            let (_, _, sup_more, sup_less) = words(attr, false);
            steps.push(format!("sortuję według liczby osób poniżej każdej z {n}"));
            let gen = |s: &str| format!("{}ego", s.trim_end_matches('y'));
            let (from, to) = if *most_first { (sup_more, sup_less) } else { (sup_less, sup_more) };
            Ok(Solution {
                answer: format!("Od {} do {}: {}.", gen(from), gen(to), order.join(", ")),
                steps,
                verified: true,
            })
        }
    }
}

trait IfMore {
    fn if_more(&self, more: bool) -> &'static str;
}

impl IfMore for (&'static str, &'static str, &'static str, &'static str) {
    fn if_more(&self, more: bool) -> &'static str {
        if more { self.0 } else { self.1 }
    }
}

impl Graph {
    fn chain_between(&self, top: &str, bottom: &str) -> Vec<String> {
        // BFS for the shortest path top → bottom
        let mut prev: BTreeMap<String, String> = BTreeMap::new();
        let mut q = VecDeque::from([top.to_string()]);
        while let Some(x) = q.pop_front() {
            if x == bottom {
                break;
            }
            for y in self.edges.get(&x).into_iter().flatten() {
                if !prev.contains_key(y) && y != top {
                    prev.insert(y.clone(), x.clone());
                    q.push_back(y.clone());
                }
            }
        }
        let mut path = vec![bottom.to_string()];
        let mut cur = bottom.to_string();
        while let Some(p) = prev.get(&cur) {
            path.push(p.clone());
            cur = p.clone();
        }
        path.reverse();
        path
    }
}

/// Convenience: is this text a relational puzzle we can work on? (at least one comparison and a query)
pub fn analyse(text: &str) -> Option<(Problem, Query)> {
    let p = parse(text);
    if p.relations.is_empty() {
        return None;
    }
    let q = parse_query(text, &p)?;
    Some((p, q))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ABCD: &str = "Adam jest starszy od Bartka, Bartek jest starszy od Cezarego, a Cezary jest starszy od Daniela. Kto jest najmłodszy?";

    #[test]
    fn parses_relations_with_inflected_names() {
        let p = parse(ABCD);
        let r: Vec<(String, String)> = p.relations.iter().map(|r| (r.greater.clone(), r.lesser.clone())).collect();
        assert_eq!(r, vec![("Adam".into(), "Bartek".into()), ("Bartek".into(), "Cezary".into()), ("Cezary".into(), "Daniel".into())]);
    }

    #[test]
    fn youngest_is_daniel_and_verified() {
        let (p, q) = analyse(ABCD).unwrap();
        assert_eq!(q, Query::Extreme { attr: Attr::Age, most: false });
        let s = solve(&p, &q).unwrap();
        assert!(s.answer.starts_with("Najmłodszy jest Daniel."), "{}", s.answer);
        assert_eq!(s.answer, "Najmłodszy jest Daniel. Daniel jest młodszy niż Cezary, a w łańcuchu Adam > Bartek > Cezary > Daniel stoi na samym końcu.");
        assert!(s.verified);
        assert!(s.steps.iter().any(|x| x.contains("3 z 3")));
    }

    #[test]
    fn oldest_mixed_comparatives_and_feminine() {
        let t = "Ewa jest młodsza od Ani. Ania jest młodsza niż Kasia. Kto jest najstarszy?";
        let (p, q) = analyse(t).unwrap();
        let s = solve(&p, &q).unwrap();
        assert!(s.answer.starts_with("Najstarsza jest Kasia."), "{}", s.answer);
    }

    #[test]
    fn yes_no_and_which() {
        let p = parse("Adam jest wyższy od Bartka. Bartek jest wyższy od Cezarego.");
        let q = parse_query("Czy Cezary jest wyższy od Adama?", &p).unwrap();
        assert!(solve(&p, &q).unwrap().answer.starts_with("Nie."));
        let q = parse_query("Kto jest wyższy: Adam czy Cezary?", &p).unwrap();
        assert!(solve(&p, &q).unwrap().answer.starts_with("Adam jest wyższy"));
    }

    #[test]
    fn contradiction_and_missing_information_are_reported() {
        let p = parse("Adam jest starszy od Bartka. Bartek jest starszy od Adama.");
        let q = Query::Extreme { attr: Attr::Age, most: false };
        assert!(matches!(solve(&p, &q), Err(LogicError::Contradiction(_))));
        let p = parse("Adam jest starszy od Bartka. Cezary jest starszy od Bartka.");
        let q = Query::Extreme { attr: Attr::Age, most: true };
        assert_eq!(solve(&p, &q), Err(LogicError::Underdetermined(vec!["Adam".into(), "Cezary".into()])));
    }

    #[test]
    fn order() {
        let (p, q) = analyse("Adam jest starszy od Bartka, Bartek jest starszy od Cezarego. Ustaw ich w kolejności od najmłodszego.").unwrap();
        assert_eq!(solve(&p, &q).unwrap().answer, "Od najmłodszego do najstarszego: Cezary, Bartek, Adam.");
    }

    #[test]
    fn no_false_positives() {
        assert!(analyse("Kraków jest stolicą Małopolski.").is_none());
        assert!(analyse("Kto był najstarszym papieżem?").is_none()); // a knowledge question, no relations given
    }
}
