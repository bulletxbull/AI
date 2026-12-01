//! Intent classifier: what does the user want? Looks at the whole message *and* the conversation (the
//! current task, whether there is a previous answer to refer to). Returns every intent present with a score
//! and the reasons. Rules are explicit and tested; uncertain messages are not sent to aggressive search.

use crate::{calc, logic};
use regex::Regex;
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Intent {
    Command,
    MathematicalReasoning,
    LogicalReasoning,
    Correction,
    FollowUp,
    Clarification,
    CodeGeneration,
    CodeExplanation,
    Research,
    CreativeTask,
    Comparison,
    Opinion,
    FactualQuery,
    Instruction,
    Statement,
    Greeting,
    SmallTalk,
    Question,
}

impl Intent {
    pub fn name(self) -> &'static str {
        match self {
            Intent::Command => "COMMAND",
            Intent::MathematicalReasoning => "MATHEMATICAL_REASONING",
            Intent::LogicalReasoning => "LOGICAL_REASONING",
            Intent::Correction => "CORRECTION",
            Intent::FollowUp => "FOLLOW_UP",
            Intent::Clarification => "CLARIFICATION",
            Intent::CodeGeneration => "CODE_GENERATION",
            Intent::CodeExplanation => "CODE_EXPLANATION",
            Intent::Research => "RESEARCH",
            Intent::CreativeTask => "CREATIVE_TASK",
            Intent::Comparison => "COMPARISON",
            Intent::Opinion => "OPINION",
            Intent::FactualQuery => "FACTUAL_QUERY",
            Intent::Instruction => "INSTRUCTION",
            Intent::Statement => "STATEMENT",
            Intent::Greeting => "GREETING",
            Intent::SmallTalk => "SMALL_TALK",
            Intent::Question => "QUESTION",
        }
    }
}

/// The kind of task the conversation is busy with (from the context engine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKind {
    Code,
    Creative,
    Factual,
    Calculation,
    Reasoning,
    Other,
}

#[derive(Clone, Debug, Default)]
pub struct ContextHint {
    pub has_previous: bool,
    pub previous_explainable: bool,
    pub current_task: Option<TaskKind>,
}

#[derive(Clone, Debug)]
pub struct Classification {
    pub intents: Vec<(Intent, f32)>,
    pub primary: Intent,
    pub reasons: Vec<String>,
    pub about_user: bool,
    /// the message continues / modifies the current task rather than starting something new
    pub continuation: bool,
    /// the message explicitly switches topic ("a teraz…", "zmieńmy temat")
    pub topic_switch: bool,
}

impl Classification {
    pub fn has(&self, i: Intent) -> bool {
        self.intents.iter().any(|(x, _)| *x == i)
    }
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

re!(GREETING, r"^(hej|hejka|cześć|czesc|siema|siemka|witaj|witam|elo|hello|hi|dzień dobry|dobry wieczór|dobranoc|do widzenia|na razie|pa)\b[\s!.,]*$");
re!(SMALLTALK, r"\b(jak się masz|jak się czujesz|co słychać|co tam|jak leci|jak u ciebie|kim jesteś|co umiesz|co potrafisz|jak masz na imię|jesteś tam|dzięki|dziękuję|dziekuje|super|świetnie|dobra robota|brawo|wow|łał|ooo+|haha|xd|lol|okej|ok|spoko|nieważne|widzę,? że|widze,? że|rozumiesz|masz błędy|mylisz się|jesteś (mądry|głupi|super|dobry|zły|słaby)|słabo|miło)\b");
re!(CLARIFY, r"^(\?+|huh\??|hę\??|że co\??|co\?|eee\??)$|\b(co masz na myśli|nie rozumiem|o co chodzi|możesz powtórzyć|powtórz|doprecyzuj|jak to\??$)");
re!(CORRECTION, r"^(nie[,.!]|nie tak|źle|błąd)|\b(chodziło mi o|miało być|to nie (to|tak|jest to)|źle (policzyłeś|zrozumiałeś)|popraw (to|odpowiedź|się)|pomyliłeś|nieprawda)\b");
re!(CONTINUE, r"^(ale )?(i tak |no )?(spróbuj|próbuj|dawaj|dalej|kontynuuj|jeszcze raz|zrób to|zrób inaczej|napisz to|pokaż|no to pisz|śmiało)\b|\b(ale i tak spróbuj|spróbuj jeszcze raz|zrób to inaczej|jednak spróbuj|mówię,? spróbuj|spróbuj napisać)\b");
re!(MODIFY, r"^(dodaj|zmień|usuń|popraw|przerób|rozbuduj|uprość|przepisz|zamień|użyj|niech)\b");
re!(TOPIC_SWITCH, r"^(a teraz|teraz|zmieńmy temat|inne pytanie|nowe pytanie|a tak w ogóle|zmiana tematu)\b");
re!(FOLLOW_START, r"^(a|ale|i|to|więc|czyli|no|oraz|a jak|a co|a kto|a gdzie|a kiedy|a dlaczego|dlaczego|czemu|skąd|jak to|a ile|i co)\b");
re!(WHY, r"\b(dlaczego|czemu|skąd wiesz|uzasadnij|wyjaśnij|wytłumacz|jak do tego doszedłeś|z czego to wynika)\b");
re!(REFERRING, r"\b(to rozwiązanie|ta odpowiedź|ten kod|tego kodu|ta funkcja|tej funkcji|ta pętla|pętli|to|tego|tym|tamto|on|ona|ono|oni|jego|jej|ich|wtedy|tam|ten wynik|powyższ\w*)\b");
re!(CODE_NOUN, r"\b(kod\w*|program\w*|skrypt\w*|funkcj\w*|klas[aęyi]\b|metod\w*|pętl\w*|loop|algorytm\w*|kalkulator\w*|aplikacj\w*|gr[aęy]\b|bot\w*|parser\w*)\b");
re!(CODE_LANG, r"(?:^|\s)(python\w*|pythonie|rust\w*|ruście|c\+\+|cpp|javascript\w*|js|typescript|java\b|javie|go\b|golang|bash\w*|sql|html|css|kotlin\w*|c#|php)\b");
re!(CODE_VERB, r"^(napisz|stwórz|zrób|wygeneruj|zaimplementuj|zaprogramuj|przygotuj|utwórz|daj|pokaż)\b");
re!(CODE_EXPLAIN, r"\b(dlaczego użyłeś|po co (jest|ta|ten)|co robi (ten|ta|to)|jak działa (ten|ta|to) (kod|funkcja|pętla|program)|wyjaśnij (ten|to|mi ten) (kod|program)|wytłumacz (ten|ten kod)|co oznacza (ta|ten) linia)\b");
re!(FACTUAL, r"\b(kim (był|była|byli|jest|są)|kto (to|był|była|napisał|wynalazł|odkrył|założył|zbudował|namalował|skomponował)|co to (jest|są|był)|czym (jest|są|był|była)|gdzie (leży|jest|znajduje się|mieszkał|urodził)|kiedy (był|była|było|powstał|powstała|zaczęła|zaczął|skończył|odbyła|odbył|urodził|zmarł)|opowiedz (mi )?o|co wiesz o|jak działa|ile (lat|wynosi|ma)|jaka jest stolica|wyjaśnij,? (czym|co to|jak działa))\b");
re!(RESEARCH, r"\b(najnowsz\w*|aktualn\w*|dzisiaj|dziś|obecnie|w tym roku|wczoraj|ostatni\w* (wersj\w*|wiadomo\w*|wydani\w*)|cen[ay]|kurs (walut|dolara|euro)|pogod\w*|wynik meczu|wyszukaj|sprawdź w (internecie|sieci)|w internecie|w sieci|google)\b");
re!(CREATIVE, r"\b(napisz|wymyśl|ułóż|opowiedz|stwórz) (mi )?(krótki |krótkie |krótką )?(wiersz|opowiadanie|historię|historyjkę|piosenkę|żart|bajkę|limeryk|rymowankę|scenariusz|nazwę|list)\b|\bwymyśl\b");
re!(COMPARISON, r"\b(porównaj|czym się różni|czym różni się|różnic\w*|co jest lepsze|lepszy niż|gorszy niż|vs\.?|versus)\b");
re!(OPINION, r"\b(co myślisz|co sądzisz|twoim zdaniem|twoja opinia|uważasz|podoba ci się|jakie jest twoje zdanie|wolisz)\b");
re!(QUESTION_WORD, r"^(kto|co|gdzie|kiedy|jak|jaki|jaka|jakie|jakim|którym|który|która|które|dlaczego|czemu|czy|ile|po co|skąd|w jakim|w którym|o czym)\b");
re!(STATEMENT_CUE, r"\b(nazywa się|nazywam się|mam na imię|jest napisan\w*|są napisan\w*|piszę w|programuję w|używam|mieszkam|pracuję|lubię|uczę się|mój|moja|moje)\b");
re!(ABOUT_USER, r"\b(mój|moja|moje|mojego|mojej|moim|jak mam na imię|jak się nazywam|gdzie mieszkam|co lubię)\b");
re!(PUZZLE, r"\b(zagadk\w*|etykiet\w*|kłamie|kłamca|prawdomówn\w*|wynika z tego|otwierając|wszystkie .+ są błędne|ile (sposobów|kombinacji|możliwości))\b");
re!(MATH_WORDS, r"\b(równani\w*|pierwiast\w*|procent\w*|ułamek|ułamk\w*|całk\w*|pochodn\w*|logarytm\w*|potęg\w*|średni\w* arytmetyczn\w*)\b");
re!(IMPERATIVE, r"^(napisz|wyjaśnij|opisz|podaj|pokaż|stwórz|zrób|przetłumacz|streść|policz|oblicz|wymień|zaproponuj|zaprojektuj|sprawdź|popraw|dodaj|zmień|wytłumacz|przygotuj)\b");

pub fn classify(text: &str, ctx: &ContextHint) -> Classification {
    let t = text.trim();
    let lower = t.to_lowercase();
    let lower = lower.trim_end_matches(['.', '!']).to_string();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let short = words.len() <= 7;
    let is_question = t.ends_with('?') || QUESTION_WORD.is_match(&lower);
    let mut scores: Vec<(Intent, f32, String)> = Vec::new();
    fn add(v: &mut Vec<(Intent, f32, String)>, i: Intent, s: f32, why: &str) {
        v.push((i, s, why.to_string()));
    }

    if t.starts_with('/') {
        return Classification { intents: vec![(Intent::Command, 1.0)], primary: Intent::Command,
                                reasons: vec!["COMMAND: zaczyna się od /".into()], about_user: false,
                                continuation: false, topic_switch: false };
    }
    let topic_switch = TOPIC_SWITCH.is_match(&lower);
    let in_code_task = ctx.current_task == Some(TaskKind::Code);
    let mut continuation = false;

    if !calc::find_calculations(t).is_empty() {
        add(&mut scores, Intent::MathematicalReasoning, if calc::is_pure_calculation(t) { 1.0 } else { 0.85 }, "działanie arytmetyczne");
    } else if MATH_WORDS.is_match(&lower) {
        add(&mut scores, Intent::MathematicalReasoning, 0.7, "pojęcia matematyczne");
    }
    if logic::analyse(t).is_some() {
        add(&mut scores, Intent::LogicalReasoning, 1.0, "relacje i pytanie o wniosek z nich");
    } else if !logic::parse(t).relations.is_empty() || PUZZLE.is_match(&lower) {
        add(&mut scores, Intent::LogicalReasoning, 0.75, "zadanie logiczne");
    }
    // code: an explicit request, or a continuation / modification of the current code task
    let code_request = (CODE_VERB.is_match(&lower) || IMPERATIVE.is_match(&lower)) && (CODE_NOUN.is_match(&lower) || CODE_LANG.is_match(&lower));
    if CODE_EXPLAIN.is_match(&lower) || (in_code_task && WHY.is_match(&lower) && REFERRING.is_match(&lower)) {
        add(&mut scores, Intent::CodeExplanation, 0.9, "pytanie o działanie kodu");
    } else if code_request && !CREATIVE.is_match(&lower) {
        add(&mut scores, Intent::CodeGeneration, 0.95, "polecenie napisania kodu");
    }
    if ctx.has_previous && !topic_switch {
        if CONTINUE.is_match(&lower) && ctx.current_task.is_some() {
            continuation = true;
            add(&mut scores, Intent::FollowUp, 0.95, "kontynuacja bieżącego zadania („spróbuj”, „dalej”)");
            if in_code_task {
                add(&mut scores, Intent::CodeGeneration, 0.9, "kontynuacja zadania z kodem");
            }
        } else if MODIFY.is_match(&lower) && in_code_task {
            continuation = true;
            add(&mut scores, Intent::FollowUp, 0.9, "zmiana bieżącego kodu");
            add(&mut scores, Intent::CodeGeneration, 0.92, "modyfikacja wcześniejszego kodu");
        } else if short && (FOLLOW_START.is_match(&lower) || REFERRING.is_match(&lower)) {
            let s = if WHY.is_match(&lower) && ctx.previous_explainable { 0.95 } else { 0.8 };
            add(&mut scores, Intent::FollowUp, s, "krótkie dopytanie do poprzedniej wymiany");
        } else if WHY.is_match(&lower) && REFERRING.is_match(&lower) {
            add(&mut scores, Intent::FollowUp, 0.85, "prośba o uzasadnienie poprzedniej odpowiedzi");
        }
        if CORRECTION.is_match(&lower) {
            add(&mut scores, Intent::Correction, 0.9, "poprawka poprzedniej odpowiedzi");
        }
    }
    if CLARIFY.is_match(&lower) {
        add(&mut scores, Intent::Clarification, 0.9, "prośba o wyjaśnienie / niezrozumienie");
    }
    if GREETING.is_match(&lower) {
        add(&mut scores, Intent::Greeting, 0.95, "powitanie");
    } else if SMALLTALK.is_match(&lower) && !code_request && !FACTUAL.is_match(&lower) {
        add(&mut scores, Intent::SmallTalk, if short { 0.9 } else { 0.7 }, "zwykła rozmowa / reakcja");
    }
    if RESEARCH.is_match(&lower) {
        add(&mut scores, Intent::Research, 0.9, "informacje aktualne (wymaga internetu)");
    }
    if CREATIVE.is_match(&lower) {
        add(&mut scores, Intent::CreativeTask, 0.9, "tekst twórczy");
    }
    if COMPARISON.is_match(&lower) {
        add(&mut scores, Intent::Comparison, 0.8, "porównanie");
    }
    if OPINION.is_match(&lower) {
        add(&mut scores, Intent::Opinion, 0.9, "pytanie o opinię");
    }
    if FACTUAL.is_match(&lower) {
        add(&mut scores, Intent::FactualQuery, 0.85, "pytanie o fakt (kim/czym/gdzie/kiedy)");
    }
    if !is_question && !IMPERATIVE.is_match(&lower) && STATEMENT_CUE.is_match(&lower) {
        add(&mut scores, Intent::Statement, 0.9, "informacja do zapamiętania");
    }
    if IMPERATIVE.is_match(&lower) && !scores.iter().any(|s| matches!(s.0, Intent::CodeGeneration | Intent::CreativeTask | Intent::MathematicalReasoning | Intent::FactualQuery)) {
        add(&mut scores, Intent::Instruction, 0.75, "polecenie wykonania zadania");
    }
    if is_question {
        add(&mut scores, Intent::Question, 0.5, "pytanie");
    }
    if scores.is_empty() {
        // unclear: treat as conversation (no aggressive search)
        add(&mut scores, Intent::SmallTalk, 0.5, "brak wyraźnych sygnałów — traktuję jak rozmowę, bez wyszukiwania");
    }
    // a greeting/small talk next to a real request stays as a secondary intent
    let substantive = scores.iter().any(|s| !matches!(s.0, Intent::Greeting | Intent::SmallTalk | Intent::Question | Intent::Statement));
    if substantive {
        for s in scores.iter_mut().filter(|s| matches!(s.0, Intent::Greeting | Intent::SmallTalk)) {
            s.1 = s.1.min(0.55);
        }
    }
    scores.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
    scores.dedup_by(|a, b| a.0 == b.0);
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    // a follow-up that continues a task is reported as that task (FOLLOW_UP stays as secondary intent)
    let primary = if continuation {
        scores.iter().find(|s| s.0 != Intent::FollowUp && s.1 >= 0.85).map(|s| s.0).unwrap_or(Intent::FollowUp)
    } else {
        scores[0].0
    };
    Classification {
        intents: scores.iter().filter(|s| s.1 >= 0.5).map(|s| (s.0, s.1)).collect(),
        primary,
        reasons: scores.iter().map(|s| format!("{}: {}", s.0.name(), s.2)).collect(),
        about_user: ABOUT_USER.is_match(&lower),
        continuation,
        topic_switch,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn primary(t: &str) -> Intent {
        classify(t, &ContextHint::default()).primary
    }

    fn in_task(t: &str, task: TaskKind) -> Classification {
        classify(t, &ContextHint { has_previous: true, previous_explainable: false, current_task: Some(task) })
    }

    #[test]
    fn conversation() {
        assert_eq!(primary("Hej"), Intent::Greeting);
        assert_eq!(primary("Jak się masz?"), Intent::SmallTalk);
        assert_eq!(primary("ooo widzę że rozumiesz dużo już"), Intent::SmallTalk);
        assert_eq!(primary("Ooo widzę, że dużo już rozumiesz"), Intent::SmallTalk);
        assert_eq!(primary("okej widze że masz błędy"), Intent::SmallTalk);
        assert_eq!(primary("pomocy"), Intent::SmallTalk); // unclear → conversation, not encyclopedia
        assert_eq!(primary("huh?"), Intent::Clarification);
    }

    #[test]
    fn code_and_continuations() {
        assert_eq!(primary("Napisz krótki kod w Pythonie"), Intent::CodeGeneration);
        assert_eq!(primary("napisz loop do pythona"), Intent::CodeGeneration);
        assert_eq!(primary("Zrób mi kalkulator w Pythonie"), Intent::CodeGeneration);
        let c = in_task("Ale i tak spróbuj", TaskKind::Code);
        assert!(c.continuation && c.has(Intent::FollowUp));
        assert_eq!(c.primary, Intent::CodeGeneration);
        let c = in_task("Dodaj obsługę dzielenia", TaskKind::Code);
        assert!(c.continuation);
        assert_eq!(c.primary, Intent::CodeGeneration);
        assert_eq!(in_task("Dlaczego użyłeś pętli?", TaskKind::Code).primary, Intent::CodeExplanation);
        // topic switch is not a continuation
        let c = in_task("A teraz wyjaśnij, czym jest GPU", TaskKind::Code);
        assert!(c.topic_switch && !c.continuation);
        assert_eq!(c.primary, Intent::FactualQuery);
    }

    #[test]
    fn reasoning_math_facts() {
        assert_eq!(primary("Adam jest starszy od Bartka, Bartek jest starszy od Cezarego, a Cezary jest starszy od Daniela. Kto jest najmłodszy?"), Intent::LogicalReasoning);
        assert_eq!(primary("5323 × 3242"), Intent::MathematicalReasoning);
        assert_eq!(primary("Kim był Mikołaj Kopernik?"), Intent::FactualQuery);
        assert_eq!(primary("Jaka jest najnowsza wersja Rust?"), Intent::Research);
        assert_eq!(primary("Napisz wiersz o jesieni"), Intent::CreativeTask);
        assert_eq!(primary("Mój projekt nazywa się AETHER."), Intent::Statement);
        assert_eq!(in_task("Nie, chodziło mi o coś innego", TaskKind::Other).primary, Intent::Correction);
    }
}
