//! The orchestrator. One message goes through:
//!
//!   intent (with context) → context resolution → remember stated facts → TOOL ROUTER
//!     calculator · logic solver · explanation of the previous result · facts from the conversation ·
//!     research (needs internet) → retrieval gate → knowledge → candidate generation → ranking →
//!     confidence → state & memory update
//!
//! Each reply names the component that produced it, and a trace records every decision with its reason
//! and timing (shown in diagnostic mode).

use crate::calc;
use crate::codecheck::CodeReport;
use crate::confidence::{self, Confidence, Evidence};
use crate::context::{ConversationState, Explainable, FactChange, Resolution};
use crate::effort::{self, Level};
use crate::gate::{self, GateDecision};
use crate::generate::{Candidate, GenRequest, Generator, Prompt};
use crate::intent::{classify, Classification, Intent, TaskKind};
use crate::knowledge::{Hit, Knowledge};
use crate::logic::{self, LogicError};
use crate::memory::MemoryDb;
use crate::rank::{self, RankContext, TaskType};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    Calculator,
    LogicSolver,
    Explanation,
    ContextFacts,
    Memorised,
    Research,
    Model { retrieval: bool },
    NoModel,
}

impl Route {
    pub fn label(&self) -> &'static str {
        match self {
            Route::Calculator => "kalkulator",
            Route::LogicSolver => "solver logiczny",
            Route::Explanation => "wyjaśnienie poprzedniego wyniku",
            Route::ContextFacts => "fakty z rozmowy",
            Route::Memorised => "pamięć rozmowy",
            Route::Research => "research (brak internetu)",
            Route::Model { retrieval: true } => "model + indeks wiedzy",
            Route::Model { retrieval: false } => "model",
            Route::NoModel => "brak modelu",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RankRow {
    pub index: usize,
    pub total: f32,
    pub criteria: String,
    pub rejected: Option<String>,
    pub preview: String,
}

#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub intents: Vec<(String, f32)>,
    pub reasons: Vec<String>,
    pub resolution: String,
    pub context_notes: Vec<String>,
    pub gate: Option<GateDecision>,
    pub sources: usize,
    pub difficulty: f32,
    pub difficulty_reasons: Vec<String>,
    pub requested: usize,
    pub generated: usize,
    pub unique: usize,
    pub duplicates: usize,
    pub ranking: Vec<RankRow>,
    pub choice: String,
    pub steps: Vec<String>,
    pub timings: Vec<(&'static str, f64)>,
    pub tokens: TokenUsage,
}

/// How many tokens the model used for one answer (0 everywhere = no model call, e.g. calculator).
#[derive(Clone, Copy, Debug, Default)]
pub struct TokenUsage {
    /// prompt tokens read by the model (each generation call counted)
    pub prompt: usize,
    /// tokens written across all variants, including duplicates and retries
    pub generated: usize,
    /// tokens of the chosen answer (0 when a source quote or a tool won)
    pub answer: usize,
    /// model context window
    pub context_window: usize,
    /// number of generation calls (1, or 2 after a retry)
    pub calls: usize,
    /// time the model spent writing tokens / reading the prompt, ms
    pub decode_ms: f64,
    pub prefill_ms: f64,
}

impl TokenUsage {
    pub fn total(&self) -> usize {
        self.prompt + self.generated
    }
    /// generated tokens per second of decoding
    pub fn tokens_per_s(&self) -> f64 {
        if self.decode_ms > 0.0 { self.generated as f64 / (self.decode_ms / 1e3) } else { 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Response {
    pub text: String,
    pub route: Route,
    pub confidence: Confidence,
    pub sources: Vec<Hit>,
    pub code: Option<CodeReport>,
    pub trace: Trace,
    /// none of the candidates did what was asked; `text` is the best attempt
    pub unfulfilled: bool,
    /// the chosen answer is a quotation from source [n] (Knowledge Engine), not model text
    pub quoted_source: Option<usize>,
}

pub enum Event<'a> {
    Stage(&'a str),
    CandidateStart(usize),
    CandidateToken(usize, &'a str),
    CandidateDone(usize),
}

pub struct Assistant {
    pub generator: Option<Box<dyn Generator>>,
    pub knowledge: Option<Knowledge>,
    pub memory: Option<MemoryDb>,
    pub state: ConversationState,
    pub effort: Level,
}

/// System message with facts — the same format the chat model was fine-tuned on.
pub fn facts_message(hits: &[Hit]) -> String {
    let mut lines = vec!["Fakty:".to_string()];
    for (i, h) in hits.iter().enumerate() {
        let t: String = h.text.split_whitespace().collect::<Vec<_>>().join(" ");
        let t = if t.chars().count() > 350 {
            let cut: String = t.chars().take(350).collect();
            format!("{}…", cut.rsplit_once(' ').map(|(a, _)| a).unwrap_or(&cut))
        } else {
            t
        };
        lines.push(format!("[{}] {}: {}", i + 1, h.title, t));
    }
    lines.join("\n")
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

impl Assistant {
    pub fn new(generator: Option<Box<dyn Generator>>, knowledge: Option<Knowledge>, memory: Option<MemoryDb>, effort: Level) -> Self {
        let mut state = ConversationState::new();
        if let Some(m) = &memory {
            state.facts = m.load_facts();
        }
        Assistant { generator, knowledge, memory, state, effort }
    }

    fn done(&mut self, msg: &str, text: String, route: Route, conf: Confidence, cls: &Classification,
            resolved: &crate::context::Resolved, explanation: Option<Explainable>, mut trace: Trace, t0: Instant) -> Response {
        self.state.finish(msg, &text, cls, resolved, explanation, None, true, None);
        if let Some(m) = &self.memory {
            let _ = m.record_exchange(msg, &text, cls.primary.name(), self.effort.name());
        }
        trace.timings.push(("razem", ms(t0)));
        Response { text, route, confidence: conf, sources: vec![], code: None, trace, unfulfilled: false, quoted_source: None }
    }

    pub fn respond(&mut self, msg: &str, on: &mut dyn FnMut(Event)) -> Response {
        let t0 = Instant::now();
        let profile = self.effort.profile();
        let deadline = t0 + Duration::from_millis(profile.time_budget_ms);
        let mut trace = Trace::default();

        // 1. intent with context
        let t = Instant::now();
        let cls = classify(msg, &self.state.hint());
        trace.intents = cls.intents.iter().map(|(i, s)| (i.name().to_string(), *s)).collect();
        trace.reasons = cls.reasons.clone();
        trace.timings.push(("intencja", ms(t)));

        // 2. context resolution
        let t = Instant::now();
        let resolved = self.state.resolve(msg, &cls);
        trace.resolution = format!("{:?}", resolved.kind);
        trace.context_notes = resolved.notes.clone();
        // 3. remember stated facts
        let changes = if cls.has(Intent::Statement) { self.state.observe_user(msg) } else { vec![] };
        let mut contradiction = false;
        for ch in &changes {
            let f = match ch {
                FactChange::Added(f) => f,
                FactChange::Replaced(old, f) => {
                    contradiction = true;
                    trace.steps.push(format!("zmiana informacji: {} — {}: {old} → {}", f.subject, f.attribute, f.value));
                    f
                }
            };
            if let Some(m) = &self.memory {
                let _ = m.save_fact(f);
            }
        }
        trace.timings.push(("kontekst", ms(t)));

        // 4. tool router — exact components first
        let t = Instant::now();
        if cls.primary == Intent::MathematicalReasoning {
            let calcs = calc::find_calculations(msg);
            if !calcs.is_empty() {
                on(Event::Stage("kalkulator"));
                for (e, _) in &calcs {
                    trace.steps.extend(calc::explain(e));
                }
                let text = calcs.iter().map(|(e, v)| format!("{e} = {v}")).collect::<Vec<_>>().join("\n");
                let (e, v) = (calcs[0].0.clone(), calcs[0].1.to_string());
                trace.choice = "obliczone dokładnie kalkulatorem (bez modelu), sprawdzone działaniem odwrotnym".into();
                trace.timings.push(("narzędzie", ms(t)));
                let conf = confidence::assess(&Evidence { tool_verified: Some(true), ..Default::default() });
                return self.done(msg, text, Route::Calculator, conf, &cls, &resolved,
                                 Some(Explainable::Calculation { expression: e, value: v }), trace, t0);
            }
        }
        if cls.primary == Intent::LogicalReasoning {
            if let Some((problem, query)) = logic::analyse(msg) {
                on(Event::Stage("solver logiczny"));
                let (text, verified, expl) = match logic::solve(&problem, &query) {
                    Ok(sol) => {
                        trace.steps.extend(sol.steps.iter().cloned());
                        (sol.answer.clone(), sol.verified, Some(Explainable::Reasoning(sol)))
                    }
                    Err(LogicError::Contradiction(c)) => (format!("Te informacje są sprzeczne: wychodzi {}, czyli ktoś byłby większy od samego siebie.", c.join(" > ")), true, None),
                    Err(LogicError::Underdetermined(c)) => (format!("Z podanych informacji nie da się tego jednoznacznie ustalić — pasuje więcej niż jedna osoba: {}.", c.join(", ")), true, None),
                    Err(LogicError::NoData) => ("Nie mam relacji, z których mógłbym to wywnioskować.".into(), false, None),
                };
                trace.choice = "rozwiązane solverem relacji (graf + niezależne sprawdzenie przez domknięcie)".into();
                trace.timings.push(("narzędzie", ms(t)));
                let conf = confidence::assess(&Evidence { tool_verified: Some(verified), ..Default::default() });
                return self.done(msg, text, Route::LogicSolver, conf, &cls, &resolved, expl, trace, t0);
            }
        }
        let why = ["dlaczego", "czemu", "skąd", "uzasadnij", "wyjaśnij", "wytłumacz", "z czego"].iter().any(|w| msg.to_lowercase().contains(w));
        if cls.has(Intent::FollowUp) && why && cls.primary != Intent::CodeExplanation {
            if let Some(prev) = self.state.last_explainable().cloned() {
                let text = match prev.explanation.as_ref().unwrap() {
                    Explainable::Reasoning(sol) => format!("Bo tak wynika z podanych relacji:\n{}",
                        sol.steps.iter().skip(1).map(|s| format!("• {s}")).collect::<Vec<_>>().join("\n")),
                    Explainable::Calculation { expression, .. } => format!("Liczyłem tak:\n{}",
                        calc::explain(expression).iter().map(|s| format!("• {s}")).collect::<Vec<_>>().join("\n")),
                    Explainable::Fact(f) => format!("Bo wcześniej to powiedziałeś: {} — {}: {}.", f.subject, f.attribute, f.value),
                };
                trace.steps.push(format!("odniesienie do: „{}”", prev.user));
                trace.choice = "wyjaśnienie z zapisanych kroków poprzedniego rozwiązania".into();
                trace.timings.push(("narzędzie", ms(t)));
                let conf = confidence::assess(&Evidence { tool_verified: Some(true), ..Default::default() });
                return self.done(msg, text, Route::Explanation, conf, &cls, &resolved, prev.explanation.clone(), trace, t0);
            }
        }
        if cls.primary != Intent::Statement && (cls.has(Intent::Question) || cls.about_user) {
            if let Some((text, fact)) = self.state.answer_from_facts(msg) {
                trace.steps.push(format!("fakt z rozmowy: {} · {} = {}", fact.subject, fact.attribute, fact.value));
                trace.choice = "odpowiedź z faktów podanych w rozmowie (bez modelu i bez wyszukiwania)".into();
                trace.timings.push(("narzędzie", ms(t)));
                let conf = confidence::assess(&Evidence { from_user_facts: true, ..Default::default() });
                return self.done(msg, text, Route::ContextFacts, conf, &cls, &resolved, Some(Explainable::Fact(fact)), trace, t0);
            }
        }
        if cls.primary == Intent::Statement && !changes.is_empty() {
            let said: Vec<String> = changes.iter().map(|c| match c {
                FactChange::Added(f) => format!("{} — {}: {}", f.subject, f.attribute, f.value),
                FactChange::Replaced(old, f) => format!("{} — {}: {} (wcześniej: {old})", f.subject, f.attribute, f.value),
            }).collect();
            let text = format!("Zapamiętałem: {}.", said.join("; "));
            trace.choice = "informacja zapisana w pamięci (fakty z rozmowy)".into();
            trace.timings.push(("narzędzie", ms(t)));
            let mut conf = confidence::assess(&Evidence { from_user_facts: true, contradiction, ..Default::default() });
            conf.reasons.push("zapis faktu".into());
            return self.done(msg, text, Route::Memorised, conf, &cls, &resolved, None, trace, t0);
        }

        // 5. retrieval gate + knowledge
        let t = Instant::now();
        let decision = gate::decide(&cls, &resolved, false, profile.facts);
        trace.timings.push(("bramka", ms(t)));
        if decision.needs_internet {
            let text = format!("To pytanie wymaga aktualnych informacji z internetu ({}), a ta wersja AETHER działa offline — moduł Research nie jest jeszcze zaimplementowany. Nie będę zgadywał.",
                               decision.subject);
            trace.gate = Some(decision);
            trace.choice = "uczciwa informacja o braku dostępu do aktualnych danych".into();
            let conf = confidence::assess(&Evidence { needs_internet: true, ..Default::default() });
            return self.done(msg, text, Route::Research, conf, &cls, &resolved, None, trace, t0);
        }
        let t = Instant::now();
        let mut hits = vec![];
        if decision.retrieve {
            if let Some(k) = &self.knowledge {
                on(Event::Stage("wyszukiwanie w indeksie wiedzy"));
                hits = k.search(&decision.terms, profile.facts);
                if profile.expand_search && hits.iter().all(|h| !h.exact) && !hits.is_empty() {
                    let mut more = decision.terms.clone();
                    more.extend(crate::knowledge::key_terms(&hits[0].title, 3));
                    for h in k.search(&more, profile.facts) {
                        if hits.len() < profile.facts && !hits.iter().any(|x| x.text == h.text) {
                            hits.push(h);
                        }
                    }
                    trace.steps.push("ULTRA: drugie wyszukiwanie z pojęciami z pierwszego wyniku".into());
                }
            }
        }
        trace.sources = hits.len();
        trace.timings.push(("wyszukiwanie", ms(t)));
        trace.gate = Some(decision.clone());

        // 6. generation
        let Some(generator) = self.generator.as_mut() else {
            let text = "Model językowy nie jest załadowany, więc na to pytanie nie mam jak odpowiedzieć.".to_string();
            let conf = confidence::assess(&Evidence { rejected_all: true, ..Default::default() });
            return self.done(msg, text, Route::NoModel, conf, &cls, &resolved, None, trace, t0);
        };
        // a question answered from retrieved facts is judged as a factual answer, whatever its surface intent
        let task = if decision.retrieve { TaskType::Factual } else { TaskType::of(cls.primary) };
        let (diff, diff_reasons) = effort::difficulty(&cls, msg);
        let n = effort::candidates_for(&profile, diff);
        trace.difficulty = diff;
        trace.difficulty_reasons = diff_reasons;
        trace.requested = n;
        let code_task = matches!(cls.primary, Intent::CodeGeneration);
        let language = resolved.task.as_ref().and_then(|t| t.language.clone()).or_else(|| code_task.then(|| "Python".to_string()));
        if code_task && resolved.task.as_ref().is_some_and(|t| t.language.is_none()) {
            trace.steps.push("język nie podany — przyjmuję Python".into());
        }
        let history: Vec<(String, String)> = {
            let k = if matches!(task, TaskType::SmallTalk) { 1 } else { 2 };
            self.state.turns.iter().rev().skip(1).take(k).rev().map(|t| (t.user.clone(), t.answer.clone())).collect()
        };
        let prompt = if code_task {
            let base = if resolved.kind == Resolution::Modification { resolved.task.as_ref().and_then(|t| t.artifact.clone()) } else { None };
            Prompt::Code { language: language.clone().unwrap(), instruction: resolved.instruction.clone(), base }
        } else if cls.primary == Intent::CodeExplanation {
            let code = self.state.current_task.as_ref().and_then(|t| t.artifact.clone()).unwrap_or_default();
            Prompt::Chat { system: (!code.is_empty()).then(|| format!("Kod:\n{code}")), history, user: msg.to_string() }
        } else {
            let user = if resolved.kind == Resolution::Continuation { resolved.instruction.clone() } else { msg.to_string() };
            Prompt::Chat { system: (!hits.is_empty()).then(|| facts_message(&hits)), history, user }
        };
        let temperature = match task {
            TaskType::Factual if !hits.is_empty() => 0.35,
            TaskType::Code => 0.6,
            TaskType::SmallTalk => 0.8,
            _ => 0.7,
        };
        let req = GenRequest { prompt, n, regen: profile.regen, temperature, two_temperatures: profile.two_temperatures,
                               max_tokens: if code_task { profile.max_new_tokens.max(200) } else { profile.max_new_tokens }, deadline };
        let t = Instant::now();
        on(Event::Stage("generowanie"));
        let mut current = usize::MAX;
        let report = generator.generate(&req, &mut |i, piece| {
            if i != current {
                if current != usize::MAX {
                    on(Event::CandidateDone(current));
                }
                current = i;
                on(Event::CandidateStart(i));
            }
            on(Event::CandidateToken(i, piece));
        });
        if current != usize::MAX {
            on(Event::CandidateDone(current));
        }
        trace.generated = report.generated;
        trace.tokens = TokenUsage { prompt: report.prompt_tokens, generated: report.generated_tokens, answer: 0,
                                    context_window: report.context_window, calls: 1,
                                    decode_ms: report.decode_ms, prefill_ms: report.prefill_ms };
        trace.unique = report.candidates.len();
        trace.duplicates = report.duplicates;
        if report.stopped_by_deadline {
            trace.steps.push(format!("limit czasu effort {} ({} ms) — przerwano generowanie kolejnych wariantów", self.effort.label(), profile.time_budget_ms));
        }
        trace.timings.push(("generowanie", ms(t)));

        // 7. ranking
        let t = Instant::now();
        let ctx = RankContext {
            instruction: resolved.instruction.clone(),
            subject: decision.subject.clone(),
            language: language.clone(),
            facts: hits.iter().map(|h| (h.title.clone(), h.text.clone())).collect(),
            exact_fact: hits.iter().any(|h| h.exact),
            follow_up_topic: (resolved.kind == Resolution::TopicFollowUp).then(|| resolved.topic.clone()).flatten(),
        };
        let mut cands: Vec<Candidate> = report.candidates;
        // Knowledge Engine as a tool: the source sentence that best answers the question competes with the model
        let mut quote: Option<(usize, usize)> = None; // (candidate index, source index)
        if task == TaskType::Factual && !hits.is_empty() {
            if let Some((text, src)) = crate::knowledge::extract_answer(msg, &hits) {
                quote = Some((cands.len(), src));
                trace.steps.push(format!("Knowledge Engine: cytat ze źródła [{}] jako dodatkowy wariant", src + 1));
                cands.push(Candidate { text, tokens: 0, mean_logprob: -0.7, temperature: 0.0 });
            }
        }
        let mut ranked = rank::rank(task, &cands, &ctx);
        // all variants weak → one more round (warmer, a few new variants), if the effort's time budget allows
        let weak = ranked.first().is_none_or(|b| b.rejected.is_some() || b.criteria.clarity < 0.6);
        if weak && profile.regen > 0 && Instant::now() + Duration::from_millis(300) < deadline {
            let retry = GenRequest { n: (n / 2).max(2), temperature: (temperature + 0.2).min(1.2), ..req.clone() };
            let extra = generator.generate(&retry, &mut |_, _| {});
            let before = cands.len();
            for c in extra.candidates {
                if !cands.iter().any(|x| crate::generate::near_duplicate(&x.text, &c.text)) {
                    cands.push(c);
                }
            }
            trace.generated += extra.generated;
            trace.tokens.prompt += extra.prompt_tokens;
            trace.tokens.generated += extra.generated_tokens;
            trace.tokens.calls += 1;
            trace.tokens.decode_ms += extra.decode_ms;
            trace.tokens.prefill_ms += extra.prefill_ms;
            trace.steps.push(format!("wszystkie warianty słabe — ponowna próba: +{} nowych", cands.len() - before));
            ranked = rank::rank(task, &cands, &ctx);
        }
        trace.ranking = ranked.iter().map(|s| RankRow {
            index: s.index, total: s.total, rejected: s.rejected.clone(),
            criteria: format!("trafność {:.2} · polecenie {:.2} · kontekst {:.2} · poprawność {:.2} · kompletność {:.2} · źródła {:.2} · jasność {:.2}",
                              s.criteria.relevance, s.criteria.compliance, s.criteria.context, s.criteria.correctness,
                              s.criteria.completeness, s.criteria.grounding, s.criteria.clarity),
            preview: cands[s.index].text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect(),
        }).collect();
        trace.timings.push(("ranking", ms(t)));
        let best = ranked.first();
        let all_rejected = best.is_none_or(|b| b.rejected.is_some());
        let (mut text, code, support, compliance, clarity, relevance) = match best {
            Some(b) => (cands[b.index].text.clone(), b.code.clone(), b.support, b.criteria.compliance, b.criteria.clarity, b.criteria.relevance),
            None => (String::new(), None, None, 0.0, 0.0, 0.0),
        };
        trace.tokens.answer = best.map(|b| cands[b.index].tokens).unwrap_or(0);
        let bad_numbers = best.map(|b| b.unsupported_numbers.clone()).unwrap_or_default();
        if !bad_numbers.is_empty() {
            trace.steps.push(format!("liczby spoza źródeł w wybranej odpowiedzi: {}", bad_numbers.join(", ")));
        }
        let quoted_source = match (best, quote) {
            (Some(b), Some((qi, src))) if b.index == qi => Some(src),
            _ => None,
        };
        trace.choice = match best {
            Some(b) if quoted_source.is_some() && b.rejected.is_none() => format!("cytat ze źródła [{}] — wyżej ocenione niż warianty modelu ({:.2})", quoted_source.unwrap() + 1, b.total),
            Some(b) if b.rejected.is_none() => format!("wariant {} — najwyższa ocena łączna {:.2}", b.index + 1, b.total),
            Some(b) => format!("żaden wariant nie spełnił polecenia (najlepszy {}: {})", b.index + 1, b.rejected.clone().unwrap_or_default()),
            None => "brak wariantów".into(),
        };
        if all_rejected && code_task {
            text = format!("Nie udało mi się napisać poprawnego kodu — {} prób, żadna nie przeszła kontroli. Najlepsza próba:\n{}",
                           trace.generated, text);
        }

        // 8. confidence (from evidence, not from the ranking score)
        let conf = confidence::assess(&Evidence {
            needed_facts: decision.retrieve, facts_found: hits.len(), exact_source: hits.iter().any(|h| h.exact),
            support, compliance, clarity, code_syntax_ok: code.as_ref().filter(|c| c.checked).map(|c| c.syntax_ok),
            small_talk: task == TaskType::SmallTalk, contradiction, rejected_all: all_rejected,
            unsupported_numbers: !bad_numbers.is_empty(), quoted: quoted_source.is_some(), relevance, ..Default::default()
        });

        // 9. state & memory
        let artifact = code.as_ref().filter(|c| c.code_likeness >= 0.5).map(|c| c.code.clone());
        let topic = if task == TaskType::Factual { hits.iter().find(|h| h.exact).map(|h| h.title.clone()).or(Some(decision.subject.clone()).filter(|s| !s.is_empty())) } else { None };
        let task_kind_topic = if code_task { Some(format!("kod: {}", resolved.instruction)) } else { topic };
        self.state.finish(msg, &text, &cls, &resolved, None, artifact, !all_rejected, task_kind_topic);
        if self.state.current_task.as_ref().is_some_and(|t| t.kind != TaskKind::Code) && code_task {
            self.state.current_task = resolved.task.clone();
        }
        if let Some(m) = &self.memory {
            let _ = m.record_exchange(msg, &text, cls.primary.name(), self.effort.name());
        }
        trace.timings.push(("razem", ms(t0)));
        Response { text, route: Route::Model { retrieval: decision.retrieve }, confidence: conf, sources: hits, code, trace,
                   unfulfilled: all_rejected, quoted_source }
    }
}
