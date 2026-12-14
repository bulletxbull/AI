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
    /// Execution Environment: generated, compiled and tested in the sandbox
    CodeLoop { verified: bool },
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
            Route::CodeLoop { verified: true } => "model + testy w piaskownicy",
            Route::CodeLoop { verified: false } => "model + piaskownica (niezweryfikowane)",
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
    /// tokens of the chosen answer / of all generated candidates (for tok/s statistics)
    pub chosen_tokens: usize,
    pub total_tokens: usize,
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
    /// structured message components (see `protocol`), e.g. code-loop test results
    pub components: Vec<serde_json::Value>,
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
    /// Execution Environment (sandbox, toolchains, workspace); None = code is only parsed, never run
    pub exec: Option<crate::exec::ExecEnv>,
    /// FASTMODE: one candidate, no retries, no verification rounds — reported in the trace
    pub fast: bool,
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
        Assistant { generator, knowledge, memory, state, effort, exec: None, fast: false }
    }

    fn done(&mut self, msg: &str, text: String, route: Route, conf: Confidence, cls: &Classification,
            resolved: &crate::context::Resolved, explanation: Option<Explainable>, mut trace: Trace, t0: Instant) -> Response {
        self.state.finish(msg, &text, cls, resolved, explanation, None, true, None);
        if let Some(m) = &self.memory {
            let _ = m.record_exchange(msg, &text, cls.primary.name(), self.effort.name());
        }
        trace.timings.push(("razem", ms(t0)));
        Response { text, route, confidence: conf, sources: vec![], code: None, trace, unfulfilled: false, quoted_source: None, components: vec![] }
    }

    pub fn respond(&mut self, msg: &str, on: &mut dyn FnMut(Event)) -> Response {
        let t0 = Instant::now();
        let profile = if self.fast { effort::fastmode(self.effort.profile()) } else { self.effort.profile() };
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
        // Execution Environment: write → compile → test → fix, instead of judging code by its look
        if code_task && self.exec.as_ref().is_some_and(|e| e.sandbox.available()) {
            let lang = language.as_deref().and_then(crate::exec::toolchain::Language::parse);
            if let Some(lang) = lang {
                return self.code_loop(msg, lang, &cls, &resolved, &profile, trace, t0, on);
            }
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
        if let Some(b) = best {
            trace.chosen_tokens = cands[b.index].tokens;
        }
        trace.total_tokens = cands.iter().map(|c| c.tokens).sum();
        let all_rejected = best.is_none_or(|b| b.rejected.is_some());
        let (mut text, code, support, compliance, clarity, relevance) = match best {
            Some(b) => (cands[b.index].text.clone(), b.code.clone(), b.support, b.criteria.compliance, b.criteria.clarity, b.criteria.relevance),
            None => (String::new(), None, None, 0.0, 0.0, 0.0),
        };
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
                   unfulfilled: all_rejected, quoted_source, components: vec![] }
    }
}

impl Assistant {
    /// The Code Testing Loop with the language model as the code source. Confidence comes from test
    /// results: HIGH only when independent tests passed in the sandbox.
    #[allow(clippy::too_many_arguments)]
    fn code_loop(&mut self, msg: &str, lang: crate::exec::toolchain::Language, cls: &Classification, resolved: &crate::context::Resolved,
                 profile: &effort::Profile, mut trace: Trace, t0: Instant, on: &mut dyn FnMut(Event)) -> Response {
        use crate::exec::coder::{Budget, Coder, CoderEvent, ModelSource, Verification};
        let env = self.exec.as_ref().unwrap();
        let work_root = match env.workspace.scratch("kod") {
            Ok(d) => d,
            Err(e) => {
                let text = format!("Nie mogę przygotować katalogu zadania: {e}");
                let conf = Confidence { level: crate::confidence::Level::Unknown, reasons: vec![text.clone()] };
                return self.done(msg, text, Route::CodeLoop { verified: false }, conf, cls, resolved, None, trace, t0);
            }
        };
        let coder = Coder { sandbox: &env.sandbox, toolchains: &env.toolchains, work_root };
        let budget = Budget::from_effort(profile);
        let generator = self.generator.as_mut().unwrap();
        let mut source = ModelSource { generator: generator.as_mut(), max_tokens: profile.max_new_tokens };
        on(Event::Stage(&format!("pętla kodu: {} · do {} prób × {} wariantów", lang.name(), budget.max_attempts, budget.candidates_per_attempt)));
        // task memory: the task survives a closed session (plan, result, files)
        let task_id = self.memory.as_ref().and_then(|m| m.data().create_task(&resolved.instruction, m.project.get(), &serde_json::json!({})).ok());
        let out = coder.solve(&mut source, &resolved.instruction, lang, &budget, &mut |e| match e {
            CoderEvent::Plan(p) => {
                let last = p.steps.iter().rev().find(|s| s.status != crate::exec::planner::StepStatus::Pending).map(|s| s.title.clone()).unwrap_or_default();
                on(Event::Stage(&format!("plan: {last}")));
            }
            CoderEvent::Candidate { attempt, index, total, summary } => on(Event::Stage(&format!("próba {attempt}, wariant {index}/{total}: {summary}"))),
        });
        // save the result into the active project — only code that passed its checks
        let mut saved = None;
        let usable = matches!(out.verification, Verification::Verified { .. } | Verification::RanOnly { ran_ok: true, .. });
        if let (Some(code), Some(m), true) = (&out.code, &self.memory, usable) {
            if let Some(pid) = m.project.get() {
                if let Ok(p) = m.data().project(pid) {
                    let rel = format!("{}/{}", p.workspace_path, lang.source_file());
                    if env.workspace.write(&rel, code).is_ok() {
                        let _ = m.data().sync_project_files(&env.workspace, pid);
                        saved = Some(format!("{}/{}", p.name, lang.source_file()));
                    }
                }
            }
        }
        if let (Some(tid), Some(m)) = (task_id, &self.memory) {
            let ok = matches!(out.verification, Verification::Verified { .. } | Verification::RanOnly { ran_ok: true, .. });
            let _ = m.data().update_task(tid, if ok { "done" } else { "failed" }, &serde_json::to_value(&out.plan).unwrap_or_default(),
                &serde_json::json!({"language": lang.name(), "code": out.code, "status": out.status_line(), "attempts": out.attempts.len(),
                                    "dir": out.dir.as_ref().map(|d| env.workspace.display(d))}), false);
        }
        trace.steps.push(format!("pętla kodu ({} ms): testy {} ({}), prób {}", out.elapsed_ms, out.tests.len(),
                                 out.concept.unwrap_or("brak biblioteki — tylko uruchomienie"), out.attempts.len()));
        trace.steps.extend(out.plan.render().lines().map(|l| format!("  {l}")));
        trace.generated = out.attempts.iter().map(|a| a.evaluations.len()).sum();
        trace.unique = trace.generated;
        trace.requested = budget.candidates_per_attempt * budget.max_attempts;
        let verified = matches!(out.verification, Verification::Verified { .. });
        let (level, reason) = match &out.verification {
            Verification::Verified { tests } => (crate::confidence::Level::High, format!("kod przeszedł {tests} niezależnych testów w piaskownicy (kompilacja + uruchomienie)")),
            Verification::RanOnly { ran_ok: true, .. } => (crate::confidence::Level::Medium, "kod się kompiluje i uruchamia, ale brak niezależnych testów — poprawność niesprawdzona".into()),
            Verification::EnvironmentMissing(m) => (crate::confidence::Level::Unknown, format!("nie można sprawdzić: {m}")),
            other => (crate::confidence::Level::Low, match other {
                Verification::Partial { passed, total } => format!("przechodzi tylko {passed} z {total} testów"),
                _ => out.status_line(),
            }),
        };
        let mut text = String::new();
        if let Some(code) = &out.code {
            text.push_str(&format!("```{}\n{}\n```\n", lang.name().to_lowercase(), code.trim_end()));
        }
        text.push_str(&out.status_line());
        if let Some(best) = out.best() {
            if let Some(t) = &best.tests {
                for (case, o) in out.tests.iter().zip(t.outcomes.iter()).take(8) {
                    text.push_str(&format!("\n  {} {} — {}{}", if o.passed { "✔" } else { "✘" }, o.name, case.describe(),
                                           if o.passed { String::new() } else { format!(": {}", o.detail) }));
                }
            }
        }
        if let Some(s) = &saved {
            text.push_str(&format!("\nZapisano w projekcie: {s}"));
        } else if let Some(d) = &out.dir {
            text.push_str(&format!("\nPliki zadania: workspace/{}", env.workspace.display(d)));
        }
        let code_report = out.code.as_ref().map(|c| CodeReport {
            language: lang.name().into(), code: c.clone(), checked: true,
            syntax_ok: !matches!(&out.verification, Verification::Failed(d) if d.kind == crate::exec::analyze::FailureKind::CompileError),
            error_nodes: 0, lines: c.lines().count(), code_likeness: 1.0,
        });
        let conf = Confidence { level, reasons: vec![reason] };
        let artifact = out.code.clone();
        self.state.finish(msg, &text, cls, resolved, None, artifact, verified, Some(format!("kod: {}", resolved.instruction)));
        if let Some(m) = &self.memory {
            let _ = m.record_exchange(msg, &text, cls.primary.name(), self.effort.name());
        }
        trace.timings.push(("pętla kodu", out.elapsed_ms as f64));
        trace.timings.push(("razem", ms(t0)));
        let unfulfilled = !verified && !matches!(out.verification, Verification::RanOnly { ran_ok: true, .. });
        // structured components for the web UI (same information as `text`)
        let mut components = vec![];
        if let Some(code) = &out.code {
            components.push(serde_json::json!({"type": "code", "language": lang.name(), "filename": lang.source_file(), "code": code}));
        }
        let ran_ok = matches!(out.verification, Verification::RanOnly { ran_ok: true, .. });
        components.push(serde_json::json!({"type": "status", "status": if verified { "success" } else if ran_ok { "warning" } else { "error" }, "text": out.status_line()}));
        if let Some(t) = out.best().and_then(|b| b.tests.as_ref()) {
            let items: Vec<serde_json::Value> = out.tests.iter().zip(t.outcomes.iter()).map(|(c, o)| serde_json::json!({
                "name": o.name, "passed": o.passed, "case": c.describe(), "detail": if o.passed { String::new() } else { o.detail.clone() }})).collect();
            components.push(serde_json::json!({"type": "tests", "passed": t.passed(), "total": t.outcomes.len(), "items": items}));
        }
        components.push(serde_json::json!({"type": "steps", "title": "Plan i przebieg zadania", "collapsed": true,
            "items": out.plan.steps.iter().map(|s| serde_json::json!({"title": s.title, "status": format!("{:?}", s.status).to_lowercase(), "note": s.note})).collect::<Vec<_>>()}));
        if let Some(s) = &saved {
            components.push(serde_json::json!({"type": "file", "path": s, "note": "zapisano w aktywnym projekcie"}));
        }
        Response { text, route: Route::CodeLoop { verified }, confidence: conf, sources: vec![], code: code_report, trace, unfulfilled, quoted_source: None, components }
    }
}

/// Result of [`Assistant::continue_answer`].
pub struct Continuation {
    /// the new text exactly as generated (to be appended to the partial answer)
    pub added: String,
    pub tokens: usize,
    pub generation_ms: f64,
}

impl Assistant {
    /// Continue an answer that was cut off (Stop button or token limit): the model receives the
    /// conversation frame and the partial answer, and writes on from its last token. One candidate,
    /// no ranking — the continuation is the model's own text and is labelled as such by the caller.
    pub fn continue_answer(&mut self, user: &str, partial: &str, history: Vec<(String, String)>, on: &mut dyn FnMut(Event)) -> Option<Continuation> {
        let profile = self.effort.profile();
        let g = self.generator.as_mut()?;
        let req = GenRequest {
            prompt: Prompt::Continue { history, user: user.to_string(), partial: partial.to_string() },
            n: 1, regen: 0, temperature: 0.7, two_temperatures: false, max_tokens: profile.max_new_tokens,
            deadline: Instant::now() + Duration::from_millis(profile.time_budget_ms),
        };
        on(Event::Stage("kontynuuję przerwaną odpowiedź od jej ostatniego słowa"));
        let t = Instant::now();
        let mut added = String::new();
        on(Event::CandidateStart(0));
        let rep = g.generate(&req, &mut |i, piece| {
            added.push_str(piece);
            on(Event::CandidateToken(i, piece));
        });
        on(Event::CandidateDone(0));
        let tokens = rep.candidates.first().map(|c| c.tokens).unwrap_or(0);
        Some(Continuation { added, tokens, generation_ms: t.elapsed().as_secs_f64() * 1000.0 })
    }
}
