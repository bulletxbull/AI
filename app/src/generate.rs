//! Candidate generation with the language model (Rust int8 engine from `aether_native`).
//!
//! Two prompt styles: a chat frame (system facts + recent exchanges + message, control tokens) and a code
//! file (the format the model saw in its code corpus: "path/file.py" then the code). Candidates branch from
//! one processed prompt (KV-cache state cloned), duplicates and near-duplicates are detected and replaced by
//! a new attempt at a higher temperature (within the budget), and the report says how many were unique.
//! Hard deadline: no new candidate starts after it.

use aether_native::infer::{self, Model, Rng, State};
use aether_native::tokenizer::Tokenizer;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug)]
pub enum Prompt {
    Chat { system: Option<String>, history: Vec<(String, String)>, user: String },
    Code { language: String, instruction: String, base: Option<String> },
}

#[derive(Clone, Debug)]
pub struct GenRequest {
    pub prompt: Prompt,
    pub n: usize,
    pub regen: usize,
    pub temperature: f32,
    pub two_temperatures: bool,
    pub max_tokens: usize,
    pub deadline: Instant,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub text: String,
    pub tokens: usize,
    pub mean_logprob: f32,
    pub temperature: f32,
}

#[derive(Clone, Debug, Default)]
pub struct GenReport {
    pub candidates: Vec<Candidate>,
    pub generated: usize,
    pub duplicates: usize,
    pub stopped_by_deadline: bool,
    /// tokens in the prompt (input) that the model read
    pub prompt_tokens: usize,
    /// tokens written by the model across all attempts, duplicates included
    pub generated_tokens: usize,
    /// model context window (0 = unknown)
    pub context_window: usize,
    /// wall time spent writing tokens (after the prompt was read), ms
    pub decode_ms: f64,
    /// wall time spent reading the prompt (prefill), ms
    pub prefill_ms: f64,
}

pub trait Generator {
    /// `on_token(candidate index, text piece)` is called exactly once per generated token; the piece is empty
    /// while a token ends in the middle of a UTF-8 character (its text arrives with the next one).
    fn generate(&mut self, req: &GenRequest, on_token: &mut dyn FnMut(usize, &str)) -> GenReport;
    fn description(&self) -> String;
}

fn normalise(s: &str) -> String {
    s.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

fn words(s: &str) -> HashSet<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// Identical after normalisation, or ≥ 85 % word overlap (Jaccard).
pub fn near_duplicate(a: &str, b: &str) -> bool {
    if normalise(a) == normalise(b) {
        return true;
    }
    let (wa, wb) = (words(a), words(b));
    if wa.is_empty() || wb.is_empty() {
        return false; // different after normalisation and nothing to compare word by word
    }
    let inter = wa.intersection(&wb).count() as f32;
    inter / wa.union(&wb).count() as f32 >= 0.85
}

/// Generic candidate loop with duplicate detection, shared by the real model and test doubles.
pub fn collect(req: &GenRequest, mut attempt: impl FnMut(usize, f32, &mut dyn FnMut(usize, &str)) -> Option<Candidate>,
               on_token: &mut dyn FnMut(usize, &str)) -> GenReport {
    let mut rep = GenReport::default();
    let mut extra = req.regen;
    let mut i = 0;
    while rep.candidates.len() < req.n {
        if Instant::now() >= req.deadline && !rep.candidates.is_empty() {
            rep.stopped_by_deadline = true;
            break;
        }
        let base_t = if req.two_temperatures && i % 2 == 1 { req.temperature * 0.6 } else { req.temperature };
        let t = base_t + 0.15 * (req.regen - extra) as f32; // warmer after duplicates
        let Some(c) = attempt(i, t, on_token) else { break };
        rep.generated += 1;
        rep.generated_tokens += c.tokens;
        i += 1;
        if rep.candidates.iter().any(|x| near_duplicate(&x.text, &c.text)) {
            rep.duplicates += 1;
            if extra == 0 {
                // budget for new attempts used up: stop instead of padding the list with copies
                if rep.generated >= req.n + req.regen {
                    break;
                }
                continue;
            }
            extra -= 1;
            continue;
        }
        rep.candidates.push(c);
    }
    rep
}

pub struct LmGenerator {
    model: Model,
    tok: Tokenizer,
    rng: Rng,
    pub path: String,
    /// the model was fine-tuned for conversation (stage "sft"): code tasks use the chat frame too
    pub chat_tuned: bool,
}

/// The "meta" object from an .aew header (step, stage, n_params, …).
pub fn aew_meta(path: &Path) -> Option<serde_json::Value> {
    let bytes = std::fs::read(path).ok()?;
    let n = u32::from_le_bytes(bytes.get(4..8)?.try_into().ok()?) as usize;
    let h: serde_json::Value = serde_json::from_slice(bytes.get(8..8 + n)?).ok()?;
    Some(h["meta"].clone())
}

pub const CODE_SYSTEM: &str = "Odpowiadaj samym kodem w języku";

impl LmGenerator {
    pub fn load(model_path: &Path, tokenizer_path: &Path, quantize: bool) -> Result<LmGenerator, String> {
        let bytes = std::fs::read(model_path).map_err(|e| format!("{}: {e}", model_path.display()))?;
        let model = Model::load(&bytes, quantize)?;
        let tok = Tokenizer::load(tokenizer_path)?;
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
        let chat_tuned = aew_meta(model_path).is_some_and(|m| m["stage"] == "sft");
        Ok(LmGenerator { model, tok, rng: Rng::new(seed), path: model_path.display().to_string(), chat_tuned })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    pub fn max_seq_len(&self) -> usize {
        self.model.cfg.max_seq_len
    }

    fn prompt_ids(&self, prompt: &Prompt, max_tokens: usize) -> (Vec<u32>, Vec<u32>) {
        let sp = |n: &str| self.tok.special(n).expect("special token");
        let limit = self.max_seq_len().saturating_sub(max_tokens + 4);
        match prompt {
            Prompt::Chat { system, history, user } => {
                let render = |sys: Option<&String>, hist: &[(String, String)]| {
                    let mut ids = vec![];
                    if let Some(s) = sys {
                        ids.push(sp("<|system|>"));
                        ids.extend(self.tok.encode(s));
                        ids.push(sp("<|end|>"));
                    }
                    for (u, a) in hist {
                        ids.push(sp("<|user|>"));
                        ids.extend(self.tok.encode(u));
                        ids.push(sp("<|end|>"));
                        ids.push(sp("<|assistant|>"));
                        ids.extend(self.tok.encode(a));
                        ids.push(sp("<|end|>"));
                    }
                    ids.push(sp("<|user|>"));
                    ids.extend(self.tok.encode(user));
                    ids.push(sp("<|end|>"));
                    ids.push(sp("<|assistant|>"));
                    ids
                };
                // drop the oldest exchanges first, then the facts, until it fits
                let mut hist: Vec<(String, String)> = history.clone();
                let mut sys = system.clone();
                loop {
                    let ids = render(sys.as_ref(), &hist);
                    if ids.len() <= limit || (hist.is_empty() && sys.is_none()) {
                        let n = ids.len();
                        return (ids[n.saturating_sub(limit)..].to_vec(), vec![sp("<|end|>"), self.tok.eos()]);
                    }
                    if !hist.is_empty() {
                        hist.remove(0);
                    } else {
                        sys = None;
                    }
                }
            }
            Prompt::Code { language, instruction, base } if self.chat_tuned => {
                // the format of the code examples in the SFT data (app/src/bin/aether_data.rs)
                let user = match base {
                    Some(b) => format!("{instruction}\n\nObecny kod:\n{}", b.trim_end()),
                    None => instruction.clone(),
                };
                let chat = Prompt::Chat { system: Some(format!("{CODE_SYSTEM} {language}.")), history: vec![], user };
                self.prompt_ids(&chat, max_tokens)
            }
            Prompt::Code { language, instruction, base } => {
                // the code corpus format: "<repo>/<path>\n\n<content>"; the task goes into a comment/docstring
                let (ext, comment) = match language.as_str() {
                    "Python" => ("py", "#"),
                    "Rust" => ("rs", "//"),
                    "C++" => ("cpp", "//"),
                    "C" => ("c", "//"),
                    "JavaScript" => ("js", "//"),
                    "TypeScript" => ("ts", "//"),
                    "Go" => ("go", "//"),
                    "Java" => ("java", "//"),
                    "C#" => ("cs", "//"),
                    "Kotlin" => ("kt", "//"),
                    "Swift" => ("swift", "//"),
                    "Ruby" => ("rb", "#"),
                    "PHP" => ("php", "//"),
                    "Zig" => ("zig", "//"),
                    _ => ("txt", "#"),
                };
                let slug: String = crate::knowledge::fold(instruction).chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>()
                    .split('_').filter(|w| w.len() > 2).take(3).collect::<Vec<_>>().join("_");
                let mut text = format!("aether/examples/{}.{ext}\n\n{comment} {instruction}\n", if slug.is_empty() { "program" } else { &slug });
                if let Some(b) = base {
                    text.push_str(b.trim_end());
                    text.push('\n');
                }
                let ids = self.tok.encode(&text);
                let n = ids.len();
                (ids[n.saturating_sub(limit)..].to_vec(), vec![self.tok.eos()])
            }
        }
    }
}

impl Generator for LmGenerator {
    fn description(&self) -> String {
        format!("własny model ({})", self.path)
    }

    fn generate(&mut self, req: &GenRequest, on_token: &mut dyn FnMut(usize, &str)) -> GenReport {
        let (ids, stops) = self.prompt_ids(&req.prompt, req.max_tokens);
        let is_code = matches!(req.prompt, Prompt::Code { .. }) && !self.chat_tuned;
        let penalty = if is_code { 1.15 } else { 1.3 }; // code repeats tokens legitimately, but not whole lines
        let mut base = State::new(&self.model.cfg);
        let t_prefill = Instant::now();
        if self.model.prefill(&mut base, &ids).is_err() {
            return GenReport::default();
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        let t_decode = Instant::now();
        let (model, tok, rng) = (&self.model, &self.tok, &mut self.rng);
        let max_len = model.cfg.max_seq_len;
        let prompt_tokens = ids.len();
        let mut rep = collect(req, |i, t, cb| {
            let mut st = base.clone();
            let mut out: Vec<u32> = vec![];
            let mut lps = vec![];
            let mut shown = 0usize;
            while out.len() < req.max_tokens && st.pos < max_len {
                let shaped = infer::penalize(&st.logits, &st.recent, penalty);
                let tk = infer::sample(&shaped, t.max(0.05), 50, 0.95, rng);
                if stops.contains(&tk) {
                    break;
                }
                lps.push(infer::logprob(&st.logits, tk));
                out.push(tk);
                if model.step(&mut st, tk).is_err() {
                    break;
                }
                let text = tok.decode(&out);
                if !text.ends_with('\u{fffd}') {
                    cb(i, &text[shown.min(text.len())..]);
                    shown = text.len();
                } else {
                    cb(i, ""); // still one token: the counter on screen must match the model's real output
                }
                if is_code && (text.contains("\n\n\n") || text.lines().last().is_some_and(|l| l.ends_with(".py") && !l.contains(' ') && l.contains('/'))) {
                    break;
                }
            }
            let mut text = tok.decode(&out);
            if is_code {
                if let Some(p) = text.find("\n\n\n") {
                    text.truncate(p);
                }
            }
            let mean = if lps.is_empty() { -99.0 } else { lps.iter().sum::<f32>() / lps.len() as f32 };
            Some(Candidate { text: text.trim().to_string(), tokens: out.len(), mean_logprob: mean, temperature: t })
        }, on_token);
        rep.decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
        rep.prefill_ms = prefill_ms;
        rep.prompt_tokens = prompt_tokens;
        rep.context_window = max_len;
        rep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn req(n: usize, regen: usize) -> GenRequest {
        GenRequest { prompt: Prompt::Chat { system: None, history: vec![], user: "hej".into() }, n, regen, temperature: 0.8,
                     two_temperatures: false, max_tokens: 20, deadline: Instant::now() + Duration::from_secs(5) }
    }

    #[test]
    fn duplicates_are_detected_and_not_counted() {
        // 16 identical variants requested → one unique candidate, duplicates reported, bounded attempts
        let rep = collect(&req(16, 3), |_, t, _| Some(Candidate { text: "Cześć! W czym mogę pomóc?".into(), tokens: 6, mean_logprob: -0.1, temperature: t }), &mut |_, _| {});
        assert_eq!(rep.candidates.len(), 1);
        assert!(rep.duplicates >= 3);
        assert!(rep.generated <= 16 + 3);
    }

    #[test]
    fn near_duplicates() {
        assert!(near_duplicate("Cześć! W czym mogę pomóc?", "cześć, w czym mogę  pomóc"));
        assert!(!near_duplicate("Cześć! W czym mogę pomóc?", "Dzień dobry! Co mogę dla ciebie zrobić?"));
    }

    #[test]
    fn distinct_candidates_are_kept_and_warmer_after_duplicates() {
        let texts = ["a b c d", "a b c d", "x y z w", "p q r s"];
        let mut temps = vec![];
        let rep = collect(&req(3, 2), |i, t, _| {
            temps.push(t);
            texts.get(i).map(|s| Candidate { text: s.to_string(), tokens: 4, mean_logprob: -1.0, temperature: t })
        }, &mut |_, _| {});
        assert_eq!(rep.candidates.len(), 3);
        assert_eq!(rep.duplicates, 1);
        assert!(temps[2] > temps[0]);
    }
}
