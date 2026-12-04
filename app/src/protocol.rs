//! AETHER message protocol `aether-msg/1` — structured message content for the web UI.
//!
//! A message is `{"protocol": "aether-msg/1", "blocks": [ … ]}`. Every block is an object with a
//! `type`; the frontend validates each block against its schema and renders unknown or invalid blocks
//! as plain text, never as HTML. Model text travels as a `markdown` block (rendered by the UI's own
//! safe Markdown renderer); the model may embed components in it as a fenced block
//! ```` ```aether-component {json} ``` ```` which goes through the same validation.
//!
//! Block types (fields; `?` = optional):
//!   markdown {text}                      · heading {level 1–4, text}       · paragraph {text}
//!   code {language?, code, filename?}    · terminal {command?, stdout?, stderr?, exit_code?}
//!   status {status: info|success|warning|error, text}   · card {variant: info|success|warning|error, title?, text}
//!   tests {passed, total, items:[{name, passed, case?, detail?}]}
//!   steps {title?, collapsed?, items:[{title, status?: pending|running|done|failed|skipped, note?}]}
//!   progress {value 0–1, label?}         · stats {items:[{label, value}]}
//!   table {headers:[…], rows:[[…]]}      · comparison {headers:[…], rows:[[…]]}
//!   expandable {title, text}             · divider {}          · math {tex, display?}
//!   sources {items:[{n, title, url?, license?}]}   · confidence {level, reasons:[…]}
//!   file {path, note?}                   · image {src (https: or data:image/), alt?}
//!   button {label, action: "send", value}  (sends `value` as the next user message — nothing else)
use crate::assistant::{Response, Route, Trace};
use serde_json::{json, Value};

pub const PROTOCOL: &str = "aether-msg/1";

/// Content blocks of an assistant response.
pub fn blocks(r: &Response) -> Vec<Value> {
    let mut out: Vec<Value> = if !r.components.is_empty() { r.components.clone() } else { vec![json!({"type": "markdown", "text": r.text})] };
    match r.route {
        Route::Calculator => out.push(json!({"type": "status", "status": "success", "text": "obliczone dokładnie kalkulatorem i sprawdzone działaniem odwrotnym"})),
        Route::LogicSolver => out.push(json!({"type": "status", "status": "success", "text": "rozwiązane solverem relacji z niezależnym sprawdzeniem"})),
        Route::Research => out.push(json!({"type": "status", "status": "warning", "text": "brak dostępu do internetu — moduł Research nie jest zaimplementowany"})),
        _ => {}
    }
    if r.unfulfilled && r.components.is_empty() {
        out.push(json!({"type": "status", "status": "warning", "text": "żaden wariant nie spełnił w pełni polecenia — to najlepsza próba"}));
    }
    if !r.sources.is_empty() {
        out.push(json!({"type": "sources", "items": r.sources.iter().enumerate().map(|(i, h)| json!({
            "n": i + 1, "title": h.title, "url": h.url, "license": h.license})).collect::<Vec<_>>()}));
    }
    out
}

/// What the assistant actually did, step by step — the content of the "Myślenie" panel.
pub fn thinking(t: &Trace, fast: bool) -> Vec<String> {
    let mut v = vec![];
    if fast {
        v.push("FASTMODE: jeden wariant, bez ponownych prób i bez rund weryfikacji — rozumowanie ograniczone".into());
    }
    if !t.intents.is_empty() {
        v.push(format!("Rozpoznaję, o co chodzi: {}", t.intents.iter().take(3).map(|(n, s)| format!("{n} {s:.2}")).collect::<Vec<_>>().join(", ")));
    }
    v.extend(t.reasons.iter().take(3).map(|r| format!("  · {r}")));
    if !t.resolution.is_empty() {
        v.push(format!("Kontekst rozmowy: {}", t.resolution));
    }
    v.extend(t.context_notes.iter().map(|n| format!("  · {n}")));
    if let Some(g) = &t.gate {
        v.push(if g.retrieve { format!("Szukam w indeksie wiedzy: „{}” — {}", g.subject, g.reason) } else { format!("Nie szukam w źródłach — {}", g.reason) });
        if g.retrieve {
            v.push(format!("  · znalezione fragmenty: {}", t.sources));
        }
    }
    if t.requested > 0 {
        v.push(format!("Trudność {:.1} → zamawiam {} wariant(ów) odpowiedzi; wygenerowane {}, unikalne {}, duplikaty {}",
                       t.difficulty, t.requested, t.generated, t.unique, t.duplicates));
    }
    v.extend(t.difficulty_reasons.iter().take(3).map(|r| format!("  · {r}")));
    if !t.ranking.is_empty() {
        v.push("Porównuję warianty (7 kryteriów):".into());
        for r in t.ranking.iter().take(5) {
            v.push(format!("  · wariant {} — {:.2}{} — „{}”", r.index + 1, r.total,
                           r.rejected.as_ref().map(|x| format!(" (odrzucony: {x})")).unwrap_or_default(), r.preview.chars().take(80).collect::<String>()));
        }
    }
    v.extend(t.steps.iter().cloned());
    if !t.choice.is_empty() {
        v.push(format!("Wybór: {}", t.choice));
    }
    if !t.timings.is_empty() {
        v.push(format!("Czasy: {}", t.timings.iter().map(|(n, ms)| format!("{n} {ms:.0} ms")).collect::<Vec<_>>().join(" · ")));
    }
    v
}

/// Generation statistics — only what the backend actually measured.
pub fn stats(t: &Trace, elapsed_ms: u64, generation_ms: Option<f64>) -> Value {
    let mut s = json!({"time_ms": elapsed_ms});
    if t.chosen_tokens > 0 {
        s["tokens"] = json!(t.chosen_tokens);
    }
    if let Some(gen_ms) = generation_ms.filter(|g| *g > 0.0 && t.total_tokens > 0) {
        s["generated_tokens"] = json!(t.total_tokens);
        s["tokens_per_s"] = json!(((t.total_tokens as f64) / (gen_ms / 1000.0) * 10.0).round() / 10.0);
    }
    s
}
