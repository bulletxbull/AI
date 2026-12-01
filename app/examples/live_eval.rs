//! Live evaluation with the real model: the spec's tests and the user's session. Writes a Markdown table.
//! cargo run --release -p aether-app --example live_eval > benchmarks/etap-naprawa-live.md
use aether::assistant::{Assistant, Event};
use aether::effort::Level;
use aether::generate::LmGenerator;
use aether::knowledge::Knowledge;
use std::time::Instant;
fn main() {
    std::env::set_var("RAYON_NUM_THREADS", "6");
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap()).join(".aether");
    let run = home.join("runs/chat");
    let cases: &[(&str, &[&str], &str)] = &[
        ("1 powitanie", &["Hej"], "GREETING, wyszukiwanie OFF"),
        ("2 rozmowa", &["Jak się masz?"], "SMALL_TALK, OFF"),
        ("3 kontynuacja", &["Napisz krótki kod w Pythonie", "Ale i tak spróbuj"], "kontynuacja kodu, OFF"),
        ("4 zmiana tematu", &["Napisz program w C++", "A teraz wyjaśnij, czym jest GPU"], "nowy temat"),
        ("5 logika", &["Adam jest starszy od Bartka. Bartek jest starszy od Cezarego. Cezary jest starszy od Daniela. Kto jest najmłodszy?"], "Daniel"),
        ("6 matematyka", &["5323 × 3242"], "17257166"),
        ("7 zbędny retrieval", &["Ooo widzę, że dużo już rozumiesz"], "SMALL_TALK, OFF"),
        ("8 modyfikacja", &["Zrób mi kalkulator w Pythonie", "Dodaj obsługę dzielenia"], "modyfikacja kodu"),
        ("sesja: ooo", &["ooo widzę że rozumiesz dużo już"], "bez Krytycznego racjonalizmu"),
        ("sesja: pomocy", &["pomocy"], "bez klubów piłkarskich"),
        ("sesja: spróbuj", &["ooo widzę że rozumiesz dużo już", "napisz krótki kod w python", "ale i tak spróbuj"], "kontynuacja kodu"),
        ("fakt", &["Kim był Mikołaj Kopernik?"], "astronom, 1473"),
        ("dopytanie", &["Kim był Mikołaj Kopernik?", "a kiedy umarł?"], "1543"),
        ("II wojna", &["kiedy zaczęła się II wojna światowa"], "1939"),
    ];
    println!("| test | oczekiwane | intencja | kontekst | wyszukiwanie | warianty (wyg./unik.) | komponent | pewność | czas | odpowiedź |");
    println!("|---|---|---|---|---|---|---|---|---:|---|");
    for (name, turns, expected) in cases {
        let gen = LmGenerator::load(&run.join("model.aew"), &run.join("tokenizer.json"), true).unwrap();
        let mut a = Assistant::new(Some(Box::new(gen)), Knowledge::open(&home.join("data/knowledge.sqlite3")).ok(), None, Level::High);
        let mut last = None;
        let t = Instant::now();
        for m in *turns {
            last = Some(a.respond(m, &mut |_e: Event| {}));
        }
        let r = last.unwrap();
        let g = r.trace.gate.as_ref().map(|g| if g.retrieve { format!("ON ({})", r.sources.len()) } else { "OFF".into() }).unwrap_or("–".into());
        let comp = match r.quoted_source { Some(n) => format!("cytat [{}]", n + 1), None => r.route.label().into() };
        println!("| {name} | {expected} | {} | {} | {g} | {}/{} | {comp} | {} | {:.2} s | {} |",
                 r.trace.intents.first().map(|i| i.0.clone()).unwrap_or_default(), r.trace.resolution,
                 r.trace.generated, r.trace.unique, r.confidence.level.label(), t.elapsed().as_secs_f64(),
                 r.text.replace('\n', " ⏎ ").replace('|', "/").chars().take(110).collect::<String>());
    }
}
