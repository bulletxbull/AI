//! Code-generation evaluation through the full assistant pipeline with the real model.
//! For each request: does the chosen answer contain code that a real parser accepts (tree-sitter)?
//! cargo run --release -p aether-app --example code_eval -- <label> [run]
use aether::assistant::{Assistant, Event};
use aether::effort::Level;
use aether::generate::LmGenerator;

const REQUESTS: &[&str] = &[
    "napisz kalkulator w python",
    "napisz kod w python",
    "Napisz funkcję w Pythonie, która dodaje dwie liczby",
    "Napisz funkcję w Pythonie, która zwraca największy element listy",
    "Napisz funkcję w Pythonie, która odwraca napis",
    "Napisz funkcję w Pythonie, która sprawdza, czy liczba jest pierwsza",
    "Napisz funkcję w Pythonie: Return the sum of a list of numbers",
    "Napisz funkcję w Pythonie: Read a file and return its lines",
    "Napisz funkcję w Pythonie, która liczy silnię",
    "Napisz pętlę w Pythonie, która wypisuje liczby od 1 do 10",
    "Napisz funkcję w Ruście, która dodaje dwie liczby",
    "Zrób mi kalkulator w Pythonie",
];

fn main() {
    std::env::set_var("RAYON_NUM_THREADS", "6");
    let label = std::env::args().nth(1).unwrap_or("pomiar".into());
    let run = std::env::args().nth(2).unwrap_or("chat".into());
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap()).join(".aether");
    let dir = home.join("runs").join(&run);
    let gen = LmGenerator::load(&dir.join("model.aew"), &dir.join("tokenizer.json"), true).unwrap();
    let step = aether::generate::aew_meta(&dir.join("model.aew")).map(|m| m["step"].clone()).unwrap_or_default();
    let mut a = Assistant::new(Some(Box::new(gen)), None, None, Level::High);
    let (mut code, mut valid) = (0, 0);
    println!("## {label} (model {run}, krok {step}, effort HIGH)\n\n| polecenie | kod? | składnia | wybrana odpowiedź |\n|---|---|---|---|");
    for r in REQUESTS {
        a.state = Default::default();
        let resp = a.respond(r, &mut |_e: Event| {});
        let c = resp.code.clone();
        let is_code = c.as_ref().is_some_and(|c| c.code_likeness >= 0.5);
        let ok = c.as_ref().is_some_and(|c| c.syntax_ok) && is_code && !resp.unfulfilled;
        code += is_code as i32;
        valid += ok as i32;
        let shown = c.map(|c| c.code).unwrap_or(resp.text.clone());
        println!("| {r} | {} | {} | `{}` |", if is_code { "tak" } else { "nie" }, if ok { "✔" } else { "✘" },
                 shown.replace('\n', " ⏎ ").replace('|', "/").replace('`', "'").chars().take(110).collect::<String>());
    }
    println!("\n**{label}: kod w {code}/{n}, poprawna składnia w {valid}/{n}**", n = REQUESTS.len());
}
